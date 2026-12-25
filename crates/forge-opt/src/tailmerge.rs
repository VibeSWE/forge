//! Tail merging: blocks that end with the same instructions and the same
//! terminator (a jump, branch, or switch to the same blocks, a return, a
//! trap, or an `invoke` with equivalent destinations) share one copy
//! of those instructions.
//!
//! ```text
//! block3:  v9 = iconst.i32 2;  v10 = call @alloc(..); store v9, v10+56; ...; jump block7(v10)
//! block4:  v20 = iconst.i32 1; v21 = call @alloc(..); store v20, v21+56; ...; jump block7(v21)
//!   =>
//! block3:  v9 = iconst.i32 2;  jump block9(v9)
//! block4:  v20 = iconst.i32 1; jump block9(v20)
//! block9(v30: i32): v31 = call @alloc(..); store v30, v31+56; ...; jump block7(v31)
//! ```
//! A constructor inlined in every arm of a `match` (one boxed `Hir` per
//! assertion kind, one error value per parser failure) leaves arms that
//! differ only in a constant or an operand computed before them. The
//! common suffix of such blocks moves to a new block; each operand that
//! differs between them becomes a parameter of that block. Instructions
//! whose results are used outside their block never move, and the
//! constants of the suffix stay where they are (the new block gets its
//! own copies of the ones all agree on).
//!
//! Under `panic=unwind` the arms end with an `invoke` instead of a jump:
//! its invoking call moves with it (the shared tail holds at least that
//! call, right before the `invoke`, as the verifier wants), and the
//! arguments of both edges are operands like the others. What the tail
//! passes the unwind edge was computed before the call, as it was in each
//! arm.
//!
//! In split form (`forge_ir::unwind::split_unwind_edges`) every `invoke`
//! has a landing pad of its own, most often one that only jumps to the
//! cleanup with its exception and values computed before the call, and the
//! normal edge of a call that panics a `trap` of its own:
//!
//! ```text
//! block16: call @handle_alloc_error(v62, v63); invoke block17, unwind block19
//! block17: trap 1
//! block19: v59 = landingpad; jump block1362(v59, v61, v18)
//! ```
//! Such edges compare by what they do (the cleanup they jump to, the
//! exception's place among its arguments; the trap code), and what such a
//! pad passes besides the exception is an operand of the `invoke`. The
//! shared tail gets a pad of its own that passes the same values (from the
//! tail's parameters where they differ); the arms' pads and traps go.
//!
//! Before that, `sink_stores` moves the stores that every predecessor
//! of a join makes to the same address, right before jumping to it, into
//! the join: the stored values that differ become parameters of the join
//! (`FORGE_NO_STORE_SINK=1` turns this off).
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;

/// Longest suffix compared (instructions, the jump included).
const MAX_TAIL: usize = 64;
/// Parameters of a shared tail, at most.
const MAX_PARAMS: usize = 6;
/// Instructions a merge must save, at least.
const MIN_SAVED: isize = 1;
/// Blocks compared with one leader, at most.
const MAX_CANDS: usize = 64;

#[inline]
fn is_konst(d: &InstData) -> bool {
    matches!(d, InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } | InstData::SymbolAddr { .. } | InstData::StackAddr { .. })
}

/// The constant behind an operand, if it is one.
fn konst(f: &Function, v: Value) -> Option<InstData> {
    let d = f.value_inst_data(v)?;
    is_konst(d).then_some(*d)
}

/// `i` with its operands blanked out (`None`: never moved).
fn shape(f: &Function, decls: &ModuleDecls, i: Inst) -> Option<InstData> {
    let mut d = *f.inst(i);
    let z = Value::new(0);
    let blank = |l: ValueList| ValueList { start: 0, len: l.len };
    // A guaranteed tail call stays whole in its arm: shared, its marker
    // would get the callee as a block parameter (no `return_call` of a
    // function by its name is left) or its result would reach the call
    // through one (next to another arm's plain call of the same signature).
    if crate::util::is_musttail_call(f, decls, i) {
        return None;
    }
    match &mut d {
        InstData::Call { callee, args } => {
            // Inline `asm!` calls can depend on their `[rip]` position and
            // require literal `symbol_addr` operands for `sym` relocations
            // rather than block parameters.
            if crate::util::is_inline_asm_call(decls, *callee) {
                return None;
            }
            *args = blank(*args);
        }
        InstData::CallIndirect { callee, args, .. } => {
            *callee = z;
            *args = blank(*args);
        }
        InstData::Jump { dest } => dest.args = blank(dest.args),
        InstData::Return { args } => *args = blank(*args),
        InstData::Brif { cond, then_dest, else_dest } => {
            *cond = z;
            then_dest.args = blank(then_dest.args);
            else_dest.args = blank(else_dest.args);
        }
        InstData::Invoke { normal, unwind, .. } => {
            normal.args = blank(normal.args);
            unwind.args = blank(unwind.args);
        }
        InstData::Trap { .. } => {}
        InstData::LandingPad | InstData::Switch { .. } | InstData::TlsAddr { .. } => {
            return None;
        }
        _ => crate::inline::remap_fixed(&mut d, |_| z),
    }
    Some(d)
}

/// Where an edge of an `invoke` leads, compared by what it does.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum Dest {
    /// This block (its arguments are operands of the `invoke`).
    Block(Block),
    /// A block without parameters that only traps, with this code.
    Trap(TrapCode),
    /// A landing pad that only jumps on ([`pad_jump`]): where to, and a bit
    /// per argument of that jump that is the exception it landed with.
    Pad { to: Block, exc: u64 },
}

/// How an `invoke` ends its block.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
struct InvokeEnd {
    catch: bool,
    normal: Dest,
    unwind: Dest,
}

/// How a block ends: the blocks whose tails may merge end the same way.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum End {
    Jump(Block),
    Return,
    Brif(Block, Block),
    Switch { default: Block, cases: usize },
    Trap(TrapCode),
    Invoke(InvokeEnd),
}

/// Match labels and destinations in operand order. The selector and the
/// values passed by each edge are compared as operands of the tail.
fn same_switch(f: &Function, a: SwitchRef, b: SwitchRef) -> bool {
    let (a, b) = (&f.switches[a.index()], &f.switches[b.index()]);
    let edge = |(label, bc): &(u64, BlockCall)| (*label, bc.block, bc.args.len);
    a.default.block == b.default.block
        && a.default.args.len == b.default.args.len
        && a.cases.iter().map(edge).eq(b.cases.iter().map(edge))
}

/// `b` only traps (without parameters): with what code.
fn trap_only(f: &Function, b: Block) -> Option<TrapCode> {
    match *f.block_insts(b) {
        [t] if f.block_params(b).is_empty() => match *f.inst(t) {
            InstData::Trap { code } => Some(code),
            _ => None,
        },
        _ => None,
    }
}

/// `pad` only passes on what it landed with: `e = landingpad`, `jump
/// to(..)` to another block, without parameters. Its exception and jump.
fn pad_jump(f: &Function, pad: Block) -> Option<(Value, BlockCall)> {
    let &[lp, j] = f.block_insts(pad) else { return None };
    let (InstData::LandingPad, InstData::Jump { dest }) = (*f.inst(lp), *f.inst(j)) else { return None };
    let e = f.first_result(lp);
    (f.block_params(pad).is_empty() && dest.block != pad && dest.args.len <= 64 && f.resolve(e) == e).then_some((e, dest))
}

/// How the `invoke` `t` ends its block (`None`: `t` is not one).
fn invoke_end(f: &Function, t: Inst) -> Option<InvokeEnd> {
    let InstData::Invoke { normal, unwind, catch } = *f.inst(t) else { return None };
    let normal = match trap_only(f, normal.block) {
        Some(code) if normal.args.is_empty() => Dest::Trap(code),
        _ => Dest::Block(normal.block),
    };
    let unwind = match pad_jump(f, unwind.block) {
        Some((e, dest)) => {
            let args = f.list(dest.args);
            let exc = (0..args.len()).filter(|&k| f.resolve(args[k]) == e).fold(0u64, |m, k| m | 1u64 << k);
            Dest::Pad { to: dest.block, exc }
        }
        None => Dest::Block(unwind.block),
    };
    Some(InvokeEnd { catch, normal, unwind })
}

/// The operands of `i` as tails compare them: those of an `invoke` whose
/// landing pad only jumps on ([`Dest::Pad`]) end with what that pad
/// passes, the exception aside.
fn operands(f: &Function, i: Inst) -> SmallVec<[Value; 4]> {
    let mut ops = f.inst_args(i);
    if let InstData::Invoke { unwind, .. } = *f.inst(i)
        && let Some((e, dest)) = pad_jump(f, unwind.block)
    {
        ops.extend(f.list(dest.args).iter().copied().filter(|&a| f.resolve(a) != e));
    }
    ops
}

/// The exception of the landing pad of `t`, when that pad only jumps on,
/// is used by that jump alone (the pad goes when the tails merge).
fn pad_local(f: &Function, t: Inst, ext: &[bool]) -> bool {
    match *f.inst(t) {
        InstData::Invoke { unwind, .. } => pad_jump(f, unwind.block).is_none_or(|(e, _)| !ext.get(e.index()).copied().unwrap_or(true)),
        _ => true,
    }
}

/// What the `invoke` ending `b` has of its own that goes with it, beyond
/// what the one ending `a` has, in machine instructions roughly: a landing
/// pad that only jumps on (the jump and the moves of what it passes), a
/// block that only traps.
fn own_ends(f: &Function, a: Block, b: Block) -> isize {
    let edges = |x: Block| match f.terminator(x).map(|t| *f.inst(t)) {
        Some(InstData::Invoke { normal, unwind, .. }) => Some((normal.block, unwind.block)),
        _ => None,
    };
    let (Some((na, ua)), Some((nb, ub))) = (edges(a), edges(b)) else { return 0 };
    let trap = (nb != na && trap_only(f, nb).is_some()) as isize;
    let pad = match pad_jump(f, ub) {
        Some((_, dest)) if ub != ua => 1 + dest.args.len as isize / 2,
        _ => 0,
    };
    trap + pad
}

/// How an operand of the shared tail is obtained.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Src {
    /// Result `r` of the `k`-th instruction from the end of the tail.
    Internal(u32, u32),
    /// The same value in every block.
    Shared(Value),
    /// The same constant in every block (the leader's).
    Const(Value),
    /// Differs: a parameter of the tail block.
    Param,
}

/// Fast comparison of operand types without allocating two `SmallVec`s in the
/// common non-`Invoke` case.
#[inline]
fn same_operand_types(f: &Function, x: Inst, y: Inst) -> bool {
    match (*f.inst(x), *f.inst(y)) {
        (InstData::Store { value: v1, addr: a1, .. }, InstData::Store { value: v2, addr: a2, .. }) => {
            f.value_type(v1) == f.value_type(v2) && f.value_type(a1) == f.value_type(a2)
        }
        (InstData::Load { addr: a1, .. }, InstData::Load { addr: a2, .. }) => {
            f.value_type(a1) == f.value_type(a2)
        }
        (InstData::Binary { args: [a1, b1], .. }, InstData::Binary { args: [a2, b2], .. })
        | (InstData::Icmp { args: [a1, b1], .. }, InstData::Icmp { args: [a2, b2], .. }) => {
            f.value_type(a1) == f.value_type(a2) && f.value_type(b1) == f.value_type(b2)
        }
        (InstData::Unary { arg: a1, .. }, InstData::Unary { arg: a2, .. }) => {
            f.value_type(a1) == f.value_type(a2)
        }
        (InstData::Select { cond: c1, args: [a1, b1] }, InstData::Select { cond: c2, args: [a2, b2] }) => {
            f.value_type(c1) == f.value_type(c2) && f.value_type(a1) == f.value_type(a2) && f.value_type(b1) == f.value_type(b2)
        }
        (InstData::Call { args: l1, .. }, InstData::Call { args: l2, .. })
        | (InstData::Return { args: l1 }, InstData::Return { args: l2 }) => {
            let (s1, s2) = (f.list(l1), f.list(l2));
            s1.len() == s2.len() && s1.iter().zip(s2).all(|(&u, &v)| f.value_type(u) == f.value_type(v))
        }
        (InstData::Jump { dest: d1 }, InstData::Jump { dest: d2 }) => {
            let (s1, s2) = (f.list(d1.args), f.list(d2.args));
            s1.len() == s2.len() && s1.iter().zip(s2).all(|(&u, &v)| f.value_type(u) == f.value_type(v))
        }
        (InstData::Trap { .. }, InstData::Trap { .. }) => true,
        _ => operands(f, x).iter().map(|&v| f.value_type(v)).eq(operands(f, y).iter().map(|&v| f.value_type(v))),
    }
}

/// Matched non-constant instructions of `a` and `b` from the end (index 0:
/// the terminators), compared by shape only (invokes by [`invoke_end`]).
fn walk(f: &Function, decls: &ModuleDecls, a: Block, b: Block, ext: &[bool], preserve_extracts: bool, out: &mut SmallVec<[(Inst, Inst); 16]>) {
    out.clear();
    let (ia, ib) = (f.block_insts(a), f.block_insts(b));
    let (mut pa, mut pb) = (ia.len(), ib.len());
    loop {
        while pa > 0 && is_konst(f.inst(ia[pa - 1])) {
            pa -= 1;
        }
        while pb > 0 && is_konst(f.inst(ib[pb - 1])) {
            pb -= 1;
        }
        if pa == 0 || pb == 0 || out.len() >= MAX_TAIL {
            return;
        }
        let (x, y) = (ia[pa - 1], ib[pb - 1]);
        let (dx, dy) = (f.inst(x), f.inst(y));
        if std::mem::discriminant(dx) != std::mem::discriminant(dy) {
            return;
        }
        // Invokes by where their edges lead, and only with pads that can go.
        let same = match (*dx, *dy) {
            (InstData::Invoke { .. }, InstData::Invoke { .. }) => invoke_end(f, x) == invoke_end(f, y) && pad_local(f, x, ext) && pad_local(f, y, ext),
            (InstData::Switch { table: a, .. }, InstData::Switch { table: b, .. }) => same_switch(f, a, b),
            _ => {
                let s = shape(f, decls, x);
                s.is_some() && s == shape(f, decls, y)
            }
        };
        if !same {
            return;
        }
        // Different byte-aligned immediate shifts selecting a narrow
        // integer field should stay in their own arms. Factoring them
        // into a parameterized shift creates a count register, a
        // variable shift and often an extra move on every dispatch.
        // Keep merging the already matched common suffix.
        if preserve_extracts
            && !(f.blocks[a.index()].cold && f.blocks[b.index()].cold)
            && !(f.pgo_block_counts.get(a.index()) == Some(&0) && f.pgo_block_counts.get(b.index()) == Some(&0))
            && let (InstData::Binary { op: BinaryOp::Ushr, args: [_, ax] },
                    InstData::Binary { op: BinaryOp::Ushr, args: [_, ay] }) = (*dx, *dy)
            && let (Some((_, cx)), Some((_, cy))) = (crate::util::iconst_of(f, ax), crate::util::iconst_of(f, ay))
            && cx != cy && cx > 0 && cy > 0 && cx < 64 && cy < 64
            && cx % 8 == 0 && cy % 8 == 0
            && f.value_type(f.first_result(x)) == Type::I64
            && f.value_type(f.first_result(y)) == Type::I64
            && out.last().is_some_and(|&(tx, ty)| {
                let field = |trunc, shift, amount| {
                    matches!(*f.inst(trunc), InstData::Unary { op: UnaryOp::Trunc, ty: t @ (Type::I8 | Type::I16 | Type::I32), arg }
                        if f.resolve(arg) == f.first_result(shift) && amount + u128::from(t.bits()) <= 64)
                };
                field(tx, x, cx) && field(ty, y, cy)
            })
        {
            return;
        }
        if f.inst_results(x).any(|v| ext[v.index()]) || f.inst_results(y).any(|v| ext[v.index()]) {
            return;
        }
        // The same types (a store's width is its value's).
        if !f.inst_results(x).map(|v| f.value_type(v)).eq(f.inst_results(y).map(|v| f.value_type(v)))
            || !same_operand_types(f, x, y)
        {
            return;
        }
        out.push((x, y));
        pa -= 1;
        pb -= 1;
    }
}

type ParamPlan = (Vec<Src>, Vec<SmallVec<[Value; 8]>>);

/// Operand sources and parameter tuples of the first `len` instructions of
/// the tail shared by `members = 0..n_members` (`0` is the leader), or `None`
/// if some operand is computed inside one tail and not at the same place in
/// another, or if more than [`MAX_PARAMS`] parameters would be needed.
///
/// `tail_pos[inst.index()] == (gen, m, k)` identifies instruction `inst` at
/// position `k` of member `m` in O(1) without per-candidate hash maps, using
/// that candidate blocks (and therefore their instructions) are disjoint.
fn classify_with_params(
    f: &Function,
    all_ops: &[Vec<SmallVec<[Value; 4]>>],
    tail_pos: &[(u32, u16, u8)],
    epoch: u32,
    n_members: usize,
    len: usize,
) -> Option<ParamPlan> {
    let internal = |v: Value, m: usize| -> Option<(u32, u32)> {
        if let ValueDef::Result(di, r) = f.value_def(v)
            && let Some(&(g, dm, dk)) = tail_pos.get(di.index())
            && g == epoch
            && dm as usize == m
            && (dk as usize) < len
        {
            Some((dk as u32, r as u32))
        } else {
            None
        }
    };
    let mut srcs = Vec::new();
    let mut tuples: Vec<SmallVec<[Value; 8]>> = Vec::new();
    let mut tup: SmallVec<[Value; 8]> = SmallVec::new();
    for k in 0..len {
        let lead_ops = &all_ops[0][k];
        for s in 0..lead_ops.len() {
            let u = lead_ops[s];
            let pu = internal(u, 0);
            let mut src = match pu {
                Some((p, r)) => Src::Internal(p, r),
                None => Src::Shared(u),
            };
            let mut ku: Option<Option<InstData>> = None;
            for (m, member_ops) in all_ops[..n_members].iter().enumerate().skip(1) {
                let v = member_ops[k][s];
                let pv = internal(v, m);
                match (pu, pv) {
                    (Some(p), Some(q)) if p == q => {}
                    (None, None) => {
                        if u != v {
                            src = match src {
                                Src::Shared(_) | Src::Const(_) => {
                                    let ku = *ku.get_or_insert_with(|| konst(f, u));
                                    if ku.is_some() && ku == konst(f, v) {
                                        Src::Const(u)
                                    } else {
                                        Src::Param
                                    }
                                }
                                _ => Src::Param,
                            };
                        }
                    }
                    _ => return None,
                }
            }
            if src == Src::Param {
                tup.clear();
                for ops in &all_ops[..n_members] {
                    tup.push(ops[k][s]);
                }
                if !tuples.contains(&tup) {
                    if tuples.len() >= MAX_PARAMS {
                        return None;
                    }
                    tuples.push(tup.clone());
                }
            }
            srcs.push(src);
        }
    }
    Some((srcs, tuples))
}

/// `b` ends in an `invoke` whose invoking call is right before it: a tail
/// of at least two instructions then moves the call with the `invoke`.
/// (Not a block where something stands between them, which only a pass in
/// progress leaves, nor one without a call, whose `invoke` is a jump.)
fn call_before_invoke(f: &Function, b: Block) -> bool {
    let insts = f.block_insts(b);
    insts.len() >= 2 && f.inst(insts[insts.len() - 2]).is_call()
}

/// Merge rounds, at most: a block left with only a jump forwards its
/// predecessors to the shared tail, and the blocks that branched to it the
/// same way can share their own tails in the next round.
const ROUNDS: usize = 4;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.layout.len() < 3 {
        return false;
    }
    let mut changed = coalesce_slots(f, cx);
    if crate::options().store_sink && sink_stores(f) {
        crate::dce::dce(f);
        changed = true;
    }
    for _ in 0..ROUNDS {
        let mut step = false;
        if round(f, cx.decls, cx.decls.x86_64 && cx.level == crate::OptLevel::O3 && f.opt_size.level() == 0) {
            step = true;
            if forward(f) {
                step = true;
            }
        }
        if merge_const_blocks(f) {
            step = true;
        }
        if !step {
            break;
        }
        changed = true;
    }
    changed
}

#[derive(Default)]
struct CoalesceScratch {
    inst_block: Vec<u32>,
    outside: Vec<bool>,
    b_to_act: Vec<u32>,
    block_reach: Vec<u64>,
    s_blocks: Vec<u64>,
    s_reach: Vec<u64>,
}

thread_local! {
    static COALESCE_SCRATCH: std::cell::RefCell<CoalesceScratch> = std::cell::RefCell::new(CoalesceScratch::default());
}

fn recycle_coalesce_scratch(sc: CoalesceScratch) {
    if sc.inst_block.capacity() <= 1 << 16
        && sc.outside.capacity() <= 1 << 16
        && sc.b_to_act.capacity() <= 1 << 14
        && sc.block_reach.capacity() <= 1 << 15
        && sc.s_blocks.capacity() <= 64
        && sc.s_reach.capacity() <= 64
    {
        let _ = COALESCE_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

/// Reuse storage for slots that cannot interfere. An escaping slot conflicts
/// with slots in reachable blocks. A nonescaping single-block slot can only
/// be observed again if control returns to that block. Sharing the slot ID
/// also exposes common stores and tails in cold error or match arms.
fn coalesce_slots(f: &mut Function, cx: &PassCtx) -> bool {
    const MAX_BLOCKS: usize = 2048;
    const MAX_ACTIVE: usize = 512;
    let nslots = f.slots.len();
    if nslots < 2 || f.layout.len() < 3 || f.layout.len() > MAX_BLOCKS {
        return false;
    }
    let mut slot_blocks: Vec<SmallVec<[Block; 2]>> = vec![SmallVec::new(); nslots];
    let mut sc = COALESCE_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    sc.inst_block.clear();
    sc.inst_block.resize(f.insts.len(), u32::MAX);
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            sc.inst_block[i.index()] = b.0;
            if let InstData::StackAddr { slot, .. } = *f.inst(i) {
                let list = &mut slot_blocks[slot.index()];
                if list.last() != Some(&b) {
                    list.push(b);
                }
            }
        }
    }
    let mut live: Vec<usize> = (0..nslots).filter(|&s| !slot_blocks[s].is_empty()).collect();
    if live.len() < 2 {
        recycle_coalesce_scratch(sc);
        return false;
    }
    sc.b_to_act.clear();
    sc.b_to_act.resize(f.blocks.len(), u32::MAX);
    let mut active: Vec<Block> = Vec::new();
    for &s in &live {
        for &b in &slot_blocks[s] {
            if sc.b_to_act[b.index()] == u32::MAX {
                if active.len() == MAX_ACTIVE {
                    recycle_coalesce_scratch(sc);
                    return false;
                }
                sc.b_to_act[b.index()] = active.len() as u32;
                active.push(b);
            }
        }
    }
    if active.len() < 2 {
        recycle_coalesce_scratch(sc);
        return false;
    }
    // A nonescaping slot can be observed only within its own block, but its
    // contents can survive a trip around a loop back to that block.
    // Only scan for cross-block uses when at least one live slot is single-block.
    let has_single_block = live.iter().any(|&s| slot_blocks[s].len() == 1);
    let block_local: Vec<bool> = if has_single_block {
        sc.outside.clear();
        sc.outside.resize(f.values.len(), false);
        let resolved = crate::util::pipe_operands_resolved(f);
        let inst_block = &sc.inst_block;
        let outside = &mut sc.outside;
        macro_rules! mark_out {
            ($v:expr, $b:expr) => {{
                let v = if resolved { $v } else { f.resolve($v) };
                if let ValueDef::Result(def, _) = f.value_def(v)
                    && inst_block[def.index()] != $b.0
                {
                    outside[v.index()] = true;
                }
            }};
        }
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Trap { .. }
                    | InstData::LandingPad
                    | InstData::VariadicStart
                    | InstData::Fence { .. } => {}
                    InstData::Unary { arg, .. }
                    | InstData::Load { addr: arg, .. }
                    | InstData::AtomicLoad { addr: arg, .. }
                    | InstData::Splat { arg, .. } => mark_out!(arg, b),
                    InstData::Binary { args: [a, b2], .. }
                    | InstData::Icmp { args: [a, b2], .. }
                    | InstData::Fcmp { args: [a, b2], .. }
                    | InstData::Overflow { args: [a, b2], .. }
                    | InstData::Store { value: a, addr: b2, .. }
                    | InstData::AtomicStore { value: a, addr: b2, .. } => {
                        mark_out!(a, b);
                        mark_out!(b2, b);
                    }
                    InstData::Select { cond, args: [a, b2] } => {
                        mark_out!(cond, b);
                        mark_out!(a, b);
                        mark_out!(b2, b);
                    }
                    InstData::Call { args, .. } | InstData::Return { args } => {
                        for &v in f.list(args) {
                            mark_out!(v, b);
                        }
                    }
                    InstData::Jump { dest } => {
                        for &v in f.list(dest.args) {
                            mark_out!(v, b);
                        }
                    }
                    InstData::Brif { cond, then_dest, else_dest } => {
                        mark_out!(cond, b);
                        for &v in f.list(then_dest.args) {
                            mark_out!(v, b);
                        }
                        for &v in f.list(else_dest.args) {
                            mark_out!(v, b);
                        }
                    }
                    _ => f.for_each_arg(i, |v| mark_out!(v, b)),
                }
            }
        }
        slot_blocks
            .iter()
            .enumerate()
            .map(|(s, blocks)| {
                let &[b] = blocks.as_slice() else { return false };
                crate::util::stack_addr_stays_local(
                    f, b, f.block_insts(b), StackSlot::new(s), &sc.outside, cx.decls,
                    |callee| crate::fnattr::summary_of(cx, callee),
                )
            })
            .collect()
    } else {
        vec![false; nslots]
    };
    let nwords = active.len().div_ceil(64);
    let nb = f.blocks.len();
    sc.block_reach.clear();
    sc.block_reach.resize(nb * nwords, 0);
    for (ai, &b) in active.iter().enumerate() {
        sc.block_reach[b.index() * nwords + ai / 64] |= 1u64 << (ai % 64);
    }
    // Compute exact all-pairs reachability over `active` via backward postorder
    // bitset propagation (`reach[b] |= reach[succ]`): 1 pass on DAGs, ~2 on loops.
    {
        let ana = crate::util::analyses_rpo(f);
        let cfg = &ana.cfg;
        let rpo = ana.rpo();
        let order: &[Block] = if rpo.len() == f.layout.len() { rpo } else { &f.layout };
        if nwords == 1 {
            loop {
                let mut prop_changed = false;
                for &b in order.iter().rev() {
                    let bi = b.index();
                    let mut cur = sc.block_reach[bi];
                    for &s in cfg.succs(b) {
                        cur |= sc.block_reach[s.index()];
                    }
                    if cur != sc.block_reach[bi] {
                        sc.block_reach[bi] = cur;
                        prop_changed = true;
                    }
                }
                if !prop_changed {
                    break;
                }
            }
        } else {
            loop {
                let mut prop_changed = false;
                for &b in order.iter().rev() {
                    let bi = b.index() * nwords;
                    for &s in cfg.succs(b) {
                        let si = s.index() * nwords;
                        if si == bi {
                            continue;
                        }
                        for w in 0..nwords {
                            let src = sc.block_reach[si + w];
                            let dst = &mut sc.block_reach[bi + w];
                            let next = *dst | src;
                            if next != *dst {
                                *dst = next;
                                prop_changed = true;
                            }
                        }
                    }
                }
                if !prop_changed {
                    break;
                }
            }
        }
    }
    // Sort largest size / align first so compatible smaller slots can also
    // reuse an existing slot after exact `(size, align)` matching.
    live.sort_unstable_by(|&a, &b| {
        let (sa, sb) = (f.slots[a], f.slots[b]);
        (sb.size, sb.align, a).cmp(&(sa.size, sa.align, b))
    });
    let intersects = |a: &[u64], b: &[u64]| a.iter().zip(b).any(|(x, y)| (x & y) != 0);
    struct Color {
        rep: StackSlot,
        size: u32,
        align: u32,
        cold: bool,
        blocks: SmallVec<[u64; 2]>,
        reach: SmallVec<[u64; 2]>,
    }
    let mut colors: Vec<Color> = Vec::new();
    let mut remap: Vec<StackSlot> = (0..nslots).map(StackSlot::new).collect();
    sc.s_blocks.clear();
    sc.s_blocks.resize(nwords, 0);
    sc.s_reach.clear();
    sc.s_reach.resize(nwords, 0);
    let mut changed = false;
    for &s in &live {
        sc.s_blocks.fill(0);
        sc.s_reach.fill(0);
        let s_cold = slot_blocks[s].iter().all(|&b| f.blocks[b.index()].cold);
        for &b in &slot_blocks[s] {
            let ai = sc.b_to_act[b.index()] as usize;
            sc.s_blocks[ai / 64] |= 1u64 << (ai % 64);
            let row_start = b.index() * nwords;
            if block_local[s] {
                // A reachable block interferes only if it can get back here
                // and clobber bytes we may still read on the next visit.
                let ai_word = ai / 64;
                let ai_bit = 1u64 << (ai % 64);
                for w in 0..nwords {
                    let mut bits = sc.block_reach[row_start + w];
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let other = w * 64 + tz;
                        let ob = active[other].index();
                        if sc.block_reach[ob * nwords + ai_word] & ai_bit != 0 {
                            sc.s_reach[w] |= 1u64 << tz;
                        }
                    }
                }
            } else {
                let row = &sc.block_reach[row_start..row_start + nwords];
                for (dst, &src) in sc.s_reach.iter_mut().zip(row) {
                    *dst |= src;
                }
            }
        }
        let sd = f.slots[s];
        let s_blocks = &sc.s_blocks;
        let s_reach = &sc.s_reach;
        let fits = |c: &Color| {
            c.cold == s_cold
                && !intersects(s_blocks, &c.blocks)
                && !intersects(s_reach, &c.blocks)
                && !intersects(&c.reach, s_blocks)
        };
        // Prefer an exact `(size, align)` color so identical-type temporaries
        // share one slot ID; fall back to any larger/more-aligned color.
        let picked = colors
            .iter()
            .position(|c| c.size == sd.size && c.align == sd.align && fits(c))
            .or_else(|| colors.iter().position(|c| c.size >= sd.size && c.align >= sd.align && fits(c)));
        if let Some(ci) = picked {
            let c = &mut colors[ci];
            for (dst, &src) in c.blocks.iter_mut().zip(s_blocks) {
                *dst |= src;
            }
            for (dst, &src) in c.reach.iter_mut().zip(s_reach) {
                *dst |= src;
            }
            remap[s] = c.rep;
            changed = true;
        } else {
            colors.push(Color {
                rep: StackSlot::new(s),
                size: sd.size,
                align: sd.align,
                cold: s_cold,
                blocks: SmallVec::from_slice(s_blocks),
                reach: SmallVec::from_slice(s_reach),
            });
        }
    }
    recycle_coalesce_scratch(sc);
    if !changed {
        return false;
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for ii in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[ii];
            if let InstData::StackAddr { slot, .. } = f.inst_mut(i) {
                let to = remap[slot.index()];
                if to != *slot {
                    *slot = to;
                }
            }
        }
    }
    // The blocks that use a slot say nothing of where its markers are, and
    // two lifetimes need not nest: a slot that now holds another's bytes is
    // unscoped, like the one merged into it.
    let mut merged = vec![false; nslots];
    for (s, &to) in remap.iter().enumerate() {
        if to.index() != s {
            merged[s] = true;
            merged[to.index()] = true;
        }
    }
    crate::util::drop_lifetimes_where(f, |s| merged[s.index()]);
    true
}

/// Merge identical parameter-less blocks that contain only constant
/// materializations and a `Jump`, `Return`, or `Trap` (such as the constant
/// stubs left behind after `tailmerge` factors out a shared error/call tail).
fn merge_const_blocks(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    // Collect candidate parameter-less constant-only blocks grouped by
    // (terminator kind, target/code, arg count). Only buckets with >= 2
    // blocks can merge; most functions have none and skip all value/use scans.
    let mut cands: SmallVec<[(u64, Block); 8]> = SmallVec::new();
    for &b in &f.layout {
        if b == entry || !f.block_params(b).is_empty() {
            continue;
        }
        let Some((&term, body)) = f.block_insts(b).split_last() else { continue };
        let bucket_key = match *f.inst(term) {
            InstData::Jump { dest } if dest.block != b => {
                // Keep `0u64 << 60` tag explicit for symmetry with Return (`1u64 << 60`) and Trap (`2u64 << 60`).
                #[allow(clippy::identity_op)]
                {
                    (0u64 << 60) | ((dest.args.len as u64) << 32) | (dest.block.0 as u64)
                }
            }
            InstData::Return { args } => (1u64 << 60) | ((args.len as u64) << 32),
            InstData::Trap { code } => (2u64 << 60) | (code.0 as u64),
            _ => continue,
        };
        if body.iter().all(|&i| is_konst(f.inst(i))) {
            cands.push((bucket_key, b));
        }
    }
    if cands.len() < 2 {
        return false;
    }
    // Retain only blocks sharing a bucket key with at least one other block.
    let mut dup_keys: SmallVec<[u64; 8]> = cands.iter().map(|&(k, _)| k).collect();
    dup_keys.sort_unstable();
    let mut any_dup = false;
    for w in dup_keys.windows(2) {
        if w[0] == w[1] {
            any_dup = true;
            break;
        }
    }
    if !any_dup {
        return false;
    }
    let mut kept_cands: SmallVec<[Block; 8]> = SmallVec::new();
    for &(k, b) in &cands {
        let p = dup_keys.partition_point(|&x| x < k);
        if p + 1 < dup_keys.len() && dup_keys[p + 1] == k {
            kept_cands.push(b);
        }
    }
    let cands = kept_cands;
    let mut sc = TM_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    sc.inst_block.clear();
    sc.inst_block.resize(f.insts.len(), u32::MAX);
    let mut any_const_body = false;
    for &b in &cands {
        let insts = f.block_insts(b);
        if insts.len() > 1 {
            any_const_body = true;
            for &i in &insts[..insts.len() - 1] {
                sc.inst_block[i.index()] = b.0;
            }
        }
    }
    sc.ext.clear();
    if any_const_body {
        sc.ext.resize(f.values.len(), false);
        let resolved = crate::util::pipe_operands_resolved(f);
        let inst_block = &sc.inst_block;
        let ext = &mut sc.ext;
        macro_rules! check_ext {
            ($v:expr, $b:expr) => {{
                let v = if resolved { $v } else { f.resolve($v) };
                if let ValueDef::Result(def, _) = f.value_def(v) {
                    let ib = inst_block[def.index()];
                    if ib != u32::MAX && ib != $b.0 {
                        ext[v.index()] = true;
                    }
                }
            }};
        }
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Trap { .. }
                    | InstData::LandingPad
                    | InstData::VariadicStart
                    | InstData::Fence { .. } => {}
                    InstData::Unary { arg, .. }
                    | InstData::Load { addr: arg, .. }
                    | InstData::AtomicLoad { addr: arg, .. }
                    | InstData::Splat { arg, .. } => check_ext!(arg, b),
                    InstData::Binary { args: [a, b2], .. }
                    | InstData::Icmp { args: [a, b2], .. }
                    | InstData::Fcmp { args: [a, b2], .. }
                    | InstData::Overflow { args: [a, b2], .. }
                    | InstData::Store { value: a, addr: b2, .. }
                    | InstData::AtomicStore { value: a, addr: b2, .. } => {
                        check_ext!(a, b);
                        check_ext!(b2, b);
                    }
                    InstData::Select { cond, args: [a, b2] } => {
                        check_ext!(cond, b);
                        check_ext!(a, b);
                        check_ext!(b2, b);
                    }
                    InstData::Call { args, .. } | InstData::Return { args } => {
                        for &v in f.list(args) {
                            check_ext!(v, b);
                        }
                    }
                    InstData::Jump { dest } => {
                        for &v in f.list(dest.args) {
                            check_ext!(v, b);
                        }
                    }
                    InstData::Brif { cond, then_dest, else_dest } => {
                        check_ext!(cond, b);
                        for &v in f.list(then_dest.args) {
                            check_ext!(v, b);
                        }
                        for &v in f.list(else_dest.args) {
                            check_ext!(v, b);
                        }
                    }
                    _ => {
                        f.for_each_arg(i, |v| {
                            check_ext!(v, b);
                        });
                    }
                }
            }
        }
    }
    let inst_block = &sc.inst_block;
    let outside = &sc.ext;
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum ArgKey {
        Konst(InstData),
        Val(Value),
    }
    let arg_keys = |f: &Function, b: Block, list: ValueList| -> SmallVec<[ArgKey; 4]> {
        f.list(list)
            .iter()
            .map(|&v| {
                let v = f.resolve(v);
                if let ValueDef::Result(def, _) = f.value_def(v)
                    && inst_block[def.index()] == b.0
                    && let Some(d) = konst(f, v)
                {
                    ArgKey::Konst(d)
                } else {
                    ArgKey::Val(v)
                }
            })
            .collect()
    };
    let loop_class = if f.ptr_32 && crate::util::may_have_loops(f) {
        loop_merge_class(f)
    } else {
        None
    };
    type ConstBlockKey = (u8, u32, u32, SmallVec<[ArgKey; 4]>);
    let mut seen: FxHashMap<ConstBlockKey, Block> = FxHashMap::default();
    let mut redir: FxHashMap<Block, Block> = FxHashMap::default();
    for &b in &cands {
        let (&term, body) = f.block_insts(b).split_last().unwrap();
        if any_const_body && body.iter().any(|&i| f.inst_results(i).any(|v| outside[v.index()])) {
            continue;
        }
        let lc = loop_class.as_ref().map_or(u32::MAX, |v| v[b.index()]);
        if lc == u32::MAX - 1 {
            continue;
        }
        let key = match *f.inst(term) {
            InstData::Jump { dest } => (0u8, dest.block.0, lc, arg_keys(f, b, dest.args)),
            InstData::Return { args } => (1u8, 0u32, u32::MAX, arg_keys(f, b, args)),
            InstData::Trap { code } => (2u8, code.0 as u32, u32::MAX, SmallVec::new()),
            _ => continue,
        };
        match seen.entry(key) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(b);
            }
            std::collections::hash_map::Entry::Occupied(e) => {
                let rep = *e.get();
                redir.insert(b, rep);
            }
        }
    }
    if sc.inst_block.capacity() <= 1 << 16 && sc.ext.capacity() <= 1 << 16 && sc.tail_pos.capacity() <= 1 << 16 {
        let _ = TM_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
    if redir.is_empty() {
        return false;
    }
    for (&from, &to) in &redir {
        f.blocks[to.index()].cold &= f.blocks[from.index()].cold;
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if redir.contains_key(&b) {
            continue;
        }
        let Some(t) = f.terminator(b) else { continue };
        f.for_each_dest_mut(t, |bc| {
            if let Some(&to) = redir.get(&bc.block) {
                bc.block = to;
            }
        });
    }
    f.layout.retain(|b| !redir.contains_key(b));
    true
}

/// New parameters a join gets for the values its predecessors store, at most.
const MAX_SINK_PARAMS: usize = 4;

/// Canonical base address of a store: either an SSA value (defined above the
/// join) or a stack slot (valid anywhere in the function).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum StoreBase {
    Value(Value),
    Slot(StackSlot),
}

/// Where a store writes, and how.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
struct StoreKey {
    base: StoreBase,
    offset: i32,
    ty: Type,
    flags: MemFlags,
}

/// Canonicalize `(addr, offset)` through `nonnull`, constant `iadd`s, and
/// `stack_addr`.
fn canonical_store_addr(f: &Function, addr: Value, offset: i32) -> (StoreBase, i32) {
    let mut cur = f.resolve(addr);
    let mut off = i64::from(offset);
    for _ in 0..4 {
        let Some(d) = f.value_inst_data(cur) else { break };
        match *d {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                cur = f.resolve(arg);
            }
            InstData::StackAddr { slot, offset: so } => {
                if let Some(sum) = off.checked_add(i64::from(so))
                    && let Ok(sum32) = i32::try_from(sum)
                {
                    return (StoreBase::Slot(slot), sum32);
                }
                break;
            }
            // With 32-bit pointers, the sum and the access offset both wrap
            // modulo 2^32 (see `disjoint`): the constant is a signed `i32`.
            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } if f.value_type(cur) == f.ptr_ty() => {
                let step = match crate::util::iconst_sext(f, b) {
                    Some(k) => Some((a, k)),
                    None => crate::util::iconst_sext(f, a).map(|k| (b, k)),
                };
                if let Some((other, k)) = step
                    && let Some(sum) = off.checked_add(k)
                    && i32::try_from(sum).is_ok()
                {
                    cur = f.resolve(other);
                    off = sum;
                    continue;
                }
                break;
            }
            _ => break,
        }
    }
    (StoreBase::Value(cur), off as i32)
}

/// The store `i` (not a volatile one): where it writes and what.
fn store_key(f: &Function, i: Inst) -> Option<(StoreKey, Value)> {
    let InstData::Store { flags, value, addr, offset } = *f.inst(i) else { return None };
    if flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let value = f.resolve(value);
    let (base, offset) = canonical_store_addr(f, addr, offset);
    Some((StoreKey { base, offset, ty: f.value_type(value), flags }, value))
}

/// Size and alignment of an access proven to stay inside its stack slot.
fn in_bounds_slot(f: &Function, key: &StoreKey) -> Option<StackSlotData> {
    let StoreBase::Slot(slot) = key.base else { return None };
    let slot = f.slots[slot.index()];
    let off = i64::from(key.offset);
    (off >= 0 && off + i64::from(key.ty.bytes()) <= i64::from(slot.size)).then_some(slot)
}

fn nonfaulting(f: &Function, key: &StoreKey) -> bool {
    let size = key.ty.bytes();
    key.flags.contains(MemFlags::NOTRAP) || in_bounds_slot(f, key).is_some_and(|slot| {
        (!key.flags.contains(MemFlags::ALIGNED) || (slot.align >= size && i64::from(key.offset) % i64::from(size) == 0)) && (!key.flags.contains(MemFlags::ALIGN16) || (slot.align >= 16 && i64::from(key.offset) % 16 == 0))
    })
}

/// `a` and `b` write apart (different stack slots, or same base with ranges
/// that do not overlap).
fn disjoint(f: &Function, a: &StoreKey, b: &StoreKey) -> bool {
    match (a.base, b.base) {
        (StoreBase::Slot(s1), StoreBase::Slot(s2)) if s1 != s2 => in_bounds_slot(f, a).is_some() && in_bounds_slot(f, b).is_some(),
        (x, y) if x == y && f.ptr_32 => {
            (b.offset.wrapping_sub(a.offset) as u32) >= a.ty.bytes()
                && (a.offset.wrapping_sub(b.offset) as u32) >= b.ty.bytes()
        }
        (x, y) if x == y => {
            let (a0, b0) = (i64::from(a.offset), i64::from(b.offset));
            a0 + i64::from(a.ty.bytes()) <= b0 || b0 + i64::from(b.ty.bytes()) <= a0
        }
        _ => false,
    }
}

/// The stores at the end of `p`, last first: those followed only by other
/// stores and by instructions that neither touch memory nor trap, up to the
/// terminator. A volatile or atomic store, a load or a call ends them.
fn tail_stores(f: &Function, p: Block) -> SmallVec<[(Inst, StoreKey, Value); 8]> {
    let insts = f.block_insts(p);
    let mut out = SmallVec::new();
    for &i in insts[..insts.len().saturating_sub(1)].iter().rev() {
        if let Some((k, v)) = store_key(f, i) {
            out.push((i, k, v));
            if out.len() >= MAX_TAIL {
                break;
            }
        } else if !f.inst(i).is_pure() {
            break;
        }
    }
    out
}

/// What a sunk store stores.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Stored {
    /// The same value from every predecessor, defined above the join.
    Shared(Value),
    /// The same constant everywhere (the leader's, copied into the join).
    Const(Value),
    /// A new parameter of the join, by index.
    Param(usize),
}

/// Filter `keep` to stores that can legally move past all remaining/reordered
/// stores in every tail, and build their `Stored` sources + parameter tuples.
fn plan_store_sink(
    f: &Function,
    tails: &[&[(Inst, StoreKey, Value)]],
    mut keep: Vec<StoreKey>,
    above: &impl Fn(Value) -> bool,
    base_tuples: &[SmallVec<[Value; 8]>],
    max_new_params: usize,
) -> (Vec<StoreKey>, Vec<Stored>, Vec<SmallVec<[Value; 8]>>) {
    let pos = |t: &[(Inst, StoreKey, Value)], k: &StoreKey| t.iter().position(|x| x.1 == *k);
    loop {
        // Reordering stores requires disjoint destinations and proof that
        // neither access can fault before the other write happens.
        loop {
            let lead = |k: &StoreKey| keep.iter().position(|x| x == k);
            let ok: Vec<bool> = keep
                .iter()
                .map(|k| {
                    let lk = lead(k).unwrap();
                    tails.iter().all(|t| {
                        let p = pos(t, k).unwrap();
                        t[..p].iter().all(|x| {
                            lead(&x.1).is_some_and(|lx| lx < lk)
                                || (nonfaulting(f, k) && nonfaulting(f, &x.1) && disjoint(f, &x.1, k))
                        })
                    })
                })
                .collect();
            if ok.iter().all(|&o| o) {
                break;
            }
            let mut n = 0;
            keep.retain(|_| {
                n += 1;
                ok[n - 1]
            });
        }
        let mut srcs: Vec<Stored> = Vec::with_capacity(keep.len());
        let mut tuples: Vec<SmallVec<[Value; 8]>> = base_tuples.to_vec();
        for k in &keep {
            let vals: SmallVec<[Value; 8]> = tails.iter().map(|t| t[pos(t, k).unwrap()].2).collect();
            let src = if vals.iter().all(|&v| v == vals[0]) && above(vals[0]) {
                Stored::Shared(vals[0])
            } else if konst(f, vals[0]).is_some() && vals.iter().all(|&v| konst(f, v) == konst(f, vals[0])) {
                Stored::Const(vals[0])
            } else {
                Stored::Param(tuples.iter().position(|t| *t == vals).unwrap_or_else(|| {
                    tuples.push(vals);
                    tuples.len() - 1
                }))
            };
            srcs.push(src);
        }
        if tuples.len() - base_tuples.len() <= max_new_params {
            return (keep, srcs, tuples);
        }
        // Too many parameters: the store farthest from the jump that needs one stays.
        let k = srcs.iter().rposition(|s| matches!(s, Stored::Param(idx) if *idx >= base_tuples.len())).unwrap();
        keep.remove(k);
    }
}

/// Emit `keep` stores (and any needed constants / stack slot addresses) in reverse
/// leader order into `head` + `stores`.
fn emit_sunk_stores(
    f: &mut Function,
    keep: &[StoreKey],
    srcs: &[Stored],
    params: &[Value],
    head: &mut Vec<Inst>,
    const_of: &mut FxHashMap<Value, Value>,
) -> Vec<Inst> {
    let mut slot_of: FxHashMap<StackSlot, Value> = FxHashMap::default();
    let mut stores: Vec<Inst> = Vec::with_capacity(keep.len());
    for (k, s) in keep.iter().zip(srcs).rev() {
        let value = match *s {
            Stored::Shared(v) => v,
            Stored::Param(p) => params[p],
            Stored::Const(u) => *const_of.entry(u).or_insert_with(|| {
                let d = *f.value_inst_data(u).unwrap();
                let ci = f.make_inst(d, &[f.value_type(u)]);
                head.push(ci);
                f.first_result(ci)
            }),
        };
        let addr = match k.base {
            StoreBase::Value(v) => v,
            StoreBase::Slot(slot) => *slot_of.entry(slot).or_insert_with(|| {
                let ptr_ty = f.ptr_ty();
                let si = f.make_inst(InstData::StackAddr { slot, offset: 0 }, &[ptr_ty]);
                head.push(si);
                f.first_result(si)
            }),
        };
        stores.push(f.make_inst(InstData::Store { flags: k.flags, value, addr, offset: k.offset }, &[]));
    }
    stores
}

/// Sinks the stores that end every predecessor of a join into it, and when
/// only a subset of plain-jump predecessors share tail stores, sinks them
/// into a shared intermediate block jumping to the join:
///
/// ```text
/// block1:  store v5, v0+8;  store v6, v0+16; jump block3
/// block2:  store v7, v0+8;  store v6, v0+16; jump block3
///   =>
/// block1:  jump block3(v5)
/// block2:  jump block3(v7)
/// block3(v9: i64): store v9, v0+8; store v6, v0+16; ...
/// ```
/// Each arm of a `match` that builds the returned value writes its fields
/// through the `sret` pointer and jumps to the shared epilogue: the join
/// writes them once. Volatile and atomic stores never move.
fn has_tail_store(f: &Function, p: Block) -> bool {
    let insts = f.block_insts(p);
    for &i in insts[..insts.len().saturating_sub(1)].iter().rev() {
        match *f.inst(i) {
            InstData::Store { flags, .. } => return !flags.contains(MemFlags::VOLATILE),
            d if d.is_pure() => {}
            _ => return false,
        }
    }
    false
}

pub(crate) fn sink_stores(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    // Pre-scan for join blocks targeted by >= 2 distinct jump predecessors that
    // actually end with a non-volatile store. Most functions have none and avoid
    // building CFG, cloning layout, or canonicalizing store addresses.
    let mut store_jumps = vec![0u32; f.blocks.len()];
    let mut cand_joins: SmallVec<[Block; 8]> = SmallVec::new();
    for &p in &f.layout {
        let Some(t) = f.terminator(p) else { continue };
        let InstData::Jump { dest } = *f.inst(t) else { continue };
        let j = dest.block;
        if j == entry || j == p {
            continue;
        }
        if matches!(f.block_insts(j).first().map(|&i| f.inst(i)), Some(InstData::LandingPad)) {
            continue;
        }
        if has_tail_store(f, p) {
            let c = &mut store_jumps[j.index()];
            *c += 1;
            if *c == 2 {
                cand_joins.push(j);
            }
        }
    }
    if cand_joins.is_empty() {
        return false;
    }
    // Preserve layout order of join blocks for deterministic behavior.
    let mut joins_in_layout: SmallVec<[Block; 8]> = SmallVec::new();
    for &b in &f.layout {
        if store_jumps[b.index()] >= 2 {
            joins_in_layout.push(b);
        }
    }
    let cfg_ana = crate::util::analyses(f);
    let mut dom_ana: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut blocks_of = None;
    let mut changed = false;
    for j in joins_in_layout {
        let preds = cfg_ana.cfg.preds(j);
        let jumps = |f: &Function, p: Block| p != j && matches!(f.terminator(p).map(|t| *f.inst(t)), Some(InstData::Jump { dest }) if dest.block == j);
        let dt = dom_ana.get_or_insert_with(|| crate::util::analyses_dom(f)).dt();
        if !dt.is_reachable(j) {
            continue;
        }
        let blocks_of = blocks_of.get_or_insert_with(|| crate::util::inst_blocks(f));
        let above = |f: &Function, v: Value| {
            let d = match f.value_def(v) {
                ValueDef::Result(i, _) => blocks_of.get(i.index()).copied().unwrap_or(Block::INVALID),
                ValueDef::Param(b, _) => b,
                _ => Block::INVALID,
            };
            d.is_valid() && d != j && dt.dominates(d, j)
        };
        let base_ok = |f: &Function, b: StoreBase| match b {
            StoreBase::Slot(_) => true,
            StoreBase::Value(v) => above(f, v),
        };
        let all_plain_jumps = preds.iter().all(|&p| jumps(f, p)) && !(1..preds.len()).any(|k| preds[..k].contains(&preds[k]));

        // Step A: sink stores made by EVERY predecessor directly into `j`.
        if all_plain_jumps {
            let tails: Vec<_> = preds.iter().map(|&p| tail_stores(f, p)).collect();
            let tail_refs: Vec<&[(Inst, StoreKey, Value)]> = tails.iter().map(|t| t.as_slice()).collect();
            let keep: Vec<StoreKey> = tails[0]
                .iter()
                .map(|x| x.1)
                .filter(|k| base_ok(f, k.base) && tails.iter().all(|t| t.iter().filter(|x| x.1 == *k).count() == 1))
                .collect();
            if !keep.is_empty() {
                let (keep, srcs, tuples) = plan_store_sink(f, &tail_refs, keep, &|v| above(f, v), &[], MAX_SINK_PARAMS);
                if (preds.len() - 1) * keep.len() > tuples.len()
                    && f.block_params(j).len().saturating_add(tuples.len()) <= u16::MAX as usize
                {
                    let preds_vec: SmallVec<[Block; 8]> = preds.iter().copied().collect();
                    let params: Vec<Value> = tuples
                        .iter()
                        .map(|t| {
                            let ty = f.value_type(t[0]);
                            f.append_block_param(j, ty)
                        })
                        .collect();
                    let mut head: Vec<Inst> = Vec::new();
                    let mut const_of: FxHashMap<Value, Value> = FxHashMap::default();
                    let stores = emit_sunk_stores(f, &keep, &srcs, &params, &mut head, &mut const_of);
                    head.extend(stores);
                    f.blocks[j.index()].insts.splice(0..0, head);
                    let pos = |t: &[(Inst, StoreKey, Value)], k: &StoreKey| t.iter().position(|x| x.1 == *k).unwrap();
                    for (m, &p) in preds_vec.iter().enumerate() {
                        let gone: SmallVec<[Inst; 8]> = keep.iter().map(|k| tails[m][pos(&tails[m], k)].0).collect();
                        f.blocks[p.index()].insts.retain(|i| !gone.contains(i));
                        let t = f.terminator(p).unwrap();
                        let InstData::Jump { dest } = *f.inst(t) else { unreachable!() };
                        let mut args: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
                        args.extend(tuples.iter().map(|tu| tu[m]));
                        let dest = f.block_call(j, &args);
                        *f.inst_mut(t) = InstData::Jump { dest };
                    }
                    changed = true;
                }
            }
        }

        // Step B: subset-predecessor store sinking into a shared intermediate
        // block `s -> jump j(...)` when `>= 2` plain-jump predecessors share
        // tail stores that not all predecessors of `j` share.
        let mut jp: Vec<Block> = preds.iter().copied().filter(|&p| dt.is_reachable(p) && jumps(f, p)).collect();
        jp.sort_unstable();
        jp.dedup();
        if jp.len() < 2 {
            continue;
        }
        let jp_tails: Vec<_> = jp.iter().map(|&p| tail_stores(f, p)).collect();
        // Eligible keys per predecessor (occur once in that predecessor, base valid in `s`).
        let jp_keys: Vec<SmallVec<[StoreKey; 8]>> = jp_tails
            .iter()
            .map(|t| {
                t.iter()
                    .map(|x| x.1)
                    .filter(|k| base_ok(f, k.base) && t.iter().filter(|x| x.1 == *k).count() == 1)
                    .collect()
            })
            .collect();
        let mut avail: Vec<usize> = (0..jp.len()).filter(|&idx| !jp_keys[idx].is_empty()).collect();
        let j_nparams = f.block_params(j).len();
        while avail.len() >= 2 {
            let lead_idx = avail.remove(0);
            // Match each remaining candidate by count of common eligible store keys.
            let mut cands: Vec<(usize, usize)> = Vec::new();
            for &ci in avail.iter().take(MAX_CANDS) {
                let common = jp_keys[lead_idx].iter().filter(|k| jp_keys[ci].contains(k)).count();
                if common > 0 {
                    cands.push((common, ci));
                }
            }
            if cands.is_empty() {
                continue;
            }
            cands.sort_by_key(|&(c, _)| std::cmp::Reverse(c));
            type SubBest = (usize, usize, Vec<StoreKey>, Vec<Stored>, Vec<Stored>, Vec<SmallVec<[Value; 8]>>);
            let mut best: Option<SubBest> = None;
            for n in 1..=cands.len() {
                if n < cands.len() && cands[n].0 == cands[n - 1].0 {
                    continue;
                }
                let members_idx: SmallVec<[usize; 16]> = std::iter::once(lead_idx).chain(cands[..n].iter().map(|&(_, ci)| ci)).collect();
                let mut common_keys: Vec<StoreKey> = jp_keys[lead_idx]
                    .iter()
                    .copied()
                    .filter(|k| members_idx[1..].iter().all(|&mi| jp_keys[mi].contains(k)))
                    .collect();
                if common_keys.is_empty() {
                    continue;
                }
                // Classify forwarded arguments of `jump j(...)`.
                let mut j_srcs: Vec<Stored> = Vec::with_capacity(j_nparams);
                let mut base_tuples: Vec<SmallVec<[Value; 8]>> = Vec::new();
                let mut j_args_ok = true;
                for k in 0..j_nparams {
                    let vals: SmallVec<[Value; 8]> = members_idx
                        .iter()
                        .map(|&mi| {
                            let t = f.terminator(jp[mi]).unwrap();
                            let InstData::Jump { dest } = *f.inst(t) else { unreachable!() };
                            f.resolve(f.list(dest.args)[k])
                        })
                        .collect();
                    let src = if vals.iter().all(|&v| v == vals[0]) && above(f, vals[0]) {
                        Stored::Shared(vals[0])
                    } else if konst(f, vals[0]).is_some() && vals.iter().all(|&v| konst(f, v) == konst(f, vals[0])) {
                        Stored::Const(vals[0])
                    } else {
                        let idx = base_tuples.iter().position(|t| *t == vals).unwrap_or_else(|| {
                            base_tuples.push(vals);
                            base_tuples.len() - 1
                        });
                        if base_tuples.len() > MAX_SINK_PARAMS + 2 {
                            j_args_ok = false;
                            break;
                        }
                        Stored::Param(idx)
                    };
                    j_srcs.push(src);
                }
                if !j_args_ok {
                    continue;
                }
                let tail_refs: Vec<&[(Inst, StoreKey, Value)]> = members_idx.iter().map(|&mi| jp_tails[mi].as_slice()).collect();
                let (keep, srcs, tuples) = plan_store_sink(f, &tail_refs, std::mem::take(&mut common_keys), &|v| above(f, v), &base_tuples, MAX_SINK_PARAMS);
                if keep.is_empty() {
                    continue;
                }
                let new_store_params = tuples.len() - base_tuples.len();
                let gross = (members_idx.len() - 1) * keep.len();
                // Account for parameter moves and the new intermediate block.
                let cost = new_store_params + 1;
                if gross > cost && best.as_ref().is_none_or(|b| gross - cost > b.0) {
                    best = Some((gross - cost, n, keep, j_srcs, srcs, tuples));
                }
            }
            let Some((_, n, keep, j_srcs, srcs, tuples)) = best else { continue };
            let members_idx: SmallVec<[usize; 16]> = std::iter::once(lead_idx).chain(cands[..n].iter().map(|&(_, ci)| ci)).collect();
            let s = f.create_block();
            f.blocks[s.index()].cold = members_idx.iter().all(|&mi| f.blocks[jp[mi].index()].cold);
            let params: Vec<Value> = tuples
                .iter()
                .map(|t| {
                    let ty = f.value_type(t[0]);
                    f.append_block_param(s, ty)
                })
                .collect();
            let mut head: Vec<Inst> = Vec::new();
            let mut const_of: FxHashMap<Value, Value> = FxHashMap::default();
            let stores = emit_sunk_stores(f, &keep, &srcs, &params, &mut head, &mut const_of);
            let j_args: SmallVec<[Value; 8]> = j_srcs
                .iter()
                .map(|src| match *src {
                    Stored::Shared(v) => v,
                    Stored::Param(p) => params[p],
                    Stored::Const(u) => *const_of.entry(u).or_insert_with(|| {
                        let d = *f.value_inst_data(u).unwrap();
                        let ci = f.make_inst(d, &[f.value_type(u)]);
                        head.push(ci);
                        f.first_result(ci)
                    }),
                })
                .collect();
            head.extend(stores);
            let dest = f.block_call(j, &j_args);
            let jmp = f.make_inst(InstData::Jump { dest }, &[]);
            head.push(jmp);
            f.blocks[s.index()].insts = head;
            let pos = |t: &[(Inst, StoreKey, Value)], k: &StoreKey| t.iter().position(|x| x.1 == *k).unwrap();
            for (m, &mi) in members_idx.iter().enumerate() {
                let p = jp[mi];
                let gone: SmallVec<[Inst; 8]> = keep.iter().map(|k| jp_tails[mi][pos(&jp_tails[mi], k)].0).collect();
                f.blocks[p.index()].insts.retain(|i| !gone.contains(i));
                let t = f.terminator(p).unwrap();
                let args: SmallVec<[Value; 8]> = tuples.iter().map(|tu| tu[m]).collect();
                let dest = f.block_call(s, &args);
                *f.inst_mut(t) = InstData::Jump { dest };
            }
            let jpos = f.layout.iter().position(|&b| b == j).unwrap();
            f.layout.insert(jpos, s);
            avail.retain(|idx| !members_idx.contains(idx));
            changed = true;
        }
    }
    changed
}

/// Bypass blocks left with a single jump. A parameterless block's
/// operands dominate its predecessors. A block that just passes through
/// its own parameters reuses each predecessor's argument list unchanged.
fn forward(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let mut fwd: FxHashMap<Block, (BlockCall, bool)> = FxHashMap::default();
    let mut has_params = false;
    for &b in &f.layout {
        if b == entry || f.block_insts(b).len() != 1 {
            continue;
        }
        let t = f.block_insts(b)[0];
        if let InstData::Jump { dest } = *f.inst(t)
            && dest.block != b
        {
            let params = f.block_params(b);
            let pass_through = !params.is_empty() && f.list(dest.args).iter().map(|&v| f.resolve(v)).eq(params.iter().copied());
            if params.is_empty() || pass_through {
                fwd.insert(b, (dest, pass_through));
                has_params |= pass_through;
            }
        }
    }
    if has_params {
        for (b, i) in f.layout_insts() {
            f.for_each_arg(i, |v| {
                if let ValueDef::Param(p, _) = f.value_def(f.resolve(v))
                    && p != b && fwd.get(&p).is_some_and(|&(_, pass)| pass)
                {
                    fwd.remove(&p);
                }
            });
        }
    }
    if fwd.is_empty() {
        return false;
    }
    let mut any = false;
    // Branches to a forwarded block that stay (one hop only).
    let mut refs: FxHashMap<Block, u32> = FxHashMap::default();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let switch = matches!(f.inst(t), InstData::Switch { .. });
        let simple = (switch || matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. })) && !fwd.contains_key(&b);
        let mut dests: SmallVec<[BlockCall; 2]> = SmallVec::new();
        f.for_each_dest(t, |bc| dests.push(*bc));
        let mut new: SmallVec<[BlockCall; 2]> = SmallVec::new();
        for bc in &dests {
            match fwd.get(&bc.block) {
                Some(&(to, true)) if simple => {
                    new.push(BlockCall { block: to.block, args: bc.args });
                    any = true;
                }
                // A switch can have many edges to the same forwarding
                // block. Keep any shared edge copies in that block.
                Some(&(to, false)) if simple && bc.args.is_empty() && (!switch || to.args.is_empty()) => {
                    let args: SmallVec<[Value; 8]> = f.list(to.args).iter().copied().collect();
                    new.push(f.block_call(to.block, &args));
                    any = true;
                }
                _ => {
                    if fwd.contains_key(&bc.block) {
                        *refs.entry(bc.block).or_default() += 1;
                    }
                    new.push(*bc);
                }
            }
        }
        let mut k = 0;
        f.for_each_dest_mut(t, |bc| {
            *bc = new[k];
            k += 1;
        });
    }
    if any {
        f.layout.retain(|b| !fwd.contains_key(b) || refs.get(b).copied().unwrap_or(0) > 0);
    }
    any
}

/// On `wasm32` (`ptr_32`), tail merging must preserve CFG reducibility so
/// functions stay on the zero-overhead Ramsey structured-CFG path rather than
/// falling back to the irreducible `br_table` state-machine dispatcher.
///
/// For each block `b`, returns the innermost natural loop containing both `b`
/// and at least one successor of `b` (`u32::MAX` if no successor stays inside
/// any loop containing `b`, or `u32::MAX - 1` if `b` is a loop header so
/// `merge_const_blocks` never redirects a loop header). Merging blocks that
/// share the same class cannot create a second entry into any natural loop.
fn loop_merge_class(f: &Function) -> Option<Vec<u32>> {
    let ana = crate::util::analyses_loops(f);
    let li = ana.li();
    if li.loops.is_empty() {
        return None;
    }
    let in_loop = |b: Block, target: u32| -> bool {
        let mut cur = li.block_loop[b.index()];
        while let Some(lid) = cur {
            if lid == target {
                return true;
            }
            cur = li.loops[lid as usize].parent;
        }
        false
    };
    let mut is_header = vec![false; f.blocks.len()];
    for lp in &li.loops {
        is_header[lp.header.index()] = true;
    }
    let mut cls = vec![u32::MAX; f.blocks.len()];
    for &b in &f.layout {
        if is_header[b.index()] {
            cls[b.index()] = u32::MAX - 1;
            continue;
        }
        let Some(mut cur) = li.block_loop[b.index()] else { continue };
        let Some(t) = f.terminator(b) else { continue };
        loop {
            let mut stays = false;
            f.for_each_dest(t, |bc| {
                stays |= in_loop(bc.block, cur);
            });
            if stays {
                cls[b.index()] = cur;
                break;
            }
            match li.loops[cur as usize].parent {
                Some(p) => cur = p,
                None => break,
            }
        }
    }
    Some(cls)
}

#[derive(Default)]
struct TailMergeScratch {
    inst_block: Vec<u32>,
    ext: Vec<bool>,
    tail_pos: Vec<(u32, u16, u8)>,
    tail_gen: u32,
    /// The blocks of each tail shape, and the shapes in layout order.
    groups: FxHashMap<(End, InstData, u32), SmallVec<[Block; 4]>>,
    keys: Vec<(End, InstData, u32)>,
}

/// A larger table of tail shapes is freed after its round: emptying it
/// costs its capacity, whatever the next function's size.
const MAX_KEPT_GROUPS: usize = 1 << 10;

thread_local! {
    static TM_SCRATCH: std::cell::RefCell<TailMergeScratch> = std::cell::RefCell::new(TailMergeScratch::default());
}

/// One round of merges.
fn round(f: &mut Function, decls: &ModuleDecls, preserve_extracts: bool) -> bool {
    // A tail includes at least one non-constant instruction before its
    // terminator. Use both shapes to keep unrelated arms from filling the
    // comparison window in large groups with the same exit.
    // Most rounds find no two blocks of one shape: the table is kept between
    // rounds, and a shape's few blocks are stored in its entry.
    let mut sc = TM_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut groups = std::mem::take(&mut sc.groups);
    let mut keys = std::mem::take(&mut sc.keys);
    groups.clear();
    keys.clear();
    let loop_class = if f.ptr_32 && crate::util::may_have_loops(f) {
        loop_merge_class(f)
    } else {
        None
    };
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        let end = match *f.inst(t) {
            InstData::Jump { dest } if dest.block != b => End::Jump(dest.block),
            InstData::Return { .. } => End::Return,
            InstData::Trap { code } => End::Trap(code),
            InstData::Brif { then_dest, else_dest, .. } if then_dest.block != b && else_dest.block != b => End::Brif(then_dest.block, else_dest.block),
            InstData::Switch { table, .. } => {
                let s = &f.switches[table.index()];
                if s.default.block == b || s.cases.iter().any(|(_, bc)| bc.block == b) {
                    continue;
                }
                End::Switch { default: s.default.block, cases: s.cases.len() }
            }
            InstData::Invoke { normal, unwind, .. } if normal.block != b && unwind.block != b && call_before_invoke(f, b) => {
                let Some(e) = invoke_end(f, t) else { continue };
                End::Invoke(e)
            }
            _ => continue,
        };
        let Some(prev) = f.block_insts(b).iter().rev().skip(1).copied().find(|&i| !is_konst(f.inst(i))) else { continue };
        let Some(prev) = shape(f, decls, prev) else {
            continue;
        };
        let lc = match end {
            End::Return | End::Trap(_) => u32::MAX,
            _ => match loop_class.as_ref() {
                Some(v) => {
                    let c = v[b.index()];
                    // In `round()`, a loop header `H` stays the header (its
                    // tail moves into a new block dominated by `H`), so it
                    // shares the class of its own loop (`li.block_loop[H]`)
                    // unless it exits; keep headers separate from non-headers
                    // for simplicity and guaranteed reducibility.
                    if c == u32::MAX - 1 { continue; }
                    c
                }
                None => u32::MAX,
            },
        };
        let key = (end, prev, lc);
        let g = groups.entry(key).or_default();
        if g.is_empty() {
            keys.push(key);
        }
        g.push(b);
    }
    if !groups.values().any(|g| g.len() >= 2) {
        if groups.capacity() <= MAX_KEPT_GROUPS {
            sc.groups = groups;
            sc.keys = keys;
        }
        let _ = TM_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
        return false;
    }
    // Block of every instruction in candidate blocks (and their landing pads),
    // and values used outside the block that defines them.
    sc.inst_block.clear();
    sc.inst_block.resize(f.insts.len(), u32::MAX);
    let mut has_pad_group = false;
    for (&key, g) in &groups {
        if g.len() < 2 {
            continue;
        }
        let is_pad = matches!(key.0, End::Invoke(e) if matches!(e.unwind, Dest::Pad { .. }));
        has_pad_group |= is_pad;
        for &b in g {
            for &i in f.block_insts(b) {
                sc.inst_block[i.index()] = b.0;
            }
            if is_pad
                && let Some(t) = f.terminator(b)
                && let InstData::Invoke { unwind, .. } = *f.inst(t)
            {
                for &i in f.block_insts(unwind.block) {
                    sc.inst_block[i.index()] = unwind.block.0;
                }
            }
        }
    }
    // Treat the arguments passed by an invoke's private landing pad like
    // the invoke's own arguments. apply() remaps the pad's jump as part of
    // the tail, so it can use results computed before the moved call.
    let mut pad_sources = FxHashMap::default();
    if has_pad_group {
        let ana = crate::util::analyses(f);
        for &b in &f.layout {
            let Some(t) = f.terminator(b) else { continue };
            let cold = f.blocks[b.index()].cold || f.invoking_call(b).is_some_and(|i| {
                matches!(*f.inst(i), InstData::Call { callee, .. } if {
                    let d = decls.func(callee);
                    d.cold || d.noreturn
                })
            });
            if let InstData::Invoke { normal, unwind, .. } = *f.inst(t)
                && cold && normal.block != unwind.block
                && unwind.args.is_empty()
                && ana.cfg.preds(unwind.block) == [b]
                && pad_jump(f, unwind.block).is_some()
            {
                pad_sources.insert(unwind.block, b.0);
            }
        }
    }
    sc.ext.clear();
    sc.ext.resize(f.values.len(), false);
    let inst_block = &sc.inst_block;
    let ext = &mut sc.ext;
    let has_pads = !pad_sources.is_empty();
    let resolved = crate::util::pipe_operands_resolved(f);
    macro_rules! mark_round_ext {
        ($v:expr, $b:expr, $pad_source:expr) => {{
            let v = if resolved { $v } else { f.resolve($v) };
            if let ValueDef::Result(d, _) = f.value_def(v) {
                let ib = inst_block[d.index()];
                if ib != u32::MAX && ib != $b.0 && Some(ib) != $pad_source {
                    ext[v.index()] = true;
                }
            }
        }};
    }
    for &b in &f.layout {
        let pad_source = if has_pads { pad_sources.get(&b).copied() } else { None };
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::VariadicStart
                | InstData::Fence { .. } => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => mark_round_ext!(arg, b, pad_source),
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    mark_round_ext!(a, b, pad_source);
                    mark_round_ext!(b2, b, pad_source);
                }
                InstData::Select { cond, args: [a, b2] } => {
                    mark_round_ext!(cond, b, pad_source);
                    mark_round_ext!(a, b, pad_source);
                    mark_round_ext!(b2, b, pad_source);
                }
                InstData::Call { args, .. } | InstData::Return { args } => {
                    for &v in f.list(args) {
                        mark_round_ext!(v, b, pad_source);
                    }
                }
                InstData::Jump { dest } => {
                    for &v in f.list(dest.args) {
                        mark_round_ext!(v, b, pad_source);
                    }
                }
                InstData::Brif { cond, then_dest, else_dest } => {
                    mark_round_ext!(cond, b, pad_source);
                    for &v in f.list(then_dest.args) {
                        mark_round_ext!(v, b, pad_source);
                    }
                    for &v in f.list(else_dest.args) {
                        mark_round_ext!(v, b, pad_source);
                    }
                }
                _ => {
                    f.for_each_arg(i, |v| {
                        mark_round_ext!(v, b, pad_source);
                    });
                }
            }
        }
    }
    let mut changed = false;
    // Landing pads or traps of the merged arms' own were left behind.
    let mut dropped = false;
    let mut pair: SmallVec<[(Inst, Inst); 16]> = SmallVec::new();
    let tail_pos = &mut sc.tail_pos;
    let mut tail_gen = sc.tail_gen;
    for &key in &keys {
        let drops = matches!(key.0, End::Invoke(e) if matches!(e.normal, Dest::Trap(_)) || matches!(e.unwind, Dest::Pad { .. }));
        let mut avail = std::mem::take(groups.get_mut(&key).unwrap());
        while avail.len() >= 2 {
            let leader = avail.remove(0);
            // Match length with every other candidate.
            let mut lens: Vec<(usize, Block, Vec<Inst>)> = Vec::new();
            let mut lead_tail: Vec<Inst> = Vec::new();
            for &b in avail.iter().take(MAX_CANDS) {
                walk(f, decls, leader, b, ext, preserve_extracts, &mut pair);
                if pair.len() >= 2 {
                    if pair.len() > lead_tail.len() {
                        lead_tail = pair.iter().map(|p| p.0).collect();
                    }
                    lens.push((pair.len(), b, pair.iter().map(|p| p.1).collect()));
                }
            }
            if lens.is_empty() {
                continue;
            }
            lens.sort_by_key(|entry| std::cmp::Reverse(entry.0));
            // Populate O(1) instruction-position table and resolved operands once
            // for the leader and all matching candidates.
            if tail_pos.len() < f.insts.len() {
                tail_pos.resize(f.insts.len(), (0, 0, 0));
            }
            tail_gen = tail_gen.wrapping_add(1);
            if tail_gen == 0 {
                tail_pos.fill((0, 0, 0));
                tail_gen = 1;
            }
            let resolve_tail = |tail: &[Inst]| -> Vec<SmallVec<[Value; 4]>> {
                tail.iter()
                    .map(|&i| {
                        let mut ops = operands(f, i);
                        if !resolved {
                            for v in &mut ops {
                                *v = f.resolve(*v);
                            }
                        }
                        ops
                    })
                    .collect()
            };
            let mut all_ops: Vec<Vec<SmallVec<[Value; 4]>>> = Vec::with_capacity(lens.len() + 1);
            for (k, &inst) in lead_tail.iter().enumerate() {
                tail_pos[inst.index()] = (tail_gen, 0, k as u8);
            }
            all_ops.push(resolve_tail(&lead_tail));
            for (mi, l) in lens.iter().enumerate() {
                let member = (mi + 1) as u16;
                for (k, &inst) in l.2.iter().enumerate() {
                    tail_pos[inst.index()] = (tail_gen, member, k as u8);
                }
                all_ops.push(resolve_tail(&l.2));
            }
            // What each candidate's invoke has of its own beyond the tail.
            let ends: Vec<isize> = lens.iter().map(|l| own_ends(f, leader, l.1)).collect();
            // Best group: the candidates matching at least `lens[n-1].0`.
            type TailCandidate = (isize, usize, usize, Vec<Src>, Vec<SmallVec<[Value; 8]>>);
            let mut best: Option<TailCandidate> = None;
            for n in 1..=lens.len() {
                if n < lens.len() && lens[n].0 == lens[n - 1].0 {
                    continue;
                }
                let mut len = lens[n - 1].0;
                while len >= 2 {
                    // A one-instruction tail only when it is a call (an extra
                    // jump next to it costs little).
                    if len == 2 && !f.inst(lead_tail[1]).is_call() {
                        break;
                    }
                    if let Some((srcs, tuples)) = classify_with_params(f, &all_ops, tail_pos, tail_gen, n + 1, len) {
                        // The new block's constants, and a move per member
                        // for each parameter that is not a constant
                        // everywhere (a constant is set where it was).
                        let mut consts: SmallVec<[Value; 4]> = SmallVec::new();
                        for s in &srcs {
                            if let Src::Const(u) = *s
                                && !consts.contains(&u)
                            {
                                consts.push(u);
                            }
                        }
                        let members = (n + 1) as isize;
                        let moves = tuples.iter().filter(|tu| tu.iter().any(|&v| konst(f, v).is_none())).count() as isize;
                        // Machine instructions, roughly: a call also sets its arguments.
                        let body: isize = lead_tail[1..len]
                            .iter()
                            .map(|&i| match f.inst(i) {
                                InstData::Call { args, .. } => 2 + args.len as isize / 2,
                                InstData::CallIndirect { args, .. } => 3 + args.len as isize / 2,
                                _ => 1,
                            })
                            .sum();
                        let saved = (members - 1) * body + ends[..n].iter().sum::<isize>() - consts.len() as isize - members * moves;
                        if saved >= MIN_SAVED && best.as_ref().is_none_or(|b| saved > b.0) {
                            best = Some((saved, n, len, srcs, tuples));
                        }
                        break;
                    }
                    len -= 1;
                }
            }
            let Some((_, n, len, srcs, tuples)) = best else { continue };
            let members: Vec<Block> = std::iter::once(leader).chain(lens[..n].iter().map(|l| l.1)).collect();
            let tails: Vec<Vec<Inst>> = std::iter::once(lead_tail[..len].to_vec()).chain(lens[..n].iter().map(|l| l.2[..len].to_vec())).collect();
            apply(f, &members, &tails, &srcs, &tuples, ext);
            avail.retain(|b| !members.contains(b));
            changed = true;
            dropped |= drops;
        }
    }
    if dropped {
        crate::util::remove_unreachable_blocks(f);
    }
    sc.tail_gen = tail_gen;
    if groups.capacity() <= MAX_KEPT_GROUPS {
        sc.groups = groups;
        sc.keys = keys;
    }
    if sc.inst_block.capacity() <= 1 << 16 && sc.ext.capacity() <= 1 << 16 && sc.tail_pos.capacity() <= 1 << 16 {
        let _ = TM_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
    changed
}

fn apply(f: &mut Function, members: &[Block], tails: &[Vec<Inst>], srcs: &[Src], tuples: &[SmallVec<[Value; 8]>], ext: &[bool]) {
    let len = tails[0].len();
    let t = f.create_block();
    f.blocks[t.index()].cold = members.iter().all(|b| f.blocks[b.index()].cold);
    let params: Vec<Value> = tuples
        .iter()
        .map(|tu| {
            let ty = f.value_type(tu[0]);
            f.append_block_param(t, ty)
        })
        .collect();
    let mut consts: Vec<Inst> = Vec::new();
    let mut const_of: FxHashMap<Value, Value> = FxHashMap::default();
    let mut body: Vec<Inst> = Vec::with_capacity(len);
    // New results by tail position.
    let mut res: Vec<SmallVec<[Value; 2]>> = vec![SmallVec::new(); len];
    // The landing pad of the tail's own, if the arms' only jumped on.
    let mut pad: Option<Block> = None;
    for k in (0..len).rev() {
        let x = tails[0][k];
        // `srcs` is ordered from the end of the tail: operands of position k.
        let start: usize = (0..k).map(|j| operands(f, tails[0][j]).len()).sum();
        let args = operands(f, x);
        let mut ops: SmallVec<[Value; 8]> = SmallVec::new();
        for j in 0..args.len() {
            let v = match srcs[start + j] {
                Src::Internal(p, r) => res[p as usize][r as usize],
                Src::Shared(u) => u,
                Src::Const(u) => match const_of.get(&u) {
                    Some(&c) => c,
                    None => {
                        let d = *f.value_inst_data(u).unwrap();
                        let ty = f.value_type(u);
                        let ci = f.make_inst(d, &[ty]);
                        let c = f.first_result(ci);
                        consts.push(ci);
                        const_of.insert(u, c);
                        c
                    }
                },
                Src::Param => {
                    let vals: SmallVec<[Value; 8]> = tails
                        .iter()
                        .map(|tl| {
                            let o = operands(f, tl[k]);
                            f.resolve(o[j])
                        })
                        .collect();
                    params[tuples.iter().position(|tu| *tu == vals).unwrap()]
                }
            };
            ops.push(v);
        }
        let mut d = *f.inst(x);
        match &mut d {
            InstData::Call { args, .. } | InstData::Return { args } => *args = f.make_list(&ops),
            InstData::CallIndirect { callee, args, .. } => {
                *callee = ops[0];
                *args = f.make_list(&ops[1..]);
            }
            InstData::Jump { dest } => dest.args = f.make_list(&ops),
            InstData::Brif { cond, then_dest, else_dest } => {
                let nt = then_dest.args.len as usize;
                *cond = ops[0];
                then_dest.args = f.make_list(&ops[1..1 + nt]);
                else_dest.args = f.make_list(&ops[1 + nt..]);
            }
            InstData::Switch { arg, table } => {
                let mut data = f.switches[table.index()].clone();
                let mut rest = &ops[1..];
                for bc in data.cases.iter_mut().map(|(_, bc)| bc).chain(std::iter::once(&mut data.default)) {
                    let (args, tail) = rest.split_at(bc.args.len());
                    bc.args = f.make_list(args);
                    rest = tail;
                }
                *arg = ops[0];
                *table = f.create_switch(data);
            }
            // (`inst_args` lists the normal edge's arguments first.) With
            // a normal edge that only traps, the leader's trap does for
            // all. A landing pad that only jumps on is each arm's own: the
            // tail gets one too, which passes what the arms' did (what
            // follows the edges' arguments among the operands) and its own
            // exception, the tail's call being its only unwind edge.
            InstData::Invoke { normal, unwind, .. } => {
                let nn = normal.args.len as usize;
                let nu = nn + unwind.args.len as usize;
                let jump = pad_jump(f, unwind.block);
                normal.args = f.make_list(&ops[..nn]);
                unwind.args = f.make_list(&ops[nn..nu]);
                if let Some((e, to)) = jump {
                    let p = f.create_block();
                    f.blocks[p.index()].cold = true;
                    let ptr_ty = f.ptr_ty();
                    let lp = f.make_inst(InstData::LandingPad, &[ptr_ty]);
                    let ne = f.first_result(lp);
                    let mut rest = ops[nu..].iter().copied();
                    let pass: SmallVec<[Value; 8]> = f.list(to.args).iter().map(|&a| if f.resolve(a) == e { ne } else { rest.next().unwrap() }).collect();
                    let dest = f.block_call(to.block, &pass);
                    let j = f.make_inst(InstData::Jump { dest }, &[]);
                    f.blocks[p.index()].insts = vec![lp, j];
                    *unwind = BlockCall { block: p, args: ValueList::EMPTY };
                    pad = Some(p);
                }
            }
            _ => {
                let n = std::cell::Cell::new(0usize);
                crate::inline::remap_fixed(&mut d, |_| {
                    let i = n.get();
                    n.set(i + 1);
                    ops[i]
                });
            }
        }
        let tys: SmallVec<[Type; 2]> = f.inst_results(x).map(|v| f.value_type(v)).collect();
        let ni = f.make_inst(d, &tys);
        f.copy_loc(x, ni);
        res[k] = f.inst_results(ni).collect();
        body.push(ni);
    }
    consts.extend(body);
    f.blocks[t.index()].insts = consts;
    // The members keep everything but the tail and jump to the new block.
    for (m, &b) in members.iter().enumerate() {
        let tail = &tails[m];
        f.blocks[b.index()].insts.retain(|i| !tail.contains(i));
        let args: SmallVec<[Value; 8]> = tuples.iter().map(|tu| tu[m]).collect();
        let dest = f.block_call(t, &args);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.blocks[b.index()].insts.push(j);
        // Constants only the tail used go.
        let mut used: rustc_hash::FxHashSet<Value> = Default::default();
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                used.insert(f.resolve(v));
            });
        }
        let keep: Vec<Inst> = f
            .block_insts(b)
            .iter()
            .copied()
            .filter(|&i| {
                !is_konst(f.inst(i)) || {
                    let v = f.first_result(i);
                    used.contains(&v) || ext.get(v.index()).copied().unwrap_or(true)
                }
            })
            .collect();
        f.blocks[b.index()].insts = keep;
    }
    let pos = f.layout.iter().position(|&b| b == members[0]).unwrap();
    f.layout.insert(pos + 1, t);
    if let Some(p) = pad {
        f.layout.insert(pos + 2, p);
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;

    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    use super::*;
    use crate::OptLevel;

    fn merge(src: &str) -> (Module, Module, FuncId, bool) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: OptLevel::O3, attrs: None };
        let changed = crate::run_pass("merge_tails", opt.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&opt).unwrap();
        (orig, opt, id, changed)
    }

    fn check_run(orig: &Module, opt: &Module, id: FuncId, args: &[u64]) {
        let args: Vec<_> = args.iter().copied().map(Val::u64).collect();
        let before = run_outcome(orig, id, &args, 10_000);
        assert!(before.result.is_ok(), "{before:?}");
        check_refines(&before, &run_outcome(opt, id, &args, 10_000)).unwrap();
    }

    #[test]
    fn tailmerge_keeps_distinct_immediate_packed_field_shifts() {
        let src = r#"
func @f(i64, i64, i64) -> i64 export {
block0(x: i64, y: i64, tag: i64):
  brif tag, block1, block2
block1:
  c1 = iconst.i64 32
  s1 = ushr x, c1
  f1 = trunc.i16 s1
  a1 = uext.i64 f1
  b1 = iadd a1, y
  r1 = imul b1, y
  return r1
block2:
  c2 = iconst.i64 16
  s2 = ushr x, c2
  f2 = trunc.i16 s2
  a2 = uext.i64 f2
  b2 = iadd a2, y
  r2 = imul b2, y
  return r2
}
"#;
        for (x86, level, size, cold, second, expected) in [
            (true, OptLevel::O3, OptSize::None, false, 16, 2),
            (true, OptLevel::O3, OptSize::None, false, 32, 1),
            (true, OptLevel::O3, OptSize::None, false, 17, 1),
            (false, OptLevel::O3, OptSize::None, false, 16, 1),
            (true, OptLevel::O2, OptSize::None, false, 16, 1),
            (true, OptLevel::O3, OptSize::Size, false, 16, 1),
            (true, OptLevel::O3, OptSize::None, true, 16, 1),
        ] {
            let src = src.replace("c2 = iconst.i64 16", &format!("c2 = iconst.i64 {second}"));
            let orig = parse_module(&src).unwrap();
            let mut opt = orig.clone();
            opt.decls.x86_64 = x86;
            let id = opt.decls.func_by_name("f").unwrap();
            let f = opt.bodies[id.index()].as_mut().unwrap();
            f.opt_size = size;
            if cold {
                for &b in &f.layout[1..] {
                    f.blocks[b.index()].cold = true;
                }
            }
            let cx = PassCtx { decls: &opt.decls, level, attrs: None };
            assert!(crate::run_pass("merge_tails", f, &cx));
            let shifts: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
                InstData::Binary { op: BinaryOp::Ushr, args: [_, count] } => Some(count),
                _ => None,
            }).collect();
            assert_eq!(shifts.len(), expected, "{f}");
            if expected == 2 {
                assert!(shifts.iter().all(|&v| crate::util::iconst_of(f, v).is_some()), "{f}");
            }
            // The tail after the shifts must still be factored.
            assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Imul, .. })).count(), 1, "{f}");
            verify_module(&opt).unwrap();
            for x in [0, u64::MAX, 0x12ab_3456_789a_0bcdu64] {
                for tag in [0, 1] {
                    check_run(&orig, &opt, id, &[x, 3, tag]);
                }
            }
        }
    }

    #[test]
    fn ptr32_store_canonicalization_folds_the_wrapping_address_add() {
        let m = parse_module(r#"
ptr32
func @f(i32, i32) export {
block0(p: i32, x: i32):
  k = iconst.i32 8
  q = iadd p, k
  store x, q
  return
}
"#).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        let (addr, offset) = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
            InstData::Store { addr, offset, .. } => Some((addr, offset)),
            _ => None,
        }).unwrap();
        // `p + 8` wraps modulo 2^32 like the store's offset does.
        let p = f.block_params(f.entry_block().unwrap())[0];
        assert_eq!(canonical_store_addr(f, addr, offset), (StoreBase::Value(p), 8));
    }

    #[test]
    fn wide_match_finds_call_tails_past_unrelated_returns() {
        let mut src = String::from("decl @sink(i64) import nounwind\nfunc @f(i64, i64) -> i64 export {\nblock0(tag: i64, x: i64):\n");
        let last = MAX_CANDS + 2;
        let cases = (1..last).map(|i| format!("{}: block{i}", i - 1)).collect::<Vec<_>>().join(", ");
        writeln!(src, "  switch tag, block{last} [{cases}]").unwrap();
        for i in 1..=last {
            writeln!(src, "block{i}:\n  k{i} = iconst.i64 {i}\n  r{i} = iadd x, k{i}").unwrap();
            if i == 1 || i == last {
                writeln!(src, "  call @sink(r{i})").unwrap();
            }
            writeln!(src, "  return r{i}").unwrap();
        }
        src.push_str("}\n");

        let (orig, opt, id, changed) = merge(&src);
        assert!(changed);
        let f = opt.body(id).unwrap();
        let calls: Vec<_> = f.layout_insts().filter(|&(_, i)| f.inst(i).is_call()).collect();
        assert_eq!(calls.len(), 1, "{opt}");
        assert_eq!(f.block_params(calls[0].0).len(), 1, "{opt}");
        for tag in [0, 1, MAX_CANDS as u64, last as u64] {
            check_run(&orig, &opt, id, &[tag, 63]);
        }
    }

    const SWITCH_TAILS: &str = r#"
decl @sink(i64) import nounwind
func @f(i64, i64, i64) -> i64 export {
block0(tag: i64, mode: i64, x: i64):
  brif tag, block1, block2
block1:
  k1 = iconst.i64 17
  a1 = iadd x, k1
  z1 = imul a1, a1
  call @sink(z1)
  switch mode, block5(a1, z1) [5: block3(a1), 0: block4(z1, mode)]
block2:
  k2 = iconst.i64 19
  a2 = iadd x, k2
  z2 = imul a2, a2
  call @sink(z2)
  switch mode, block5(a2, z2) [5: block3(a2), 0: block4(z2, mode)]
block3(a3: i64):
  return a3
block4(a4: i64, m4: i64):
  r4 = isub a4, m4
  return r4
block5(a5: i64, z5: i64):
  r5 = bxor a5, z5
  return r5
}
"#;

    #[test]
    fn switches_with_matching_edges_share_a_parameterized_tail() {
        let (orig, opt, id, changed) = merge(SWITCH_TAILS);
        assert!(changed);
        let f = opt.body(id).unwrap();
        let switches: Vec<_> = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Switch { .. })).collect();
        assert_eq!(switches.len(), 1, "{opt}");
        assert_eq!(f.block_params(switches[0].0).len(), 1, "{opt}");
        for tag in [0, 1] {
            for mode in [0, 5, 8] {
                check_run(&orig, &opt, id, &[tag, mode, 11]);
            }
        }
    }

    #[test]
    fn switches_with_different_labels_or_targets_keep_their_tails() {
        for edge in ["6: block3(a2)", "5: block4(a2, mode)"] {
            let src = SWITCH_TAILS.replace("5: block3(a2)", edge);
            let (orig, opt, id, changed) = merge(&src);
            assert!(!changed, "{opt}");
            for mode in [0, 5, 6] {
                check_run(&orig, &opt, id, &[0, mode, 11]);
            }
        }
    }

    #[test]
    fn switch_arms_forward_their_parameters_directly_to_the_shared_tail() {
        let src = r#"
decl @sink(i64) import nounwind
func @f(i64, i64, i64) -> i64 export {
block0(tag: i64, x: i64, y: i64):
  switch tag, block1(x) [0: block2(y), 5: block2(x)]
block1(a: i64):
  p = imul a, a
  q = isub p, a
  call @sink(q)
  return q
block2(b: i64):
  r = imul b, b
  s = isub r, b
  call @sink(s)
  return s
}
"#;
        let (orig, opt, id, changed) = merge(src);
        let f = opt.body(id).unwrap();
        assert!(changed);
        assert_eq!(f.layout.len(), 2, "{opt}");
        assert_eq!(f.block_params(f.layout[1]).len(), 1);
        for (tag, value) in [(0, 7), (5, 3), (8, 3)] {
            check_run(&orig, &opt, id, &[tag, 3, 7]);
            assert_eq!(run_outcome(&opt, id, &[Val::u64(tag), Val::u64(3), Val::u64(7)], 10_000).result,
                Ok(vec![Val::u64(value * value - value)]));
        }
    }

    #[test]
    fn a_forwarding_parameter_used_in_a_successor_keeps_its_block() {
        let mut m = parse_module(r#"
func @f(i64) -> i64 export {
block0(x: i64):
  jump block1(x)
block1(a: i64):
  jump block2(a)
block2(b: i64):
  q = imul a, b
  return q
}
"#).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        assert!(!forward(m.bodies[id.index()].as_mut().unwrap()));
        verify_module(&m).unwrap();
    }

    #[test]
    fn values_forwarded_by_private_cold_pads_can_move_with_the_invoking_call() {
        let src = r#"
unwind
decl @__forge_test_throw(i64) import
func @step(i64) local cold {
block0(x: i64):
  brif x, block1, block2
block1:
  call @__forge_test_throw(x)
  trap 1
block2:
  return
}
func @f(i64, i64, i64) -> i64 export {
block0(tag: i64, x: i64, y: i64):
  brif tag, block1, block2
block1: cold
  k1 = iconst.i64 17
  a = imul y, k1
  b = isub a, y
  call @step(x)
  invoke block3, catch block4
block2: cold
  k2 = iconst.i64 19
  c = imul y, k2
  d = isub c, y
  call @step(x)
  invoke block3, catch block5
block3:
  return y
block4:
  e4 = landingpad
  jump block6(e4, b)
block5:
  e5 = landingpad
  jump block6(e5, d)
block6(e: i64, n: i64):
  r = iadd e, n
  return r
}
"#;
        let (orig, opt, id, changed) = merge(src);
        assert!(changed);
        let f = opt.body(id).unwrap();
        assert!(!forge_ir::unwind::needs_unwind_split(f), "{opt}");
        for op in [BinaryOp::Imul, BinaryOp::Isub] {
            assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Binary { op: d, .. } if *d == op)).count(), 1, "{opt}");
        }
        for tag in [0, 1] {
            for x in [0, 3] {
                check_run(&orig, &opt, id, &[tag, x, 11]);
            }
        }
    }

    #[test]
    fn matching_switch_tails_on_invoke_normal_edges_keep_split_pads() {
        let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @sink(i64) import nounwind
func @step(i64) -> i64 local {
block0(x: i64):
  one = iconst.i64 1
  odd = band one, x
  brif odd, block1, block2
block1: cold
  call @__forge_test_throw(x)
  trap 1
block2:
  return x
}
func @f(i64, i64, i64) -> i64 export {
block0(tag: i64, mode: i64, x: i64):
  brif tag, block1, block2
block1:
  a = call @step(x)
  invoke block3(a), catch block5
block2:
  b = call @step(x)
  invoke block4(b), catch block6
block3(a3: i64):
  k3 = iconst.i64 7
  r3 = iadd a3, k3
  call @sink(r3)
  switch mode, block7(r3) [0: block8(r3), 5: block9(r3)]
block4(b4: i64):
  k4 = iconst.i64 11
  r4 = iadd b4, k4
  call @sink(r4)
  switch mode, block7(r4) [0: block8(r4), 5: block9(r4)]
block5: cold
  e5 = landingpad
  k5 = iconst.i64 101
  r5 = iadd e5, k5
  return r5
block6: cold
  e6 = landingpad
  k6 = iconst.i64 103
  r6 = imul e6, k6
  return r6
block7(a7: i64):
  return a7
block8(a8: i64):
  r8 = iadd a8, x
  return r8
block9(a9: i64):
  r9 = isub a9, x
  return r9
}
"#;
        let (orig, opt, id, changed) = merge(src);
        assert!(changed);
        let f = opt.body(id).unwrap();
        assert!(!forge_ir::unwind::needs_unwind_split(orig.body(id).unwrap()));
        assert!(!forge_ir::unwind::needs_unwind_split(f), "{opt}");
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Switch { .. })).count(), 1, "{opt}");
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Invoke { catch: true, .. })).count(), 2, "{opt}");
        for tag in [0, 1] {
            for mode in [0, 5, 8] {
                for x in [2, 3] {
                    check_run(&orig, &opt, id, &[tag, mode, x]);
                }
            }
        }
    }

    /// A `match` whose arms fill an `sret` aggregate and jump to the epilogue.
    const SRET_ARMS: &str = r#"
func @f(i64, i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(tag: i64, x: i64, y: i64):
  out = stack_addr ss0
  switch tag, block3 [0: block1, 1: block2]
block1:
  k1 = iconst.i64 1
  a1 = iadd x, y
  store aligned k1, out
  store aligned a1, out+8
  store aligned x, out+16
  store aligned y, out+24
  jump block4
block2:
  k2 = iconst.i64 1
  a2 = imul x, y
  store aligned k2, out
  store aligned a2, out+8
  store aligned y, out+16
  store aligned x, out+24
  jump block4
block3:
  k3 = iconst.i64 1
  a3 = isub x, y
  store aligned k3, out
  store aligned a3, out+8
  store aligned x, out+16
  store aligned x, out+24
  jump block4
block4:
  l0 = load.i64 aligned out
  l1 = load.i64 aligned out+8
  l2 = load.i64 aligned out+16
  l3 = load.i64 aligned out+24
  s0 = iadd l0, l1
  s1 = imul l2, s0
  s2 = bxor s1, l3
  return s2
}
"#;

    fn stores(f: &Function) -> Vec<Block> {
        f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).map(|(b, _)| b).collect()
    }

    const THREE_ARMS: &str = r#"
func @f(i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(tag: i64, x: i64, y: i64):
  out = stack_addr ss0
  switch tag, block3 [0: block1, 1: block2]
block1:
  a = iadd x, y
  store aligned a, out
  jump block4
block2:
  b = imul x, y
  store aligned b, out
  jump block4
block3:
  c = isub x, y
  store aligned c, out
  jump block4
block4:
  l = load.i64 aligned out
  return l
}
"#;

    #[test]
    fn arms_storing_different_values_to_one_place_share_the_store() {
        let (orig, opt, id, changed) = merge(THREE_ARMS);
        assert!(changed);
        let f = opt.body(id).unwrap();
        let j = *f.layout.last().unwrap();
        assert_eq!(stores(f), vec![j], "{opt}");
        assert_eq!(f.block_params(j).len(), 1, "{opt}");
        for tag in [0, 1, 2] {
            check_run(&orig, &opt, id, &[tag, 6, 7]);
        }
    }

    #[test]
    fn one_store_of_two_arms_is_not_worth_a_parameter() {
        let src = THREE_ARMS
            .replace("switch tag, block3 [0: block1, 1: block2]", "brif tag, block1, block2")
            .replace("block3:\n  c = isub x, y\n  store aligned c, out\n  jump block4\n", "");
        assert_ne!(src, THREE_ARMS);
        let (orig, opt, id, _) = merge(&src);
        let f = opt.body(id).unwrap();
        assert_eq!(stores(f).len(), 2, "{opt}");
        assert!(f.layout.iter().all(|&b| b == f.layout[0] || f.block_params(b).is_empty()), "{opt}");
        for tag in [0, 1] {
            check_run(&orig, &opt, id, &[tag, 6, 7]);
        }
    }

    #[test]
    fn sret_fields_stored_by_every_arm_move_to_the_join() {
        let (orig, opt, id, changed) = merge(SRET_ARMS);
        assert!(changed);
        let f = opt.body(id).unwrap();
        let j = *f.layout.last().unwrap();
        // One store per field, in the join; the constant tag field needs no
        // parameter, the three others one each.
        assert_eq!(stores(f), vec![j; 4], "{opt}");
        assert_eq!(f.block_params(j).len(), 3, "{opt}");
        for tag in [0, 1, 2] {
            check_run(&orig, &opt, id, &[tag, 5, 9]);
        }
    }

    #[test]
    fn sinking_stops_at_the_parameter_limit() {
        // Six fields that all differ: the four nearest the jump move.
        let mut src = String::from("func @f(i64, i64, i64) -> i64 export {\n  ss0 = slot 48 align 8\nblock0(tag: i64, x: i64, y: i64):\n  out = stack_addr ss0\n  switch tag, block3 [0: block1, 1: block2]\n");
        for (b, op) in [(1, "iadd"), (2, "isub"), (3, "imul")] {
            writeln!(src, "block{b}:").unwrap();
            for k in 0..6 {
                writeln!(src, "  c{b}_{k} = iconst.i64 {}\n  v{b}_{k} = {op} x, c{b}_{k}\n  store aligned v{b}_{k}, out+{}", k + 3, 8 * k).unwrap();
            }
            writeln!(src, "  jump block4").unwrap();
        }
        src.push_str("block4:\n  l0 = load.i64 aligned out\n  l5 = load.i64 aligned out+40\n  r = iadd l0, l5\n  return r\n}\n");
        let (orig, opt, id, changed) = merge(&src);
        assert!(changed);
        let f = opt.body(id).unwrap();
        let j = *f.layout.last().unwrap();
        assert_eq!(f.block_params(j).len(), MAX_SINK_PARAMS, "{opt}");
        assert_eq!(stores(f).iter().filter(|&&b| b == j).count(), MAX_SINK_PARAMS, "{opt}");
        for tag in [0, 1, 2] {
            check_run(&orig, &opt, id, &[tag, 5, 9]);
        }
    }

    #[test]
    fn stores_that_may_not_move_stay_in_their_arms() {
        let volatile: String = SRET_ARMS
            .lines()
            .map(|l| if l.ends_with(", out+24") { l.replace("store aligned", "store volatile aligned") } else { l.to_string() })
            .collect::<Vec<_>>()
            .join("\n");
        let cases = [
            volatile,
            // Another offset (which also overlaps the field before).
            SRET_ARMS.replacen("store aligned y, out+24", "store aligned y, out+20", 1),
            // Another type.
            SRET_ARMS.replacen("store aligned y, out+24", "t = trunc.i32 y\n  store aligned t, out+24", 1),
            // A load after it.
            SRET_ARMS.replacen("store aligned y, out+24", "store aligned y, out+24\n  z = load.i64 aligned out", 1),
        ];
        for src in cases {
            assert_ne!(src, SRET_ARMS);
            let (orig, opt, id, _) = merge(&src);
            let f = opt.body(id).unwrap();
            let j = *f.layout.last().unwrap();
            // The last field stays in every arm.
            let in_join = f.block_insts(j).iter().any(|&i| matches!(*f.inst(i), InstData::Store { offset: 24, .. }));
            assert!(!in_join, "{opt}");
            for tag in [0, 1, 2] {
                check_run(&orig, &opt, id, &[tag, 5, 9]);
            }
        }
    }

    #[test]
    fn atomic_stores_stay_in_their_arms() {
        let src = r#"
func @f(i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(tag: i64, x: i64, y: i64):
  out = stack_addr ss0
  brif tag, block1, block2
block1:
  a = iadd x, y
  atomic_store seqcst a, out
  jump block3
block2:
  b = imul x, y
  atomic_store seqcst b, out
  jump block3
block3:
  l = load.i64 aligned out
  return l
}
"#;
        let (orig, opt, id, _) = merge(src);
        let f = opt.body(id).unwrap();
        let j = *f.layout.last().unwrap();
        let atomics: Vec<Block> = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::AtomicStore { .. })).map(|(b, _)| b).collect();
        assert_eq!(atomics.len(), 2, "{opt}");
        assert!(!atomics.contains(&j), "{opt}");
        assert!(f.block_params(j).is_empty(), "{opt}");
        for tag in [0, 1] {
            check_run(&orig, &opt, id, &[tag, 5, 9]);
        }
    }

    #[test]
    fn joins_reached_otherwise_than_by_plain_jumps_keep_their_stores() {
        let cases = [
            // A conditional branch into the join.
            THREE_ARMS.replacen("store aligned c, out\n  jump block4", "store aligned c, out\n  brif y, block4, block4", 1),
            // A base one arm computes for itself (the join is not dominated by it).
            THREE_ARMS.replacen("a = iadd x, y\n  store aligned a, out", "a = iadd x, y\n  o1 = stack_addr ss1\n  store aligned a, o1", 1).replace("  ss0 = slot 8 align 8\n", "  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\n"),
        ];
        for src in cases {
            assert_ne!(src, THREE_ARMS);
            let (orig, opt, id, _) = merge(&src);
            let f = opt.body(id).unwrap();
            let j = *f.layout.last().unwrap();
            assert!(!stores(f).contains(&j), "{opt}");
            for tag in [0, 1, 2] {
                check_run(&orig, &opt, id, &[tag, 5, 9]);
            }
        }
        // A join that jumps to itself.
        let src = r#"
func @f(i64, i64, i64) export {
  ss0 = slot 8 align 8
block0(tag: i64, x: i64, y: i64):
  out = stack_addr ss0
  brif tag, block1, block2
block1:
  store aligned x, out
  jump block3
block2:
  store aligned y, out
  jump block3
block3:
  store aligned y, out
  jump block3
}
"#;
        let (_, opt, id, _) = merge(src);
        let f = opt.body(id).unwrap();
        assert_eq!(stores(f).len(), 3, "{opt}");
        assert!(f.layout.iter().all(|&b| f.block_params(b).is_empty() || b == f.layout[0]), "{opt}");
    }

    #[test]
    fn a_loop_header_entered_by_plain_jumps_takes_their_stores() {
        let src = r#"
func @f(i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(tag: i64, x: i64, y: i64):
  out = stack_addr ss0
  store aligned x, out
  jump block1(tag)
block1(n: i64):
  one = iconst.i64 1
  m = isub n, one
  brif m, block2, block3
block2:
  store aligned x, out
  jump block1(m)
block3:
  l = load.i64 aligned out
  return l
}
"#;
        let (orig, opt, id, changed) = merge(src);
        assert!(changed);
        let f = opt.body(id).unwrap();
        assert_eq!(stores(f).len(), 1, "{opt}");
        assert_eq!(stores(f)[0], f.layout[1], "{opt}");
        for n in [1, 3] {
            check_run(&orig, &opt, id, &[n, 5, 9]);
        }
    }

    #[test]
    fn invoke_edges_into_a_join_keep_their_stores() {
        let src = r#"
unwind
decl @__forge_test_throw(i64) import
func @step(i64) local {
block0(x: i64):
  brif x, block1, block2
block1:
  call @__forge_test_throw(x)
  trap 1
block2:
  return
}
func @f(i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(tag: i64, x: i64, y: i64):
  out = stack_addr ss0
  brif tag, block1, block2
block1:
  a = iadd x, y
  store aligned a, out
  call @step(y)
  invoke block3, catch block4
block2:
  b = imul x, y
  store aligned b, out
  jump block3
block3:
  l = load.i64 aligned out
  return l
block4:
  e = landingpad
  return e
}
"#;
        let (orig, opt, id, _) = merge(src);
        let f = opt.body(id).unwrap();
        assert_eq!(stores(f).len(), 2, "{opt}");
        for tag in [0, 1] {
            check_run(&orig, &opt, id, &[tag, 5, 0]);
        }
    }

    #[test]
    fn store_sink_by_env() {
        // The options are read once per process: again in a child with it set.
        const NAME: &str = "FORGE_NO_STORE_SINK";
        if std::env::var_os("FORGE_STORE_SINK_EXPECT").is_none() {
            for (val, on) in [("1", false), ("0", true), ("", true)] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "tailmerge::tests::store_sink_by_env"])
                    .env_remove("FORGE_OPT_DISABLE")
                    .env(NAME, val)
                    .env("FORGE_STORE_SINK_EXPECT", if on { "1" } else { "0" })
                    .output()
                    .unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{val:?}: {out:?}");
            }
            return;
        }
        let on = std::env::var("FORGE_STORE_SINK_EXPECT").as_deref() == Ok("1");
        assert_eq!(crate::options().store_sink, on);
        let (orig, opt, id, _) = merge(SRET_ARMS);
        let f = opt.body(id).unwrap();
        let j = *f.layout.last().unwrap();
        assert_eq!(stores(f).iter().filter(|&&b| b == j).count(), if on { 4 } else { 0 }, "{opt}");
        for tag in [0, 1, 2] {
            check_run(&orig, &opt, id, &[tag, 5, 9]);
        }
    }

    #[test]
    fn loop_reentry_keeps_contents_of_nonescaping_slots() {
        let src = r#"
func @access(ptr, i64) -> i64 local nounwind {
block0(p: ptr, first: i64):
  brif first, block1, block2
block1:
  initial = iconst.i64 11
  store initial, p
  return initial
block2:
  saved = load.i64 p
  return saved
}
func @f() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  one = iconst.i64 1
  zero = iconst.i64 0
  jump block1(one)
block1(first: i64):
  a = stack_addr ss0
  value = call @access(a, first)
  brif first, block2, block3
block2:
  b = stack_addr ss1
  other = iconst.i64 22
  store other, b
  jump block1(zero)
block3:
  return value
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("f").unwrap();
        let access = opt.decls.func_by_name("access").unwrap();
        let table = crate::fnattr::Summaries::new(&opt.decls);
        table.set(access, crate::fnattr::Summary { nocapture: 1, ..Default::default() });
        let attrs = Some(crate::fnattr::AttrView { table: &table, hidden: None });
        let cx = PassCtx { decls: &opt.decls, level: OptLevel::O3, attrs };
        assert!(!coalesce_slots(opt.bodies[id.index()].as_mut().unwrap(), &cx), "{opt}");
        verify_module(&opt).unwrap();
        check_run(&orig, &opt, id, &[]);
    }

    #[test]
    fn noreturn_invoke_can_capture_a_slot_used_by_its_landing_pad() {
        let src = r#"
unwind
data @saved local data align 8 zero 8
decl @__forge_test_throw(i64) import noreturn
func @capture(ptr) local noreturn {
block0(p: ptr):
  cell = symbol_addr @saved
  store p, cell
  tag = iconst.i64 1
  call @__forge_test_throw(tag)
  trap 1
}
func @f() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  a = stack_addr ss0
  initial = iconst.i64 11
  store initial, a
  call @capture(a)
  invoke block1, catch block2
block1:
  trap 1
block2:
  exc = landingpad
  b = stack_addr ss1
  other = iconst.i64 22
  store other, b
  cell = symbol_addr @saved
  saved = load.ptr cell
  result = load.i64 saved
  return result
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: OptLevel::O3, attrs: None };
        assert!(!coalesce_slots(opt.bodies[id.index()].as_mut().unwrap(), &cx), "{opt}");
        verify_module(&opt).unwrap();
        for m in [&orig, &opt] {
            let mut interp = forge_interp::Interpreter::new(m);
            interp.register_host("__forge_test_throw", |_, _| Err(forge_interp::Trap::Unwind(1)));
            assert_eq!(interp.call("f", &[]).unwrap(), [Val::i64(11)]);
        }
    }

    #[test]
    fn store_sinking_requires_both_crossed_stores_to_be_nonfaulting() {
        for subset in [false, true] {
            let branch = if subset { "switch tag, block3 [0: block1, 1: block2]" } else { "brif tag, block1, block2" };
            let extra = if subset { "block3:
  jump block4
" } else { "" };
            for (common, crossed, sinks) in [("notrap ", "", false), ("", "notrap ", false), ("notrap ", "notrap ", true)] {
                let src = format!(r#"
func @f(i64, ptr, i64) export {{
block0(tag: i64, out: ptr, value: i64):
  {branch}
block1:
  store {common}value, out
  store {common}value, out+8
  store {crossed}value, out+16
  jump block4
block2:
  store {common}value, out
  store {common}value, out+8
  store {crossed}value, out+24
  jump block4
{extra}block4:
  return
}}
"#);
                let mut m = parse_module(&src).unwrap();
                verify_module(&m).unwrap();
                let id = m.decls.func_by_name("f").unwrap();
                let f = m.bodies[id.index()].as_mut().unwrap();
                assert_eq!(sink_stores(f), sinks, "subset={subset}
{m}");
                assert_eq!(stores(m.body(id).unwrap()).len(), if sinks { 4 } else { 6 }, "{m}");
                verify_module(&m).unwrap();
            }
        }
    }

    #[test]
    fn mutually_unreachable_slots_coalesce_and_merge_const_error_stubs() {
        let src = r#"
decl @report(i64, ptr) -> i64 import nounwind
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
  ss2 = slot 16 align 8
block0(tag: i64, ctx: i64):
  switch tag, block3 [0: block1, 1: block2]
block1: cold
  p1 = stack_addr ss0
  c1 = iconst.i64 14
  store c1, p1
  r1 = call @report(ctx, p1)
  return r1
block2: cold
  p2 = stack_addr ss1
  c2 = iconst.i64 14
  store c2, p2
  r2 = call @report(ctx, p2)
  return r2
block3: cold
  p3 = stack_addr ss2
  c3 = iconst.i64 5
  store c3, p3
  r3 = call @report(ctx, p3)
  return r3
}
"#;
        let (orig, opt, id, changed) = merge(src);
        assert!(changed);
        let f = opt.body(id).unwrap();
        // All three mutually-unreachable error slots coalesce into one, all
        // three tails share one call to `@report`, and the two identical
        // `iconst 14` stubs collapse into a single block.
        let calls = f.layout_insts().filter(|&(_, i)| f.inst(i).is_call()).count();
        assert_eq!(calls, 1, "{opt}");
        let distinct_slots: std::collections::HashSet<_> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::StackAddr { slot, .. } => Some(slot),
                _ => None,
            })
            .collect();
        assert_eq!(distinct_slots.len(), 1, "{opt}");
        assert_eq!(f.layout.len(), 4, "{opt}");
        let _ = (orig, id);
    }

    #[test]
    fn subset_predecessors_sink_shared_slot_stores_into_intermediate_block() {
        let src = r#"
func @f(i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
block0(tag: i64, x: i64, y: i64):
  switch tag, block4 [0: block1, 1: block2, 2: block3]
block1:
  p1 = stack_addr ss0
  store x, p1
  store y, p1+8
  store x, p1+16
  jump block5(x)
block2:
  p2 = stack_addr ss0
  store y, p2
  store x, p2+8
  store y, p2+16
  jump block5(y)
block3:
  p3 = stack_addr ss0
  store x, p3
  store x, p3+8
  store y, p3+16
  jump block5(x)
block4:
  z = iadd x, y
  jump block5(z)
block5(res: i64):
  p5 = stack_addr ss0
  a = load.i64 p5
  b = load.i64 p5+8
  c = load.i64 p5+16
  s1 = iadd a, b
  s2 = iadd s1, c
  out = iadd s2, res
  return out
}
"#;
        let (orig, opt, id, changed) = merge(src);
        assert!(changed);
        let f = opt.body(id).unwrap();
        // `block1..block3` share the three slot stores into one intermediate block
        // while `block4` still jumps straight to `block5`.
        assert_eq!(stores(f).len(), 3, "{opt}");
        for tag in [0, 1, 2] {
            check_run(&orig, &opt, id, &[tag, 11, 29]);
        }
    }

    #[test]
    fn inline_asm_calls_are_never_tail_merged() {
        // Two branches calling the same `__forge_x86_asm_` template with distinct
        // `symbol_addr` operands must not merge (turning the `sym` operand into a
        // block parameter breaks x86-64 inline asm lowering).
        let src_sym = r#"
data @a local rodata align 8 = "\01\00\00\00\00\00\00\00"
data @b local rodata align 8 = "\02\00\00\00\00\00\00\00"
decl @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(ptr) -> i64 import nounwind
func @f(i64) -> i64 export {
block0(cond: i64):
  zero = iconst.i64 0
  cmp = icmp ne cond, zero
  brif cmp, block1, block2
block1:
  sa = symbol_addr @a
  r1 = call @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(sa)
  return r1
block2:
  sb = symbol_addr @b
  r2 = call @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(sb)
  return r2
}
"#;
        let (_, opt, id, changed) = merge(src_sym);
        assert!(!changed, "{opt}");
        let f = opt.body(id).unwrap();
        let calls = f.layout_insts().filter(|&(_, i)| f.inst(i).is_call()).count();
        assert_eq!(calls, 2, "{opt}");

        // Identical zero-arg `[rip]` templates in separate branches must also stay
        // distinct so each site observes its own code address.
        let src_rip = r#"
decl @__forge_x86_asm_488d0500000000_oq0() -> i64 import nounwind
func @f(i64) -> i64 export {
block0(cond: i64):
  zero = iconst.i64 0
  cmp = icmp ne cond, zero
  brif cmp, block1, block2
block1:
  r1 = call @__forge_x86_asm_488d0500000000_oq0()
  return r1
block2:
  r2 = call @__forge_x86_asm_488d0500000000_oq0()
  return r2
}
"#;
        let (_, opt, id, changed) = merge(src_rip);
        assert!(!changed, "{opt}");
        let f = opt.body(id).unwrap();
        let calls = f.layout_insts().filter(|&(_, i)| f.inst(i).is_call()).count();
        assert_eq!(calls, 2, "{opt}");
    }

    #[test]
    fn guaranteed_tail_calls_are_never_tail_merged() {
        // `become` as the frontend writes it: `p = call
        // @__forge_wasm_musttail(callee)`, `call_indirect p(..)`, `return`.
        // The backend needs each one whole in its arm, the marker's operand a
        // literal `symbol_addr` and its result read by its own call alone.
        let whole = |opt: &Module, id: FuncId, markers: usize| {
            let f = opt.body(id).unwrap();
            let mut seen = 0;
            for &b in &f.layout {
                let insts = f.block_insts(b);
                for (k, &i) in insts.iter().enumerate() {
                    let InstData::Call { callee, args } = *f.inst(i) else { continue };
                    assert_eq!(opt.decls.func(callee).name, forge_ir::wasm_intrinsic::MUSTTAIL, "{opt}");
                    seen += 1;
                    let addr = f.resolve(f.list(args)[0]);
                    assert!(matches!(f.value_inst_data(addr), Some(InstData::SymbolAddr { .. })), "callee by block parameter:\n{opt}");
                    assert_eq!(k + 3, insts.len(), "{opt}");
                    let InstData::CallIndirect { callee: through, .. } = *f.inst(insts[k + 1]) else { panic!("marker without its call:\n{opt}") };
                    assert_eq!(f.resolve(through), f.first_result(i), "{opt}");
                    assert!(matches!(f.inst(insts[k + 2]), InstData::Return { .. }), "{opt}");
                }
            }
            assert_eq!(seen, markers, "{opt}");
            let indirect = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::CallIndirect { .. })).count();
            (seen, indirect)
        };
        // Two arms that `become` two functions returning two values: shared,
        // the callee would be a block parameter and the `return_call` of a
        // function by its name (the only tail call between a caller and a
        // callee that both return on the operand stack) would be gone.
        let two = r#"
ptr32
decl @MARKER(i32) -> i32 import nounwind
decl @a(i32, i32) -> i32, i32 import
decl @b(i32, i32) -> i32, i32 import
func @f(i32, i32) -> i32, i32 export {
  sig0 = (i32, i32) -> i32, i32
block0(c: i32, x: i32):
  brif c, block1, block2
block1:
  a1 = symbol_addr @a
  p1 = call @MARKER(a1)
  u1, v1 = call_indirect sig0, p1(c, x)
  return u1, v1
block2:
  a2 = symbol_addr @b
  p2 = call @MARKER(a2)
  u2, v2 = call_indirect sig0, p2(c, x)
  return u2, v2
}
"#;
        // A `match` with three such arms: three `return_call`, not one
        // `return_call_indirect`.
        let three = r#"
ptr32
decl @MARKER(i32) -> i32 import nounwind
decl @op0(i32, i64) -> i64 import
decl @op1(i32, i64) -> i64 import
decl @op2(i32, i64) -> i64 import
func @f(i32, i64) -> i64 export {
  sig0 = (i32, i64) -> i64
block0(pc: i32, acc: i64):
  brif pc, block1, block2
block1:
  a0 = symbol_addr @op0
  p0 = call @MARKER(a0)
  r0 = call_indirect sig0, p0(pc, acc)
  return r0
block2:
  one = iconst.i64 1
  odd = band acc, one
  brif odd, block3, block4
block3:
  a1 = symbol_addr @op1
  p1 = call @MARKER(a1)
  r1 = call_indirect sig0, p1(pc, acc)
  return r1
block4:
  a2 = symbol_addr @op2
  p2 = call @MARKER(a2)
  r2 = call_indirect sig0, p2(pc, acc)
  return r2
}
"#;
        // One arm leaves with `become`, the other calls a function pointer
        // of the same signature: shared, the marker's result would reach the
        // call through a block parameter, next to an address no marker made.
        let mixed = r#"
ptr32
decl @MARKER(i32) -> i32 import nounwind
decl @g(i32, i32) -> i32 import
func @f(i32, i32, i32) -> i32 export {
  sig0 = (i32, i32) -> i32
block0(c: i32, x: i32, fp: i32):
  brif c, block1, block2
block1:
  a1 = symbol_addr @g
  p1 = call @MARKER(a1)
  r1 = call_indirect sig0, p1(c, x)
  return r1
block2:
  r2 = call_indirect sig0, fp(c, x)
  return r2
}
"#;
        for (src, markers, calls) in [(two, 2, 2), (three, 3, 3), (mixed, 1, 2)] {
            let (_, opt, id, changed) = merge(&src.replace("MARKER", forge_ir::wasm_intrinsic::MUSTTAIL));
            assert!(!changed, "{opt}");
            assert_eq!(whole(&opt, id, markers), (markers, calls), "{opt}");
            // It is the marker that keeps them apart: the same arms around
            // any other opaque call share one `call_indirect`.
            let (_, opt, id, changed) = merge(&src.replace("MARKER", "opaque"));
            assert!(changed, "{opt}");
            let f = opt.body(id).unwrap();
            let indirect = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::CallIndirect { .. })).count();
            assert_eq!(indirect, 1, "{opt}");
        }
    }

    #[test]
    fn ptr32_tailmerge_preserves_cfg_reducibility() {
        // `block1` (preheader outside loop) and `block3` (inside loop) have
        // identical tails jumping to `block2` (the loop header). Merging them
        // on `ptr32` would make the merged tail a second entry into the loop
        // cycle, turning the CFG irreducible for WebAssembly.
        let src = r#"
ptr32
decl @tick(i32) -> i32 import nounwind
func @f(i32, i32) -> i32 export {
block0(n: i32, flag: i32):
  z = iconst.i32 0
  c = icmp ne flag, z
  brif c, block1, block4
block1:
  a1 = call @tick(n)
  jump block2(a1)
block2(x: i32):
  one = iconst.i32 1
  x2 = isub x, one
  done = icmp eq x2, z
  brif done, block5(x2), block3
block3:
  a2 = call @tick(x2)
  jump block2(a2)
block4:
  jump block5(n)
block5(res: i32):
  return res
}
"#;
        let (_, opt, id, changed) = merge(src);
        assert!(!changed, "must not merge loop preheader with loop latch on ptr32:\n{opt}");
        // Verify CFG stays reducible: every back-edge target dominates its source.
        let f = opt.body(id).unwrap();
        let ana = crate::util::analyses_loops(f);
        let dom = ana.dt();
        let mut rpo_pos = vec![u32::MAX; f.blocks.len()];
        for (pos, &b) in ana.rpo().iter().enumerate() {
            rpo_pos[b.index()] = pos as u32;
        }
        for &b in &f.layout {
            let Some(term) = f.terminator(b) else { continue };
            f.for_each_dest(term, |bc| {
                if rpo_pos[bc.block.index()] <= rpo_pos[b.index()] {
                    assert!(dom.dominates(bc.block, b), "irreducible back-edge {b} -> {}:\n{opt}", bc.block);
                }
            });
        }
    }
}
