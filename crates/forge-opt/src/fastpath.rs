//! Keep the way through a function that calls nothing free of a frame.
//!
//! A function that makes a call somewhere saves the link register and the
//! callee-saved registers its values live in on every entry, also on the
//! entries that return before any call: an iterator's `next` that hands out
//! the next element and only refills on an empty buffer, a destructor that
//! tests a tag first, a lookup whose miss allocates. This pass, run once
//! per module after every inlining decision, splits such a function in two:
//!
//! * the function itself keeps the blocks that reach a `return` through
//!   blocks that need no frame (no call, nothing that lowers to one, no
//!   landing pad, and no stack-slot address use). Where they leave
//!   for the rest, the block they enter becomes `return call @f.slow(..)`,
//!   a tail call: this half is a leaf and its values stay in the registers
//!   a call would clobber;
//! * `f.slow` is a copy of the function entered at those blocks (a selector
//!   says which, when there are several). The values that are live there
//!   are its parameters. A value the copy defines again (the kept blocks of
//!   a loop the rest comes back to are in both halves) goes through a stack
//!   slot that `sroa` turns back into block params.
//!
//! The copy holds everything the entered blocks reach, so nothing ever
//! comes back to the first half: what is duplicated is what both halves
//! reach. Every kept block reaches a `return` without a frame, and every
//! block the kept ones leave for needs one or is cold: no way that could
//! have done without the frame pays for the split. A function is split
//! when that costs little code ([`MAX_COST`]): one or two ways into the
//! rest and nothing shared ([`MAX_SHARED`]). Larger splits pay too (an
//! iterator whose refill comes back to the test of the fast way: all of the
//! loop is in both halves), but measured on a real application they bought
//! a quarter more run time for twenty times the code. Most splits that
//! share a few instructions are a loop's entry test: the kept part is the
//! loop that runs zero times, and the copy holds the test again (bench/
//! realworld: 42 such splits, +860 bytes; none of `bench/programs` runs
//! faster with them).

use forge_ir::*;
use rustc_hash::FxHashMap;

use crate::util::*;
use crate::{OptLevel, PassCtx};

/// What a split may add to the code: the instructions both halves hold,
/// and three for each block of the rest the kept part enters (the tail
/// call there, and its way into the copy).
const MAX_COST: usize = 8;
/// Instructions of the kept part that the rest comes back to, and that both
/// halves therefore hold.
const MAX_SHARED: usize = 0;
/// Wave 30.4 Tier A: tiny acyclic shared return tail (`keep ∩ rest` successor-closed).
const MAX_ACYCLIC_TAIL_SHARED: usize = 10;
const MAX_ACYCLIC_TAIL_COST: usize = 18;
/// Wave 30.4 Tier B: all-cold multi-exit acyclic cold-recovery tail (e.g.
/// `String::write_char` / UTF-8 / varint / buffer encoders whose slow exits
/// are all `#[cold]` grow/panic blocks). Duplicated code lives strictly inside
/// the cold `.slow` outline.
const MAX_COLD_TAIL_WAYS: usize = 8;
const MAX_COLD_TAIL_SHARED: usize = 96;
const MAX_COLD_TAIL_COST: usize = 128;
/// What a split may cost: [`MAX_COST`] and [`MAX_SHARED`].
#[derive(Clone, Copy)]
pub(crate) struct Budget {
    pub cost: usize,
    pub shared: usize,
}

/// Arguments passed in registers, per register file (AArch64; SysV x86-64
/// FP registers). SysV x86-64 has only six integer argument registers.
const MAX_REGS: usize = 8;
const MAX_X86_SYSV_INT_REGS: usize = 6;

/// `FORGE_FASTPATH_COST=<n>` (tuning): [`MAX_COST`].
fn max_cost() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_FASTPATH_COST").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_COST))
}

/// `FORGE_FASTPATH_SHARED=<n>` (tuning): [`MAX_SHARED`].
fn max_shared() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_FASTPATH_SHARED").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_SHARED))
}

/// `FORGE_FASTPATH_STATS=1` says what the pass did with each function.
fn stats() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_FASTPATH_STATS").is_ok_and(|v| v != "0"))
}

/// `FORGE_NO_FASTPATH=1` turns the pass off.
fn disabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_NO_FASTPATH").is_ok_and(|v| v != "0"))
}

/// `FORGE_NO_SHRINK_WRAP=1` disables machine-level shrink-wrapping (matching
/// `forge-aarch64` / `forge-x86_64`), so `fastpath` keeps splitting trivial
/// early-return guards when it is set.
pub(crate) fn shrink_wrap_env_enabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var_os("FORGE_NO_SHRINK_WRAP").is_some_and(|v| v != "0"))
}

/// Whether `f` will receive a stack-protector canary in codegen (matching
/// `forge_codegen::stack_protect::needs_canary`), which disables machine
/// shrink-wrapping.
fn has_stack_canary(f: &Function) -> bool {
    if f.ptr_32 {
        return false;
    }
    match f.stack_protector {
        StackProtector::None => false,
        StackProtector::Basic => f.slots.iter().any(|s| s.align <= 1 && s.size >= 8),
        StackProtector::Strong => f.slots.iter().any(|s| s.size > 0),
        StackProtector::All => true,
    }
}

/// Whether machine-level shrink-wrapping is expected to run for `f` on the
/// current target. When shrink-wrapping is disabled (Windows targets, variadic
/// functions, stack-protector functions, or `FORGE_NO_SHRINK_WRAP=1`),
/// `fastpath` keeps its existing `.slow` outlining behavior.
fn shrink_wrap_applies(f: &Function, target_shrink_wrap: bool) -> bool {
    target_shrink_wrap && f.sig.call_conv != forge_ir::CallConv::Win64 && f.sig.variadic_from.is_none() && !has_stack_canary(f)
}

/// May the code generator need a frame for `i`: a call, or what it lowers
/// to one (memory operations, thread-local addresses, 128-bit arithmetic).
/// A stack slot needs one where its address is used, see [`plan`].
fn needs_frame(f: &Function, i: Inst) -> bool {
    match *f.inst(i) {
        InstData::Call { .. }
        | InstData::CallIndirect { .. }
        | InstData::Invoke { .. }
        | InstData::MemOp { .. }
        | InstData::TlsAddr { .. }
        | InstData::LandingPad => true,
        InstData::Binary { args: [a, _], .. } | InstData::Overflow { args: [a, _], .. } => f.value_type(a) == Type::I128,
        InstData::Unary { ty, arg, .. } => ty == Type::I128 || f.value_type(arg) == Type::I128,
        _ => false,
    }
}

struct Plan {
    /// The blocks of the rest the kept ones enter, in layout order.
    targets: Vec<Block>,
    /// Everything the targets reach.
    rest: BitSet,
    /// The parameters of the copy. The function's own come first, as its
    /// signature has them: they are in the registers they travel in. The
    /// others are shared by the targets, each of which hands over what is
    /// live where it is entered.
    params: Vec<AbiParam>,
    /// Per target: the values live there, each with its parameter.
    live: Vec<Vec<(Value, usize)>>,
    /// Per target: the parameter of each of its block params.
    xfer: Vec<Vec<usize>>,
    /// Constants and addresses the kept part computes for the rest: the
    /// copy computes them again where it uses them.
    remat: Vec<Value>,
    /// Block of each value's definition.
    home: Vec<Block>,
    /// Instructions both halves hold, instructions kept, cold targets.
    shape: (usize, usize, usize),
    /// Whether every outlined target is cold (marks `.slow` cold).
    all_cold: bool,
    /// Shared blocks (`keep ∩ rest`) duplicated into both halves (for PGO count partitioning).
    shared_blocks: Vec<Block>,
}

/// A value any block can compute again: a constant or an address.
fn remat(f: &Function, v: Value) -> bool {
    matches!(
        f.value_inst_data(v),
        Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } | InstData::SymbolAddr { .. } | InstData::StackAddr { .. })
    )
}

/// Blocks of `set` from which a `return` is reached through blocks of `set`.
fn reaches_return(f: &Function, set: &BitSet) -> BitSet {
    let n = f.blocks.len();
    let mut seen = BitSet::new(n);
    let mut stack: Vec<u32> = Vec::new();
    for b in set.iter() {
        if matches!(f.terminator(Block::new(b)).map(|t| f.inst(t)), Some(InstData::Return { .. })) {
            seen.insert(b);
            stack.push(b as u32);
        }
    }
    if stack.is_empty() {
        return seen;
    }
    // Predecessors inside `set`, as one array indexed through `start`.
    let mut start = vec![0u32; n + 1];
    for b in set.iter() {
        for s in f.successors(Block::new(b)) {
            if set.contains(s.index()) {
                start[s.index() + 1] += 1;
            }
        }
    }
    for k in 0..n {
        start[k + 1] += start[k];
    }
    let mut fill = start.clone();
    let mut preds = vec![0u32; start[n] as usize];
    for b in set.iter() {
        for s in f.successors(Block::new(b)) {
            if set.contains(s.index()) {
                preds[fill[s.index()] as usize] = b as u32;
                fill[s.index()] += 1;
            }
        }
    }
    while let Some(b) = stack.pop() {
        for &p in &preds[start[b as usize] as usize..start[b as usize + 1] as usize] {
            if seen.insert(p as usize) {
                stack.push(p);
            }
        }
    }
    seen
}

/// What [`plan`] says of a function it leaves alone because a kept block
/// would use the address of a stack slot ([`split_address_edges`] may help).
const ADDRESSES: &str = "stack addresses";

fn plan(f: &Function, decls: &ModuleDecls, budget: Budget, win64: bool, shrink_wrap: bool) -> Result<Plan, &'static str> {
    let entry = f.entry_block().ok_or("no body")?;
    if f.block_insts(entry).iter().any(|&i| needs_frame(f, i)) {
        return Err("the entry needs a frame");
    }
    let mut addresses = false;
    plan_in(f, decls, entry, budget, win64, shrink_wrap, &mut addresses).map_err(|why| if addresses { ADDRESSES } else { why })
}

/// Whether `t` is cold or immediately calls a cold/noreturn callee or traps.
fn target_is_cold(f: &Function, decls: &ModuleDecls, t: Block) -> bool {
    if f.blocks[t.index()].cold {
        return true;
    }
    for &i in f.block_insts(t) {
        match *f.inst(i) {
            InstData::Call { callee, .. } => {
                let d = decls.func(callee);
                if d.cold || d.noreturn {
                    return true;
                }
            }
            InstData::Trap { .. } => return true,
            _ => {}
        }
    }
    false
}

/// Whether `v` is a constant, an unmodified entry parameter, or a trivial
/// cast/select of those (no real fast-path computation).
fn is_trivial_value(f: &Function, entry: Block, v: Value, depth: u8) -> bool {
    let v = f.resolve(v);
    match f.values[v.index()].def {
        ValueDef::Param(b, _) => b == entry,
        ValueDef::Result(i, _) => match *f.inst(i) {
            InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } | InstData::SymbolAddr { .. } => true,
            InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc | UnaryOp::Bitcast, arg, .. }
                if depth > 0 =>
            {
                is_trivial_value(f, entry, arg, depth - 1)
            }
            InstData::Select { args: [a, b], .. } if depth > 0 => {
                is_trivial_value(f, entry, a, depth - 1) && is_trivial_value(f, entry, b, depth - 1)
            }
            // Constant offset of a boolean/flag result (e.g. `sign as usize + 3` in early-return formatters).
            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } if depth > 0 => {
                let is_flag = |v: Value| match f.value_inst_data(f.resolve(v)) {
                    Some(InstData::Icmp { .. }) => true,
                    Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => {
                        f.value_type(*arg) == Type::I8
                    }
                    _ => false,
                };
                (matches!(f.value_inst_data(f.resolve(b)), Some(InstData::Iconst { .. })) && is_flag(a))
                    || (matches!(f.value_inst_data(f.resolve(a)), Some(InstData::Iconst { .. })) && is_flag(b))
            }
            _ => false,
        },
        ValueDef::Alias(_) => false,
    }
}

/// Root pointer behind constant-offset pointer arithmetic.
fn addr_root(f: &Function, mut v: Value) -> Value {
    for _ in 0..8 {
        v = f.resolve(v);
        match f.value_inst_data(v) {
            Some(InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [a, b] }) => {
                if matches!(f.value_inst_data(f.resolve(*b)), Some(InstData::Iconst { .. })) {
                    v = *a;
                    continue;
                }
                if matches!(f.value_inst_data(f.resolve(*a)), Some(InstData::Iconst { .. })) {
                    v = *b;
                    continue;
                }
                break;
            }
            Some(InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) => v = *arg,
            _ => break,
        }
    }
    f.resolve(v)
}

/// Whether `v` is a trivial value or a direct field load from an entry parameter
/// (e.g. copying an input struct unchanged into `sret` on an empty guard).
fn is_sret_copy_value(f: &Function, entry: Block, v: Value) -> bool {
    let v = f.resolve(v);
    if is_trivial_value(f, entry, v, 4) {
        return true;
    }
    if let Some(InstData::Load { addr, .. }) = f.value_inst_data(v) {
        let root = addr_root(f, *addr);
        return matches!(f.values[root.index()].def, ValueDef::Param(b, _) if b == entry);
    }
    false
}

/// Whether `rest` contains a cycle (a loop in the outlined body).
/// Caches each frame's successor list once to guarantee `O(V + E)` time even
/// on large `Switch` terminators.
fn rest_has_cycle(f: &Function, rest: &BitSet) -> bool {
    let n = f.blocks.len();
    // 0 = unvisited, 1 = on DFS stack, 2 = finished
    let mut state = vec![0u8; n];
    let mut stack: Vec<(usize, smallvec::SmallVec<[Block; 2]>, usize)> = Vec::new();
    for start in rest.iter() {
        if state[start] != 0 {
            continue;
        }
        state[start] = 1;
        stack.push((start, f.successors(Block::new(start)), 0));
        while let Some((b, succs, si)) = stack.last_mut() {
            if *si < succs.len() {
                let s = succs[*si].index();
                *si += 1;
                if !rest.contains(s) {
                    continue;
                }
                match state[s] {
                    1 => return true,
                    0 => {
                        state[s] = 1;
                        stack.push((s, f.successors(Block::new(s)), 0));
                    }
                    _ => {}
                }
            } else {
                state[*b] = 2;
                stack.pop();
            }
        }
    }
    false
}

/// Whether `keep ∩ rest` is a strictly acyclic, successor-closed return tail
/// and `keep` itself is acyclic (Wave 30.4, Lean `T25` / `T29`).
///
/// Specifically:
/// * `keep` contains no cycle (`!rest_has_cycle(f, keep)`),
/// * every block `b ∈ keep ∩ rest` has every successor also in `keep ∩ rest`
///   (so execution never re-enters `rest \ keep` from the shared tail, preventing
///   mixed `keep <-> rest` loops), and has a valid `Return` / branch terminator
///   (never `Trap` or `Invoke`, which cannot be in `keep` anyway).
fn shared_tail_valid(f: &Function, keep: &BitSet, rest: &BitSet) -> bool {
    if rest_has_cycle(f, keep) {
        return false;
    }
    let mut any_shared = false;
    for b in keep.iter() {
        if !rest.contains(b) {
            continue;
        }
        any_shared = true;
        let blk = Block::new(b);
        let Some(term) = f.terminator(blk) else {
            return false;
        };
        if !matches!(
            f.inst(term),
            InstData::Return { .. } | InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }
        ) {
            return false;
        }
        for s in f.successors(blk) {
            let si = s.index();
            if !(keep.contains(si) && rest.contains(si)) {
                return false;
            }
        }
    }
    any_shared
}

/// Reject splitting functions whose outlined `rest` is non-cold and whose kept
/// half is merely a trivial early-return guard (returning void, constants, or
/// unmodified parameters without performing real fast-path work). Outlining
/// the common body into a distant `.slow` symbol hurts iTLB and adds a tail
/// call on the hot path, while machine-level shrink-wrapping already avoids
/// the prologue/epilogue on the early return in place.
fn is_trivial_early_exit(
    f: &Function,
    decls: &ModuleDecls,
    entry: Block,
    keep: &BitSet,
    rest: &BitSet,
    targets: &[Block],
    inspect_shared_tail: bool,
) -> bool {
    if targets.iter().all(|&t| target_is_cold(f, decls, t)) {
        return false;
    }
    // Check if any kept return produces a computed or loaded value.
    for b in keep.iter() {
        if let Some(t) = f.terminator(Block::new(b))
            && let InstData::Return { args } = *f.inst(t)
        {
            for &v in f.list(args) {
                if !is_trivial_value(f, entry, v, 4) {
                    return false;
                }
            }
        }
    }
    // Find blocks in `keep` that cannot reach `targets` through `keep`:
    // these execute exclusively on the early-return side (not shared setup
    // before the guard branch).
    let n = f.blocks.len();
    let mut reaches_rest = BitSet::new(n);
    let mut stack: Vec<usize> = Vec::new();
    for b in keep.iter() {
        if f.successors(Block::new(b)).into_iter().any(|s| targets.contains(&s)) && reaches_rest.insert(b) {
            stack.push(b);
        }
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in keep.iter() {
        for s in f.successors(Block::new(b)) {
            if keep.contains(s.index()) {
                preds[s.index()].push(b);
            }
        }
    }
    while let Some(b) = stack.pop() {
        for &p in &preds[b] {
            if reaches_rest.insert(p) {
                stack.push(p);
            }
        }
    }
    let sret_param = f.sig.params.iter().position(|p| p.purpose == ArgPurpose::StructReturn).and_then(|i| f.block_params(entry).get(i).copied());
    fn derives_from_entry_param(f: &Function, entry: Block, v: Value, depth: u8) -> bool {
        let v = f.resolve(v);
        if matches!(f.values[v.index()].def, ValueDef::Param(pb, _) if pb == entry) {
            return true;
        }
        if depth == 0 {
            return false;
        }
        match f.value_inst_data(v) {
            Some(InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [a, b] }) => {
                derives_from_entry_param(f, entry, *a, depth - 1)
                    || derives_from_entry_param(f, entry, *b, depth - 1)
            }
            Some(InstData::Unary { op: UnaryOp::Bitcast | UnaryOp::NonNull, arg, .. }) => {
                derives_from_entry_param(f, entry, *arg, depth - 1)
            }
            _ => false,
        }
    }
    let is_entry_param = |v: Value| derives_from_entry_param(f, entry, v, 6);
    let mut has_trivial_store = false;
    for b in keep.iter() {
        if reaches_rest.contains(b) || (!inspect_shared_tail && rest.contains(b)) {
            continue;
        }
        for &i in f.block_insts(Block::new(b)) {
            match *f.inst(i) {
                InstData::AtomicStore { .. } | InstData::AtomicRmw { .. } | InstData::AtomicCas { .. } => return false,
                InstData::Store { value, addr, .. } => {
                    let to_sret = sret_param.is_some_and(|sr| addr_root(f, addr) == f.resolve(sr));
                    let const_to_param = is_entry_param(addr)
                        && matches!(f.value_inst_data(f.resolve(value)), Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. }));
                    if !(const_to_param || (to_sret && is_sret_copy_value(f, entry, value))) {
                        return false;
                    }
                    has_trivial_store = true;
                }
                InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Set, args: [dst, src, len] } => {
                    let small_const = matches!(f.value_inst_data(f.resolve(len)), Some(InstData::Iconst { imm, .. }) if (0..=16).contains(imm));
                    let const_src = matches!(f.value_inst_data(f.resolve(src)), Some(InstData::Iconst { .. } | InstData::SymbolAddr { .. }));
                    if !(small_const && const_src && is_entry_param(dst)) {
                        return false;
                    }
                    has_trivial_store = true;
                }
                _ => {}
            }
        }
    }
    if has_trivial_store {
        let rest_insts: usize = rest.iter().map(|b| f.blocks[b].insts.len()).sum();
        if rest_insts <= 16 && !rest_has_cycle(f, rest) {
            return false;
        }
    }
    true
}

fn plan_in(f: &Function, decls: &ModuleDecls, entry: Block, budget: Budget, win64: bool, shrink_wrap: bool, addresses: &mut bool) -> Result<Plan, &'static str> {
    let n = f.blocks.len();
    // The blocks the entry reaches through blocks that need no frame and
    // are not cold. Only those, and the ones they leave for, are looked at:
    // most functions call something right away.
    let mut bad = BitSet::new(n);
    let mut clean = BitSet::new(n);
    let mut keep;
    let mut rounds = 0;
    loop {
        let mut cand = BitSet::new(n);
        let mut stack = vec![entry];
        let mut seen = BitSet::new(n);
        seen.insert(entry.index());
        while let Some(b) = stack.pop() {
            if f.blocks[b.index()].cold || bad.contains(b.index()) {
                continue;
            }
            if !clean.contains(b.index()) {
                if f.block_insts(b).iter().any(|&i| needs_frame(f, i)) {
                    bad.insert(b.index());
                    continue;
                }
                clean.insert(b.index());
            }
            cand.insert(b.index());
            for s in f.successors(b) {
                if seen.insert(s.index()) {
                    stack.push(s);
                }
            }
        }
        if !cand.contains(entry.index()) {
            return Err("the entry needs a frame");
        }
        keep = reaches_return(f, &cand);
        if !keep.contains(entry.index()) {
            return Err("no way out without a frame");
        }
        // A kept block computes the address of a stack slot only for the
        // rest: one that uses it needs the frame.
        let mut more = false;
        for b in keep.iter().filter(|_| !f.slots.is_empty()) {
            let mut uses = false;
            for &i in &f.blocks[b].insts {
                f.for_each_arg(i, |v| uses |= matches!(f.value_inst_data(v), Some(InstData::StackAddr { .. })));
            }
            if uses {
                bad.insert(b);
                more = true;
            }
        }
        if !more {
            break;
        }
        *addresses = true;
        rounds += 1;
        if rounds == 4 {
            return Err(ADDRESSES);
        }
    }
    let mut rest = BitSet::new(n);
    let mut ways = 0;
    for b in keep.iter() {
        for s in f.successors(Block::new(b)) {
            if !keep.contains(s.index()) && rest.insert(s.index()) {
                ways += 1;
            }
        }
    }
    let max_allowed_ways_cost = if budget.cost >= MAX_COST {
        budget.cost.max(MAX_COLD_TAIL_COST)
    } else {
        budget.cost
    };
    if ways == 0 || 3 * ways > max_allowed_ways_cost {
        return Err(if ways == 0 { "nothing needs a frame" } else { "costs too much" });
    }
    let targets: Vec<Block> = f.layout.iter().copied().filter(|b| rest.contains(b.index())).collect();
    let mut stack = targets.clone();
    while let Some(b) = stack.pop() {
        for s in f.successors(b) {
            if rest.insert(s.index()) {
                stack.push(s);
            }
        }
    }
    let shared = keep.iter().filter(|&b| rest.contains(b)).map(|b| f.blocks[b].insts.len()).sum::<usize>();
    let all_cold = targets.iter().all(|&t| target_is_cold(f, decls, t));
    let within_base = shared + 3 * targets.len() <= budget.cost && shared <= budget.shared;
    let sw_applies = shrink_wrap_applies(f, shrink_wrap);
    let acyclic_tail_split = !within_base
        && budget.cost >= MAX_COST
        && shared > 0
        && shared_tail_valid(f, &keep, &rest)
        && ((shared <= MAX_ACYCLIC_TAIL_SHARED
            && shared + 3 * targets.len() <= MAX_ACYCLIC_TAIL_COST
            && (targets.len() >= 2 || !sw_applies))
            || (all_cold
                && targets.len() >= 2
                && targets.len() <= MAX_COLD_TAIL_WAYS
                && shared <= MAX_COLD_TAIL_SHARED
                && shared + 3 * targets.len() <= MAX_COLD_TAIL_COST
                && !rest_has_cycle(f, &rest)));
    if !within_base && !acyclic_tail_split {
        return Err("costs too much");
    }
    // The rest must be what needs the frame; a function whose calls are all
    // behind the kept part's `return`s has nothing to gain.
    if !rest.iter().any(|b| bad.contains(b) || f.blocks[b].insts.iter().any(|&i| needs_frame(f, i))) {
        return Err("nothing needs a frame");
    }
    if sw_applies && is_trivial_early_exit(f, decls, entry, &keep, &rest, &targets, acyclic_tail_split) {
        return Err("trivial early exit");
    }
    let shape = (shared, keep.iter().map(|b| f.blocks[b].insts.len()).sum::<usize>(), targets.iter().filter(|t| f.blocks[t.index()].cold).count());
    // Where the kept blocks define each of their values.
    let mut home = vec![Block::INVALID; f.values.len()];
    for b in keep.iter() {
        let b = Block::new(b);
        for &p in f.block_params(b) {
            home[p.index()] = b;
        }
        for &i in f.block_insts(b) {
            for v in f.inst_results(i) {
                home[v.index()] = b;
            }
        }
    }
    // What the rest uses of them, and where: a set of candidates per block
    // (the uses, but for a value the block itself defines).
    let mut again: Vec<Value> = Vec::new();
    let mut cands: Vec<Value> = Vec::new();
    let mut cand_ix: FxHashMap<Value, u32> = FxHashMap::default();
    let rest_blocks: Vec<Block> = f.layout.iter().copied().filter(|b| rest.contains(b.index())).collect();
    let mut gens = vec![0u64; n];
    let mut many = false;
    for &b in &rest_blocks {
        let mut g = 0u64;
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                let h = home[v.index()];
                if h == Block::INVALID {
                    return;
                }
                let k = match cand_ix.get(&v) {
                    Some(&k) => k,
                    None => {
                        let k = if remat(f, v) {
                            again.push(v);
                            u32::MAX
                        } else {
                            cands.push(v);
                            cands.len() as u32 - 1
                        };
                        cand_ix.insert(v, k);
                        k
                    }
                };
                if k >= 64 {
                    many |= k != u32::MAX;
                } else if h != b {
                    g |= 1 << k;
                }
            });
        }
        gens[b.index()] = g;
    }
    if many {
        return Err("too many values");
    }
    // Their liveness over the rest: a target is handed what is live where
    // it is entered. (A value both halves define is dead from its
    // definition in the copy up.)
    let mut kills = vec![0u64; n];
    for (k, &v) in cands.iter().enumerate() {
        kills[home[v.index()].index()] |= 1 << k;
    }
    let mut live_in = vec![0u64; n];
    let mut changed = !cands.is_empty();
    while changed {
        changed = false;
        for &b in rest_blocks.iter().rev() {
            let mut out = 0u64;
            for s in f.successors(b) {
                out |= live_in[s.index()];
            }
            let new = gens[b.index()] | (out & !kills[b.index()]);
            changed |= new != live_in[b.index()];
            live_in[b.index()] = new;
        }
    }
    // Parameters. The function's own keep their places; a target puts each
    // other value it hands over in a parameter of its type that it does not
    // use yet.
    let own = f.block_params(entry);
    if own.len() != f.sig.params.len() {
        return Err("parameters");
    }
    let mut params: Vec<AbiParam> = f.sig.params.clone();
    let mut bound = vec![false; params.len()];
    let mut live: Vec<Vec<(Value, usize)>> = Vec::new();
    let mut xfer: Vec<Vec<usize>> = Vec::new();
    for &t in &targets {
        let mut used = vec![false; params.len()];
        let mut l: Vec<(Value, usize)> = Vec::new();
        let mine: Vec<Value> = (0..cands.len()).filter(|&k| live_in[t.index()] >> k & 1 != 0).map(|k| cands[k]).collect();
        for &v in &mine {
            if let Some(j) = own.iter().position(|&p| p == v) {
                used[j] = true;
                l.push((v, j));
            }
        }
        let place = |ty: Type, used: &mut Vec<bool>, params: &mut Vec<AbiParam>| {
            if ty == Type::I128 {
                return None;
            }
            // First a parameter that is no one's own, then one of the
            // function's that is dead here.
            let free = |j: usize, used: &[bool], params: &[AbiParam]| !used[j] && params[j] == AbiParam::new(ty);
            let j = (own.len()..params.len()).chain(0..own.len()).find(|&j| free(j, used, params)).unwrap_or_else(|| {
                params.push(AbiParam::new(ty));
                used.push(false);
                params.len() - 1
            });
            used[j] = true;
            Some(j)
        };
        for &v in &mine {
            if !own.contains(&v) {
                let j = place(f.value_type(v), &mut used, &mut params).ok_or("a 128-bit value")?;
                l.push((v, j));
            }
        }
        let mut x = Vec::new();
        for &p in f.block_params(t) {
            x.push(place(f.value_type(p), &mut used, &mut params).ok_or("a 128-bit value")?);
        }
        bound.resize(params.len(), false);
        for &(_, j) in &l {
            bound[j] = true;
        }
        for &j in &x {
            bound[j] = true;
        }
        live.push(l);
        xfer.push(x);
    }
    // Everything travels in registers, or the call is no tail call. An own
    // parameter no target hands over goes first when there are too many.
    let fn_win64 = f.sig.call_conv == forge_ir::CallConv::Win64 || (win64 && f.sig.call_conv != forge_ir::CallConv::SysV64);
    let fits = |params: &[AbiParam]| {
        // `ByVal` arguments travel on the caller's stack and cannot be
        // forwarded as `ByVal` in a register-only tail call. Returning `false`
        // forces the trim path below, where any kept `ByVal` parameter becomes
        // an `ArgPurpose::Normal` pointer: the callee-owned stack copy remains
        // valid across the tail-call `jmp`.
        if params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. })) {
            return false;
        }
        if fn_win64 {
            // The optional selector shares one of the four positional slots.
            // Win64 passes vector arguments through temporaries in the caller.
            return params.len() + usize::from(targets.len() > 1) <= 4
                && params.iter().all(|p| p.ty != Type::I128 && !p.ty.is_vector());
        }
        let max_ints = if decls.x86_64 { MAX_X86_SYSV_INT_REGS } else { MAX_REGS };
        let fps = params.iter().filter(|p| p.ty.uses_fp_regs()).count();
        let ints = params.len() - fps + usize::from(targets.len() > 1);
        ints <= max_ints && fps <= MAX_REGS && params.iter().all(|p| p.ty != Type::I128)
    };
    if !fits(&params) {
        let mut renum = vec![usize::MAX; params.len()];
        let mut kept: Vec<AbiParam> = Vec::new();
        for (j, p) in params.iter().enumerate() {
            if bound[j] {
                renum[j] = kept.len();
                // What a parameter's purpose says of its neighbours (or of
                // the caller's memory) no longer holds in a signature some
                // of them left: but for a struct-return pointer, plain.
                let purpose = if p.purpose == ArgPurpose::StructReturn { p.purpose } else { ArgPurpose::Normal };
                kept.push(AbiParam { purpose, ..*p });
            }
        }
        if !fits(&kept) {
            return Err("too many values");
        }
        params = kept;
        for j in live.iter_mut().flat_map(|l| l.iter_mut().map(|e| &mut e.1)).chain(xfer.iter_mut().flatten()) {
            *j = renum[*j];
        }
    }
    let shared_blocks: Vec<Block> = keep.iter().filter(|&b| rest.contains(b)).map(Block::new).collect();
    Ok(Plan { targets, rest, params, live, xfer, remat: again, home, shape, all_cold, shared_blocks })
}

fn zero(f: &mut Function, ty: Type, out: &mut Vec<Inst>) -> Value {
    match ty {
        Type::V256 => {
            let (zi, zv) = make_vconst(f, 0);
            out.push(zi);
            let (ci, cv) = make1(f, InstData::VConcat { args: [zv, zv] }, Type::V256);
            out.push(ci);
            cv
        }
        Type::V512 => {
            let (zi, zv) = make_vconst(f, 0);
            out.push(zi);
            let (hi, hv) = make1(f, InstData::VConcat { args: [zv, zv] }, Type::V256);
            out.push(hi);
            let (ci, cv) = make1(f, InstData::VConcat { args: [hv, hv] }, Type::V512);
            out.push(ci);
            cv
        }
        Type::V128 => {
            let (i, v) = make_vconst(f, 0);
            out.push(i);
            v
        }
        _ => {
            let (i, v) = make_const(f, ty, 0).expect("a scalar constant");
            out.push(i);
            v
        }
    }
}

/// The copy of `f` entered at the plan's targets.
fn slow_half(f: &Function, p: &Plan, name: &str) -> (Function, bool) {
    // The slots the first half may have started: live on the way in.
    let started = crate::util::slots_live_entering(f, &p.targets);
    let mut g = f.clone();
    g.resolve_all_aliases();
    g.name = name.to_string();
    g.emit_order.clear();
    // These describe the entry params of the original.
    g.ro_args.clear();
    g.noalias_args.clear();
    g.deref_args.clear();
    g.ro_slices.clear();
    g.ro_slice_loads.clear();
    let e = g.create_block();
    let ep: Vec<Value> = p.params.iter().map(|a| g.append_block_param(e, a.ty)).collect();
    let sel = (p.targets.len() > 1).then(|| g.append_block_param(e, Type::I32));
    // A value the copy does not define again, in the same parameter
    // wherever it is handed over, is that parameter. The others live in a
    // stack slot of the copy: a target writes what it is entered with, a
    // definition the copy has too writes again, the uses read. `sroa`
    // makes block params of that.
    let mut direct: FxHashMap<Value, Value> = FxHashMap::default();
    let mut slots: FxHashMap<Value, StackSlot> = FxHashMap::default();
    for &(v, j) in p.live.iter().flatten() {
        let one = !p.rest.contains(p.home[v.index()].index()) && p.live.iter().flatten().all(|&(w, k)| w != v || k == j);
        if one {
            direct.insert(v, ep[j]);
        } else {
            let ty = f.value_type(v);
            slots.entry(v).or_insert_with(|| g.create_stack_slot(ty.bytes(), ty.bytes()));
        }
    }
    let flags = MemFlags::trusted().with(MemFlags::STACK);
    let rest_blocks: Vec<Block> = g.layout.iter().copied().filter(|b| p.rest.contains(b.index())).collect();
    // A constant or an address with several users is computed once, on
    // the way in (the original had it in one place too).
    let mut users: FxHashMap<Value, u32> = FxHashMap::default();
    for &b in &rest_blocks {
        for &i in &g.blocks[b.index()].insts {
            g.for_each_arg(i, |a| {
                if p.remat.contains(&a) {
                    *users.entry(a).or_default() += 1;
                }
            });
        }
    }
    let mut once: FxHashMap<Value, Value> = FxHashMap::default();
    for &a in &p.remat {
        if users.get(&a).is_some_and(|&n| n > 1) {
            let d = *g.value_inst_data(a).unwrap();
            let (ni, nv) = make1(&mut g, d, f.value_type(a));
            g.blocks[e.index()].insts.push(ni);
            once.insert(a, nv);
        }
    }
    for &b in &rest_blocks {
        let old = std::mem::take(&mut g.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len());
        for i in old {
            let mut subst: smallvec::SmallVec<[(Value, Value); 2]> = smallvec::SmallVec::new();
            let mut prep: smallvec::SmallVec<[Inst; 4]> = smallvec::SmallVec::new();
            for a in g.inst_args(i) {
                if subst.iter().any(|l| l.0 == a) {
                    continue;
                }
                if let Some(&nv) = once.get(&a) {
                    subst.push((a, nv));
                } else if p.remat.contains(&a) {
                    let d = *g.value_inst_data(a).unwrap();
                    let (ni, nv) = make1(&mut g, d, f.value_type(a));
                    prep.push(ni);
                    subst.push((a, nv));
                } else if let Some(&nv) = direct.get(&a) {
                    subst.push((a, nv));
                } else if let Some(&slot) = slots.get(&a) {
                    let ptr_ty = g.ptr_ty();
                    let (ai, av) = make1(&mut g, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
                    let (li, lv) = make1(&mut g, InstData::Load { ty: f.value_type(a), flags, addr: av, offset: 0 }, f.value_type(a));
                    prep.extend([ai, li]);
                    subst.push((a, lv));
                }
            }
            if !prep.is_empty() {
                let at = if matches!(g.inst(i), InstData::Invoke { .. }) {
                    new.iter().rposition(|&prev| g.inst(prev).is_call()).unwrap_or(new.len())
                } else {
                    new.len()
                };
                new.splice(at..at, prep);
            }
            if !subst.is_empty() {
                unshare_inst_lists(&mut g, i);
                g.map_args(i, |a| subst.iter().find(|l| l.0 == a).map_or(a, |l| l.1));
            }
            new.push(i);
        }
        g.blocks[b.index()].insts = new;
    }
    let store = |g: &mut Function, v: Value, slot: StackSlot| {
        let ptr_ty = g.ptr_ty();
        let (ai, av) = make1(g, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
        let si = g.make_inst(InstData::Store { flags, value: v, addr: av, offset: 0 }, &[]);
        [ai, si]
    };
    for (&v, &slot) in &slots {
        let b = p.home[v.index()];
        if !p.rest.contains(b.index()) {
            continue;
        }
        let at = match g.values[v.index()].def {
            ValueDef::Result(d, _) => g.blocks[b.index()].insts.iter().position(|&x| x == d).expect("the definition is in its block") + 1,
            _ => 0,
        };
        let s = store(&mut g, v, slot);
        g.blocks[b.index()].insts.splice(at..at, s);
    }
    // The way in: per target, what it is entered with.
    let mut ways: Vec<BlockCall> = Vec::new();
    for (ti, &t) in p.targets.iter().enumerate() {
        let l = if sel.is_some() { g.append_block() } else { e };
        for &(v, j) in &p.live[ti] {
            if let Some(&slot) = slots.get(&v) {
                let s = store(&mut g, ep[j], slot);
                g.blocks[l.index()].insts.extend(s);
            }
        }
        let args: Vec<Value> = p.xfer[ti].iter().map(|&j| ep[j]).collect();
        let dest = g.block_call(t, &args);
        if sel.is_some() {
            let j = g.make_inst(InstData::Jump { dest }, &[]);
            g.blocks[l.index()].insts.push(j);
            g.blocks[l.index()].cold = g.blocks[t.index()].cold;
            let none = g.make_list(&[]);
            ways.push(BlockCall { block: l, args: none });
        } else {
            ways.push(dest);
        }
    }
    let term = match (sel, ways.len()) {
        (None, _) => InstData::Jump { dest: ways[0] },
        (Some(sel), 2) => InstData::Brif { cond: sel, then_dest: ways[1], else_dest: ways[0] },
        (Some(sel), k) => {
            let cases: Vec<(u64, BlockCall)> = (0..k - 1).map(|ti| (ti as u64, ways[ti])).collect();
            let table = g.create_switch(SwitchData { cases, default: ways[k - 1] });
            InstData::Switch { arg: sel, table }
        }
    };
    for slot in started {
        let li = g.make_inst(InstData::Lifetime { kind: LifetimeKind::Start, slot }, &[]);
        g.blocks[e.index()].insts.push(li);
    }
    let ti = g.make_inst(term, &[]);
    g.blocks[e.index()].insts.push(ti);
    g.layout.insert(0, e);
    g.sig = Signature { params: p.params.clone(), returns: f.sig.returns.clone(), call_conv: f.sig.call_conv, variadic_from: None };
    if sel.is_some() {
        g.sig.params.push(AbiParam::new(Type::I32));
    }
    remove_unreachable_blocks(&mut g);
    (g, !slots.is_empty())
}

/// Turns the plan's targets into tail calls of `slow`.
fn fast_half(f: &mut Function, p: &Plan, slow: FuncId) {
    let rets: Vec<Type> = f.sig.returns.iter().map(|r| r.ty).collect();
    let own: Vec<Value> = f.block_params(f.entry_block().unwrap()).to_vec();
    for (ti, &t) in p.targets.iter().enumerate() {
        let mut insts = Vec::new();
        let mut args: Vec<Value> = Vec::new();
        for (j, a) in p.params.iter().enumerate() {
            let v = if let Some(&(v, _)) = p.live[ti].iter().find(|e| e.1 == j) {
                v
            } else if let Some(k) = p.xfer[ti].iter().position(|&x| x == j) {
                f.block_params(t)[k]
            } else if j < own.len() && f.sig.params.get(j) == Some(a) {
                // Dead here, and where it travels already.
                own[j]
            } else {
                zero(f, a.ty, &mut insts)
            };
            args.push(v);
        }
        if p.targets.len() > 1 {
            let (i, v) = make_const(f, Type::I32, ti as u128).unwrap();
            insts.push(i);
            args.push(v);
        }
        let args = f.make_list(&args);
        let call = f.make_inst(InstData::Call { callee: slow, args }, &rets);
        let results: Vec<Value> = f.inst_results(call).collect();
        let results = f.make_list(&results);
        let ret = f.make_inst(InstData::Return { args: results }, &[]);
        insts.extend([call, ret]);
        f.blocks[t.index()].insts = insts;
    }
    remove_unreachable_blocks(f);
    if !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::StackAddr { .. })) {
        crate::util::drop_lifetimes_where(f, |_| true);
        clear_slots(f);
    }
    f.emit_order.clear();
}

/// Drops every stack slot of a function none of whose laid-out
/// instructions names one. Instructions off the layout still may (the slow
/// arm's `stack_addr`s, the lifetime markers just dropped): they get
/// slot-free stand-ins first, so the function stays valid (the verifier
/// checks every instruction's slot) until `compact` drops them, and with
/// `compact` disabled.
fn clear_slots(f: &mut Function) {
    for k in 0..f.insts.len() {
        let i = Inst::new(k);
        match f.insts[k] {
            InstData::StackAddr { .. } => {
                let stand_in = match f.inst_results(i).next() {
                    Some(r) => InstData::Iconst { ty: f.value_type(r), imm: 0 },
                    None => InstData::Fence { order: AtomicOrdering::Relaxed },
                };
                f.insts[k] = stand_in;
            }
            InstData::Lifetime { .. } => f.insts[k] = InstData::Fence { order: AtomicOrdering::Relaxed },
            _ => {}
        }
    }
    f.slots.clear();
}

/// Does some edge hand the address of a stack slot to its target?
fn passes_address(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        let mut passes = false;
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| passes |= f.list(bc.args).iter().any(|&v| matches!(f.value_inst_data(v), Some(InstData::StackAddr { .. }))));
        }
        passes
    })
}

/// Gives every edge that hands the address of a stack slot to its target a
/// block of its own: the block then stands for the edge in the rest (the
/// copy computes the address there), and the block the edge leaves can stay.
fn split_address_edges(f: &mut Function) -> bool {
    let mut changed = false;
    for k in 0..f.layout.len() {
        let b = f.layout[k];
        let Some(t) = f.terminator(b) else { continue };
        if matches!(f.inst(t), InstData::Invoke { .. } | InstData::Return { .. }) {
            continue;
        }
        let mut edges: smallvec::SmallVec<[BlockCall; 2]> = smallvec::SmallVec::new();
        f.for_each_dest(t, |bc| edges.push(*bc));
        let mut new: smallvec::SmallVec<[Option<Block>; 2]> = smallvec::SmallVec::new();
        for bc in &edges {
            let passes = f.list(bc.args).iter().any(|&v| matches!(f.value_inst_data(v), Some(InstData::StackAddr { .. })));
            new.push(passes.then(|| {
                let x = f.append_block();
                f.blocks[x.index()].cold = f.blocks[bc.block.index()].cold;
                let j = f.make_inst(InstData::Jump { dest: *bc }, &[]);
                f.blocks[x.index()].insts.push(j);
                x
            }));
        }
        if new.iter().any(Option::is_some) {
            let empty = f.make_list(&[]);
            let mut k = 0;
            f.for_each_dest_mut(t, |bc| {
                if let Some(x) = new[k] {
                    *bc = BlockCall { block: x, args: empty };
                }
                k += 1;
            });
            changed = true;
        }
    }
    changed
}

pub fn run(m: &mut Module, level: OptLevel, win64: bool, target_shrink_wrap: bool) -> bool {
    !disabled() && run_with(m, level, Budget { cost: max_cost(), shared: max_shared() }, win64, target_shrink_wrap && shrink_wrap_env_enabled())
}

/// [`run`] with what a split may cost.
pub(crate) fn run_with(m: &mut Module, level: OptLevel, budget: Budget, win64: bool, shrink_wrap: bool) -> bool {
    let candidates: Vec<usize> = (0..m.bodies.len())
        .filter(|&k| {
            let d = m.decls.func(FuncId::new(k));
            !d.noreturn
                && !d.cold
                && !d.name.starts_with("__forge_")
                && m.bodies[k].as_ref().is_some_and(|f| f.opt_size == OptSize::None && f.layout.len() >= 3 && f.sig.variadic_from.is_none())
        })
        .collect();
    if candidates.is_empty() {
        return false;
    }
    let show_stats = stats();
    let analyze_one = |k: usize| {
        let f = m.bodies[k].as_ref().unwrap();
        let mut p = plan(f, &m.decls, budget, win64, shrink_wrap);
        let mut replacement = None;
        // An edge that hands a stack address to the rest keeps its block
        // from being kept: try with such edges in blocks of their own.
        if p.as_ref().is_err_and(|&why| why == ADDRESSES) && passes_address(f) {
            let mut split = f.clone();
            split_address_edges(&mut split);
            if let Ok(q) = plan(&split, &m.decls, budget, win64, shrink_wrap) {
                replacement = Some(split);
                p = Ok(q);
            }
        }
        p.map(|p| (replacement, p))
    };
    let n = candidates.len();
    let threads = forge_ir::threads::limit().min(n / 16 + 1);
    let plans: Vec<_> = if threads <= 1 {
        candidates.iter().map(|&k| analyze_one(k)).collect()
    } else {
        let out: Vec<_> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let result = analyze_one(candidates[i]);
                *out[i].lock().unwrap() = Some(result);
            }
        });
        out.into_iter().map(|slot| slot.into_inner().unwrap().unwrap()).collect()
    };

    // Materialize split pairs in deterministic FuncId order.
    let mut work: Vec<(usize, FuncId, Function, Function, bool)> = Vec::new();
    // Debug info: where each function's entry is (built for the first split).
    let mut debug_at: Option<FxHashMap<FuncId, usize>> = None;
    for (k, planned) in candidates.into_iter().zip(plans) {
        let (replacement, p) = match planned {
            Ok(plan) => plan,
            Err(why) => {
                if show_stats {
                    eprintln!("fastpath: {} left alone: {why}", m.bodies[k].as_ref().unwrap().name);
                }
                continue;
            }
        };
        let id = FuncId::new(k);
        let name = format!("{}.slow", m.decls.func(id).name);
        if m.decls.func_by_name(&name).is_some() {
            if show_stats {
                eprintln!("fastpath: {} left alone: its name", m.bodies[k].as_ref().unwrap().name);
            }
            continue;
        }
        let nounwind = m.decls.func(id).nounwind;
        let target_features = m.decls.func(id).target_features.clone();
        let mut f = replacement.unwrap_or_else(|| m.bodies[k].take().unwrap());
        m.bodies[k] = None;
        if show_stats {
            eprintln!("fastpath: {} split, targets {} cold {} shared {} kept {} of {} params {}", f.name, p.targets.len(), p.shape.2, p.shape.0, p.shape.1, f.num_live_insts(), p.params.len());
        }
        let (mut g, slots) = slow_half(&f, &p, &name);
        if f.pgo_entry_count.is_some() {
            let mut has_unknown = false;
            let mut slow_cnt: u64 = 0;
            for &t in &p.targets {
                let c = f.pgo_block_counts.get(t.index()).copied().unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
                if c == crate::pgo::PGO_COUNT_UNKNOWN {
                    has_unknown = true;
                } else {
                    slow_cnt = slow_cnt.saturating_add(c).min(crate::pgo::PGO_COUNT_MAX);
                }
            }
            if has_unknown {
                g.pgo_entry_count = None;
                g.pgo_block_counts.clear();
            } else {
                g.pgo_entry_count = Some(slow_cnt);
                if slow_cnt == 0 {
                    g.pgo_block_counts = vec![0; g.blocks.len()];
                } else {
                    // Partition shared-tail block counts between fast and slow
                    // halves so neither copy double-counts total executions.
                    for &sb in &p.shared_blocks {
                        let bi = sb.index();
                        if let Some(&c) = f.pgo_block_counts.get(bi)
                            && c != crate::pgo::PGO_COUNT_UNKNOWN
                        {
                            if let Some(gc) = g.pgo_block_counts.get_mut(bi) {
                                *gc = c.min(slow_cnt);
                            }
                            f.pgo_block_counts[bi] = c.saturating_sub(slow_cnt);
                        }
                    }
                }
            }
        }
        let slow = m.declare_func(&name, g.sig.clone(), Linkage::Local);
        m.decls.funcs[slow.index()].inline = InlineHint::Never;
        m.decls.funcs[slow.index()].nounwind = nounwind;
        m.decls.funcs[slow.index()].target_features = target_features;
        if p.all_cold {
            m.decls.funcs[slow.index()].cold = true;
        }
        // Debug info: the slow half is code of the function it was split
        // from (its instructions keep their locations): a line table for
        // it too, under its own symbol.
        if let Some(dbg) = m.decls.debug.as_deref_mut() {
            let at = debug_at.get_or_insert_with(|| dbg.funcs.iter().enumerate().map(|(i, d)| (d.func, i)).collect());
            if let Some(&i) = at.get(&id) {
                let entry = DebugFunc { func: slow, linkage_name: name.clone(), ..dbg.funcs[i].clone() };
                dbg.funcs.push(entry);
            }
        }
        fast_half(&mut f, &p, slow);
        work.push((k, slow, f, g, slots));
    }
    if work.is_empty() {
        return false;
    }
    let decls = &m.decls;
    let cx = PassCtx { decls, level, attrs: None };
    let clean_pair = |(_, _, f, g, slots): &mut (usize, FuncId, Function, Function, bool)| {
        let passes: [&[&str]; 2] = [if *slots { &["sroa", "dce", "cfg_simplify", "layout", "compact"] } else { &["layout", "compact"] }, &["dce", "cfg_simplify", "layout", "compact"]];
        for (func, list) in [g, f].into_iter().zip(passes) {
            for name in list {
                // With the pool-ownership checks around each pass.
                crate::run_pass(name, func, &cx);
            }
        }
    };
    let nw = work.len();
    let wthreads = forge_ir::threads::limit().min(nw / 2 + 1);
    if wthreads <= 1 {
        for item in &mut work {
            clean_pair(item);
        }
    } else {
        type CleanWorkItem = (usize, FuncId, Function, Function, bool);
        let slots: Vec<std::sync::Mutex<Option<CleanWorkItem>>> =
            work.into_iter().map(|w| std::sync::Mutex::new(Some(w))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(wthreads, || {
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                let mut item = slot.lock().unwrap().take().unwrap();
                clean_pair(&mut item);
                *slot.lock().unwrap() = Some(item);
            }
        });
        work = slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect();
    }
    for (k, slow, f, g, _) in work {
        m.bodies[k] = Some(f);
        m.define_func(slow, g);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_case(src: &str, x86_64: bool, win64: bool) -> (Module, bool) {
        let mut m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        m.decls.x86_64 = x86_64;
        let changed = run_with(&mut m, OptLevel::O3, Budget { cost: 8, shared: 8 }, win64, true);
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        (m, changed)
    }

    #[test]
    fn fastpath_enforces_x86_sysv_6_int_cap_win64_4_cap_and_byval_trim() {
        // 6 live int args: splits on SysV x86-64 (cap 6), rejected on Win64 (cap 4).
        let six_live = r#"
decl @work(i64, i64, i64, i64, i64, i64) -> i64 import
func @six(i64, i64, i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64):
  brif v0, block1, block2
block1:
  a = iadd v1, v2
  return a
block2:
  r = call @work(v0, v1, v2, v3, v4, v5)
  return r
}
"#;
        let (m, changed) = run_case(six_live, true, false);
        assert!(changed, "6 live ints must split on SysV x86-64");
        assert_eq!(m.decls.func(m.decls.func_by_name("six.slow").unwrap()).sig.params.len(), 6);
        assert!(!run_case(six_live, true, true).1, "6 live ints must not split on Win64 (cap 4)");

        // 7 live int args: rejected on SysV x86-64 (cap 6), splits on AArch64 (cap 8).
        let seven_live = r#"
decl @work(i64, i64, i64, i64, i64, i64, i64) -> i64 import
func @seven(i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64, v6: i64):
  brif v0, block1, block2
block1:
  a = iadd v1, v2
  return a
block2:
  r = call @work(v0, v1, v2, v3, v4, v5, v6)
  return r
}
"#;
        assert!(!run_case(seven_live, true, false).1, "7 live ints must not split on SysV x86-64");
        assert!(run_case(seven_live, false, false).1, "7 live ints must still split on AArch64");

        // 7 total int args with 1 dead in slow path: trims down to 6 and splits on SysV x86-64.
        let seven_trims_to_six = r#"
decl @work(i64, i64, i64, i64, i64, i64) -> i64 import
func @trim6(i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64, v6: i64):
  brif v0, block1, block2
block1:
  a = iadd v1, v6
  return a
block2:
  r = call @work(v1, v2, v3, v4, v5, v6)
  return r
}
"#;
        let (m, changed) = run_case(seven_trims_to_six, true, false);
        assert!(changed, "7 int args with 1 dead in slow path must trim to 6 on SysV x86-64");
        assert_eq!(m.decls.func(m.decls.func_by_name("trim6.slow").unwrap()).sig.params.len(), 6);

        // 4 live int args on Win64: fits (cap 4); 5 live int args on Win64: rejected.
        let four_live = r#"
decl @work(i64, i64, i64, i64) -> i64 import
func @four(i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  brif v0, block1, block2
block1:
  a = iadd v1, v2
  return a
block2:
  r = call @work(v0, v1, v2, v3)
  return r
}
"#;
        let five_live = r#"
decl @work(i64, i64, i64, i64, i64) -> i64 import
func @five(i64, i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64):
  brif v0, block1, block2
block1:
  a = iadd v1, v2
  return a
block2:
  r = call @work(v0, v1, v2, v3, v4)
  return r
}
"#;
        assert!(run_case(four_live, true, true).1, "4 live ints must split on Win64");
        assert!(!run_case(five_live, true, true).1, "5 live ints must not split on Win64");
        assert!(run_case(five_live, true, false).1, "5 live ints must split on SysV x86-64");

        // `ByVal` forces the trim path and kept `ByVal` params become `Normal` pointers.
        let byval_case = r#"
decl @work(i64, i64) -> i64 import
func @with_byval(i64, i64 byval 32 8, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  brif v0, block1, block2
block1:
  a = iadd v0, v2
  return a
block2:
  r = call @work(v1, v2)
  return r
}
"#;
        let (m, changed) = run_case(byval_case, true, false);
        assert!(changed, "ByVal param should take trim path and split");
        let slow_sig = &m.decls.func(m.decls.func_by_name("with_byval.slow").unwrap()).sig;
        assert_eq!(slow_sig.params.len(), 2);
        assert!(slow_sig.params.iter().all(|p| p.purpose == ArgPurpose::Normal), "{slow_sig:?}");
    }

    #[test]
    fn fastpath_skips_opt_size_functions_in_o3_module() {
        let src = r#"
decl @work(i64, i64) -> i64 import
func @o3_fn(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  a = iadd v0, v1
  return a
block2:
  r = call @work(v0, v1)
  return r
}
func @size_fn(i64, i64) -> i64 export {
  opt_cap 2
  opt_size s
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  a = iadd v0, v1
  return a
block2:
  r = call @work(v0, v1)
  return r
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        let changed = run_with(&mut m, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, false);
        assert!(changed);
        assert!(m.decls.func_by_name("o3_fn.slow").is_some(), "O3 function should split");
        assert!(m.decls.func_by_name("size_fn.slow").is_none(), "opt_size=s function must not split");
    }

    #[test]
    fn trivial_const_store_early_exit_does_not_split_main_body() {
        let src = r#"
decl @work(i64, i64) -> i64 import
func @format_like(i64, i64) -> i64 export {
  opt_cap 2
block0(out: i64, flag: i64):
  brif flag, block1, block2
block1:
  k = iconst.i32 1234
  store k, out
  r0 = iconst.i64 3
  return r0
block2:
  a = call @work(out, flag)
  jump block3(a)
block3(x: i64):
  k1 = iconst.i64 1
  nx = isub x, k1
  done = icmp eq nx, k1
  brif done, block4, block3(nx)
block4:
  return x
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        let _ = run_with(&mut m, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true);
        assert!(m.decls.func_by_name("format_like.slow").is_none(), "trivial const-store early exit must not banish main body to .slow");
    }

    #[test]
    fn wave30_acyclic_shared_tail_unshare_and_pgo_sentinel() {
        use forge_interp::{Val, check_refines, run_outcome};

        // 1. Positive (Tier B ONLY: `shared = 13 > MAX_ACYCLIC_TAIL_SHARED (10)` and
        //    `shared + 3*2 = 19 > MAX_ACYCLIC_TAIL_COST (18)`, all-cold targets with real
        //    `@grow` body so interpreter checks BOTH fast AND slow paths).
        let write_char_like = r#"
func @grow(i64, i64) -> i64 local cold {
block0(buf: i64, need: i64):
  r = iadd buf, need
  return r
}
func @write_like(i64, i64, i64) -> i64 export {
block0(buf: i64, c: i64, cap: i64):
  c128 = iconst.i64 128
  is_ascii = icmp ult c, c128
  brif is_ascii, block1, block2
block1:
  c1 = iconst.i64 1
  ok1 = icmp uge cap, c1
  brif ok1, block5(c1), block3
block2:
  c2 = iconst.i64 2
  ok2 = icmp uge cap, c2
  brif ok2, block5(c2), block4
block3: cold
  _g1 = call @grow(buf, c1)
  jump block5(c1)
block4: cold
  _g2 = call @grow(buf, c2)
  jump block5(c2)
block5(n: i64):
  k1 = iconst.i64 1
  k2 = iconst.i64 3
  k3 = iconst.i64 7
  k4 = iconst.i64 15
  t0 = iadd buf, n
  t1 = bxor t0, c
  t2 = iadd t1, k1
  t3 = bxor t2, k2
  t4 = iadd t3, k3
  t5 = bxor t4, k4
  t6 = iadd t5, n
  res = iadd t6, buf
  return res
}
"#;
        let orig = forge_ir::parse::parse_module(write_char_like).unwrap();
        let fid = orig.decls.func_by_name("write_like").unwrap();
        assert!(orig.body(fid).unwrap().blocks.iter().any(|b| b.insts.len() > MAX_ACYCLIC_TAIL_SHARED), "must exceed Tier A shared cap");

        // 1a. PGO near-max clamping at `PGO_COUNT_MAX` (never `PGO_COUNT_UNKNOWN`).
        let mut m = orig.clone();
        {
            let f = m.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![1000u64; f.blocks.len()];
            let mut cold_idx = 0usize;
            for bi in 0..f.blocks.len() {
                if f.blocks[bi].cold {
                    counts[bi] = if cold_idx == 0 { crate::pgo::PGO_COUNT_MAX - 2 } else { 10 };
                    cold_idx += 1;
                }
            }
            assert_eq!(cold_idx, 2);
            f.pgo_block_counts = counts;
        }
        assert!(run_with(&mut m, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true));
        forge_ir::verify::verify_module(&m).unwrap();
        let slow_id = m.decls.func_by_name("write_like.slow").unwrap();
        assert!(m.decls.func(slow_id).cold, "all-cold .slow outline must be marked cold");
        assert_eq!(m.body(slow_id).unwrap().pgo_entry_count, Some(crate::pgo::PGO_COUNT_MAX));
        // Verify interpreter equivalence on BOTH fast paths (`cap >= 2`) AND slow paths (`cap = 0`)!
        for &(buf, ch, cap) in &[(10, 65, 4), (10, 200, 4), (10, 65, 0), (10, 200, 0), (10, 200, 1)] {
            check_refines(
                &run_outcome(&orig, fid, &[Val::i64(buf), Val::i64(ch), Val::i64(cap)], 200),
                &run_outcome(&m, fid, &[Val::i64(buf), Val::i64(ch), Val::i64(cap)], 200),
            ).unwrap();
        }

        // 1b. PGO `PGO_COUNT_UNKNOWN` target clears BOTH `pgo_entry_count` AND `pgo_block_counts`.
        let mut m_unk = orig.clone();
        {
            let f = m_unk.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![1000u64; f.blocks.len()];
            let mut cold_idx = 0usize;
            for bi in 0..f.blocks.len() {
                if f.blocks[bi].cold {
                    counts[bi] = if cold_idx == 0 { crate::pgo::PGO_COUNT_UNKNOWN } else { 5 };
                    cold_idx += 1;
                }
            }
            f.pgo_block_counts = counts;
        }
        assert!(run_with(&mut m_unk, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true));
        let unk_slow = m_unk.decls.func_by_name("write_like.slow").unwrap();
        assert_eq!(m_unk.body(unk_slow).unwrap().pgo_entry_count, None);
        assert!(m_unk.body(unk_slow).unwrap().pgo_block_counts.is_empty());

        // 1c. Missing `pgo_block_counts` entries treat missing target as unknown (not `Some(0)`),
        //     whereas genuinely known all-zero target counts preserve `Some(0)` and zeroed counts.
        let mut m_miss = orig.clone();
        {
            let f = m_miss.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            f.pgo_block_counts = vec![1000]; // missing target indices
        }
        assert!(run_with(&mut m_miss, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true));
        let miss_slow = m_miss.decls.func_by_name("write_like.slow").unwrap();
        assert_eq!(m_miss.body(miss_slow).unwrap().pgo_entry_count, None);
        assert!(m_miss.body(miss_slow).unwrap().pgo_block_counts.is_empty());

        let mut m_zero = orig.clone();
        {
            let f = m_zero.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![1000u64; f.blocks.len()];
            for bi in 0..f.blocks.len() {
                if f.blocks[bi].cold {
                    counts[bi] = 0;
                }
            }
            f.pgo_block_counts = counts;
        }
        assert!(run_with(&mut m_zero, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true));
        let zero_slow = m_zero.decls.func_by_name("write_like.slow").unwrap();
        assert_eq!(m_zero.body(zero_slow).unwrap().pgo_entry_count, Some(0));
        assert!(m_zero.body(zero_slow).unwrap().pgo_block_counts.iter().all(|&c| c == 0));

        // 1d. Positive known slow count partitions shared-tail PGO counts without double-counting:
        //     shared tail (1000) with slow total (10) -> fast half gets 990, slow half gets 10.
        let mut m_part = orig.clone();
        {
            let f = m_part.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![1000u64; f.blocks.len()];
            for bi in 0..f.blocks.len() {
                if f.blocks[bi].cold {
                    counts[bi] = 5;
                }
            }
            f.pgo_block_counts = counts;
        }
        assert!(run_with(&mut m_part, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true));
        let part_slow = m_part.decls.func_by_name("write_like.slow").unwrap();
        assert_eq!(m_part.body(part_slow).unwrap().pgo_entry_count, Some(10));
        let fast_f = m_part.body(fid).unwrap();
        let fast_ret_cnt = fast_f.layout.iter().find_map(|&b| {
            let is_shared_ret = matches!(fast_f.terminator(b).map(|t| fast_f.inst(t)), Some(InstData::Return { .. }))
                && !fast_f.block_insts(b).iter().any(|&i| matches!(*fast_f.inst(i), InstData::Call { .. }));
            is_shared_ret.then(|| fast_f.pgo_block_counts.get(b.index()).copied()).flatten()
        });
        assert_eq!(fast_ret_cnt, Some(990), "fast half shared tail must subtract slow_cnt (1000 - 10 = 990)");
        let slow_ret_cnt = m_part.body(part_slow).unwrap().layout.iter().find_map(|&b| {
            matches!(m_part.body(part_slow).unwrap().terminator(b).map(|t| m_part.body(part_slow).unwrap().inst(t)), Some(InstData::Return { .. }))
                .then(|| m_part.body(part_slow).unwrap().pgo_block_counts.get(b.index()).copied())
                .flatten()
        });
        assert_eq!(slow_ret_cnt, Some(10), "slow half shared tail must clamp to slow_cnt (10)");

        // 2. Negative (Tier B cyclic `rest`): all-cold targets with >10 shared insns and a loop
        //    in `rest` MUST be rejected by `!rest_has_cycle`.
        let cyclic_rest_tier_b = r#"
decl @grow(i64) -> i64 import cold
func @cyc_rest(i64, i64, i64) -> i64 export {
block0(buf: i64, c: i64, cap: i64):
  brif c, block1, block2
block1:
  brif cap, block6, block3
block2:
  brif cap, block6, block4
block3: cold
  _g1 = call @grow(buf)
  jump block5(cap)
block4: cold
  _g2 = call @grow(c)
  jump block5(cap)
block5(k: i64):
  c1 = iconst.i64 1
  nk = isub k, c1
  brif nk, block5(nk), block6
block6:
  k1 = iconst.i64 1
  k2 = iconst.i64 2
  k3 = iconst.i64 3
  k4 = iconst.i64 4
  t0 = iadd buf, k1
  t1 = iadd t0, k2
  t2 = iadd t1, k3
  t3 = iadd t2, k4
  t4 = iadd t3, c
  t5 = iadd t4, cap
  return t5
}
"#;
        let mut mcr = forge_ir::parse::parse_module(cyclic_rest_tier_b).unwrap();
        assert!(!run_with(&mut mcr, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true), "Tier B must reject cyclic rest");

        // 3. Negative (mixed `keep <-> rest` cycle): shared block jumps back into `rest` -> rejected.
        let mixed_cycle = r#"
decl @grow(i64) -> i64 import cold
func @cyc(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  brif x, block1, block2
block1:
  brif y, block4, block3
block2: cold
  r = call @grow(x)
  jump block1
block3: cold
  r2 = call @grow(y)
  jump block1
block4:
  return x
}
"#;
        let mut mc = forge_ir::parse::parse_module(mixed_cycle).unwrap();
        assert!(!run_with(&mut mc, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true), "mixed keep/rest cycle must not split");

        // 4. Genuine slot-backed reload hazard in `slow_half` (shared `ValueList` AND shared `SwitchRef`):
        //    `block3` uses `(a, v)` -> `a` at param 0, `v` placed in new param 2;
        //    `block4` uses `(b, v)` -> `a` is dead here, so `v` reuses dead param 0 -> DIFFERENT param
        //    positions across targets -> `slow_half` MUST allocate a stack slot for `v` and emit
        //    block-local reloads in `block3` and `block4`! Both blocks share a `ValueList` AND a
        //    `SwitchRef` referencing `v`; `unshare_inst_lists` must prevent cross-block SSA leaks.
        let shared_slot_src = r#"
func @work(i64) -> i64 local cold {
block0(x: i64):
  return x
}
func @shared_vl(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  v = iadd a, b
  brif a, block1, block2
block1:
  brif b, block5(v), block3
block2:
  brif v, block5(v), block4
block3: cold
  w1 = call @work(v)
  s1 = iadd a, w1
  switch s1, block5(v) [0: block5(v)]
block4: cold
  w2 = call @work(v)
  s2 = iadd b, w2
  switch s2, block5(v) [0: block5(v)]
block5(r: i64):
  return r
}
"#;
        let mut ms = forge_ir::parse::parse_module(shared_slot_src).unwrap();
        let sid = ms.decls.func_by_name("shared_vl").unwrap();
        {
            let f = ms.bodies[sid.index()].as_mut().unwrap();
            // Locate the two cold target blocks (`block3` and `block4`) dynamically.
            let cold_blks: Vec<usize> = (0..f.blocks.len()).filter(|&bi| f.blocks[bi].cold).collect();
            assert_eq!(cold_blks.len(), 2);
            let (b3, b4) = (cold_blks[0], cold_blks[1]);
            // Share ONE `ValueList` between the two `@work(v)` calls.
            let c3 = f.blocks[b3].insts[0];
            let c4 = f.blocks[b4].insts[0];
            if let (InstData::Call { args: shared_args, .. }, InstData::Call { callee: callee4, .. }) =
                (f.insts[c3.index()], f.insts[c4.index()])
            {
                f.insts[c4.index()] = InstData::Call { callee: callee4, args: shared_args };
            }
            // Share ONE `SwitchRef` between the two `switch` terminators.
            let sw3 = *f.blocks[b3].insts.last().unwrap();
            let sw4 = *f.blocks[b4].insts.last().unwrap();
            if let (InstData::Switch { table: shared_tbl, .. }, InstData::Switch { arg: arg4, .. }) =
                (f.insts[sw3.index()], f.insts[sw4.index()])
            {
                f.insts[sw4.index()] = InstData::Switch { arg: arg4, table: shared_tbl };
            }
        }
        // Directly verify `plan` + `slow_half` actually takes the slot-backed reload path (`slots == true`)!
        let p_check = plan(ms.body(sid).unwrap(), &ms.decls, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true).expect("shared_vl must plan");
        let (slow_fn, used_slots) = slow_half(ms.body(sid).unwrap(), &p_check, "shared_vl.slow");
        assert!(used_slots, "v must be placed in different param positions across targets to force slot-backed reloads");
        forge_ir::verify::verify_function(&slow_fn, Some(&ms.decls)).unwrap();
        // Now run the full pass and verify module + interpreter equivalence across fast & slow paths.
        let orig_ms = ms.clone();
        assert!(run_with(&mut ms, OptLevel::O3, Budget { cost: MAX_COST, shared: MAX_SHARED }, false, true));
        forge_ir::verify::verify_module(&ms).unwrap();
        for &(a, b) in &[(1, 1), (1, 0), (0, 1), (0, 0)] {
            check_refines(
                &run_outcome(&orig_ms, sid, &[Val::i64(a), Val::i64(b)], 200),
                &run_outcome(&ms, sid, &[Val::i64(a), Val::i64(b)], 200),
            ).unwrap();
        }
    }
}
