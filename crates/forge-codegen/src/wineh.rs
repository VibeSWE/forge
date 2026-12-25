//! The MSVC C++ EH (`__CxxFrameHandler3`) shape of a function with unwind
//! edges in split form ([`forge_ir::unwind::split_unwind_edges`]): which
//! code runs in which funclet, and the states of the handler's tables.
//! This follows LLVM (`WinEHPrepare.cpp`: `colorEHFunclets`,
//! `cloneCommonBlocks`, `calculateCXXStateNumbers`).
//!
//! * A *pad* is the destination of an unwind edge. A `catch` pad is a try
//!   block with a catch funclet: `catch (rust_panic&)` and `catch (...)`
//!   when its `landingpad` is used (`catch_unwind`), `catch (...)` alone
//!   otherwise (a terminate pad). Any other pad is a cleanup.
//! * *Colors*: code reached from the entry without unwind edges runs in the
//!   parent. Code reached from a catch pad runs in its catch funclet, up to
//!   the code it continues in (a catchret): of the funclet its try is in,
//!   or of one that encloses that one. Code reached from cleanup
//!   pads runs in cleanup funclets. An exception that escapes a cleanup
//!   funclet terminates the process (as with MSVC and LLVM, there are no EH
//!   pads in cleanup funclets): the `invoke`s in cleanup code become plain
//!   calls and the pads only they reach get no state. That is only right
//!   for cleanups and terminate pads: a catch handler in cleanup code that
//!   takes the exception or can continue is refused. A cleanup ends by
//!   resuming (`call _Unwind_Resume`): to the caller, or to the pad that
//!   resume is invoked to. Cleanup code that reaches code of the parent or
//!   of a catch funclet (tail merging leaves one panic for the normal code
//!   and a cleanup that fail alike) runs a copy of it, unless that code can
//!   return, which a cleanup cannot. [`split_colors`] clones code that runs
//!   in several funclets.
//! * *States* ([`analyze`]): each cleanup pad and each try block gets
//!   states numbered as LLVM numbers them, so `UnwindMap`, `TryBlockMap`
//!   and the state of every call follow.
//! * *Outlining* ([`outline()`]): the parent, each catch funclet and the
//!   cleanup code become functions of their own, which share the parent's
//!   frame; see the [`outline`](mod@outline) module.

use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::{Block, BlockCall, Function, Inst, InstData, ModuleDecls, Value};

pub mod outline;
pub use outline::{Funclet, FuncletKind, OutState, OutTry, Outlined, outline};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// The call that continues unwinding at the end of a cleanup.
pub const RESUME: &str = "_Unwind_Resume";

/// The data object that a `catch (rust_panic&)` handler names
/// ([`forge_ir::unwind::MSVC_CATCH_TYPEINFO`]).
pub const CATCH_TYPEINFO: &str = forge_ir::unwind::MSVC_CATCH_TYPEINFO;

/// A funclet, or the parent function.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum Color {
    Parent,
    /// The cleanup funclets: one body shared by every cleanup pad.
    Cleanup,
    /// The catch funclet of the catch pad.
    Catch(Block),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PadKind {
    Cleanup,
    /// `rust`: the handler takes the exception (`catch (rust_panic&)`, then
    /// `catch (...)` with a null exception); otherwise `catch (...)` alone.
    Catch { rust: bool },
}

/// Where unwinding continues.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dest {
    Caller,
    Pad(Block),
}

/// The funclets each block runs in.
#[derive(Debug)]
pub struct Colors {
    /// Per block (by index): its colors in order; empty for a block that
    /// does not run.
    pub of: Vec<SmallVec<[Color; 1]>>,
    /// The pads that unwinding can reach, in the order found.
    pub pads: Vec<(Block, PadKind)>,
    /// Blocks ending in an `invoke` in cleanup code that is not a resume:
    /// a plain call on MSVC.
    pub dropped: Vec<Block>,
}

/// One pad with its place in the tables.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Pad {
    pub block: Block,
    pub kind: PadKind,
    /// The block whose `invoke` unwinds to the pad.
    pub invoker: Block,
    /// Where the invoking call runs: the parent or a catch funclet. For a
    /// resume, only the innermost common region of the cleanups that reach
    /// it is valid.
    pub region: Color,
    /// Where an exception continues that the pad's code lets through;
    /// `None` when that code cannot unwind.
    pub dest: Option<Dest>,
    /// The state of the invoking call: the cleanup's state, or the try
    /// block's `tryLow`.
    pub state: i32,
    /// Catch pads: `catchLow`, the state of the catch funclet's calls.
    pub catch_low: i32,
}

/// `UnwindMap` entry: leaving the state runs `cleanup` (a cleanup pad)
/// and continues in `to_state`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StateEntry {
    pub to_state: i32,
    pub cleanup: Option<Block>,
}

/// `TryBlockMap` entry of a catch pad.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TryBlock {
    pub try_low: i32,
    pub try_high: i32,
    pub catch_high: i32,
    pub pad: Block,
}

/// The EH tables of a function, in terms of its blocks.
#[derive(Debug)]
pub struct WinEh {
    /// Per block (by index): its funclet, `None` for a block that does not run.
    pub color: Vec<Option<Color>>,
    /// The pads in state order.
    pub pads: Vec<Pad>,
    pub states: Vec<StateEntry>,
    /// In the order `__CxxFrameHandler3` searches them on x64.
    pub tries: Vec<TryBlock>,
    /// See [`Colors::dropped`].
    pub dropped: Vec<Block>,
}

impl WinEh {
    pub fn pad(&self, block: Block) -> Option<&Pad> {
        self.pads.iter().find(|p| p.block == block)
    }

    /// The state of the calls in `color` that are not invoking calls.
    pub fn base_state(&self, color: Color) -> i32 {
        match color {
            Color::Catch(c) => self.pad(c).map_or(-1, |p| p.catch_low),
            _ => -1,
        }
    }
}

/// The `invoke` ending `b` and its invoking call.
fn invoke(f: &Function, b: Block) -> Option<(Inst, Block, Block, bool)> {
    let t = f.terminator(b)?;
    let InstData::Invoke { normal, unwind, catch } = *f.inst(t) else { return None };
    Some((f.invoking_call(b)?, normal.block, unwind.block, catch))
}

fn is_resume(f: &Function, decls: &ModuleDecls, call: Inst) -> bool {
    matches!(
        *f.inst(call),
        InstData::Call { callee, .. }
            if crate::legalize::func_id_libcall(callee).is_none() && decls.func(callee).name == RESUME
    )
}

/// Can `inst` unwind out of the code it is in?
fn may_unwind(f: &Function, decls: &ModuleDecls, inst: Inst) -> bool {
    match *f.inst(inst) {
        InstData::Call { callee, .. } => {
            crate::legalize::func_id_libcall(callee).is_none() && decls.may_unwind(callee)
        }
        InstData::CallIndirect { .. } => decls.unwind,
        _ => false,
    }
}

/// Successors of `b` without its unwind edge.
fn normal_successors(f: &Function, b: Block) -> SmallVec<[Block; 2]> {
    match f.terminator(b).map(|t| *f.inst(t)) {
        Some(InstData::Invoke { normal, .. }) => smallvec::smallvec![normal.block],
        _ => f.successors(b),
    }
}

/// The values that an instruction reads, other than by passing them to
/// block parameters that nothing reads (splitting an unwind edge passes a
/// pad's exception to the block it jumps to, whether or not that block
/// uses it).
fn read_values(f: &Function) -> rustc_hash::FxHashSet<Value> {
    let mut used = rustc_hash::FxHashSet::default();
    let mut passed: FxHashMap<Value, Vec<Value>> = FxHashMap::default();
    let mut work = Vec::new();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let mut args: Vec<Value> = Vec::new();
            f.for_each_arg(i, |a| args.push(f.resolve(a)));
            f.for_each_dest(i, |d| {
                for (&p, &a) in f.block_params(d.block).iter().zip(f.list(d.args)) {
                    let a = f.resolve(a);
                    passed.entry(p).or_default().push(a);
                    if let Some(k) = args.iter().position(|&x| x == a) {
                        args.swap_remove(k);
                    }
                }
            });
            work.extend(args);
        }
    }
    while let Some(v) = work.pop() {
        if used.insert(v)
            && let Some(args) = passed.get(&v)
        {
            work.extend(args.iter().copied());
        }
    }
    used
}

/// Is the `landingpad` of pad `b` among the `used` values?
fn exception_used(f: &Function, b: Block, used: &rustc_hash::FxHashSet<Value>) -> bool {
    f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::LandingPad) && used.contains(&f.first_result(i)))
}

/// Per block (by index): does all code from it end in a `trap` (after a
/// call that does not return, such as a panic), without returning,
/// resuming, catching or invoking? Such code can be copied into every
/// funclet that reaches it: a call in it unwinds as a plain call does in
/// each of them.
fn dead_ends(f: &Function, decls: &ModuleDecls) -> Vec<bool> {
    let mut dead = vec![false; f.blocks.len()];
    for &b in &f.layout {
        dead[b.index()] = f.block_insts(b).iter().all(|&i| {
            !matches!(*f.inst(i), InstData::Return { .. } | InstData::Invoke { .. } | InstData::LandingPad) && !is_resume(f, decls, i)
        }) && f.terminator(b).is_some();
    }
    // The largest set closed under successors.
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &f.layout {
            if dead[b.index()] && f.successors(b).iter().any(|s| !dead[s.index()]) {
                dead[b.index()] = false;
                changed = true;
            }
        }
    }
    dead
}

/// Per block (by index): can code from it reach a `return` without unwind
/// edges? Code that cannot ends in a `trap`, a resume or a loop, so cleanup
/// code may run a copy of it.
fn returns(f: &Function) -> Vec<bool> {
    let mut preds: Vec<SmallVec<[Block; 2]>> = vec![SmallVec::new(); f.blocks.len()];
    for &b in &f.layout {
        for s in normal_successors(f, b) {
            preds[s.index()].push(b);
        }
    }
    let mut returns = vec![false; f.blocks.len()];
    let mut stack: Vec<Block> =
        f.layout.iter().copied().filter(|&b| matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Return { .. }))).collect();
    while let Some(b) = stack.pop() {
        if !std::mem::replace(&mut returns[b.index()], true) {
            stack.extend(preds[b.index()].iter().copied());
        }
    }
    returns
}

/// Can the handler of the catch pad `pad` continue: return, resume, or
/// join code that something else reaches? One that cannot is a terminate
/// pad.
fn handler_continues(f: &Function, decls: &ModuleDecls, dead: &[bool], pad: Block) -> bool {
    let mut seen = rustc_hash::FxHashSet::default();
    let mut stack = vec![pad];
    while let Some(b) = stack.pop() {
        if !seen.insert(b) {
            continue;
        }
        if f.block_insts(b).iter().any(|&i| is_resume(f, decls, i)) || matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Return { .. })) {
            return true;
        }
        stack.extend(normal_successors(f, b));
    }
    f.layout.iter().filter(|b| !seen.contains(b)).any(|&b| f.successors(b).iter().any(|&s| s != pad && seen.contains(&s) && !dead[s.index()]))
}

/// Colors the blocks of `f`; see the [module docs](self).
pub fn colors(f: &Function, decls: &ModuleDecls) -> Result<Colors, String> {
    let n = f.blocks.len();
    let mut of: Vec<SmallVec<[Color; 1]>> = vec![SmallVec::new(); n];
    let mut in_edges = vec![0u32; n];
    for &b in &f.layout {
        for s in f.successors(b) {
            in_edges[s.index()] += 1;
        }
    }
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        if let InstData::Invoke { unwind, .. } = *f.inst(t)
            && (f.invoking_call(b).is_none() || !unwind.args.is_empty() || in_edges[unwind.block.index()] != 1)
        {
            return Err(format!("{b}: unwind edge is not split (forge_ir::unwind::split_unwind_edges)"));
        }
    }
    let used = read_values(f);
    let dead = dead_ends(f, decls);
    let returns = returns(f);
    let mut catch_pad = FxHashMap::default();
    for &b in &f.layout {
        if let Some((_, _, pad, catch)) = invoke(f, b) {
            catch_pad.insert(pad, (catch, b));
        }
    }
    // Paints what `start` reaches without unwind edges, up to the blocks
    // painted one of `stop` (where a catch funclet returns to the code it
    // runs in, or to code that one encloses).
    let paint = |of: &mut Vec<SmallVec<[Color; 1]>>, start: Block, color: Color, stop: &[Color]| -> Result<Vec<Block>, String> {
        let mut seen = Vec::new();
        let mut stack = vec![start];
        while let Some(b) = stack.pop() {
            let colors = &mut of[b.index()];
            if colors.contains(&color) {
                continue;
            }
            if color == Color::Cleanup {
                // A cleanup ends by resuming, never in the code of another
                // funclet: code of the parent or of a catch funclet that it
                // reaches is copied into it ([`split_colors`]), unless that
                // code can return.
                if let Some(&other) = colors.iter().find(|&&c| c != Color::Cleanup)
                    && returns[b.index()]
                {
                    return Err(match other {
                        Color::Catch(p) => format!("{b}: cleanup code continues in the code of catch handler {p}"),
                        _ => format!("{b}: cleanup code continues in the function's normal code"),
                    });
                }
            } else {
                // Code that ends in a `trap` is copied into every funclet
                // that reaches it.
                let copied = dead[b.index()];
                if color != Color::Parent && colors.contains(&Color::Parent) && !copied {
                    continue;
                }
                if b != start && stop.iter().any(|s| colors.contains(s)) && !copied {
                    continue;
                }
            }
            let at = colors.partition_point(|&c| c < color);
            colors.insert(at, color);
            seen.push(b);
            stack.extend(normal_successors(f, b));
        }
        Ok(seen)
    };
    let Some(entry) = f.entry_block() else { return Ok(Colors { of, pads: Vec::new(), dropped: Vec::new() }) };
    let parent = paint(&mut of, entry, Color::Parent, &[Color::Parent])?;
    let mut work: Vec<Block> = parent.iter().filter_map(|&b| invoke(f, b).map(|i| i.2)).collect();
    let mut pads: Vec<(Block, PadKind)> = Vec::new();
    let mut found = rustc_hash::FxHashSet::default();
    let mut dropped = Vec::new();
    // The funclet each catch pad's try is in.
    let mut region: FxHashMap<Block, Color> = FxHashMap::default();
    while let Some(p) = work.pop() {
        if !found.insert(p) {
            continue;
        }
        let (catch, invoker) = catch_pad[&p];
        let kind = if catch { PadKind::Catch { rust: exception_used(f, p, &used) } } else { PadKind::Cleanup };
        pads.push((p, kind));
        let color = if catch { Color::Catch(p) } else { Color::Cleanup };
        // A catch funclet returns to the funclet its try is in (`analyze`
        // checks it for pads that a cleanup's resume reaches). Code of an
        // enclosing catch funclet that it continues in is where that one
        // returns to in turn.
        let mut stop: SmallVec<[Color; 2]> = smallvec::smallvec![match of[invoker.index()].first() {
            Some(&c @ Color::Catch(_)) => c,
            _ => Color::Parent,
        }];
        if catch {
            region.insert(p, stop[0]);
            while let Some(&Color::Catch(q)) = stop.last() {
                stop.push(region[&q]);
            }
        }
        for b in paint(&mut of, p, color, &stop)? {
            for &i in f.block_insts(b) {
                if is_resume(f, decls, i) && catch {
                    return Err(format!("{b}: a catch handler resumes unwinding"));
                }
            }
            if !catch && matches!(f.terminator(b).map(|t| *f.inst(t)), Some(InstData::Return { .. })) {
                return Err(format!("{b}: cleanup code returns"));
            }
            let Some((call, _, target, target_catch)) = invoke(f, b) else { continue };
            if catch || is_resume(f, decls, call) {
                work.push(target);
            } else {
                // Only a handler that cannot continue (a terminate pad) goes
                // with the invoke: an exception that leaves cleanup code
                // terminates anyway.
                if target_catch && (exception_used(f, target, &used) || handler_continues(f, decls, &dead, target)) {
                    return Err(format!("{b}: a catch handler is reached from cleanup code"));
                }
                dropped.push(b);
            }
        }
    }
    dropped.sort_unstable();
    dropped.dedup();
    // Function order, as LLVM numbers its funclets.
    let pos: FxHashMap<Block, usize> = f.layout.iter().enumerate().map(|(k, &b)| (b, k)).collect();
    pads.sort_by_key(|p| pos[&p.0]);
    Ok(Colors { of, pads, dropped })
}

/// Gives every block one color: code that runs in several funclets is
/// cloned for each color after the first, and so are the pads the clones
/// unwind to (each pad keeps a single unwind edge). In copies made for
/// cleanup code, invokes other than resumes are plain calls, as
/// [`outline()`] makes those of [`Colors::dropped`]: their pads stay with
/// the code copied, and so does the code those pads reach. Returns whether
/// `f` changed.
pub fn split_colors(f: &mut Function, decls: &ModuleDecls) -> Result<bool, String> {
    let mut changed = false;
    // Each round clones the code shared with one color, then colors again:
    // a copy set must not skip the copies made for another color in the same
    // round (their colors are not known yet), or copies of a nested funclet
    // end up shared by two copies of the funclet around it, reading values
    // of the other copy. Cloned pads can share code in turn; every round adds
    // blocks, so a bound on the blocks bounds the rounds.
    let limit = 16 * f.blocks.len() + 1024;
    while f.blocks.len() <= limit {
        let c = colors(f, decls)?;
        let shared: Vec<Block> = f.layout.iter().copied().filter(|b| c.of[b.index()].len() > 1).collect();
        if shared.is_empty() {
            return Ok(changed);
        }
        changed = true;
        // The funclet each catch funclet returns to, as `colors` paints it.
        let returns_to: FxHashMap<Block, Color> = f
            .layout
            .iter()
            .filter_map(|&b| invoke(f, b).filter(|i| i.3).map(|i| (i.2, c.of[b.index()].first().copied())))
            .map(|(pad, c)| (pad, if let Some(c @ Color::Catch(_)) = c { c } else { Color::Parent }))
            .collect();
        let mut extra: Vec<Color> = shared.iter().flat_map(|b| c.of[b.index()][1..].iter().copied()).collect();
        // The cleanup round last: its copies turn invokes into plain calls,
        // and code whose first color is the cleanup's continues in them. A
        // catch funclet that shares such code gets its own copy first, or it
        // would continue in the cleanup's copy and lose its unwind edges.
        extra.sort_unstable_by_key(|&c| (c == Color::Cleanup, c));
        extra.dedup();
        for color in extra.into_iter().take(1) {
            // The blocks to copy for `color`.
            let mut set: Vec<Block> = shared.iter().copied().filter(|b| c.of[b.index()][1..].contains(&color)).collect();
            // The pads their invokes reach go with them, with the code those
            // reach up to the parent or `color` (where their catch funclets
            // return): the copies keep dominating their uses and every pad
            // keeps a single unwind edge. In cleanup code only the pads of
            // resumes: its other invokes become plain calls.
            let mut seen: rustc_hash::FxHashSet<Block> = set.iter().copied().collect();
            let kept = |i: &(Inst, Block, Block, bool)| color != Color::Cleanup || is_resume(f, decls, i.0);
            let mut stack: Vec<Block> = set.iter().filter_map(|&b| invoke(f, b).filter(kept).map(|i| i.2)).collect();
            while let Some(b) = stack.pop() {
                // Copies made for another color this round: the next
                // round colors them.
                let Some(cs) = c.of.get(b.index()) else { continue };
                if cs.contains(&Color::Parent) || cs.contains(&color) || !seen.insert(b) {
                    continue;
                }
                set.push(b);
                stack.extend(f.successors(b));
            }
            // The pads of the invokes that become plain calls stay with the
            // originals, and so does the code they reach before the copied
            // code: it runs after an original and keeps reading its values.
            // It continues in a copy only where no other copied block
            // dominates the block it enters, so no value of the copies is
            // live there. Elsewhere it keeps the original, which the next
            // round copies with the values of the originals.
            let mut after: rustc_hash::FxHashSet<Block> = rustc_hash::FxHashSet::default();
            let mut entries: rustc_hash::FxHashSet<Block> = rustc_hash::FxHashSet::default();
            if color == Color::Cleanup {
                let mut stack: Vec<Block> = set.iter().filter_map(|&b| invoke(f, b).filter(|i| !kept(i)).map(|i| i.2)).collect();
                while let Some(b) = stack.pop() {
                    if !seen.contains(&b) && after.insert(b) {
                        stack.extend(f.successors(b));
                    }
                }
                if !after.is_empty() {
                    let dt = DomTree::compute(f, &Cfg::compute(f));
                    entries = set.iter().copied().filter(|&s| !set.iter().any(|&d| d != s && dt.dominates(d, s))).collect();
                }
            }
            let (bmap, vmap) = clone_blocks(f, &set);
            if color == Color::Cleanup {
                // An exception that leaves cleanup code terminates (`colors`
                // checked the catch pads these reach).
                for &b in &set {
                    let nb = bmap[&b];
                    let Some(t) = f.terminator(nb) else { continue };
                    if let InstData::Invoke { normal, .. } = *f.inst(t)
                        && f.invoking_call(nb).is_none_or(|call| !is_resume(f, decls, call))
                    {
                        *f.inst_mut(t) = InstData::Jump { dest: normal };
                    }
                }
            }
            // The code that runs in `color` from now on goes to the copies,
            // and so do the catch funclets that return to `color` (their
            // continuation is the code of `color` they reach).
            let stays = |b: Block| {
                let cs = &c.of[b.index()];
                let returns = matches!(cs.first(), Some(Color::Catch(p)) if returns_to.get(p) == Some(&color));
                (cs.first() == Some(&color) || returns) && !bmap.contains_key(&b)
            };
            let users: Vec<Block> = f.layout.iter().copied().filter(|&b| b.index() < c.of.len() && stays(b)).collect();
            for b in users {
                let own = c.of[b.index()].first().copied();
                let after = after.contains(&b);
                let insts = f.block_insts(b).to_vec();
                for i in insts {
                    if !after {
                        f.map_args(i, |v| vmap.get(&v).copied().unwrap_or(v));
                    }
                    if f.inst(i).is_terminator() {
                        f.for_each_dest_mut(i, |bc| {
                            // A block included only because its catch funclet returns to
                            // `color` keeps edges to blocks that belong to its own color
                            // (e.g., shared dead-end code ending in a `trap`).
                            if own != Some(color) && own.is_some_and(|o| c.of.get(bc.block.index()).is_some_and(|cs| cs.contains(&o))) {
                                return;
                            }
                            if after && !entries.contains(&bc.block) {
                                return;
                            }
                            if let Some(&to) = bmap.get(&bc.block) {
                                bc.block = to;
                            }
                        });
                    }
                }
            }
        }
    }
    Err("funclet code is shared too deeply".into())
}

/// Copies `blocks`: edges between them go to the copies, other edges keep
/// their targets. Returns the block and value maps.
fn clone_blocks(f: &mut Function, blocks: &[Block]) -> (FxHashMap<Block, Block>, FxHashMap<Value, Value>) {
    let mut bmap = FxHashMap::default();
    let mut vmap = FxHashMap::default();
    for &b in blocks {
        let nb = f.create_block();
        f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
        for k in 0..f.block_params(b).len() {
            let p = f.block_params(b)[k];
            let np = f.append_block_param(nb, f.value_type(p));
            vmap.insert(p, np);
        }
        bmap.insert(b, nb);
        f.layout.push(nb);
        if !f.emit_order.is_empty() {
            f.emit_order.push(nb);
        }
    }
    let mut copies = Vec::new();
    for &b in blocks {
        for k in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[k];
            let tys: SmallVec<[forge_ir::Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
            let ni = f.make_inst(*f.inst(i), &tys);
            for (old, new) in f.inst_results(i).zip(f.inst_results(ni)).collect::<SmallVec<[_; 2]>>() {
                vmap.insert(old, new);
            }
            f.copy_loc(i, ni);
            f.append_inst(bmap[&b], ni);
            copies.push(ni);
        }
    }
    for ni in copies {
        fresh_lists(f, ni);
        f.map_args(ni, |v| vmap.get(&v).copied().unwrap_or(v));
        if f.inst(ni).is_terminator() {
            f.for_each_dest_mut(ni, |bc| {
                if let Some(&to) = bmap.get(&bc.block) {
                    bc.block = to;
                }
            });
        }
    }
    (bmap, vmap)
}

/// Gives a copied instruction value lists (and a switch table) of its own.
fn fresh_lists(f: &mut Function, i: Inst) {
    let copy = |f: &mut Function, l: forge_ir::ValueList| {
        let v: SmallVec<[Value; 8]> = f.list(l).into();
        f.make_list(&v)
    };
    match *f.inst(i) {
        InstData::Call { callee, args } => {
            let args = copy(f, args);
            *f.inst_mut(i) = InstData::Call { callee, args };
        }
        InstData::CallIndirect { sig, callee, args } => {
            let args = copy(f, args);
            *f.inst_mut(i) = InstData::CallIndirect { sig, callee, args };
        }
        InstData::Return { args } => {
            let args = copy(f, args);
            *f.inst_mut(i) = InstData::Return { args };
        }
        InstData::Switch { arg, table } => {
            let mut t = f.switches[table.index()].clone();
            for k in 0..t.cases.len() {
                t.cases[k].1.args = copy(f, t.cases[k].1.args);
            }
            t.default.args = copy(f, t.default.args);
            let table = f.create_switch(t);
            *f.inst_mut(i) = InstData::Switch { arg, table };
        }
        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Invoke { .. } => {
            let mut lists = SmallVec::<[forge_ir::ValueList; 2]>::new();
            f.for_each_dest(i, |bc| lists.push(bc.args));
            let lists: SmallVec<[forge_ir::ValueList; 2]> = lists.into_iter().map(|l| copy(f, l)).collect();
            let mut k = 0;
            f.for_each_dest_mut(i, |bc| {
                bc.args = lists[k];
                k += 1;
            });
        }
        _ => {}
    }
}

/// Where the code of a cleanup unwinds to, as a lattice.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Exit {
    None,
    One(Dest),
    Many,
}

impl Exit {
    fn join(self, o: Exit) -> Exit {
        match (self, o) {
            (Exit::None, x) | (x, Exit::None) => x,
            (Exit::One(a), Exit::One(b)) if a == b => self,
            _ => Exit::Many,
        }
    }
}

/// Numbers the states of `f`, whose blocks have one color each
/// ([`split_colors`]). `None` when `f` has no unwind edge.
pub fn analyze(f: &Function, decls: &ModuleDecls) -> Result<Option<WinEh>, String> {
    let c = colors(f, decls)?;
    if c.pads.is_empty() {
        return Ok(None);
    }
    if let Some(b) = f.layout.iter().find(|b| c.of[b.index()].len() > 1) {
        return Err(format!("{b} runs in several funclets (wineh::split_colors)"));
    }
    let color: Vec<Option<Color>> = c.of.iter().map(|cs| cs.first().copied()).collect();
    let invoker: FxHashMap<Block, Block> =
        f.layout.iter().filter_map(|&b| invoke(f, b).map(|i| (i.2, b))).collect();

    // Where the code of each cleanup unwinds to.
    let cleanup_blocks: Vec<Block> = f.layout.iter().copied().filter(|b| color[b.index()] == Some(Color::Cleanup)).collect();
    let mut exit = vec![Exit::None; f.blocks.len()];
    let own = |b: Block| {
        let mut e = Exit::None;
        let inv = invoke(f, b);
        for &i in f.block_insts(b) {
            if is_resume(f, decls, i) {
                e = e.join(match inv {
                    Some((call, _, target, _)) if call == i => Exit::One(Dest::Pad(target)),
                    _ => Exit::One(Dest::Caller),
                });
            }
        }
        e
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cleanup_blocks.iter().rev() {
            let e = normal_successors(f, b).iter().fold(own(b), |e, s| e.join(exit[s.index()]));
            if e != exit[b.index()] {
                exit[b.index()] = e;
                changed = true;
            }
        }
    }

    let n = c.pads.len();
    let index: FxHashMap<Block, usize> = c.pads.iter().enumerate().map(|(k, &(b, _))| (b, k)).collect();
    let mut dest: Vec<Option<Dest>> = vec![None; n];
    for (k, &(p, kind)) in c.pads.iter().enumerate() {
        if kind == PadKind::Cleanup {
            dest[k] = match exit[p.index()] {
                Exit::None => None,
                Exit::One(d) => Some(d),
                Exit::Many => return Err(format!("{p}: cleanup unwinds to several places")),
            };
        }
    }
    // A resume shared by several cleanups belongs to their innermost
    // common enclosing funclet. An inner handler unwinds out to that
    // region through its catch state (see dest_of_catch below). Choosing
    // the first cleanup instead makes the tables depend on block order.
    let mut incoming = vec![SmallVec::<[usize; 1]>::new(); n];
    for (k, &d) in dest.iter().enumerate() {
        if let Some(Dest::Pad(p)) = d {
            incoming[index[&p]].push(k);
        }
    }
    let mut region = vec![None; n];
    loop {
        let mut more = false;
        for (k, &(p, _)) in c.pads.iter().enumerate() {
            if region[k].is_some() {
                continue;
            }
            // Resolve enclosing regions first so each chain is complete
            // when we intersect it with another.
            let r = match color[invoker[&p].index()] {
                Some(Color::Parent) => Some(Color::Parent),
                Some(r @ Color::Catch(q)) => region[index[&q]].map(|_| r),
                Some(Color::Cleanup) => {
                    let Some((&first, rest)) = incoming[k].split_first() else { continue };
                    let ancestors = |j: usize| std::iter::successors(region[j], |r| match r {
                        Color::Catch(q) => region[index[q]],
                        _ => None,
                    });
                    ancestors(first).find(|r| rest.iter().all(|&j| ancestors(j).any(|a| a == *r)))
                }
                None => None,
            };
            region[k] = r;
            more |= r.is_some();
        }
        if !more {
            break;
        }
    }
    let region: Vec<Color> = region
        .iter()
        .zip(&c.pads)
        .map(|(r, &(p, _))| r.ok_or_else(|| format!("{p}: no region")))
        .collect::<Result<_, _>>()?;
    // Catch pads: where their funclet's code unwinds to (directly, or
    // through the pads inside it).
    let dest_of_catch = |k: usize, dest: &[Option<Dest>]| -> Result<Option<Dest>, String> {
        let (p, _) = c.pads[k];
        let me = Color::Catch(p);
        let mut e = Exit::None;
        for &b in f.layout.iter().filter(|b| color[b.index()] == Some(me)) {
            let call = invoke(f, b).map(|i| i.0);
            for &i in f.block_insts(b) {
                if Some(i) != call && may_unwind(f, decls, i) {
                    e = e.join(Exit::One(Dest::Caller));
                }
            }
        }
        for j in (0..n).filter(|&j| region[j] == me) {
            // Follow the pad's chain out of this funclet.
            let mut d = dest[j];
            let mut steps = 0;
            while let Some(Dest::Pad(t)) = d
                && region[index[&t]] == me
            {
                d = dest[index[&t]];
                steps += 1;
                if steps > n {
                    return Err(format!("{p}: unwind cycle"));
                }
            }
            if let Some(d) = d {
                e = e.join(Exit::One(d));
            }
        }
        match e {
            Exit::None => Ok(None),
            Exit::One(d) => Ok(Some(d)),
            Exit::Many => Err(format!("{p}: catch handler unwinds to several places")),
        }
    };
    // Inner catch funclets first: their exits feed the outer ones.
    let catches: Vec<usize> = (0..n).filter(|&k| matches!(c.pads[k].1, PadKind::Catch { .. })).collect();
    for _ in 0..=catches.len() {
        let mut more = false;
        for &k in &catches {
            let d = dest_of_catch(k, &dest)?;
            if d != dest[k] {
                dest[k] = d;
                more = true;
            }
        }
        if !more {
            break;
        }
    }

    // A catch funclet returns to the funclet its try block is in, which
    // can return in turn: [`outline()`] continues an inner handler in the
    // funclet of its try, which returns to code that encloses it.
    for (k, &(p, kind)) in c.pads.iter().enumerate() {
        if !matches!(kind, PadKind::Catch { .. }) {
            continue;
        }
        let encloses = |to: Color| {
            let mut r = region[k];
            for _ in 0..=n {
                if r == to {
                    return true;
                }
                let Color::Catch(q) = r else { break };
                r = region[index[&q]];
            }
            false
        };
        for &b in f.layout.iter().filter(|b| color[b.index()] == Some(Color::Catch(p))) {
            for s in normal_successors(f, b) {
                if let Some(to) = color[s.index()]
                    && to != Color::Catch(p)
                    && !encloses(to)
                {
                    return Err(format!("{b}: catch handler {p} continues in {to:?}, not in {:?}", region[k]));
                }
            }
        }
    }
    // Numbering (LLVM `calculateCXXStateNumbers`, x64 try map order).
    let mut st = Numbering { pads: &c.pads, region: &region, dest: &dest, index: &index, states: Vec::new(), tries: Vec::new(), state: vec![None; n], catch_low: vec![-1; n] };
    for k in 0..n {
        if region[k] == Color::Parent && matches!(dest[k], None | Some(Dest::Caller)) {
            st.number(k, -1)?;
        }
    }
    let mut pads = Vec::with_capacity(n);
    for k in 0..n {
        let (block, kind) = c.pads[k];
        let Some(state) = st.state[k] else {
            return Err(format!("{block}: unwinds to {:?} from {:?}, which no state reaches", dest[k], region[k]));
        };
        pads.push(Pad { block, kind, invoker: invoker[&block], region: region[k], dest: dest[k], state, catch_low: st.catch_low[k] });
    }
    pads.sort_by_key(|p| p.state);
    Ok(Some(WinEh { color, pads, states: st.states, tries: st.tries, dropped: c.dropped }))
}

struct Numbering<'a> {
    pads: &'a [(Block, PadKind)],
    region: &'a [Color],
    dest: &'a [Option<Dest>],
    index: &'a FxHashMap<Block, usize>,
    states: Vec<StateEntry>,
    tries: Vec<TryBlock>,
    state: Vec<Option<i32>>,
    catch_low: Vec<i32>,
}

impl Numbering<'_> {
    fn add(&mut self, to_state: i32, cleanup: Option<Block>) -> i32 {
        self.states.push(StateEntry { to_state, cleanup });
        self.states.len() as i32 - 1
    }

    /// Pads in the same region that unwind to pad `k`.
    fn unwinding_into(&self, k: usize) -> Vec<usize> {
        let p = self.pads[k].0;
        (0..self.pads.len()).filter(|&j| self.dest[j] == Some(Dest::Pad(p)) && self.region[j] == self.region[k]).collect()
    }

    fn number(&mut self, k: usize, parent: i32) -> Result<(), String> {
        let (p, kind) = self.pads[k];
        if self.state[k].is_some() {
            return Err(format!("{p}: reached twice while numbering states"));
        }
        match kind {
            PadKind::Cleanup => {
                let s = self.add(parent, Some(p));
                self.state[k] = Some(s);
                for j in self.unwinding_into(k) {
                    self.number(j, s)?;
                }
            }
            PadKind::Catch { .. } => {
                let try_low = self.add(parent, None);
                self.state[k] = Some(try_low);
                for j in self.unwinding_into(k) {
                    self.number(j, try_low)?;
                }
                let catch_low = self.add(parent, None);
                self.catch_low[k] = catch_low;
                // Pre-order: after the try blocks inside this one's try
                // range, before those inside its handler.
                let t = self.tries.len();
                self.tries.push(TryBlock { try_low, try_high: catch_low - 1, catch_high: catch_low, pad: p });
                let me = Color::Catch(p);
                let leaves = |j: usize| match self.dest[j] {
                    Some(Dest::Pad(q)) => self.region[self.index[&q]] != me,
                    _ => true,
                };
                let inner: Vec<usize> = (0..self.pads.len()).filter(|&j| self.region[j] == me && leaves(j)).collect();
                for j in inner {
                    self.number(j, catch_low)?;
                }
                self.tries[t].catch_high = self.states.len() as i32 - 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
