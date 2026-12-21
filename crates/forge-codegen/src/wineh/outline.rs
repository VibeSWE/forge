//! Funclets as functions of their own ([`outline()`]).
//!
//! The parent function, each catch funclet and the cleanup code become
//! separate functions, which the backend compiles one by one and lays out
//! as one function with several `.pdata` ranges. No register survives a
//! funclet entry, so:
//!
//! * the funclets share the parent's frame: every stack slot of a funclet
//!   function is the parent's slot of the same number, addressed from the
//!   establisher frame the CRT passes;
//! * a value that one function defines and another uses goes through a
//!   stack slot (volatile accesses: the function that stores never reads
//!   it). So do the block arguments a catch funclet passes to the code it
//!   continues in, and the values it returns;
//! * a catch funclet returns to a *landing* block of the function its try
//!   block is in, which the call's `invoke` unwinds to: the CRT resumes
//!   there in the frame of that call, with the callee-saved registers and
//!   the stack as after the call, as a landing pad is entered. When the
//!   handler continues in several places, a selector slot says where;
//! * a call that unwinds to a cleanup keeps an `invoke` to a pad of its
//!   own (`landingpad; trap`), which the backend does not reach: it marks
//!   the call's state, and keeps the call from being moved or tail-called;
//! * the cleanup function takes a selector, the cleanup pad to run. A
//!   resume ends it (the CRT continues with the next state); the
//!   exception pointer of a cleanup pad, which only resumes use, is gone.

use super::*;
use forge_ir::{MemFlags, Signature, StackSlot, SwitchData, TrapCode, Type, ValueDef};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FuncletKind {
    Parent,
    /// `rust`: as [`PadKind::Catch`]. The handler's `landingpad` is a load
    /// of [`Outlined::catch_obj`].
    Catch { pad: Block, rust: bool },
    /// Takes the selector of [`OutState::cleanup`].
    Cleanup,
}

#[derive(Debug)]
pub struct Funclet {
    pub kind: FuncletKind,
    pub func: Function,
    /// The state of a call by the pad its `invoke` unwinds to.
    pub pad_states: Vec<(Block, i32)>,
    /// The state of the other calls that may unwind.
    pub base_state: i32,
    /// Catch funclets: the function (an index in [`Outlined::funclets`])
    /// and the landing block the handler returns to.
    pub returns_to: Option<(usize, Block)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OutState {
    pub to_state: i32,
    /// The selector of the cleanup to run, `None` for no action.
    pub cleanup: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OutTry {
    pub try_low: i32,
    pub try_high: i32,
    pub catch_high: i32,
    /// The catch funclet (an index in [`Outlined::funclets`]).
    pub funclet: usize,
    /// `catch (rust_panic&)` then `catch (...)`, or `catch (...)` alone.
    pub rust: bool,
}

/// A function with unwind edges as the parent and its funclets.
#[derive(Debug)]
pub struct Outlined {
    /// The parent first, then the catch funclets, then the cleanup code.
    pub funclets: Vec<Funclet>,
    pub states: Vec<OutState>,
    pub tries: Vec<OutTry>,
    /// Where the CRT stores the exception object for `catch (rust_panic&)`
    /// (and the catch-all handler of the same funclet a null pointer).
    pub catch_obj: Option<StackSlot>,
}

/// Where a catch funclet continues.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CatchExit {
    To(Block),
    Return,
}

/// Splits `f` (split form, with `decls`) into its parent and funclets.
/// `None` when `f` has no unwind edge.
pub fn outline(f: &Function, decls: &ModuleDecls) -> Result<Option<Outlined>, String> {
    let mut g = f.clone();
    g.resolve_all_aliases();
    split_colors(&mut g, decls)?;
    // `demote` would turn a use that its definition does not dominate into a
    // load of a slot that nothing stored.
    forge_ir::verify::verify_function(&g, Some(decls)).map_err(|e| format!("after split_colors: {e}"))?;
    let Some(eh) = analyze(&g, decls)? else { return Ok(None) };
    let mut color = eh.color.clone();
    let ptr = g.ptr_ty();

    // Invokes in cleanup code are plain calls.
    for &b in &eh.dropped {
        let t = g.terminator(b).unwrap();
        if let InstData::Invoke { normal, .. } = *g.inst(t) {
            *g.inst_mut(t) = InstData::Jump { dest: normal };
        }
    }

    // Catch funclets return to a landing block, innermost first: the
    // landing of an inner one is code of the outer one.
    let depth = |p: &Pad| {
        let mut d = 0;
        let mut r = p.region;
        while let Color::Catch(q) = r {
            d += 1;
            r = eh.pad(q).map_or(Color::Parent, |q| q.region);
        }
        d
    };
    let mut catches: Vec<&Pad> = eh.pads.iter().filter(|p| matches!(p.kind, PadKind::Catch { .. })).collect();
    catches.sort_by_key(|p| std::cmp::Reverse(depth(p)));
    let mut landing: FxHashMap<Block, Block> = FxHashMap::default();
    let mut catch_obj = None;
    // Pads of the calls and their states.
    let mut pad_states: Vec<(Block, i32)> = Vec::new();
    // Cleanup pads whose calls continue in a shared landing, by pad.
    let mut via: FxHashMap<Block, Block> = FxHashMap::default();
    let mut shared_landings = Vec::new();
    for p in catches {
        let me = Color::Catch(p.block);
        let blocks: Vec<Block> = g.layout.iter().copied().filter(|b| color.get(b.index()).copied().flatten() == Some(me)).collect();
        let outside = |color: &[Option<Color>], b: Block| color.get(b.index()).copied().flatten() != Some(me);
        let mut exits: Vec<CatchExit> = Vec::new();
        for &b in &blocks {
            let t = g.terminator(b).unwrap();
            match *g.inst(t) {
                InstData::Return { .. } => exits.push(CatchExit::Return),
                InstData::Invoke { normal, .. } if outside(&color, normal.block) => exits.push(CatchExit::To(normal.block)),
                InstData::Invoke { .. } => {}
                _ => g.for_each_dest(t, |bc| {
                    if outside(&color, bc.block) {
                        exits.push(CatchExit::To(bc.block));
                    }
                }),
            }
        }
        exits.sort_by_key(|e| match e {
            CatchExit::To(b) => b.index() as i64,
            CatchExit::Return => -1,
        });
        exits.dedup();
        // The slots of each exit's values, and the selector.
        let tys = |g: &Function, e: CatchExit| -> Vec<Type> {
            match e {
                CatchExit::To(x) => g.block_params(x).iter().map(|&v| g.value_type(v)).collect(),
                CatchExit::Return => g.sig.returns.iter().map(|a| a.ty).collect(),
            }
        };
        let slots: Vec<Vec<StackSlot>> = exits.iter().map(|&e| tys(&g, e).iter().map(|&t| slot_for(&mut g, t)).collect()).collect();
        let sel = (exits.len() > 1).then(|| g.create_stack_slot(4, 4));

        // The landing, in the region. The CRT continues there in the frame
        // of the call that unwound, as after that call. When only the
        // call's own invoke reaches the handler, the landing is the pad of
        // that invoke. When calls unwinding to cleanups reach it too, each
        // call gets a pad that jumps to the landing, and the landing must
        // not expect anything in registers ([`demote_live_into`]).
        let direct = color[p.invoker.index()] == Some(p.region);
        let chained: Vec<&Pad> = eh.pads.iter().filter(|c| chain_catch(&eh, c) == Some(p.block)).collect();
        let l = new_block(&mut g, &mut color, p.region);
        if direct && chained.is_empty() {
            let lp = g.make_inst(InstData::LandingPad, &[ptr]);
            g.append_inst(l, lp);
            retarget(&mut g, p.invoker, p.block, l);
            pad_states.push((l, p.state));
        } else {
            if direct {
                let d = jump_pad(&mut g, &mut color, p.region, Some(l));
                retarget(&mut g, p.invoker, p.block, d);
                pad_states.push((d, p.state));
            }
            for c in chained {
                via.insert(c.block, l);
            }
            shared_landings.push(l);
        }
        let mut arms = Vec::new();
        for (k, &e) in exits.iter().enumerate() {
            let at = if exits.len() == 1 { l } else { new_block(&mut g, &mut color, p.region) };
            let vals: Vec<Value> = slots[k].iter().zip(tys(&g, e)).map(|(&s, t)| load_slot(&mut g, at, s, t, None)).collect();
            let t = match e {
                CatchExit::To(x) => InstData::Jump { dest: g.block_call(x, &vals) },
                CatchExit::Return => InstData::Return { args: g.make_list(&vals) },
            };
            let t = g.make_inst(t, &[]);
            g.append_inst(at, t);
            arms.push(at);
        }
        if exits.is_empty() {
            // The handler does not return (a terminate pad).
            let t = g.make_inst(InstData::Trap { code: TrapCode(1) }, &[]);
            g.append_inst(l, t);
        }
        if let Some(sel) = sel {
            let v = load_slot(&mut g, l, sel, Type::I32, None);
            let empty = g.make_list(&[]);
            let cases = arms.iter().enumerate().map(|(k, &b)| (k as u64, BlockCall { block: b, args: g.make_list(&[]) })).collect();
            let table = g.create_switch(SwitchData { cases, default: BlockCall { block: *arms.last().unwrap(), args: empty } });
            let t = g.make_inst(InstData::Switch { arg: v, table }, &[]);
            g.append_inst(l, t);
        }

        // The exits store their values and the selector, and return.
        let exit_of = |e: CatchExit| exits.iter().position(|&x| x == e).unwrap();
        for &b in &blocks {
            let t = g.terminator(b).unwrap();
            match *g.inst(t) {
                InstData::Return { args } => {
                    let vals: SmallVec<[Value; 4]> = g.list(args).into();
                    g.blocks[b.index()].insts.pop();
                    leave(&mut g, b, &slots[exit_of(CatchExit::Return)], &vals, sel.map(|s| (s, exit_of(CatchExit::Return))));
                }
                _ => {
                    let mut dests = Vec::new();
                    let normal_only = matches!(*g.inst(t), InstData::Invoke { .. });
                    g.for_each_dest(t, |bc| dests.push(*bc));
                    if normal_only {
                        dests.truncate(1);
                    }
                    let mut to = Vec::new();
                    for bc in dests {
                        if !outside(&color, bc.block) {
                            to.push(None);
                            continue;
                        }
                        let k = exit_of(CatchExit::To(bc.block));
                        let e = new_block(&mut g, &mut color, me);
                        g.blocks[e.index()].cold = true;
                        let vals: SmallVec<[Value; 4]> = g.list(bc.args).into();
                        leave(&mut g, e, &slots[k], &vals, sel.map(|s| (s, k)));
                        to.push(Some(e));
                    }
                    let empty = g.make_list(&[]);
                    let mut k = 0;
                    g.for_each_dest_mut(t, |bc| {
                        if let Some(Some(e)) = to.get(k) {
                            *bc = BlockCall { block: *e, args: empty };
                        }
                        k += 1;
                    });
                }
            }
        }

        landing.insert(p.block, l);
        // The handler's exception: the CRT stores it in the frame.
        let lp = g.block_insts(p.block).iter().copied().find(|&i| matches!(*g.inst(i), InstData::LandingPad)).unwrap();
        if matches!(p.kind, PadKind::Catch { rust: true }) {
            let obj = *catch_obj.get_or_insert_with(|| g.create_stack_slot(8, 8));
            let a = g.make_inst(InstData::StackAddr { slot: obj, offset: 0 }, &[ptr]);
            let addr = g.first_result(a);
            let pos = g.block_insts(p.block).iter().position(|&i| i == lp).unwrap();
            g.blocks[p.block.index()].insts.insert(pos, a);
            *g.inst_mut(lp) = InstData::Load { ty: ptr, flags: MemFlags(MemFlags::NOTRAP.0 | MemFlags::VOLATILE.0), addr, offset: 0 };
        } else {
            // Nothing reads it, but splitting the unwind edge may pass it
            // to a block that ignores it.
            *g.inst_mut(lp) = InstData::Iconst { ty: ptr, imm: 0 };
        }
    }

    // Cleanup code: a resume ends it; the exception pointer is gone.
    let cleanup_blocks: Vec<Block> = g.layout.iter().copied().filter(|b| color.get(b.index()).copied().flatten() == Some(Color::Cleanup)).collect();
    for &b in &cleanup_blocks {
        if let Some(k) = g.block_insts(b).iter().position(|&i| is_resume(&g, decls, i)) {
            g.blocks[b.index()].insts.truncate(k);
            let empty = g.make_list(&[]);
            let r = g.make_inst(InstData::Return { args: empty }, &[]);
            g.append_inst(b, r);
        }
    }
    drop_cleanup_exceptions(&mut g, &eh, &cleanup_blocks)?;

    // Calls that unwind to a cleanup: an invoke to a pad of their own.
    for p in eh.pads.iter().filter(|p| p.kind == PadKind::Cleanup) {
        let at = color[p.invoker.index()].unwrap();
        if at == Color::Cleanup {
            continue; // a resume, gone
        }
        // A call in a catch funclet whose cleanup unwinds into a try of an
        // enclosing funclet: the CRT unwinds `at` away and continues at the
        // landing, which is not code of `at`.
        let to = match via.get(&p.block).copied() {
            Some(l) if color[l.index()] != Some(at) => {
                let region = color[l.index()].unwrap();
                if !encloses(&eh, region, at) {
                    return Err(format!("{}: unwinds into a catch whose landing is in {region:?}, outside {at:?}", p.block));
                }
                None
            }
            to => to,
        };
        let d = jump_pad(&mut g, &mut color, at, to);
        retarget(&mut g, p.invoker, p.block, d);
        pad_states.push((d, p.state));
    }

    for l in shared_landings {
        demote_live_into(&mut g, &mut color, l)?;
    }
    demote(&mut g, &mut color)?;

    // The functions.
    let of = |b: Block| color.get(b.index()).copied().flatten();
    let mut funclets = Vec::new();
    let parent_pads = |c: Color| pad_states.iter().copied().filter(|&(b, _)| of(b) == Some(c)).collect::<Vec<_>>();
    let mut parent = g.clone();
    parent.layout.retain(|&b| of(b) == Some(Color::Parent));
    parent.emit_order.retain(|&b| of(b) == Some(Color::Parent));
    funclets.push(Funclet { kind: FuncletKind::Parent, func: parent, pad_states: parent_pads(Color::Parent), base_state: -1, returns_to: None });
    let mut index: FxHashMap<Block, usize> = FxHashMap::default();
    for p in eh.pads.iter().filter(|p| matches!(p.kind, PadKind::Catch { .. })) {
        let me = Color::Catch(p.block);
        let mut h = funclet_function(&g, &[], |b| of(b) == Some(me));
        let e = h.layout[0];
        let empty = h.make_list(&[]);
        let j = h.make_inst(InstData::Jump { dest: BlockCall { block: p.block, args: empty } }, &[]);
        h.append_inst(e, j);
        let PadKind::Catch { rust } = p.kind else { unreachable!() };
        index.insert(p.block, funclets.len());
        funclets.push(Funclet {
            kind: FuncletKind::Catch { pad: p.block, rust },
            func: h,
            pad_states: parent_pads(me),
            base_state: p.catch_low,
            returns_to: None,
        });
    }
    for fl in &mut funclets {
        if let FuncletKind::Catch { pad, .. } = fl.kind {
            let region = eh.pad(pad).unwrap().region;
            let to = match region {
                Color::Catch(q) => index[&q],
                _ => 0,
            };
            fl.returns_to = Some((to, landing[&pad]));
        }
    }
    let cleanups: Vec<Block> = eh.states.iter().filter_map(|s| s.cleanup).collect();
    if !cleanups.is_empty() {
        let mut h = funclet_function(&g, &[Type::I64], |b| of(b) == Some(Color::Cleanup));
        let e = h.layout[0];
        let sel = h.block_params(e)[0];
        let empty = h.make_list(&[]);
        let t = if cleanups.len() == 1 {
            InstData::Jump { dest: BlockCall { block: cleanups[0], args: empty } }
        } else {
            let cases = cleanups.iter().enumerate().map(|(k, &b)| (k as u64, BlockCall { block: b, args: h.make_list(&[]) })).collect();
            let table = h.create_switch(SwitchData { cases, default: BlockCall { block: *cleanups.last().unwrap(), args: empty } });
            InstData::Switch { arg: sel, table }
        };
        let t = h.make_inst(t, &[]);
        h.append_inst(e, t);
        funclets.push(Funclet { kind: FuncletKind::Cleanup, func: h, pad_states: Vec::new(), base_state: -1, returns_to: None });
    }
    for fl in &funclets {
        forge_ir::verify::verify_function(&fl.func, Some(decls)).map_err(|e| format!("{:?} after outlining: {e}", fl.kind))?;
    }
    let sel_of = |p: Block| cleanups.iter().position(|&c| c == p).unwrap() as u32;
    let states = eh.states.iter().map(|s| OutState { to_state: s.to_state, cleanup: s.cleanup.map(sel_of) }).collect();
    let tries = eh
        .tries
        .iter()
        .map(|t| {
            let rust = matches!(eh.pad(t.pad).unwrap().kind, PadKind::Catch { rust: true });
            OutTry { try_low: t.try_low, try_high: t.try_high, catch_high: t.catch_high, funclet: index[&t.pad], rust }
        })
        .collect();
    Ok(Some(Outlined { funclets, states, tries, catch_obj }))
}

fn new_block(g: &mut Function, color: &mut Vec<Option<Color>>, c: Color) -> Block {
    let b = g.create_block();
    g.layout.push(b);
    if !g.emit_order.is_empty() {
        g.emit_order.push(b);
    }
    if color.len() <= b.index() {
        color.resize(b.index() + 1, None);
    }
    color[b.index()] = Some(c);
    b
}

/// Does `outer` enclose the catch funclet `inner` (hold its try block, or
/// the funclet that one returns to, and so on)?
fn encloses(eh: &WinEh, outer: Color, inner: Color) -> bool {
    let mut r = inner;
    for _ in 0..=eh.pads.len() {
        let Color::Catch(q) = r else { return false };
        r = eh.pad(q).map_or(Color::Parent, |q| q.region);
        if r == outer {
            return true;
        }
    }
    false
}

/// The catch pad that unwinding from cleanup pad `c` ends in, if any.
fn chain_catch(eh: &WinEh, c: &Pad) -> Option<Block> {
    if c.kind != PadKind::Cleanup {
        return None;
    }
    let mut d = c.dest;
    for _ in 0..=eh.pads.len() {
        let Some(Dest::Pad(q)) = d else { return None };
        let q = eh.pad(q)?;
        if matches!(q.kind, PadKind::Catch { .. }) {
            return Some(q.block);
        }
        d = q.dest;
    }
    None
}

/// A pad in `c` for one call: `landingpad`, then a jump to `to`, or a trap
/// when the CRT does not come back to the function.
fn jump_pad(g: &mut Function, color: &mut Vec<Option<Color>>, c: Color, to: Option<Block>) -> Block {
    let d = new_block(g, color, c);
    g.blocks[d.index()].cold = true;
    let ptr = g.ptr_ty();
    let lp = g.make_inst(InstData::LandingPad, &[ptr]);
    g.append_inst(d, lp);
    let t = match to {
        Some(l) => InstData::Jump { dest: BlockCall { block: l, args: g.make_list(&[]) } },
        None => InstData::Trap { code: TrapCode(1) },
    };
    let t = g.make_inst(t, &[]);
    g.append_inst(d, t);
    d
}

fn slot_for(g: &mut Function, ty: Type) -> StackSlot {
    let n = ty.bytes().max(1);
    g.create_stack_slot(n, n.min(16))
}

const SHARED: MemFlags = MemFlags(MemFlags::NOTRAP.0 | MemFlags::VOLATILE.0);

/// Loads `slot` in `b`: at the end, or before instruction number `at`.
fn load_slot(g: &mut Function, b: Block, slot: StackSlot, ty: Type, at: Option<usize>) -> Value {
    let ptr = g.ptr_ty();
    let a = g.make_inst(InstData::StackAddr { slot, offset: 0 }, &[ptr]);
    let addr = g.first_result(a);
    let l = g.make_inst(InstData::Load { ty, flags: SHARED, addr, offset: 0 }, &[ty]);
    let insts = &mut g.blocks[b.index()].insts;
    let at = at.unwrap_or(insts.len());
    insts.splice(at..at, [a, l]);
    g.first_result(l)
}

/// The two instructions that store `v` to `slot`.
fn store_slot(g: &mut Function, slot: StackSlot, v: Value) -> [Inst; 2] {
    let ptr = g.ptr_ty();
    let a = g.make_inst(InstData::StackAddr { slot, offset: 0 }, &[ptr]);
    let addr = g.first_result(a);
    let s = g.make_inst(InstData::Store { flags: SHARED, value: v, addr, offset: 0 }, &[]);
    [a, s]
}

/// Ends `b` by storing `vals` to `slots` and `sel`, and returning.
fn leave(g: &mut Function, b: Block, slots: &[StackSlot], vals: &[Value], sel: Option<(StackSlot, usize)>) {
    for (&s, &v) in slots.iter().zip(vals) {
        for i in store_slot(g, s, v) {
            g.append_inst(b, i);
        }
    }
    if let Some((s, k)) = sel {
        let c = g.make_inst(InstData::Iconst { ty: Type::I32, imm: k as i64 }, &[Type::I32]);
        g.append_inst(b, c);
        let v = g.first_result(c);
        for i in store_slot(g, s, v) {
            g.append_inst(b, i);
        }
    }
    let empty = g.make_list(&[]);
    let r = g.make_inst(InstData::Return { args: empty }, &[]);
    g.append_inst(b, r);
}

/// Makes the invoke of `b` unwind to `to` instead of `from`.
fn retarget(g: &mut Function, b: Block, from: Block, to: Block) {
    let t = g.terminator(b).unwrap();
    if let InstData::Invoke { unwind, .. } = g.inst_mut(t)
        && unwind.block == from
    {
        unwind.block = to;
    }
}

/// The `landingpad`s of cleanup pads become 0: their values may only
/// reach the resumes, which are gone.
fn drop_cleanup_exceptions(g: &mut Function, eh: &WinEh, cleanup_blocks: &[Block]) -> Result<(), String> {
    let mut tainted = rustc_hash::FxHashSet::default();
    let mut pads = Vec::new();
    for p in eh.pads.iter().filter(|p| p.kind == PadKind::Cleanup) {
        if let Some(&lp) = g.block_insts(p.block).iter().find(|&&i| matches!(*g.inst(i), InstData::LandingPad)) {
            tainted.insert(g.first_result(lp));
            pads.push(lp);
        }
    }
    // Through block arguments.
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cleanup_blocks {
            let t = g.terminator(b).unwrap();
            let mut edges = Vec::new();
            g.for_each_dest(t, |bc| edges.push(*bc));
            for bc in edges {
                for (k, &a) in g.list(bc.args).iter().enumerate() {
                    if tainted.contains(&a) && tainted.insert(g.block_params(bc.block)[k]) {
                        changed = true;
                    }
                }
            }
        }
    }
    for &b in cleanup_blocks {
        for &i in g.block_insts(b) {
            let mut bad = false;
            match *g.inst(i) {
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                    // Edge arguments are fine; a condition is not.
                    if let InstData::Brif { cond: v, .. } | InstData::Switch { arg: v, .. } = *g.inst(i) {
                        bad = tainted.contains(&v);
                    }
                }
                _ => g.for_each_arg(i, |a| bad |= tainted.contains(&a)),
            }
            if bad {
                return Err(format!("{b}: the exception of a cleanup pad is used other than to resume"));
            }
        }
    }
    let ptr = g.ptr_ty();
    for lp in pads {
        *g.inst_mut(lp) = InstData::Iconst { ty: ptr, imm: 0 };
    }
    Ok(())
}

/// Values used in another function than the one defining them go through
/// stack slots.
fn demote(g: &mut Function, color: &mut Vec<Option<Color>>) -> Result<(), String> {
    let of = |b: Block| color.get(b.index()).copied().flatten();
    let def = def_blocks(g, |b| of(b).is_some());
    let mut uses: Vec<(Block, Value)> = Vec::new();
    for &b in &g.layout {
        let Some(c) = of(b) else { continue };
        for &i in g.block_insts(b) {
            g.for_each_arg(i, |v| {
                if def(g, v).and_then(of) != Some(c) {
                    uses.push((b, v));
                }
            });
        }
    }
    drop(def);
    demote_uses(g, color, uses)
}

/// The values that the code reached from the shared landing `l` uses and
/// does not define go through stack slots: the CRT enters `l` from any of
/// the calls that unwind to it, whose registers may differ.
fn demote_live_into(g: &mut Function, color: &mut Vec<Option<Color>>, l: Block) -> Result<(), String> {
    let c = color[l.index()];
    let mut reach = rustc_hash::FxHashSet::default();
    let mut stack = vec![l];
    while let Some(b) = stack.pop() {
        if color.get(b.index()).copied().flatten() == c && reach.insert(b) {
            stack.extend(normal_successors(g, b));
        }
    }
    let def = def_blocks(g, |b| color.get(b.index()).copied().flatten().is_some());
    let mut uses: Vec<(Block, Value)> = Vec::new();
    for &b in &g.layout {
        if !reach.contains(&b) {
            continue;
        }
        for &i in g.block_insts(b) {
            g.for_each_arg(i, |v| {
                if !def(g, v).is_some_and(|d| reach.contains(&d)) {
                    uses.push((b, v));
                }
            });
        }
    }
    drop(def);
    demote_uses(g, color, uses)
}

/// The block defining each value, among the blocks `keep` selects.
fn def_blocks<K: Fn(Block) -> bool>(g: &Function, keep: K) -> impl Fn(&Function, Value) -> Option<Block> + use<K> {
    let mut at: FxHashMap<Inst, Block> = FxHashMap::default();
    for &b in &g.layout {
        if keep(b) {
            for &i in g.block_insts(b) {
                at.insert(i, b);
            }
        }
    }
    move |g: &Function, v: Value| match g.value_def(v) {
        ValueDef::Result(i, _) => at.get(&i).copied(),
        ValueDef::Param(b, _) => keep(b).then_some(b),
        ValueDef::Alias(_) => None,
    }
}

/// Stores each used value to a slot after its definition, and loads it in
/// each block of `uses` before the first use.
fn demote_uses(g: &mut Function, color: &mut Vec<Option<Color>>, mut uses: Vec<(Block, Value)>) -> Result<(), String> {
    uses.sort_unstable_by_key(|&(b, v)| (b.index(), v.index()));
    uses.dedup();
    if uses.is_empty() {
        return Ok(());
    }
    let mut at: FxHashMap<Inst, Block> = FxHashMap::default();
    for &b in &g.layout {
        for &i in g.block_insts(b) {
            at.insert(i, b);
        }
    }
    let mut slot: FxHashMap<Value, StackSlot> = FxHashMap::default();
    let mut normal_edge: FxHashMap<Block, Block> = FxHashMap::default();
    for &(_, v) in &uses {
        if slot.contains_key(&v) {
            continue;
        }
        let ty = g.value_type(v);
        let s = slot_for(g, ty);
        slot.insert(v, s);
        let [a, st] = store_slot(g, s, v);
        match g.value_def(v) {
            ValueDef::Param(b, _) => {
                g.blocks[b.index()].insts.splice(0..0, [a, st]);
            }
            ValueDef::Result(i, _) => {
                let Some(&b) = at.get(&i) else { return Err(format!("{v} is used where its definition does not run")) };
                if g.invoking_call(b) == Some(i) {
                    // Nothing goes between the call and its invoke: the
                    // store goes on the normal edge.
                    let n = *normal_edge.entry(b).or_insert_with(|| {
                        let c = color[b.index()].unwrap();
                        let n = new_block(g, color, c);
                        let t = g.terminator(b).unwrap();
                        let InstData::Invoke { normal, .. } = *g.inst(t) else { unreachable!() };
                        let j = g.make_inst(InstData::Jump { dest: normal }, &[]);
                        g.append_inst(n, j);
                        let empty = g.make_list(&[]);
                        if let InstData::Invoke { normal, .. } = g.inst_mut(t) {
                            *normal = BlockCall { block: n, args: empty };
                        }
                        n
                    });
                    g.blocks[n.index()].insts.splice(0..0, [a, st]);
                } else {
                    let k = g.block_insts(b).iter().position(|&x| x == i).unwrap() + 1;
                    g.blocks[b.index()].insts.splice(k..k, [a, st]);
                }
            }
            ValueDef::Alias(_) => unreachable!(),
        }
    }
    for (b, v) in uses {
        // Before the first use; for a use by an invoke, before its call.
        let insts = g.block_insts(b);
        let uses_v = |i: Inst| {
            let mut u = false;
            g.for_each_arg(i, |a| u |= a == v);
            u
        };
        let mut first = insts.iter().position(|&i| uses_v(i)).unwrap();
        if let (InstData::Invoke { .. }, Some(c)) = (g.inst(insts[first]), g.invoking_call(b)) {
            first = first.min(insts.iter().position(|&i| i == c).unwrap());
        }
        let ty = g.value_type(v);
        let nv = load_slot(g, b, slot[&v], ty, Some(first));
        let rest: Vec<Inst> = g.block_insts(b)[first + 2..].to_vec();
        for i in rest {
            g.map_args(i, |a| if a == v { nv } else { a });
        }
    }
    Ok(())
}

/// A copy of `g` with a new entry block taking `params`, followed by the
/// blocks that `keep` selects; the entry's terminator is left to the
/// caller.
fn funclet_function(g: &Function, params: &[Type], keep: impl Fn(Block) -> bool) -> Function {
    let mut h = g.clone();
    h.sig = Signature { params: params.iter().map(|&t| forge_ir::AbiParam::new(t)).collect(), returns: Vec::new(), call_conv: forge_ir::CallConv::Default, variadic_from: None };
    h.ro_args.clear();
    h.noalias_args.clear();
    h.deref_args.clear();
    h.ro_slices.clear();
    h.ro_slice_loads.clear();
    h.stack_protector = Default::default();
    h.layout.retain(|&b| keep(b));
    h.emit_order.clear();
    let e = h.create_block();
    for &t in params {
        h.append_block_param(e, t);
    }
    h.layout.insert(0, e);
    h
}
