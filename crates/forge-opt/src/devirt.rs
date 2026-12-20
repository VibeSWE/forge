//! Devirtualization through joins.
//!
//! `instcombine` folds a load from read-only data at a literal address, and
//! calls a literal `symbol_addr` directly. Here the same happens when the
//! table or the callee reaches its use through block parameters and
//! `select`s:
//!
//! ```text
//! a:  vt1 = symbol_addr @vtable        a:  jump j(p1)
//!     jump j(p1, vt1)                  b:  jump j(p2)
//! b:  vt2 = symbol_addr @vtable   =>   j(p):
//!     jump j(p2, vt2)                      r = call @method(p)
//! j(p, vt):
//!     m = load.i64 readonly vt+24
//!     r = call_indirect sig0, m(p)
//! ```
//!
//! A block parameter that is the same address on every edge is replaced by
//! that address, whatever uses it.
//!
//! A value is followed back to the set of symbol addresses it can hold:
//! through block parameters (every incoming edge), `select` (both arms),
//! `nonnull`, constant offsets, and pointer loads from read-only data. A
//! load whose address is one of several tables folds when every table has
//! the same contents at that offset (two vtables of one type, or the null
//! drop slot of types without drop glue), and a `call_indirect` whose
//! callee is one function with the call's signature becomes a `call`.
//!
//! Only defined, read-only, non-preemptible (`Local` or `Hidden`) data is
//! read, at offsets inside the object, and a pointer only where a relocation
//! starts: anything else leaves the load alone. The call keeps its place, its
//! arguments and its results, so an invoking call keeps its unwind edge.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::util::{self, IncomingEdges};

/// What a load at a constant offset of read-only data reads.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Slot {
    /// A relocation: the address of a symbol plus a constant.
    Addr(Symbol, i32),
    /// Plain bytes, little-endian.
    Bits(u128),
}

/// The contents a load of `ty` at `off` in `d` always sees, when `d` is
/// non-preemptible read-only data defined here and the load stays inside it.
/// A relocation is only read whole.
pub(crate) fn read_slot(decls: &ModuleDecls, ptr_32: bool, d: DataId, off: i64, ty: Type) -> Option<Slot> {
    let dd = decls.datas.get(d.index())?;
    // Only non-preemptible definitions: `Weak` can be overridden at link time,
    // and `Export` can be interposed across ELF shared objects.
    if dd.kind != DataKind::ReadOnly || !matches!(dd.linkage, Linkage::Local | Linkage::Hidden) {
        return None;
    }
    let size = ty.bytes() as i64;
    if size > 16 {
        return None;
    }
    let end = off.checked_add(size)?;
    if off < 0 || end > dd.bytes.len() as i64 {
        return None;
    }
    let ptr_ty = if ptr_32 { Type::I32 } else { Type::I64 };
    let ptr_size = ptr_ty.bytes() as i64;
    let mut matched: Option<Slot> = None;
    for r in &dd.relocs {
        let ro = r.offset as i64;
        if ro < end && off < ro + ptr_size {
            if matched.is_some() || ro != off || ty != ptr_ty {
                return None;
            }
            // A wasm function "address" is a table index: no arithmetic on it.
            if ptr_32 && matches!(r.target, Symbol::Func(_)) && r.addend != 0 {
                return None;
            }
            matched = Some(Slot::Addr(r.target, i32::try_from(r.addend).ok()?));
        }
    }
    if let Some(slot) = matched {
        return Some(slot);
    }
    let mut buf = [0u8; 16];
    buf[..size as usize].copy_from_slice(&dd.bytes[off as usize..end as usize]);
    Some(Slot::Bits(u128::from_le_bytes(buf)))
}

/// The `len` bytes at `off` in the read-only data `d`, if the definition
/// is final (as for [`read_slot`]) and no relocation writes any of them.
pub(crate) fn read_plain_bytes(decls: &ModuleDecls, ptr_32: bool, d: DataId, off: i64, len: usize) -> Option<&[u8]> {
    let dd = decls.datas.get(d.index())?;
    if dd.kind != DataKind::ReadOnly || !matches!(dd.linkage, Linkage::Local | Linkage::Hidden) {
        return None;
    }
    let end = off.checked_add(len as i64)?;
    if off < 0 || end > dd.bytes.len() as i64 {
        return None;
    }
    let ptr_size = if ptr_32 { 4 } else { 8 };
    if dd.relocs.iter().any(|r| (r.offset as i64) < end && off < r.offset as i64 + ptr_size) {
        return None;
    }
    Some(&dd.bytes[off as usize..end as usize])
}

/// A symbol's address plus a constant.
type Target = (Symbol, i64);
type Targets = SmallVec<[Target; 2]>;

/// Most addresses one value is followed back to.
const MAX_TARGETS: usize = 4;
/// Most values looked at for one function.
const MAX_VISITS: u32 = 512;

struct Walk<'a> {
    decls: &'a ModuleDecls,
    entry: Option<Block>,
    /// Incoming edges, built for the first block parameter followed.
    edges: Option<IncomingEdges>,
    /// Finished values: `None` when not a known set of addresses.
    memo: FxHashMap<Value, Option<Targets>>,
    /// The block parameters being followed.
    open: SmallVec<[Value; 8]>,
    visits: u32,
}

fn add(set: &mut Targets, t: Target) -> bool {
    if !set.contains(&t) {
        if set.len() == MAX_TARGETS {
            return false;
        }
        set.push(t);
    }
    true
}

/// No block parameter still being followed is among the sources.
const CLOSED: usize = usize::MAX;

impl Walk<'_> {
    /// The addresses `v` can hold, when it only ever holds symbol
    /// addresses. The number is [`CLOSED`], or the position in `open` of
    /// the outermost block parameter still being followed that is among
    /// the sources of `v` (a loop carries the value around): the set is
    /// then what comes into that cycle from here, complete only once the
    /// walk is back at that parameter. Such a set is not offset or loaded
    /// from (each turn of the cycle would move it), and not remembered.
    fn targets(&mut self, f: &Function, v: Value) -> Option<(Targets, usize)> {
        let v = f.resolve(v);
        if let Some(known) = self.memo.get(&v) {
            return known.clone().map(|s| (s, CLOSED));
        }
        if let Some(at) = self.open.iter().position(|&p| p == v) {
            return Some((Targets::new(), at));
        }
        self.visits += 1;
        if self.visits > MAX_VISITS {
            return None;
        }
        let found = self.follow(f, v);
        match &found {
            Some((set, CLOSED)) => {
                self.memo.insert(v, Some(set.clone()));
            }
            Some(_) => {}
            None => {
                self.memo.insert(v, None);
            }
        }
        found
    }

    fn follow(&mut self, f: &Function, v: Value) -> Option<(Targets, usize)> {
        let norm = |off: i64| if f.ptr_32 { i64::from(off as i32) } else { off };
        match f.value_def(v) {
            ValueDef::Param(b, k) => {
                if Some(b) == self.entry {
                    return None;
                }
                if self.edges.is_none() {
                    let mut edges = IncomingEdges::default();
                    util::incoming_edges_into(f, &mut edges);
                    self.edges = Some(edges);
                }
                let n = self.edges.as_ref().unwrap()[b.index()].len();
                let depth = self.open.len();
                self.open.push(v);
                let mut set = Targets::new();
                let mut low = CLOSED;
                let mut ok = n != 0;
                for e in 0..n {
                    let (term, idx) = self.edges.as_ref().unwrap()[b.index()][e];
                    let arg = f.list(util::edge(f, term, idx as usize).args).get(k as usize).copied();
                    let Some((s, l)) = arg.and_then(|arg| self.targets(f, arg)) else {
                        ok = false;
                        break;
                    };
                    low = low.min(l);
                    if !s.into_iter().all(|t| add(&mut set, t)) {
                        ok = false;
                        break;
                    }
                }
                self.open.pop();
                // The cycles through `v` itself are closed now.
                ok.then_some((set, if low >= depth { CLOSED } else { low }))
            }
            ValueDef::Result(i, 0) => match *f.inst(i) {
                InstData::SymbolAddr { sym, offset } => Some((SmallVec::from_slice(&[(sym, i64::from(offset))]), CLOSED)),
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => self.targets(f, arg),
                InstData::Select { args: [a, b], .. } => {
                    let (mut set, la) = self.targets(f, a)?;
                    let (sb, lb) = self.targets(f, b)?;
                    sb.into_iter().all(|t| add(&mut set, t)).then_some((set, la.min(lb)))
                }
                InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args: [x, y] } => {
                    let (base, k) = match (util::iconst_of(f, y), util::iconst_of(f, x)) {
                        (Some((_, k)), _) => (x, k as u64 as i64),
                        (None, Some((_, k))) if op == BinaryOp::Iadd => (y, k as u64 as i64),
                        _ => return None,
                    };
                    let k = if op == BinaryOp::Isub { k.wrapping_neg() } else { k };
                    let (set, low) = self.targets(f, base)?;
                    if low != CLOSED && k != 0 {
                        return None;
                    }
                    Some((set.into_iter().map(|(s, o)| (s, norm(o.wrapping_add(k)))).collect(), low))
                }
                InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) && ty == f.ptr_ty() => {
                    let (tables, low) = self.targets(f, addr)?;
                    if low != CLOSED || tables.is_empty() {
                        return None;
                    }
                    let mut set = Targets::new();
                    for (sym, o) in tables {
                        let Symbol::Data(d) = sym else { return None };
                        let Slot::Addr(t, addend) = read_slot(self.decls, f.ptr_32, d, norm(o.wrapping_add(i64::from(offset))), ty)? else {
                            return None;
                        };
                        if !add(&mut set, (t, i64::from(addend))) {
                            return None;
                        }
                    }
                    Some((set, CLOSED))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// The complete set of addresses of `v`, when there is one.
    fn resolve(&mut self, f: &Function, v: Value) -> Option<Targets> {
        debug_assert!(self.open.is_empty());
        match self.targets(f, v)? {
            (set, CLOSED) if !set.is_empty() => Some(set),
            _ => None,
        }
    }
}

/// Is `v` a value [`Walk::targets`] can tell more about than its
/// definition does: one that joins others?
fn joins(f: &Function, entry: Option<Block>, v: Value) -> bool {
    match f.value_def(f.resolve(v)) {
        ValueDef::Param(b, _) => Some(b) != entry,
        ValueDef::Result(i, _) => matches!(f.inst(i), InstData::Select { .. }),
        _ => false,
    }
}

/// The one function `callee` can be, when the call's signature is its own.
fn single_callee(w: &mut Walk, f: &Function, sig: SigRef, callee: Value) -> Option<FuncId> {
    let set = w.resolve(f, callee)?;
    let &[(Symbol::Func(g), 0)] = &set[..] else { return None };
    (g.index() < w.decls.funcs.len() && w.decls.func(g).sig == f.sigs[sig.index()]).then_some(g)
}

/// What a load of `ty` at `addr + offset` reads, when the address joins
/// read-only tables that all agree there.
fn joined_slot(w: &mut Walk, f: &Function, ty: Type, addr: Value, offset: i32) -> Option<Slot> {
    let (base, off) = crate::alias::decompose(f, addr, i64::from(offset));
    let crate::alias::Base::Val(root) = base else { return None };
    if !joins(f, w.entry, root) {
        return None;
    }
    let tables = w.resolve(f, root)?;
    let mut slot = None;
    for (sym, o) in tables {
        let Symbol::Data(d) = sym else { return None };
        let at = o.wrapping_add(off);
        let s = read_slot(w.decls, f.ptr_32, d, if f.ptr_32 { i64::from(at as i32) } else { at }, ty)?;
        if slot.is_some_and(|prev| prev != s) {
            return None;
        }
        slot = Some(s);
    }
    slot
}

/// Folds the loads and calls whose table or callee is known through a
/// join. Returns whether `f` changed.
pub(crate) fn run(f: &mut Function, decls: &ModuleDecls) -> bool {
    let entry = f.entry_block();
    let mut w = Walk { decls, entry, edges: None, memo: FxHashMap::default(), open: SmallVec::new(), visits: 0 };
    let mut changed = false;
    let mut aliased = false;
    // A block parameter that is one address on every edge is that address
    // (so that the callees it is passed to, and the stores of it, see it).
    let ptr_ty = f.ptr_ty();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if Some(b) == entry || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));
        let mut keep: SmallVec<[bool; 8]> = SmallVec::from_elem(true, params.len());
        for (k, &p) in params.iter().enumerate() {
            if f.value_type(p) != ptr_ty {
                continue;
            }
            let Some(set) = w.resolve(f, p) else { continue };
            let &[(sym, off)] = &set[..] else { continue };
            let Ok(offset) = i32::try_from(off) else { continue };
            let (new, value) = util::make1(f, InstData::SymbolAddr { sym, offset }, ptr_ty);
            // (A landing pad stays the first instruction of its block.)
            let insts = &f.blocks[b.index()].insts;
            let at = insts.iter().position(|&i| !matches!(f.insts[i.index()], InstData::LandingPad)).unwrap_or(insts.len());
            f.blocks[b.index()].insts.insert(at, new);
            f.replace_uses(p, value);
            keep[k] = false;
        }
        if keep.contains(&false) {
            // (`resolve` built the edges.)
            let edges = w.edges.as_ref().unwrap();
            util::remove_block_params(f, b, &keep, &edges[b.index()]);
            aliased = true;
            changed = true;
        }
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let inst = f.blocks[b.index()].insts[k];
            match *f.inst(inst) {
                InstData::CallIndirect { sig, callee, args } => {
                    if let Some(g) = single_callee(&mut w, f, sig, callee) {
                        f.insts[inst.index()] = InstData::Call { callee: g, args };
                        changed = true;
                    }
                }
                InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    let data = match joined_slot(&mut w, f, ty, addr, offset) {
                        Some(Slot::Addr(sym, offset)) => Some(InstData::SymbolAddr { sym, offset }),
                        Some(Slot::Bits(bits)) => util::const_data(ty, bits),
                        None => None,
                    };
                    if let Some(data) = data {
                        // The constant takes the load's place.
                        let (new, value) = util::make1(f, data, ty);
                        let old = f.first_result(inst);
                        f.replace_uses(old, value);
                        f.blocks[b.index()].insts[k] = new;
                        aliased = true;
                        changed = true;
                    }
                }
                _ => {}
            }
        }
    }
    if aliased {
        util::resolve_aliases(f);
    }
    changed
}

/// Most 2-way guarded devirtualizations per function.
const MAX_TWO_WAY: usize = 4;

/// Exact 2-way closed-set guarded devirtualization inside non-cold loops
/// (`wave17_devirt_select_licm_avx_inttof.lean` T1–T5).
///
/// When `Walk::resolve` proves a loop `call_indirect` can ONLY target two
/// distinct functions `{g0, g1}` matching its signature (and at least one is
/// small enough to inline), replaces the `call_indirect` with:
/// ```text
///   fp0 = symbol_addr @g0
///   is0 = icmp eq callee, fp0
///   brif is0, c0, c1
/// c0: r0 = call @g0(args); jump cont(r0)
/// c1: r1 = call @g1(args); jump cont(r1)
/// cont(r): ...tail...
/// ```
/// Records `(fid, g0)` and `(fid, g1)` in `direct` so `inline_late_calls`
/// immediately inlines both arms and downstream `jump_thread`/`licm` can
/// specialize each path.
pub(crate) fn speculate_two_way(
    f: &mut Function,
    fid: FuncId,
    decls: &ModuleDecls,
    small_callees: &BitSet,
    direct: &mut Vec<(FuncId, FuncId)>,
) -> bool {
    if f.opt_size != OptSize::None || !util::may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    for _ in 0..MAX_TWO_WAY {
        let ana = util::analyses_loops(f);
        if ana.li().loops.is_empty() {
            break;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for l in &ana.li().loops {
            if f.blocks[l.header.index()].cold {
                continue;
            }
            for &b in &l.blocks {
                if !f.blocks[b.index()].cold {
                    in_loop.insert(b.index());
                }
            }
        }
        drop(ana);
        let entry = f.entry_block();
        let mut w = Walk { decls, entry, edges: None, memo: FxHashMap::default(), open: SmallVec::new(), visits: 0 };
        let mut found: Option<(Block, usize, Inst, Value, ValueList, FuncId, FuncId)> = None;
        'scan: for &b in &f.layout {
            if !in_loop.contains(b.index()) {
                continue;
            }
            let insts = f.block_insts(b);
            let n = insts.len();
            for k in 0..n {
                let inst = insts[k];
                // Never split a `call_indirect` paired with an `invoke` terminator.
                if k + 2 == n && matches!(*f.inst(insts[k + 1]), InstData::Invoke { .. }) {
                    continue;
                }
                let InstData::CallIndirect { sig, callee, args } = *f.inst(inst) else { continue };
                let Some(set) = w.resolve(f, callee) else { continue };
                let &[(Symbol::Func(g0), 0), (Symbol::Func(g1), 0)] = &set[..] else { continue };
                if g0 == g1
                    || g0.index() >= decls.funcs.len()
                    || g1.index() >= decls.funcs.len()
                    || decls.func(g0).sig != f.sigs[sig.index()]
                    || decls.func(g1).sig != f.sigs[sig.index()]
                {
                    continue;
                }
                if !small_callees.contains(g0.index()) && !small_callees.contains(g1.index()) {
                    continue;
                }
                found = Some((b, k, inst, f.resolve(callee), args, g0, g1));
                break 'scan;
            }
        }
        let Some((b, k, call_inst, callee, args, g0, g1)) = found else { break };
        let ptr_ty = f.ptr_ty();
        let cold = f.blocks[b.index()].cold;
        let args_vec: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
        let res_tys: SmallVec<[Type; 2]> = f.inst_results(call_inst).map(|v| f.value_type(v)).collect();
        let old_res: SmallVec<[Value; 2]> = f.inst_results(call_inst).collect();

        let c0 = f.create_block();
        let c1 = f.create_block();
        let cont = f.create_block();
        f.blocks[c0.index()].cold = cold;
        f.blocks[c1.index()].cold = cold;
        f.blocks[cont.index()].cold = cold;

        let cont_params: SmallVec<[Value; 2]> = res_tys.iter().map(|&t| f.append_block_param(cont, t)).collect();
        let tail: Vec<Inst> = f.blocks[b.index()].insts.split_off(k + 1);
        f.blocks[b.index()].insts.pop(); // remove `call_inst`
        f.blocks[cont.index()].insts.extend(tail);
        for (&old, &new_p) in old_res.iter().zip(&cont_params) {
            f.replace_uses(old, new_p);
        }

        let a0 = f.make_list(&args_vec);
        let ci0 = f.make_inst(InstData::Call { callee: g0, args: a0 }, &res_tys);
        f.copy_loc(call_inst, ci0);
        let r0s: SmallVec<[Value; 2]> = f.inst_results(ci0).collect();
        let j0_dest = f.block_call(cont, &r0s);
        let j0 = f.make_inst(InstData::Jump { dest: j0_dest }, &[]);
        f.append_inst(c0, ci0);
        f.append_inst(c0, j0);

        let a1 = f.make_list(&args_vec);
        let ci1 = f.make_inst(InstData::Call { callee: g1, args: a1 }, &res_tys);
        f.copy_loc(call_inst, ci1);
        let r1s: SmallVec<[Value; 2]> = f.inst_results(ci1).collect();
        let j1_dest = f.block_call(cont, &r1s);
        let j1 = f.make_inst(InstData::Jump { dest: j1_dest }, &[]);
        f.append_inst(c1, ci1);
        f.append_inst(c1, j1);

        // If `callee` is directly `load.ptr (select(cond, @vt_t, @vt_f) + off)` or
        // `load.ptr (param_of_b + off)` whose incoming edges pass known read-only
        // vtables for `{g0, g1}` (Lean T4/T5/T21), pass an `i8` selector directly
        // so both vtable loads and function-pointer comparisons vanish completely
        // (and `jump_thread` immediately specializes both arms!).
        enum DispatchCond {
            Direct(Value, bool),
            BlockParam(SmallVec<[(Inst, usize, bool); 4]>),
            CmpCallee,
        }
        let dispatch = (|| -> DispatchCond {
            let ValueDef::Result(li, 0) = f.value_def(callee) else { return DispatchCond::CmpCallee };
            let InstData::Load { ty, flags, addr, offset } = *f.inst(li) else { return DispatchCond::CmpCallee };
            if flags.contains(MemFlags::VOLATILE) || ty != ptr_ty {
                return DispatchCond::CmpCallee;
            }
            let (crate::alias::Base::Val(root), off) = crate::alias::decompose(f, addr, i64::from(offset)) else {
                return DispatchCond::CmpCallee;
            };
            let root = f.resolve(root);
            let slot_fn = |v: Value| -> Option<FuncId> {
                let (crate::alias::Base::Sym(Symbol::Data(d)), o) = crate::alias::decompose(f, v, off) else {
                    return None;
                };
                let at = if f.ptr_32 { i64::from(o as i32) } else { o };
                match read_slot(decls, f.ptr_32, d, at, ty)? {
                    Slot::Addr(Symbol::Func(g), 0) => Some(g),
                    _ => None,
                }
            };
            match f.value_def(root) {
                ValueDef::Result(si, 0) => {
                    let InstData::Select { cond, args: [vt_t, vt_f] } = *f.inst(si) else {
                        return DispatchCond::CmpCallee;
                    };
                    let (Some(gt), Some(gf)) = (slot_fn(vt_t), slot_fn(vt_f)) else {
                        return DispatchCond::CmpCallee;
                    };
                    if gt == g0 && gf == g1 {
                        DispatchCond::Direct(f.resolve(cond), true)
                    } else if gf == g0 && gt == g1 {
                        DispatchCond::Direct(f.resolve(cond), false)
                    } else {
                        DispatchCond::CmpCallee
                    }
                }
                ValueDef::Param(pb, p_idx) if pb == b => {
                    let mut edges_info: SmallVec<[(Inst, usize, bool); 4]> = SmallVec::new();
                    for &pred in &f.layout {
                        let Some(pt) = f.terminator(pred) else { continue };
                        for e in 0..util::num_edges(f, pt) {
                            let bc = util::edge(f, pt, e);
                            if bc.block != b {
                                continue;
                            }
                            let Some(&arg) = f.list(bc.args).get(p_idx as usize) else {
                                return DispatchCond::CmpCallee;
                            };
                            let Some(g) = slot_fn(arg) else {
                                return DispatchCond::CmpCallee;
                            };
                            if g == g0 {
                                edges_info.push((pt, e, true));
                            } else if g == g1 {
                                edges_info.push((pt, e, false));
                            } else {
                                return DispatchCond::CmpCallee;
                            }
                        }
                    }
                    if !edges_info.is_empty() && f.block_params(b).len() < u16::MAX as usize {
                        DispatchCond::BlockParam(edges_info)
                    } else {
                        DispatchCond::CmpCallee
                    }
                }
                _ => DispatchCond::CmpCallee,
            }
        })();
        let br = match dispatch {
            DispatchCond::Direct(cond, then_is_c0) => {
                let (t_blk, e_blk) = if then_is_c0 { (c0, c1) } else { (c1, c0) };
                let then_dest = f.block_call(t_blk, &[]);
                let else_dest = f.block_call(e_blk, &[]);
                f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[])
            }
            DispatchCond::BlockParam(edges_info) => {
                let sel_p = f.append_block_param(b, Type::I8);
                let pred_blocks = util::inst_blocks(f);
                for (pt, e, is_g0) in edges_info {
                    let pred = pred_blocks[pt.index()];
                    let (ci, cv) = util::make_const(f, Type::I8, u128::from(is_g0)).unwrap();
                    let pos = f.blocks[pred.index()].insts.len() - 1;
                    f.blocks[pred.index()].insts.insert(pos, ci);
                    util::append_edge_args(f, pt, e, &[cv]);
                }
                let then_dest = f.block_call(c0, &[]);
                let else_dest = f.block_call(c1, &[]);
                f.make_inst(InstData::Brif { cond: sel_p, then_dest, else_dest }, &[])
            }
            DispatchCond::CmpCallee => {
                let (fp_i, fp_v) = util::make1(f, InstData::SymbolAddr { sym: Symbol::Func(g0), offset: 0 }, ptr_ty);
                let (cmp_i, cmp_v) = util::make1(f, InstData::Icmp { cc: IntCC::Eq, args: [callee, fp_v] }, Type::I8);
                f.append_inst(b, fp_i);
                f.append_inst(b, cmp_i);
                let then_dest = f.block_call(c0, &[]);
                let else_dest = f.block_call(c1, &[]);
                f.make_inst(InstData::Brif { cond: cmp_v, then_dest, else_dest }, &[])
            }
        };
        f.append_inst(b, br);

        let pos = f.layout.iter().position(|&x| x == b).map_or(f.layout.len(), |p| p + 1);
        f.layout.splice(pos..pos, [c0, c1, cont]);
        util::resolve_aliases(f);
        util::pipe_fast_mark_cfg_dirty();

        for g in [g0, g1] {
            if !direct.contains(&(fid, g)) {
                direct.push((fid, g));
            }
        }
        changed = true;
    }
    changed
}
