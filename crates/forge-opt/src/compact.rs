//! Compaction: renumbers blocks, values and instructions densely in layout
//! order and drops everything unreferenced (dead instructions and values,
//! aliases, unused value-pool entries, stack slots, signatures and switch
//! tables). Run last so the backend gets tight arrays.

use forge_ir::*;

use crate::PassCtx;

#[derive(Default)]
struct CompactScratch {
    bmap: Vec<Block>,
    vmap: Vec<Value>,
    smap: Vec<StackSlot>,
    sigmap: Vec<SigRef>,
}

thread_local! {
    static COMPACT_SCRATCH: std::cell::RefCell<CompactScratch> = const {
        std::cell::RefCell::new(CompactScratch {
            bmap: Vec::new(),
            vmap: Vec::new(),
            smap: Vec::new(),
            sigmap: Vec::new(),
        })
    };
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    compact_inner(f)
}

pub fn compact(f: &mut Function) {
    compact_inner(f);
}

fn compact_inner(f: &mut Function) -> bool {
    if f.pgo_entry_count.is_some() && !f.pgo_block_counts.is_empty() {
        crate::pgo::repair_block_counts(f);
    }
    let ninsts = if !f.slots.is_empty() {
        let mut live = 0usize;
        let mut has_lifetime = false;
        for &b in &f.layout {
            let insts = f.block_insts(b);
            live += insts.len();
            if !has_lifetime {
                has_lifetime = insts.iter().any(|&i| matches!(f.inst(i), InstData::Lifetime { .. }));
            }
        }
        if has_lifetime && crate::util::drop_unreferenced_lifetimes(f) {
            f.num_live_insts()
        } else {
            live
        }
    } else {
        f.num_live_insts()
    };
    if ninsts != f.insts.len() || !is_canonical(f) {
        rebuild(f, ninsts);
        true
    } else {
        false
    }
}

/// Would rebuilding leave exactly the same tables? Density alone does not
/// establish this: instructions, results and argument lists can be reordered
/// or shared, and side tables are numbered by first use.
fn is_canonical(f: &Function) -> bool {
    if f.layout.len() != f.blocks.len()
        || f.insts.len() != f.results.len()
        || (!f.locs.is_empty() && f.locs.len() != f.insts.len())
        || (!f.pgo_block_counts.is_empty() && f.pgo_block_counts.len() != f.blocks.len())
    {
        return false;
    }

    let mut next_inst = 0;
    let mut next_value = 0;
    let mut next_arg = 0;
    let mut next_slot = 0;
    let mut next_sig = 0;
    let mut next_switch = 0;
    let mut canonical_list = |args: ValueList| {
        if args.is_empty() {
            return args == ValueList::EMPTY;
        }
        let matches = args.start as usize == next_arg;
        next_arg += args.len();
        matches
    };
    for (block_index, &b) in f.layout.iter().enumerate() {
        if b.index() != block_index {
            return false;
        }
        for (k, &p) in f.block_params(b).iter().enumerate() {
            if p.index() != next_value || f.values[next_value].def != ValueDef::Param(b, k as u16) {
                return false;
            }
            next_value += 1;
        }
        for &i in f.block_insts(b) {
            if i.index() != next_inst {
                return false;
            }
            next_inst += 1;
            let results = f.results[i.index()];
            if results.first as usize != next_value {
                return false;
            }
            let end = next_value + results.len as usize;
            if f.values[next_value..end].iter().enumerate().any(|(k, v)| v.def != ValueDef::Result(i, k as u16)) {
                return false;
            }
            next_value = end;
            let canonical_args = match *f.inst(i) {
                InstData::Call { args, .. } | InstData::Return { args } => canonical_list(args),
                InstData::Jump { dest } => canonical_list(dest.args),
                InstData::Brif { then_dest, else_dest, .. } => canonical_list(then_dest.args) && canonical_list(else_dest.args),
                InstData::Invoke { normal, unwind, .. } => canonical_list(normal.args) && canonical_list(unwind.args),
                InstData::StackAddr { slot, .. } | InstData::Lifetime { slot, .. } => {
                    if slot.index() > next_slot {
                        false
                    } else {
                        if slot.index() == next_slot {
                            next_slot += 1;
                        }
                        true
                    }
                }
                InstData::CallIndirect { sig, args, .. } => {
                    if sig.index() > next_sig {
                        false
                    } else {
                        if sig.index() == next_sig {
                            next_sig += 1;
                        }
                        canonical_list(args)
                    }
                }
                InstData::Switch { table, .. } => {
                    if table.index() != next_switch {
                        false
                    } else {
                        next_switch += 1;
                        let sw = &f.switches[table.index()];
                        sw.cases.iter().all(|(_, bc)| canonical_list(bc.args)) && canonical_list(sw.default.args)
                    }
                }
                _ => true,
            };
            if !canonical_args {
                return false;
            }
        }
    }
    // Every value definition was checked, so all operand resolutions are
    // now identity mappings. All blocks survive, including in emit_order.
    next_inst == f.insts.len()
        && next_value == f.values.len()
        && next_arg == f.pool.len()
        && next_slot == f.slots.len()
        && next_sig == f.sigs.len()
        && next_switch == f.switches.len()
}

fn rebuild(f: &mut Function, ninsts: usize) {
    if crate::util::pipe_operands_resolved(f) || !f.has_aliases() {
        rebuild_inner::<true>(f, ninsts);
    } else {
        rebuild_inner::<false>(f, ninsts);
    }
}

fn rebuild_inner<const RESOLVED: bool>(f: &mut Function, ninsts: usize) {
    let mut g = Function::new_with_ptr(std::mem::take(&mut f.name), std::mem::take(&mut f.sig), f.ptr_32);
    g.ro_args = std::mem::take(&mut f.ro_args);
    g.noalias_args = std::mem::take(&mut f.noalias_args);
    g.deref_args = std::mem::take(&mut f.deref_args);
    g.ro_slices = std::mem::take(&mut f.ro_slices);
    g.heap_promoted = f.heap_promoted;
    g.opt_cap = f.opt_cap;
    g.opt_size = f.opt_size;
    g.pre_opt = f.pre_opt;
    g.aarch64_fp16 = f.aarch64_fp16;
    g.stack_protector = f.stack_protector;
    g.pgo_entry_count = f.pgo_entry_count;
    let has_pgo_counts = !f.pgo_block_counts.is_empty();
    let mut new_pgo_counts = if has_pgo_counts { Vec::with_capacity(f.layout.len()) } else { Vec::new() };
    let nb = f.blocks.len();
    // The new function's tables are filled to known sizes: allocate once.
    let mut layout = std::mem::take(&mut f.layout);
    let mut blocks = Vec::with_capacity(layout.len());
    let nparams: usize = layout.iter().map(|b| f.blocks[b.index()].params.len()).sum();
    g.insts.reserve(ninsts);
    g.results.reserve(ninsts);
    g.values.reserve(ninsts + nparams);
    if !f.pool.is_empty() {
        g.pool.reserve(f.pool.len().min(ninsts * 2 + 16));
    }
    let mut sc = COMPACT_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    sc.bmap.clear();
    sc.bmap.resize(nb, Block::INVALID);
    sc.vmap.clear();
    sc.vmap.resize(f.values.len(), Value::INVALID);
    sc.smap.clear();
    sc.smap.resize(f.slots.len(), StackSlot::INVALID);
    sc.sigmap.clear();
    sc.sigmap.resize(f.sigs.len(), SigRef::INVALID);
    let (bmap, vmap, smap, sigmap) = (&mut sc.bmap, &mut sc.vmap, &mut sc.smap, &mut sc.sigmap);

    // Assign every value before remapping uses, including forward references.
    // Keep the old instruction IDs in the live blocks until that second pass.
    for b in &mut layout {
        let old_idx = b.index();
        let new_block = Block::new(blocks.len());
        bmap[old_idx] = new_block;
        if has_pgo_counts {
            new_pgo_counts.push(f.pgo_block_counts.get(old_idx).copied().unwrap_or(0));
        }
        let mut block = std::mem::take(&mut f.blocks[old_idx]);
        *b = new_block;
        for (idx, p) in block.params.iter_mut().enumerate() {
            let param = g.make_value(f.value_type(*p), ValueDef::Param(new_block, idx as u16));
            vmap[p.index()] = param;
            *p = param;
        }
        for &i in &block.insts {
            let ni = Inst::new(g.results.len());
            let results = f.results[i.index()];
            g.results.push(Results { first: g.values.len() as u32, len: results.len });
            if results.len == 1 {
                let old = Value(results.first);
                vmap[old.index()] = g.make_value(f.value_type(old), ValueDef::Result(ni, 0));
            } else {
                for k in 0..results.len {
                    let old = Value(results.first + u32::from(k));
                    vmap[old.index()] = g.make_value(f.value_type(old), ValueDef::Result(ni, k));
                }
            }
        }
        blocks.push(block);
    }
    g.layout = layout;
    g.emit_order = std::mem::take(&mut f.emit_order);
    g.emit_order.retain_mut(|b| {
        *b = bmap[b.index()];
        b.is_valid()
    });
    if !f.locs.is_empty() {
        g.locs.reserve(ninsts);
    }
    let mv = |v: Value| -> Value {
        let rv = if RESOLVED { v } else { f.resolve(v) };
        let r = vmap[rv.index()];
        // A hard check, in release builds too: a dangling operand (an alias
        // a pass left, a value whose definition was deleted) would become
        // `u32::MAX` here and crash much later, far from its cause (the
        // AArch64 lowering's use counts on syn 2). One predictable branch
        // per operand.
        assert!(r.is_valid(), "compact: dangling value {v}");
        r
    };
    for slot in blocks.iter_mut().flat_map(|b| &mut b.insts) {
        let oi = *slot;
        *slot = Inst::new(g.insts.len());
        if !f.locs.is_empty() {
            g.locs.push(f.locs.get(oi.index()).copied().unwrap_or(0));
        }
        let list = |g: &mut Function, l: ValueList| -> ValueList {
            if l.is_empty() {
                return ValueList::EMPTY;
            }
            let start = g.pool.len() as u32;
            g.pool.extend(f.list(l).iter().copied().map(&mv));
            ValueList { start, len: l.len }
        };
        let bc = |g: &mut Function, b: &BlockCall| BlockCall { block: bmap[b.block.index()], args: list(g, b.args) };
        let d = match f.insts[oi.index()] {
            InstData::Call { callee, args } => InstData::Call { callee, args: list(&mut g, args) },
            InstData::CallIndirect { sig, callee, args } => {
                if !sigmap[sig.index()].is_valid() {
                    sigmap[sig.index()] = SigRef::new(g.sigs.len());
                    g.sigs.push(f.sigs[sig.index()].clone());
                }
                InstData::CallIndirect { sig: sigmap[sig.index()], callee: mv(callee), args: list(&mut g, args) }
            }
            InstData::Jump { dest } => InstData::Jump { dest: bc(&mut g, &dest) },
            InstData::Brif { cond, then_dest, else_dest } => {
                InstData::Brif { cond: mv(cond), then_dest: bc(&mut g, &then_dest), else_dest: bc(&mut g, &else_dest) }
            }
            InstData::Switch { arg, table } => {
                let t = &f.switches[table.index()];
                let cases = t.cases.iter().map(|(v, b)| (*v, bc(&mut g, b))).collect();
                let default = bc(&mut g, &t.default);
                let table = g.create_switch(SwitchData { cases, default });
                InstData::Switch { arg: mv(arg), table }
            }
            InstData::Return { args } => InstData::Return { args: list(&mut g, args) },
            InstData::Invoke { normal, unwind, catch } => {
                InstData::Invoke { normal: bc(&mut g, &normal), unwind: bc(&mut g, &unwind), catch }
            }
            InstData::StackAddr { slot, offset } => {
                if !smap[slot.index()].is_valid() {
                    let s = f.slots[slot.index()];
                    smap[slot.index()] = g.create_stack_slot(s.size, s.align);
                }
                InstData::StackAddr { slot: smap[slot.index()], offset }
            }
            // `compact` dropped the markers of the slots without a
            // `stack_addr` first: this slot is kept.
            InstData::Lifetime { kind, slot } => {
                if !smap[slot.index()].is_valid() {
                    let s = f.slots[slot.index()];
                    smap[slot.index()] = g.create_stack_slot(s.size, s.align);
                }
                InstData::Lifetime { kind, slot: smap[slot.index()] }
            }
            mut d => {
                remap_fixed(&mut d, mv);
                d
            }
        };
        g.insts.push(d);
    }
    if !f.ro_slice_loads.is_empty() {
        let mut g_iblock = vec![Block::INVALID; g.insts.len()];
        for (bi, blk) in blocks.iter().enumerate() {
            let blk_id = Block::new(bi);
            for &i in &blk.insts {
                g_iblock[i.index()] = blk_id;
            }
        }
        for &(p, l, elem) in &f.ro_slice_loads {
            // At least one tagged load must remain unaliased so cross-block GVN
            // cannot re-anchor both values to earlier untyped loads in another block
            // (Lean `TwoStreamMismatchVec.cross_block_gvn_unsound_counterexample`).
            let p_unaliased = !matches!(f.values[p.index()].def, ValueDef::Alias(_));
            let l_unaliased = !matches!(f.values[l.index()].def, ValueDef::Alias(_));
            if !p_unaliased && !l_unaliased {
                continue;
            }
            let rp = f.resolve(p);
            let rl = f.resolve(l);
            if rp != rl
                && let ValueDef::Result(ip, 0) = f.values[rp.index()].def
                && let ValueDef::Result(il, 0) = f.values[rl.index()].def
                && matches!(f.insts[ip.index()], InstData::Load { .. })
                && matches!(f.insts[il.index()], InstData::Load { .. })
            {
                let np = sc.vmap[rp.index()];
                let nl = sc.vmap[rl.index()];
                if np.is_valid()
                    && nl.is_valid()
                    && np != nl
                    && let ValueDef::Result(nip, 0) = g.values[np.index()].def
                    && let ValueDef::Result(nil, 0) = g.values[nl.index()].def
                    && {
                        let bp = g_iblock[nip.index()];
                        bp.is_valid() && bp == g_iblock[nil.index()]
                    }
                    && !g.ro_slice_loads.contains(&(np, nl, elem))
                {
                    g.ro_slice_loads.push((np, nl, elem));
                }
            }
        }
    }
    if sc.bmap.capacity() <= 1 << 16 && sc.vmap.capacity() <= 1 << 16 && sc.smap.capacity() <= 1 << 16 && sc.sigmap.capacity() <= 1 << 16 {
        let _ = COMPACT_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
    g.blocks = blocks;
    g.pgo_block_counts = new_pgo_counts;
    *f = g;
}

#[inline(always)]
fn remap_fixed(d: &mut InstData, mv: impl Fn(Value) -> Value) {
    match d {
        InstData::Unary { arg, .. }
        | InstData::Splat { arg, .. }
        | InstData::ExtractLane { arg, .. }
        | InstData::VUnary { arg, .. }
        | InstData::VReduce { arg, .. }
        | InstData::VBitmask { arg, .. }
        | InstData::VHalf { arg, .. } => *arg = mv(*arg),
        InstData::VSelect { args } => {
            for a in args.iter_mut() {
                *a = mv(*a);
            }
        }
        InstData::Binary { args, .. }
        | InstData::Overflow { args, .. }
        | InstData::Icmp { args, .. }
        | InstData::Fcmp { args, .. }
        | InstData::InsertLane { args, .. }
        | InstData::VBinary { args, .. }
        | InstData::VIcmp { args, .. }
        | InstData::VFcmp { args, .. }
        | InstData::Shuffle { args, .. }
        | InstData::VConcat { args } => {
            args[0] = mv(args[0]);
            args[1] = mv(args[1]);
        }
        InstData::Select { cond, args } => {
            *cond = mv(*cond);
            args[0] = mv(args[0]);
            args[1] = mv(args[1]);
        }
        InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => *addr = mv(*addr),
        InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
            *value = mv(*value);
            *addr = mv(*addr);
        }
        InstData::AtomicRmw { addr, value, .. } => {
            *addr = mv(*addr);
            *value = mv(*value);
        }
        InstData::AtomicCas { addr, expected, replacement, .. } => {
            *addr = mv(*addr);
            *expected = mv(*expected);
            *replacement = mv(*replacement);
        }
        InstData::MemOp { args, .. } => {
            for a in args.iter_mut() {
                *a = mv(*a);
            }
        }
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::VariadicStart
        | InstData::StackAddr { .. }
        | InstData::Lifetime { .. }
        | InstData::SymbolAddr { .. }
        | InstData::TlsAddr { .. }
        | InstData::Fence { .. }
        | InstData::Vconst { .. }
        | InstData::LandingPad
        | InstData::Trap { .. } => {}
        InstData::Call { .. }
        | InstData::CallIndirect { .. }
        | InstData::Jump { .. }
        | InstData::Brif { .. }
        | InstData::Switch { .. }
        | InstData::Invoke { .. }
        | InstData::Return { .. } => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_function;

    #[test]
    fn compaction_preserves_half_capability() {
        let mut f = Function::new("half", Signature::default());
        f.aarch64_fp16 = Some(false);
        compact(&mut f);
        assert_eq!(f.aarch64_fp16, Some(false));
    }

    #[test]
    fn dense_ir_stays_in_place_and_matches_rebuilding() {
        let mut m = parse_module(r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = imul v0, v1
  return v2
}
"#).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        f.locs = vec![7, 0, 42];
        assert!(is_canonical(f));
        let mut expected = f.clone();
        rebuild(&mut expected, f.num_live_insts());
        let insts = f.insts.as_ptr();
        compact(f);
        assert_eq!(f.insts.as_ptr(), insts);
        assert_eq!(format!("{f:?}"), format!("{expected:?}"));
    }

    #[test]
    fn compaction_rebuilds_shared_argument_lists() {
        let mut m = parse_module(r#"
decl @sink(i64) import
func @f(i64) -> i64 export {
block0(v0: i64):
  call @sink(v0)
  return v0
}
"#).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let [call, ret] = *f.block_insts(f.layout[0]) else { unreachable!() };
        let InstData::Call { args, .. } = *f.inst(call) else { unreachable!() };
        *f.inst_mut(ret) = InstData::Return { args };
        f.pool.truncate(1);
        assert!(!is_canonical(f));
        compact(f);
        assert!(is_canonical(f));
        assert_eq!(f.pool, [Value::new(0), Value::new(0)]);
        verify_function(f, Some(&m.decls)).unwrap();
    }

    #[test]
    fn compaction_remaps_layout_and_locations_and_drops_dead_tables() {
        let mut m = parse_module(r#"
func @f() export {
block0:
  jump block1
block1:
  jump block2
block2:
  return
}
"#).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        f.layout.swap(1, 2);
        let dead = f.create_block();
        f.emit_order = vec![f.layout[0], dead, f.layout[2], f.layout[1]];
        f.create_stack_slot(8, 8);
        f.sigs.push(Signature::new(&[Type::I64], &[]));
        f.locs = vec![41, 42];
        f.aarch64_fp16 = Some(true);
        compact(f);
        assert_eq!(f.layout, [Block::new(0), Block::new(1), Block::new(2)]);
        assert_eq!(f.emit_order, [Block::new(0), Block::new(2), Block::new(1)]);
        assert_eq!(f.locs, [41, 0, 42]);
        assert!(f.slots.is_empty() && f.sigs.is_empty());
        assert_eq!(f.aarch64_fp16, Some(true));
        assert!(is_canonical(f));
        verify_function(f, Some(&m.decls)).unwrap();
    }

    #[test]
    fn compact_run_reports_rebuilds_and_stays_clean_in_pipeline() {
        let mut m = parse_module(r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 1
  v2 = iconst.i64 2
  brif v0, block1, block2
block1:
  return v1
block2:
  return v2
}
"#).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O1, attrs: None };
        // Add a dead unused instruction so the first compact must rebuild.
        let _dead = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 99 }, &[Type::I64]);
        assert!(run(f, &cx), "first compact::run should report rebuild");
        assert!(!run(f, &cx), "already-canonical function should not rebuild");

        // Dirty the arena again and run [compact, layout, compact].
        // `layout` is compact_preserving, so `compact` must remain clean
        // after its first rebuild and report clean in the returned mask.
        let _dead2 = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 100 }, &[Type::I64]);
        let compact_idx = crate::pass_index("compact");
        let layout_idx = crate::pass_index("layout");
        let clean = crate::run_pass_indices_with_clean([compact_idx, layout_idx, compact_idx], f, &cx, 0);
        assert!(is_canonical(f));
        assert_ne!(clean & (1 << compact_idx), 0, "compact must stay clean after rebuild + layout");

        // Passing `clean` into the next pipeline skips `compact` when only
        // compact_preserving passes run.
        let insts_ptr = f.insts.as_ptr();
        let clean2 = crate::run_pass_indices_with_clean([layout_idx, compact_idx], f, &cx, clean);
        assert_eq!(f.insts.as_ptr(), insts_ptr);
        assert_ne!(clean2 & (1 << compact_idx), 0);

        // A non-compact-preserving change must clear compact from `out_clean`.
        let mut m2 = parse_module(r#"
func @g(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iadd v0, v1
  return v2
}
"#).unwrap();
        let g = m2.bodies[0].as_mut().unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O1, attrs: None };
        let ic_idx = crate::pass_index("instcombine");
        let clean_after_ic = crate::run_pass_indices_with_clean([compact_idx, ic_idx], g, &cx2, 0);
        assert_eq!(clean_after_ic & (1 << compact_idx), 0, "instcombine change must invalidate compact");
    }

    #[test]
    fn compact_fast_paths_handle_lifetimes_and_pgo_counts() {
        // Slot with no lifetime markers stays in place when canonical.
        let mut m = parse_module(r#"
func @slot_no_lt(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  p = stack_addr ss0
  store v0, p
  r = load.i64 p
  return r
}
"#).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O1, attrs: None };
        assert!(!run(f, &cx));
        verify_function(f, Some(&m.decls)).unwrap();

        // Unreferenced lifetime marker is still dropped and rebuilt.
        let mut m_lt = parse_module(r#"
func @dead_lt() export {
  ss0 = slot 8 align 8
block0:
  lifetime_start ss0
  lifetime_end ss0
  return
}
"#).unwrap();
        let f_lt = m_lt.bodies[0].as_mut().unwrap();
        let cx_lt = PassCtx { decls: &m_lt.decls, level: crate::OptLevel::O1, attrs: None };
        assert!(run(f_lt, &cx_lt));
        assert!(f_lt.slots.is_empty());
        assert_eq!(f_lt.num_live_insts(), 1);
        verify_function(f_lt, Some(&m_lt.decls)).unwrap();

        // PGO block counts with unknown entries are still repaired.
        let mut m_pgo = parse_module(r#"
func @pgo_fn() export {
block0:
  jump block1
block1:
  return
}
"#).unwrap();
        let f_pgo = m_pgo.bodies[0].as_mut().unwrap();
        f_pgo.pgo_entry_count = Some(50);
        f_pgo.pgo_block_counts = vec![50, crate::pgo::PGO_COUNT_UNKNOWN];
        compact(f_pgo);
        assert_eq!(f_pgo.pgo_block_counts, vec![50, 50]);
    }
}
