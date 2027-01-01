//! Native Forge PGO: Ball-Larus MST instrumentation, Kirchhoff flow
//! reconstruction, self-contained zero-LLVM runtime dump, and C³/HFSort
//! hot/cold function ordering.

use std::cmp::Reverse;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use forge_ir::analysis::{Cfg, DomTree, LoopInfo, reverse_postorder};
use forge_ir::builder::{FunctionBuilder, SsaState};
use forge_ir::pgo::{
    FNV1A_OFFSET_BASIS, FNV1A_PRIME, FPROF_TRAILER_MAGIC, FuncMetaRecord, PgoProfile, build_meta_blob,
    cfg_hash_with_rpo, fnv1a_bytes,
};
use forge_ir::{
    AtomicOrdering, AtomicRmwOp, BinaryOp, Block, BlockCall, DataId, DataKind, DataReloc, FuncId,
    Function, InlineHint, Inst, InstData, IntCC, Linkage, MemFlags, MemOpKind, Module, OptSize,
    PgoTrust, Signature, SwitchData, Symbol, Type, Value,
};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// Target binary format for emitting the self-contained PGO exit hook.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PgoTarget {
    MachO,
    Elf,
    Coff,
}

/// Statistics returned by [`instrument_module`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PgoInstrumentStats {
    pub instrumented_funcs: usize,
    pub total_counters: u32,
    pub mod_hash: u64,
}

/// Statistics returned by [`apply_profile`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PgoApplyStats {
    pub total: usize,
    pub matched: usize,
    pub mismatched: usize,
    pub missing: usize,
    pub hot: usize,
    pub cold: usize,
}

/// Hot/cold function ordering and cold-section classification produced by C³/HFSort.
#[derive(Clone, Debug, Default)]
pub struct PgoLayout {
    /// Defined functions in emission order: `[ordered Hot ..., Cold ...]`.
    pub order: Vec<FuncId>,
    /// Indexed by `FuncId::index()`; `true` places the function in the cold text section.
    pub is_cold: Vec<bool>,
}

// ------------------------------------------------------------------ MST & Kirchhoff

/// One directed edge in the augmented CFG (`RPO blocks 0..n` plus virtual root `n`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MstEdge {
    pub src: usize,
    pub dst: usize,
    pub weight: u64,
    pub in_mst: bool,
    pub counter_idx: Option<u32>,
    /// True for the synthetic `(0 -> v_root)` edge used only when a function has no exit blocks.
    pub is_synthetic_infinite_exit: bool,
}

/// Minimum-instrumentation (Maximum Spanning Tree) edge selection for one function.
#[derive(Clone, Debug)]
pub struct CfgMst {
    /// Reachable blocks in reverse post-order (`rpo[0]` is function entry).
    pub rpo: Vec<Block>,
    /// Maps `Block::index()` to `0..rpo.len()`, or `u32::MAX` if unreachable.
    pub rpo_idx: Vec<u32>,
    /// Directed edges in the augmented graph (`edge 0` is always `v_root -> 0`).
    pub edges: Vec<MstEdge>,
    /// Number of non-tree edges (= number of runtime counters allocated for this function).
    pub num_counters: u32,
    /// Virtual root vertex index (`== rpo.len()`).
    pub v_root: usize,
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self { parent: (0..n).collect(), rank: vec![0; n] }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
        true
    }
}

impl CfgMst {
    /// Computes `(num_blocks, num_counters)` for `f` without constructing `DomTree`,
    /// `LoopInfo`, or running Kruskal's algorithm.
    ///
    /// In the augmented CFG (`n` reachable RPO blocks plus 1 virtual root = `n + 1`
    /// vertices), every vertex is reachable from entry and connected to `v_root`, so
    /// any spanning tree has exactly `n` edges and the non-tree counter count is
    /// always `total_edges - n`.
    fn count_with_rpo(cfg: &Cfg, rpo: &[Block]) -> (u32, u32) {
        let n = rpo.len();
        if n == 0 {
            return (0, 0);
        }
        let mut total_edges = 1usize; // virtual entry edge `v_root -> 0`
        let mut exit_edges = 0usize;
        for &b in rpo {
            let succ_len = cfg.succs(b).len();
            if succ_len == 0 {
                total_edges += 1;
                exit_edges += 1;
            } else {
                total_edges += succ_len;
            }
        }
        if exit_edges == 0 {
            total_edges += 1; // synthetic infinite-loop exit `0 -> v_root`
        }
        (n as u32, (total_edges - n) as u32)
    }

    /// Builds the Ball-Larus Maximum Spanning Tree for `f`, keeping hot/inner-loop
    /// edges inside the spanning tree so only non-tree edges are instrumented.
    pub fn build(f: &Function) -> Self {
        if f.layout.is_empty() {
            return CfgMst {
                rpo: Vec::new(),
                rpo_idx: vec![u32::MAX; f.blocks.len()],
                edges: Vec::new(),
                num_counters: 0,
                v_root: 0,
            };
        }
        let cfg = Cfg::compute(f);
        Self::build_with_cfg(f, &cfg)
    }

    fn build_with_cfg(f: &Function, cfg: &Cfg) -> Self {
        Self::build_with_dom(f, cfg, DomTree::compute(f, cfg))
    }

    fn build_with_dom(f: &Function, cfg: &Cfg, dom: DomTree) -> Self {
        let loops = LoopInfo::compute(f, cfg, &dom);
        let n = dom.rpo.len();
        let v_root = n;
        let mut edges = Vec::with_capacity(n * 2 + 2);
        // Edge 0: virtual entry edge `v_root -> entry` with minimum weight (0)
        // so an exit edge joins the MaxST instead and `v_root -> entry` is
        // always instrumented at function entry.
        edges.push(MstEdge {
            src: v_root,
            dst: 0,
            weight: 0,
            in_mst: false,
            counter_idx: None,
            is_synthetic_infinite_exit: false,
        });

        let mut exit_edges = 0usize;
        for (u, &b) in dom.rpo.iter().enumerate() {
            let term = f.terminator(b).map(|t| *f.inst(t));
            let succs = cfg.succs(b);
            if succs.is_empty() {
                let is_trap = matches!(term, Some(InstData::Trap { .. }));
                let weight = if is_trap { 10 } else { u64::MAX - 2 };
                edges.push(MstEdge {
                    src: u,
                    dst: v_root,
                    weight,
                    in_mst: false,
                    counter_idx: None,
                    is_synthetic_infinite_exit: false,
                });
                exit_edges += 1;
                continue;
            }
            let unwind_block = match term {
                Some(InstData::Invoke { unwind, .. }) => Some(unwind.block),
                _ => None,
            };
            for &s in succs {
                let v = dom.rpo_index[s.index()] as usize;
                let is_unwind = unwind_block == Some(s);
                let is_cold = is_unwind || f.blocks[s.index()].cold;
                let is_critical = succs.len() > 1 && (cfg.preds(s).len() > 1 || v == 0);
                let is_back_edge = dom.dominates(s, b);
                let depth = if is_back_edge {
                    loops.loop_depth(b).max(1)
                } else {
                    loops.loop_depth(b).min(loops.loop_depth(s))
                };
                let weight = if is_cold {
                    2 + u64::from(is_critical)
                } else {
                    let shift = depth.min(10) * 4;
                    let mut w = 1000u64.saturating_mul(1u64 << shift);
                    if is_back_edge {
                        w = w.saturating_mul(2);
                    }
                    w.saturating_add(u64::from(is_critical))
                };
                edges.push(MstEdge {
                    src: u,
                    dst: v,
                    weight,
                    in_mst: false,
                    counter_idx: None,
                    is_synthetic_infinite_exit: false,
                });
            }
        }

        // Functions with no exit blocks (infinite loops) get one synthetic
        // maximum-weight exit edge `0 -> v_root` so it enters the MaxST (never
        // instrumented) and leaves `v_root -> 0` instrumented at entry.
        if exit_edges == 0 {
            edges.push(MstEdge {
                src: 0,
                dst: v_root,
                weight: u64::MAX,
                in_mst: false,
                counter_idx: None,
                is_synthetic_infinite_exit: true,
            });
        }

        // Kruskal's Maximum Spanning Tree (deterministic tie-break by edge index).
        let mut order: Vec<usize> = (0..edges.len()).collect();
        order.sort_by_key(|&e| (Reverse(edges[e].weight), e));
        let mut uf = UnionFind::new(n + 1);
        for e in order {
            if uf.union(edges[e].src, edges[e].dst) {
                edges[e].in_mst = true;
            }
        }

        let mut next_counter = 0u32;
        for edge in &mut edges {
            if !edge.in_mst {
                debug_assert!(!edge.is_synthetic_infinite_exit);
                edge.counter_idx = Some(next_counter);
                next_counter += 1;
            }
        }

        CfgMst { rpo: dom.rpo, rpo_idx: dom.rpo_index, edges, num_counters: next_counter, v_root }
    }

    /// Reconstructs exact `(entry_count, block_counts, edge_counts)` from
    /// non-tree edge counters via Kirchhoff's flow conservation law on the MST.
    pub fn reconstruct_counts(&self, num_blocks_in_func: usize, counters: &[u64]) -> (u64, Vec<u64>, Vec<u64>) {
        let mut block_counts = vec![0u64; num_blocks_in_func];
        if self.rpo.is_empty() || self.edges.is_empty() {
            return (0, block_counts, Vec::new());
        }
        let nv = self.v_root + 1;
        let mut mst_adj: Vec<SmallVec<[(usize, usize); 4]>> = vec![SmallVec::new(); nv];
        let mut in_edges: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); nv];
        let mut out_edges: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); nv];
        let mut flow: Vec<i128> = vec![0; self.edges.len()];

        for (ei, e) in self.edges.iter().enumerate() {
            out_edges[e.src].push(ei);
            in_edges[e.dst].push(ei);
            if e.in_mst {
                mst_adj[e.src].push((e.dst, ei));
                mst_adj[e.dst].push((e.src, ei));
            } else if let Some(ci) = e.counter_idx {
                flow[ei] = i128::from(counters.get(ci as usize).copied().unwrap_or(0));
            }
        }

        // Iterative post-order traversal of the MST rooted at `v_root`.
        let mut visited = vec![false; nv];
        let mut parent_edge = vec![usize::MAX; nv];
        let mut post_order = Vec::with_capacity(nv);
        let mut stack: Vec<(usize, bool)> = Vec::with_capacity(nv * 2);
        stack.push((self.v_root, false));
        visited[self.v_root] = true;
        while let Some((v, expanded)) = stack.pop() {
            if expanded {
                post_order.push(v);
                continue;
            }
            stack.push((v, true));
            for &(nbr, ei) in &mst_adj[v] {
                if !visited[nbr] {
                    visited[nbr] = true;
                    parent_edge[nbr] = ei;
                    stack.push((nbr, false));
                }
            }
        }

        // Solve each MST edge bottom-up using flow conservation:
        // sum(in_edges[v]) == sum(out_edges[v]).
        for v in post_order {
            if v == self.v_root {
                continue;
            }
            let pe = parent_edge[v];
            debug_assert_ne!(pe, usize::MAX);
            let mut in_sum = 0i128;
            for &ei in &in_edges[v] {
                if ei != pe {
                    in_sum += flow[ei];
                }
            }
            let mut out_sum = 0i128;
            for &ei in &out_edges[v] {
                if ei != pe {
                    out_sum += flow[ei];
                }
            }
            let solved = if self.edges[pe].src == v {
                in_sum - out_sum
            } else {
                out_sum - in_sum
            };
            // Non-atomic multi-threaded counters or mid-function `exit()` can
            // produce slightly inconsistent totals; clamp to non-negative flow.
            flow[pe] = solved.max(0);
        }

        let edge_counts: Vec<u64> = flow.iter().map(|&v| v.clamp(0, i128::from(u64::MAX)) as u64).collect();
        let entry_count = edge_counts[0];
        for (u, &b) in self.rpo.iter().enumerate() {
            let mut in_sum = 0u64;
            for &ei in &in_edges[u] {
                in_sum = in_sum.saturating_add(edge_counts[ei]);
            }
            let mut out_sum = 0u64;
            for &ei in &out_edges[u] {
                out_sum = out_sum.saturating_add(edge_counts[ei]);
            }
            block_counts[b.index()] = in_sum.max(out_sum);
        }
        (entry_count, block_counts, edge_counts)
    }
}

// ------------------------------------------------------------------ Instrumentation

fn insert_counter_inc(
    f: &mut Function,
    block: Block,
    insert_at: usize,
    counters_data: DataId,
    counter_index: u32,
    atomic: bool,
) {
    let ptr_ty = f.ptr_ty();
    let byte_off = i64::from(counter_index) * 8;
    let mut seq: SmallVec<[Inst; 7]> = SmallVec::new();

    let addr = if let Ok(off) = i32::try_from(byte_off) {
        let addr_inst = f.make_inst(InstData::SymbolAddr { sym: Symbol::Data(counters_data), offset: off }, &[ptr_ty]);
        seq.push(addr_inst);
        f.first_result(addr_inst)
    } else {
        let base_inst = f.make_inst(InstData::SymbolAddr { sym: Symbol::Data(counters_data), offset: 0 }, &[ptr_ty]);
        let base = f.first_result(base_inst);
        let off_inst = f.make_inst(InstData::Iconst { ty: ptr_ty, imm: byte_off }, &[ptr_ty]);
        let off = f.first_result(off_inst);
        let add_inst = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [base, off] }, &[ptr_ty]);
        seq.push(base_inst);
        seq.push(off_inst);
        seq.push(add_inst);
        f.first_result(add_inst)
    };

    let one_inst = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 1 }, &[Type::I64]);
    let one = f.first_result(one_inst);
    seq.push(one_inst);

    if atomic {
        let rmw = f.make_inst(
            InstData::AtomicRmw {
                op: AtomicRmwOp::Add,
                ty: Type::I64,
                order: AtomicOrdering::Relaxed,
                addr,
                value: one,
            },
            &[Type::I64],
        );
        seq.push(rmw);
    } else {
        let flags = MemFlags::trusted();
        let ld_inst = f.make_inst(InstData::Load { ty: Type::I64, flags, addr, offset: 0 }, &[Type::I64]);
        let ld = f.first_result(ld_inst);
        let inc_inst = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [ld, one] }, &[Type::I64]);
        let inc = f.first_result(inc_inst);
        let st_inst = f.make_inst(InstData::Store { flags, value: inc, addr, offset: 0 }, &[]);
        seq.push(ld_inst);
        seq.push(inc_inst);
        seq.push(st_inst);
    }

    let insts = &mut f.blocks[block.index()].insts;
    insts.splice(insert_at..insert_at, seq);
}

/// First safe insertion index at the top of `block` (after any `LandingPad`).
fn top_insert_pos(f: &Function, block: Block) -> usize {
    let insts = &f.blocks[block.index()].insts;
    match insts.iter().rposition(|&i| matches!(f.insts[i.index()], InstData::LandingPad)) {
        Some(pos) => pos + 1,
        None => 0,
    }
}

/// Instruments a single function using its precomputed [`CfgMst`], writing into
/// `counters_data[counter_base .. counter_base + mst.num_counters]`.
pub fn instrument_function(
    f: &mut Function,
    mst: &CfgMst,
    counters_data: DataId,
    counter_base: u32,
    atomic: bool,
) {
    if mst.num_counters == 0 || mst.rpo.is_empty() {
        return;
    }
    let cfg = Cfg::compute(f);
    instrument_function_with_cfg(f, mst, &cfg, counters_data, counter_base, atomic);
}

fn instrument_function_with_cfg(
    f: &mut Function,
    mst: &CfgMst,
    cfg: &Cfg,
    counters_data: DataId,
    counter_base: u32,
    atomic: bool,
) {
    if mst.num_counters == 0 || mst.rpo.is_empty() {
        return;
    }
    let orig_succs: Vec<usize> = mst.rpo.iter().map(|&b| cfg.succs(b).len()).collect();
    let orig_preds: Vec<usize> = mst
        .rpo
        .iter()
        .enumerate()
        .map(|(i, &b)| cfg.preds(b).len() + usize::from(i == 0))
        .collect();

    #[cfg(debug_assertions)]
    for &b in &mst.rpo {
        if let Some(t) = f.terminator(b)
            && let InstData::Invoke { unwind, .. } = *f.inst(t)
        {
            let uw_rpo = mst.rpo_idx[unwind.block.index()] as usize;
            debug_assert_eq!(
                orig_preds[uw_rpo], 1,
                "invoke unwind destination {:?} must have a single predecessor (split_unwind_edges invariant)",
                unwind.block
            );
        }
    }

    let mut add_insts = 0usize;
    let mut add_vals = 0usize;
    let mut add_blocks = 0usize;
    for edge in &mst.edges {
        let Some(local_idx) = edge.counter_idx else { continue };
        let counter_idx = counter_base + local_idx;
        let inline_off = i32::try_from(i64::from(counter_idx) * 8).is_ok();
        let addr_insts = if inline_off { 1 } else { 3 };
        add_insts += addr_insts + if atomic { 2 } else { 4 };
        add_vals += addr_insts + if atomic { 2 } else { 3 };
        if edge.src != mst.v_root && edge.dst != mst.v_root {
            let b = mst.rpo[edge.src];
            let s = mst.rpo[edge.dst];
            let b_is_invoke = f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Invoke { .. }));
            if orig_preds[edge.dst] != 1 && (orig_succs[edge.src] != 1 || b_is_invoke) {
                add_blocks += 1;
                add_insts += 1;
                add_vals += f.blocks[s.index()].params.len();
            }
        }
    }
    f.insts.reserve_exact(add_insts);
    f.results.reserve_exact(add_insts);
    f.values.reserve_exact(add_vals);
    if add_blocks > 0 {
        f.blocks.reserve_exact(add_blocks);
    }

    for edge in &mst.edges {
        let Some(local_idx) = edge.counter_idx else { continue };
        let counter_idx = counter_base + local_idx;

        if edge.src == mst.v_root {
            // Function entry edge `v_root -> rpo[0]`.
            let entry = mst.rpo[0];
            insert_counter_inc(f, entry, 0, counters_data, counter_idx, atomic);
            continue;
        }
        if edge.dst == mst.v_root {
            // Exit edge `rpo[u] -> v_root` (Return or Trap block).
            let b = mst.rpo[edge.src];
            let pos = f.end_insert_pos(b).max(top_insert_pos(f, b));
            insert_counter_inc(f, b, pos, counters_data, counter_idx, atomic);
            continue;
        }

        let b = mst.rpo[edge.src];
        let s = mst.rpo[edge.dst];
        let b_is_invoke = f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Invoke { .. }));

        if orig_preds[edge.dst] == 1 {
            // Single-predecessor target (not entry): place at top of `s` (after any LandingPad).
            let pos = top_insert_pos(f, s);
            insert_counter_inc(f, s, pos, counters_data, counter_idx, atomic);
        } else if orig_succs[edge.src] == 1 && !b_is_invoke {
            // Single-successor source (not Invoke): place before terminator of `b`.
            let pos = f.end_insert_pos(b).max(top_insert_pos(f, b));
            insert_counter_inc(f, b, pos, counters_data, counter_idx, atomic);
        } else {
            // Critical edge (or Invoke normal edge into multi-pred block): split `b -> split -> s`.
            let split = f.append_block();
            f.blocks[split.index()].cold = f.blocks[s.index()].cold;
            if !f.emit_order.is_empty() {
                if f.blocks[split.index()].cold {
                    f.emit_order.push(split);
                } else {
                    let at = f.emit_order.iter().position(|&x| x == b).map_or(f.emit_order.len(), |k| k + 1);
                    f.emit_order.insert(at, split);
                }
            }
            let param_tys: SmallVec<[Type; 4]> =
                f.blocks[s.index()].params.iter().map(|&p| f.value_type(p)).collect();
            let mut forward_args: SmallVec<[Value; 4]> = SmallVec::with_capacity(param_tys.len());
            for ty in param_tys {
                forward_args.push(f.append_block_param(split, ty));
            }
            let dest = f.block_call(s, &forward_args);
            let jump = f.make_inst(InstData::Jump { dest }, &[]);
            f.append_inst(split, jump);
            insert_counter_inc(f, split, 0, counters_data, counter_idx, atomic);

            let term = f.terminator(b).expect("source block has terminator");
            match f.inst_mut(term) {
                InstData::Invoke { normal, unwind, .. } => {
                    // `unwind` always has `orig_preds == 1` after `split_unwind_edges`.
                    debug_assert_ne!(
                        unwind.block, s,
                        "invoke unwind destination must have a single predecessor (split_unwind_edges invariant)"
                    );
                    debug_assert_eq!(normal.block, s, "critical invoke edge must target normal destination");
                    if normal.block == s {
                        normal.block = split;
                    }
                }
                _ => {
                    f.for_each_dest_mut(term, |bc| {
                        if bc.block == s {
                            bc.block = split;
                        }
                    });
                }
            }
        }
    }
}

/// Computes a deterministic 64-bit hash identifying this module's instrumented functions.
fn compute_module_hash(records: &[FuncMetaRecord]) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    for r in records {
        h ^= fnv1a_bytes(r.name.as_bytes());
        h = h.wrapping_mul(FNV1A_PRIME);
        h ^= r.cfg_hash;
        h = h.wrapping_mul(FNV1A_PRIME);
        h ^= (u64::from(r.num_blocks) << 32) | u64::from(r.num_counters);
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

/// Declares or reuses an imported libc function, checking parameter compatibility.
fn declare_libc_func(module: &mut Module, name: &str, params: &[Type], ret: Option<Type>) -> Option<(FuncId, Vec<Type>)> {
    if let Some(id) = module.decls.func_by_name(name) {
        let existing = module.decls.func(id);
        let existing_params: Vec<Type> = existing.sig.params.iter().map(|p| p.ty).collect();
        if existing_params != params {
            return None;
        }
        let existing_rets: Vec<Type> = existing.sig.returns.iter().map(|r| r.ty).collect();
        return Some((id, existing_rets));
    }
    let rets_slice: SmallVec<[Type; 1]> = ret.into_iter().collect();
    let sig = Signature::new(params, &rets_slice);
    let id = module.declare_func(name, sig, Linkage::Import);
    module.decls.funcs[id.index()].nounwind = true;
    Some((id, rets_slice.into_vec()))
}

fn declare_local_rodata(module: &mut Module, name: &str, bytes: Vec<u8>, align: u32) -> DataId {
    let id = module.declare_data(name, Linkage::Local, DataKind::ReadOnly);
    module.decls.define_data(id, align, bytes, Vec::new());
    id
}

/// Emits a hex-formatting loop writing `8` lowercase hex characters of `val` (low 32 bits)
/// into `dst_base + dst_off .. dst_base + dst_off + 8`.
fn emit_hex8(
    b: &mut FunctionBuilder<'_>,
    hex_table: Value,
    dst_base: Value,
    dst_off: i64,
    val: Value,
    ptr_ty: Type,
) {
    let loop_blk = b.create_block();
    let done_blk = b.create_block();
    let idx_p = b.func.append_block_param(loop_blk, ptr_ty);
    let zero = b.iconst(ptr_ty, 0);
    b.jump(loop_blk, &[zero]);

    b.switch_to_block(loop_blk);
    let seven = b.iconst(ptr_ty, 7);
    let shift_nib = b.isub(seven, idx_p);
    let two = b.iconst(ptr_ty, 2);
    let shift_bits = b.ishl(shift_nib, two);
    let shifted = b.ushr(val, shift_bits);
    let nib = b.band_imm(shifted, 0xf);
    let tbl_ptr = b.iadd(hex_table, nib);
    let ch = b.load(Type::I8, MemFlags::trusted(), tbl_ptr, 0);
    let off = b.iadd_imm(idx_p, dst_off);
    let out_ptr = b.iadd(dst_base, off);
    b.store(MemFlags::trusted(), ch, out_ptr, 0);
    let next = b.iadd_imm(idx_p, 1);
    let cont = b.icmp_imm(IntCC::Ult, next, 8);
    b.brif(cont, loop_blk, &[next], done_blk, &[]);

    b.switch_to_block(done_blk);
}

/// Number of `u64` counters snapshotted per stack chunk during profile flush
/// (`512 * 8 = 4096` bytes). Each chunk is snapshotted once into stack memory,
/// folded into the FNV-1a trailer checksum, and written from that same stack
/// buffer so concurrent threads mutating live counters during process teardown
/// can never cause a checksum mismatch.
const PGO_FLUSH_CHUNK_COUNTERS: u32 = 512;

/// Emits the self-contained zero-LLVM `.fprof` flush function and process-exit
/// registration hook directly into `module`.
#[allow(clippy::too_many_arguments)]
fn emit_pgo_runtime(
    module: &mut Module,
    target: PgoTarget,
    mod_hash: u64,
    output_path: &str,
    meta_data: DataId,
    meta_len: usize,
    counters_data: DataId,
    total_counters: u32,
) {
    let ptr_ty = module.decls.ptr_ty();
    let tag = format!("{mod_hash:016x}");

    let Some((fn_getenv, getenv_rets)) = declare_libc_func(module, "getenv", &[ptr_ty], Some(ptr_ty)) else {
        return;
    };
    let Some((fn_fopen, fopen_rets)) = declare_libc_func(module, "fopen", &[ptr_ty, ptr_ty], Some(ptr_ty)) else {
        return;
    };
    let Some((fn_fwrite, fwrite_rets)) =
        declare_libc_func(module, "fwrite", &[ptr_ty, ptr_ty, ptr_ty, ptr_ty], Some(ptr_ty))
    else {
        return;
    };
    let Some((fn_fclose, fclose_rets)) = declare_libc_func(module, "fclose", &[ptr_ty], Some(Type::I32)) else {
        return;
    };
    let Some((fn_rename, rename_rets)) = declare_libc_func(module, "rename", &[ptr_ty, ptr_ty], Some(Type::I32)) else {
        return;
    };
    if getenv_rets != [ptr_ty] || fopen_rets != [ptr_ty] || fwrite_rets != [ptr_ty] || fclose_rets != [Type::I32] {
        return;
    }
    let remove_decl = declare_libc_func(module, "remove", &[ptr_ty], Some(Type::I32));

    let pid_name = match target {
        PgoTarget::Coff => "_getpid",
        PgoTarget::MachO | PgoTarget::Elf => "getpid",
    };
    let getpid_decl = declare_libc_func(module, pid_name, &[], Some(Type::I32));
    let mkdir_decl = match target {
        PgoTarget::MachO | PgoTarget::Elf => declare_libc_func(module, "mkdir", &[ptr_ty, Type::I32], Some(Type::I32)),
        PgoTarget::Coff => declare_libc_func(module, "_mkdir", &[ptr_ty], Some(Type::I32)),
    };

    let d_env_name = declare_local_rodata(
        module,
        &format!("__forge_pgo_env_{tag}"),
        b"FORGE_PGO_GEN_OUT\0".to_vec(),
        1,
    );
    let mut def_bytes = output_path.as_bytes().to_vec();
    def_bytes.push(0);
    let d_default_out = declare_local_rodata(module, &format!("__forge_pgo_def_{tag}"), def_bytes, 1);
    let d_wb = declare_local_rodata(module, &format!("__forge_pgo_wb_{tag}"), b"wb\0".to_vec(), 1);
    let d_hex = declare_local_rodata(module, &format!("__forge_pgo_hex_{tag}"), b"0123456789abcdef".to_vec(), 1);
    let d_mod_hash = declare_local_rodata(
        module,
        &format!("__forge_pgo_mh_{tag}"),
        format!("-{tag}-").into_bytes(),
        1,
    );
    let d_suffix = declare_local_rodata(module, &format!("__forge_pgo_suf_{tag}"), b".fprof\0".to_vec(), 1);
    let d_tmp_prefix = declare_local_rodata(module, &format!("__forge_pgo_tmpp_{tag}"), b".tmp-".to_vec(), 1);

    let d_seq = module.declare_data(&format!("__forge_pgo_seq_{tag}"), Linkage::Local, DataKind::Zeroed);
    module.decls.define_data(d_seq, 8, vec![0u8; 8], Vec::new());

    // Build `__forge_pgo_flush_<tag>`.
    let flush_name = format!("__forge_pgo_flush_{tag}");
    let flush_sig = match target {
        PgoTarget::MachO => Signature::new(&[ptr_ty], &[]),
        PgoTarget::Elf | PgoTarget::Coff => Signature::new(&[], &[]),
    };
    let flush_id = module.declare_func(&flush_name, flush_sig.clone(), Linkage::Local);
    {
        let fd = &mut module.decls.funcs[flush_id.index()];
        fd.nounwind = true;
        fd.inline = InlineHint::Never;
        fd.cold = true;
    }

    let mut func = Function::new_with_ptr(flush_name, flush_sig, module.decls.ptr_32);
    let slot_final = func.create_stack_slot(1024, 8);
    let slot_tmp = func.create_stack_slot(1024, 8);
    let slot_fname = func.create_stack_slot(64, 8);
    let slot_trailer = func.create_stack_slot(16, 8);
    let slot_chunk = (total_counters > 0).then(|| func.create_stack_slot(PGO_FLUSH_CHUNK_COUNTERS * 8, 8));

    let mut ssa = SsaState::default();
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let entry = b.create_block();
        if target == PgoTarget::MachO {
            b.func.append_block_param(entry, ptr_ty);
        }
        let check_env = b.create_block();
        let use_default = b.create_block();
        let have_out = b.create_block();
        let out_ptr_p = b.func.append_block_param(have_out, ptr_ty);
        let len_loop = b.create_block();
        let len_i_p = b.func.append_block_param(len_loop, ptr_ty);
        let len_check_cap = b.create_block();
        let len_done = b.create_block();
        let out_len_p = b.func.append_block_param(len_done, ptr_ty);
        let build_dir = b.create_block();
        let add_slash = b.create_block();
        let no_slash = b.create_block();
        let dir_finish = b.create_block();
        let pos_p = b.func.append_block_param(dir_finish, ptr_ty);
        let write_profile = b.create_block();
        let do_write = b.create_block();
        let fp_p = b.func.append_block_param(do_write, ptr_ty);
        let write_trailer = b.create_block();
        let final_h_p = b.func.append_block_param(write_trailer, Type::I64);
        let close_and_fail = b.create_block();
        let do_rename = b.create_block();
        let write_fail = b.create_block();
        let done = b.create_block();

        // entry: check FORGE_PGO_GEN_OUT
        b.switch_to_block(entry);
        let env_name_ptr = b.symbol_addr(Symbol::Data(d_env_name), 0);
        let env_call = b.call(fn_getenv, &[env_name_ptr], &getenv_rets);
        let env_ptr = b.func.first_result(env_call);
        let env_ok = b.icmp_imm(IntCC::Ne, env_ptr, 0);
        b.brif(env_ok, check_env, &[], use_default, &[]);

        b.switch_to_block(check_env);
        let first_ch = b.load(Type::I8, MemFlags::NOTRAP, env_ptr, 0);
        let non_empty = b.icmp_imm(IntCC::Ne, first_ch, 0);
        b.brif(non_empty, have_out, &[env_ptr], use_default, &[]);

        b.switch_to_block(use_default);
        let def_ptr = b.symbol_addr(Symbol::Data(d_default_out), 0);
        b.jump(have_out, &[def_ptr]);

        // have_out: strlen loop (bounded at 900 bytes to stay safely inside 1024-byte stack buffers)
        b.switch_to_block(have_out);
        let z0 = b.iconst(ptr_ty, 0);
        b.jump(len_loop, &[z0]);

        b.switch_to_block(len_loop);
        let ch_ptr = b.iadd(out_ptr_p, len_i_p);
        let ch = b.load(Type::I8, MemFlags::NOTRAP, ch_ptr, 0);
        let is_nul = b.icmp_imm(IntCC::Eq, ch, 0);
        b.brif(is_nul, len_done, &[len_i_p], len_check_cap, &[]);

        b.switch_to_block(len_check_cap);
        let next_i = b.iadd_imm(len_i_p, 1);
        let under_cap = b.icmp_imm(IntCC::Ult, next_i, 900);
        b.brif(under_cap, len_loop, &[next_i], done, &[]);

        // len_done: if len == 0 -> done; else always emit a unique file in the output directory.
        b.switch_to_block(len_done);
        let zero_len = b.icmp_imm(IntCC::Eq, out_len_p, 0);
        b.brif(zero_len, done, &[], build_dir, &[]);

        // build_dir: mkdir(out_ptr, 0755), build `<dir>/<pid>-<mod_hash>-<seq>.fprof`
        b.switch_to_block(build_dir);
        if let Some((fn_mkdir, mkdir_rets)) = &mkdir_decl {
            match target {
                PgoTarget::MachO | PgoTarget::Elf => {
                    let mode = b.iconst(Type::I32, 0o755);
                    b.call(*fn_mkdir, &[out_ptr_p, mode], mkdir_rets);
                }
                PgoTarget::Coff => {
                    b.call(*fn_mkdir, &[out_ptr_p], mkdir_rets);
                }
            }
        }
        let fp_base_d = b.stack_addr(slot_final, 0);
        let tp_base_d = b.stack_addr(slot_tmp, 0);
        b.memop(MemOpKind::Copy, fp_base_d, out_ptr_p, out_len_p);
        b.memop(MemOpKind::Copy, tp_base_d, out_ptr_p, out_len_p);
        let last_off = b.iadd_imm(out_len_p, -1);
        let last_ptr = b.iadd(out_ptr_p, last_off);
        let last_ch = b.load(Type::I8, MemFlags::NOTRAP, last_ptr, 0);
        let is_fwd = b.icmp_imm(IntCC::Eq, last_ch, i64::from(b'/'));
        let has_slash = if target == PgoTarget::Coff {
            let is_back = b.icmp_imm(IntCC::Eq, last_ch, i64::from(b'\\'));
            b.bor(is_fwd, is_back)
        } else {
            is_fwd
        };
        b.brif(has_slash, no_slash, &[], add_slash, &[]);

        b.switch_to_block(add_slash);
        let slash = b.iconst(Type::I8, i64::from(b'/'));
        let fp_sl = b.iadd(fp_base_d, out_len_p);
        let tp_sl = b.iadd(tp_base_d, out_len_p);
        b.store(MemFlags::trusted(), slash, fp_sl, 0);
        b.store(MemFlags::trusted(), slash, tp_sl, 0);
        let pos_plus1 = b.iadd_imm(out_len_p, 1);
        b.jump(dir_finish, &[pos_plus1]);

        b.switch_to_block(no_slash);
        b.jump(dir_finish, &[out_len_p]);

        b.switch_to_block(dir_finish);
        let pid_val = if let Some((fn_pid, pid_rets)) = &getpid_decl {
            let c = b.call(*fn_pid, &[], pid_rets);
            if pid_rets.is_empty() {
                b.iconst(ptr_ty, 0)
            } else {
                let raw = b.func.first_result(c);
                b.int_cast(raw, ptr_ty, false)
            }
        } else {
            b.iconst(ptr_ty, 0)
        };
        let seq_ptr = b.symbol_addr(Symbol::Data(d_seq), 0);
        let one64 = b.iconst(Type::I64, 1);
        let seq_raw = b.ins(
            InstData::AtomicRmw {
                op: AtomicRmwOp::Add,
                ty: Type::I64,
                order: AtomicOrdering::Relaxed,
                addr: seq_ptr,
                value: one64,
            },
            &[Type::I64],
        );
        let seq_val = b.int_cast(b.func.first_result(seq_raw), ptr_ty, false);

        // Format 41-byte filename `<pid8>-<mod_hash16>-<seq8>.fprof\0` into `slot_fname`.
        let fname_base = b.stack_addr(slot_fname, 0);
        let hex_ptr = b.symbol_addr(Symbol::Data(d_hex), 0);
        emit_hex8(&mut b, hex_ptr, fname_base, 0, pid_val, ptr_ty);
        let mh_ptr = b.symbol_addr(Symbol::Data(d_mod_hash), 0);
        let fname_mh = b.iadd_imm(fname_base, 8);
        let len18 = b.iconst(ptr_ty, 18);
        b.memop(MemOpKind::Copy, fname_mh, mh_ptr, len18);
        emit_hex8(&mut b, hex_ptr, fname_base, 26, seq_val, ptr_ty);
        let suf_ptr = b.symbol_addr(Symbol::Data(d_suffix), 0);
        let fname_suf = b.iadd_imm(fname_base, 34);
        let len7 = b.iconst(ptr_ty, 7);
        b.memop(MemOpKind::Copy, fname_suf, suf_ptr, len7);

        let fp_dst = b.iadd(fp_base_d, pos_p);
        let len41 = b.iconst(ptr_ty, 41);
        b.memop(MemOpKind::Copy, fp_dst, fname_base, len41);

        let tp_pref_dst = b.iadd(tp_base_d, pos_p);
        let tmpp_ptr = b.symbol_addr(Symbol::Data(d_tmp_prefix), 0);
        let len5 = b.iconst(ptr_ty, 5);
        b.memop(MemOpKind::Copy, tp_pref_dst, tmpp_ptr, len5);
        let tp_name_dst = b.iadd_imm(tp_pref_dst, 5);
        b.memop(MemOpKind::Copy, tp_name_dst, fname_base, len41);
        b.jump(write_profile, &[]);

        // write_profile: open temp file before snapshotting counters.
        b.switch_to_block(write_profile);
        let tp_open = b.stack_addr(slot_tmp, 0);
        let wb_ptr = b.symbol_addr(Symbol::Data(d_wb), 0);
        let open_call = b.call(fn_fopen, &[tp_open, wb_ptr], &fopen_rets);
        let fp = b.func.first_result(open_call);
        let fp_ok = b.icmp_imm(IntCC::Ne, fp, 0);
        b.brif(fp_ok, do_write, &[fp], done, &[]);

        // do_write: write header+metadata, then stream counters in stack-snapshotted
        // chunks so the exact bytes written to disk are the bytes folded into FNV-1a.
        b.switch_to_block(do_write);
        let meta_ptr = b.symbol_addr(Symbol::Data(meta_data), 0);
        let one_sz = b.iconst(ptr_ty, 1);
        let meta_sz = b.iconst(ptr_ty, meta_len as i64);
        let meta_call = b.call(fn_fwrite, &[meta_ptr, one_sz, meta_sz, fp_p], &fwrite_rets);
        let n_meta = b.func.first_result(meta_call);
        let ok_meta = b.icmp(IntCC::Eq, n_meta, meta_sz);
        let init_h = b.iconst(Type::I64, FNV1A_OFFSET_BASIS as i64);

        if let Some(slot_chunk) = slot_chunk {
            let chunk_loop = b.create_block();
            let off_p = b.func.append_block_param(chunk_loop, ptr_ty);
            let h_p = b.func.append_block_param(chunk_loop, Type::I64);
            let chunk_body = b.create_block();
            let snap_loop = b.create_block();
            let j_p = b.func.append_block_param(snap_loop, ptr_ty);
            let sh_p = b.func.append_block_param(snap_loop, Type::I64);
            let snap_body = b.create_block();
            let chunk_write = b.create_block();
            let chunk_h_p = b.func.append_block_param(chunk_write, Type::I64);

            let cnt_base = b.symbol_addr(Symbol::Data(counters_data), 0);
            let chunk_base = b.stack_addr(slot_chunk, 0);
            let total_c = b.iconst(ptr_ty, i64::from(total_counters));
            let chunk_cap = b.iconst(ptr_ty, i64::from(PGO_FLUSH_CHUNK_COUNTERS));
            let eight_sz = b.iconst(ptr_ty, 8);
            let three = b.iconst(ptr_ty, 3);
            let prime = b.iconst(Type::I64, FNV1A_PRIME as i64);
            let init_off = b.iconst(ptr_ty, 0);
            b.brif(ok_meta, chunk_loop, &[init_off, init_h], close_and_fail, &[]);

            b.switch_to_block(chunk_loop);
            let more_chunks = b.icmp(IntCC::Ult, off_p, total_c);
            b.brif(more_chunks, chunk_body, &[], write_trailer, &[h_p]);

            b.switch_to_block(chunk_body);
            let rem = b.isub(total_c, off_p);
            let is_full = b.icmp(IntCC::Uge, rem, chunk_cap);
            let chunk_len = b.select(is_full, chunk_cap, rem);
            let zero_j = b.iconst(ptr_ty, 0);
            b.jump(snap_loop, &[zero_j, h_p]);

            // Snapshot each live counter once into the stack chunk and fold that
            // exact value into the running FNV-1a checksum.
            b.switch_to_block(snap_loop);
            let more_j = b.icmp(IntCC::Ult, j_p, chunk_len);
            b.brif(more_j, snap_body, &[], chunk_write, &[sh_p]);

            b.switch_to_block(snap_body);
            let idx = b.iadd(off_p, j_p);
            let byte_off = b.ishl(idx, three);
            let c_ptr = b.iadd(cnt_base, byte_off);
            let c_val = b.atomic_load(Type::I64, AtomicOrdering::Relaxed, c_ptr);
            let buf_off = b.ishl(j_p, three);
            let buf_ptr = b.iadd(chunk_base, buf_off);
            b.store(MemFlags::trusted(), c_val, buf_ptr, 0);
            let xored = b.bxor(sh_p, c_val);
            let next_h = b.imul(xored, prime);
            let next_j = b.iadd_imm(j_p, 1);
            b.jump(snap_loop, &[next_j, next_h]);

            b.switch_to_block(chunk_write);
            let cnt_call = b.call(fn_fwrite, &[chunk_base, eight_sz, chunk_len, fp_p], &fwrite_rets);
            let n_cnt = b.func.first_result(cnt_call);
            let ok_cnt = b.icmp(IntCC::Eq, n_cnt, chunk_len);
            let next_off = b.iadd(off_p, chunk_len);
            b.brif(ok_cnt, chunk_loop, &[next_off, chunk_h_p], close_and_fail, &[]);
        } else {
            b.brif(ok_meta, write_trailer, &[init_h], close_and_fail, &[]);
        }

        // write_trailer: emit FNV-1a trailer + magic and close; only rename into place
        // if every fwrite succeeded AND fclose == 0.
        b.switch_to_block(write_trailer);
        let tr_base = b.stack_addr(slot_trailer, 0);
        b.store(MemFlags::trusted(), final_h_p, tr_base, 0);
        let tr_magic = b.iconst(Type::I64, FPROF_TRAILER_MAGIC as i64);
        b.store(MemFlags::trusted(), tr_magic, tr_base, 8);
        let sixteen_sz = b.iconst(ptr_ty, 16);
        let tr_call = b.call(fn_fwrite, &[tr_base, one_sz, sixteen_sz, fp_p], &fwrite_rets);
        let n_tr = b.func.first_result(tr_call);
        let ok_tr = b.icmp(IntCC::Eq, n_tr, sixteen_sz);

        let close_call = b.call(fn_fclose, &[fp_p], &fclose_rets);
        let close_res = b.func.first_result(close_call);
        let ok_close = b.icmp_imm(IntCC::Eq, close_res, 0);
        let ok_all = b.band(ok_tr, ok_close);
        b.brif(ok_all, do_rename, &[], write_fail, &[]);

        b.switch_to_block(close_and_fail);
        b.call(fn_fclose, &[fp_p], &fclose_rets);
        b.jump(write_fail, &[]);

        b.switch_to_block(do_rename);
        let tp_ren = b.stack_addr(slot_tmp, 0);
        let fp_ren = b.stack_addr(slot_final, 0);
        b.call(fn_rename, &[tp_ren, fp_ren], &rename_rets);
        b.jump(done, &[]);

        b.switch_to_block(write_fail);
        if let Some((fn_remove, remove_rets)) = &remove_decl {
            let tp_rem = b.stack_addr(slot_tmp, 0);
            b.call(*fn_remove, &[tp_rem], remove_rets);
        }
        b.jump(done, &[]);

        b.switch_to_block(done);
        b.ret(&[]);
    }
    module.define_func(flush_id, func);

    // Emit process-exit registration hook.
    match target {
        PgoTarget::MachO => {
            let Some((fn_cxa_atexit, cxa_rets)) =
                declare_libc_func(module, "__cxa_atexit", &[ptr_ty, ptr_ty, ptr_ty], Some(Type::I32))
            else {
                return;
            };
            let dso_handle = module
                .decls
                .data_by_name("__dso_handle")
                .unwrap_or_else(|| module.declare_data("__dso_handle", Linkage::Import, DataKind::ReadOnly));

            let init_name = format!("__forge_pgo_init_{tag}");
            let init_sig = Signature::new(&[], &[]);
            let init_id = module.declare_func(&init_name, init_sig.clone(), Linkage::Local);
            {
                let fd = &mut module.decls.funcs[init_id.index()];
                fd.nounwind = true;
                fd.inline = InlineHint::Never;
                fd.cold = true;
            }
            let mut init_fn = Function::new_with_ptr(init_name, init_sig, module.decls.ptr_32);
            let mut init_ssa = SsaState::default();
            {
                let mut b = FunctionBuilder::new(&mut init_fn, &mut init_ssa);
                let entry = b.create_block();
                b.switch_to_block(entry);
                let flush_addr = b.symbol_addr(Symbol::Func(flush_id), 0);
                let null_arg = b.iconst(ptr_ty, 0);
                let dso_addr = b.symbol_addr(Symbol::Data(dso_handle), 0);
                b.call(fn_cxa_atexit, &[flush_addr, null_arg, dso_addr], &cxa_rets);
                b.ret(&[]);
            }
            module.define_func(init_id, init_fn);

            let ctor_id = module.declare_data(
                &format!("__forge_pgo_ctor_{tag}"),
                Linkage::Local,
                DataKind::MachOInitFuncs,
            );
            module.decls.define_data(
                ctor_id,
                8,
                vec![0u8; 8],
                vec![DataReloc { offset: 0, target: Symbol::Func(init_id), addend: 0, rel32: false }],
            );
            module.decls.datas[ctor_id.index()].used = true;
        }
        PgoTarget::Elf => {
            let dtor_id =
                module.declare_data(&format!("__forge_pgo_dtor_{tag}"), Linkage::Local, DataKind::ReadOnly);
            module.decls.define_data(
                dtor_id,
                8,
                vec![0u8; 8],
                vec![DataReloc { offset: 0, target: Symbol::Func(flush_id), addend: 0, rel32: false }],
            );
            let dd = &mut module.decls.datas[dtor_id.index()];
            dd.used = true;
            dd.section = Some(".fini_array".to_string());
        }
        PgoTarget::Coff => {
            let Some((fn_atexit, atexit_rets)) =
                declare_libc_func(module, "atexit", &[ptr_ty], Some(Type::I32))
            else {
                return;
            };
            let init_name = format!("__forge_pgo_init_{tag}");
            let init_sig = Signature::new(&[], &[]);
            let init_id = module.declare_func(&init_name, init_sig.clone(), Linkage::Local);
            {
                let fd = &mut module.decls.funcs[init_id.index()];
                fd.nounwind = true;
                fd.inline = InlineHint::Never;
                fd.cold = true;
            }
            let mut init_fn = Function::new_with_ptr(init_name, init_sig, module.decls.ptr_32);
            let mut init_ssa = SsaState::default();
            {
                let mut b = FunctionBuilder::new(&mut init_fn, &mut init_ssa);
                let entry = b.create_block();
                b.switch_to_block(entry);
                let flush_addr = b.symbol_addr(Symbol::Func(flush_id), 0);
                b.call(fn_atexit, &[flush_addr], &atexit_rets);
                b.ret(&[]);
            }
            module.define_func(init_id, init_fn);

            let ctor_id =
                module.declare_data(&format!("__forge_pgo_ctor_{tag}"), Linkage::Local, DataKind::ReadOnly);
            module.decls.define_data(
                ctor_id,
                8,
                vec![0u8; 8],
                vec![DataReloc { offset: 0, target: Symbol::Func(init_id), addend: 0, rel32: false }],
            );
            let dd = &mut module.decls.datas[ctor_id.index()];
            dd.used = true;
            dd.section = Some(".CRT$XCU".to_string());
        }
    }
}

/// Lightweight per-function summary retained between Pass 1 and Pass 2 of
/// [`instrument_module`] (24 bytes per function instead of a full [`CfgMst`]).
#[derive(Copy, Clone)]
struct FuncInstrumentSummary {
    func_id: FuncId,
    num_blocks: u32,
    num_counters: u32,
    cfg_hash: u64,
}

fn summarize_for_instrument(id: FuncId, f: &Function) -> Option<FuncInstrumentSummary> {
    if f.layout.is_empty() {
        return None;
    }
    let cfg = Cfg::compute(f);
    let rpo = reverse_postorder(f, &cfg);
    let (num_blocks, num_counters) = CfgMst::count_with_rpo(&cfg, &rpo);
    if num_counters == 0 {
        return None;
    }
    Some(FuncInstrumentSummary {
        func_id: id,
        num_blocks,
        num_counters,
        cfg_hash: cfg_hash_with_rpo(f, &cfg, &rpo),
    })
}

fn instrument_one(
    f: &mut Function,
    counters_data: DataId,
    counter_base: u32,
    expected_counters: u32,
    atomic: bool,
) {
    if f.layout.is_empty() {
        return;
    }
    let cfg = Cfg::compute(f);
    let mst = CfgMst::build_with_cfg(f, &cfg);
    let _ = expected_counters;
    debug_assert_eq!(
        mst.num_counters, expected_counters,
        "Pass 1 counter summary must match CfgMst::build"
    );
    instrument_function_with_cfg(f, &mst, &cfg, counters_data, counter_base, atomic);
}

/// Instruments every defined function in `module` with MST edge counters and
/// emits a self-contained zero-LLVM `.fprof` exit flush routine.
pub fn instrument_module(
    module: &mut Module,
    target: PgoTarget,
    output_path: &str,
    atomic: bool,
) -> PgoInstrumentStats {
    if module.decls.ptr_32 {
        return PgoInstrumentStats::default();
    }

    // Pass 1: collect lightweight per-function summaries in parallel without
    // retaining full `CfgMst` structures across the module.
    let mut candidates: Vec<usize> = module
        .bodies
        .iter()
        .enumerate()
        .filter_map(|(i, body)| {
            let f = body.as_ref()?;
            (!f.layout.is_empty()).then_some(i)
        })
        .collect();
    if candidates.is_empty() {
        return PgoInstrumentStats::default();
    }

    let nc = candidates.len();
    let threads = forge_ir::threads::limit().min(nc / 16 + 1);
    let summaries: Vec<FuncInstrumentSummary> = if threads <= 1 {
        candidates
            .iter()
            .filter_map(|&idx| {
                let f = module.bodies[idx].as_ref().unwrap();
                summarize_for_instrument(FuncId::new(idx), f)
            })
            .collect()
    } else {
        // Largest first for load balance; re-sort by FuncId afterwards for exact determinism.
        let bodies = &module.bodies;
        candidates.sort_by_key(|&idx| Reverse(bodies[idx].as_ref().unwrap().insts.len()));
        let next = AtomicUsize::new(0);
        let collected: Mutex<Vec<FuncInstrumentSummary>> = Mutex::new(Vec::with_capacity(nc));
        forge_ir::threads::run(threads, || {
            let mut local: Vec<FuncInstrumentSummary> = Vec::new();
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= nc {
                    break;
                }
                let idx = candidates[k];
                let f = bodies[idx].as_ref().unwrap();
                if let Some(summary) = summarize_for_instrument(FuncId::new(idx), f) {
                    local.push(summary);
                }
            }
            if !local.is_empty() {
                collected.lock().unwrap().extend(local);
            }
        });
        let mut out = collected.into_inner().unwrap();
        out.sort_unstable_by_key(|s| s.func_id.0);
        out
    };
    drop(candidates);

    // Deterministic prefix sum for counter offsets and metadata records in exact FuncId order.
    let mut records: Vec<FuncMetaRecord> = Vec::with_capacity(summaries.len());
    let mut plan: Vec<(FuncId, u32, u32)> = Vec::with_capacity(summaries.len());
    let mut total_counters: u32 = 0;

    for summary in summaries {
        let Some(next_total) = total_counters.checked_add(summary.num_counters) else {
            break;
        };
        records.push(FuncMetaRecord {
            name: module.decls.func(summary.func_id).name.clone(),
            cfg_hash: summary.cfg_hash,
            num_blocks: summary.num_blocks,
            num_counters: summary.num_counters,
            counter_offset: total_counters,
        });
        plan.push((summary.func_id, total_counters, summary.num_counters));
        total_counters = next_total;
    }

    let instrumented_funcs = plan.len();
    if instrumented_funcs == 0 {
        return PgoInstrumentStats::default();
    }

    let mod_hash = compute_module_hash(&records);
    let tag = format!("{mod_hash:016x}");

    let counters_data =
        module.declare_data(&format!("__forge_pgo_counters_{tag}"), Linkage::Local, DataKind::Zeroed);
    module.decls.define_data(counters_data, 8, vec![0u8; (total_counters as usize) * 8], Vec::new());

    let meta_blob = build_meta_blob(&records, total_counters);
    drop(records);
    let meta_len = meta_blob.len();
    let meta_data = declare_local_rodata(module, &format!("__forge_pgo_meta_{tag}"), meta_blob, 8);

    // Pass 2: rebuild each function's CfgMst on the fly, instrument in place using
    // its precomputed counter_offset, and immediately drop the CfgMst.
    let mut work: Vec<(&mut Function, u32, u32)> = Vec::with_capacity(instrumented_funcs);
    {
        let mut plan_iter = plan.into_iter().peekable();
        for (i, body) in module.bodies.iter_mut().enumerate() {
            let Some(&(id, base, expected_counters)) = plan_iter.peek() else {
                break;
            };
            if id.index() == i {
                plan_iter.next();
                if let Some(f) = body.as_mut() {
                    work.push((f, base, expected_counters));
                }
            }
        }
    }

    let inst_threads = forge_ir::threads::limit().min(work.len() / 16 + 1);
    if inst_threads <= 1 {
        for (f, base, expected_counters) in work {
            instrument_one(f, counters_data, base, expected_counters, atomic);
        }
    } else {
        // Largest first for load balance across worker threads. Each function is
        // instrumented independently using its precomputed counter_offset.
        work.sort_by_key(|(f, _, _)| Reverse(f.insts.len()));
        let queue = Mutex::new(work.into_iter());
        forge_ir::threads::run(inst_threads, || {
            let mut batch: SmallVec<[(&mut Function, u32, u32); 16]> = SmallVec::new();
            loop {
                batch.clear();
                {
                    let mut q = queue.lock().unwrap();
                    if let Some(first) = q.next() {
                        let is_large = first.0.insts.len() >= 256;
                        batch.push(first);
                        if !is_large {
                            for _ in 1..16 {
                                match q.next() {
                                    Some(item) => batch.push(item),
                                    None => break,
                                }
                            }
                        }
                    }
                }
                if batch.is_empty() {
                    break;
                }
                for (f, base, expected_counters) in batch.drain(..) {
                    instrument_one(f, counters_data, base, expected_counters, atomic);
                }
            }
        });
    }

    emit_pgo_runtime(module, target, mod_hash, output_path, meta_data, meta_len, counters_data, total_counters);

    PgoInstrumentStats {
        instrumented_funcs,
        total_counters,
        mod_hash,
    }
}

// ------------------------------------------------------------------ Profile Application

fn apply_profile_one(f: &mut Function, name: &str, profile: &PgoProfile, stats: &mut PgoApplyStats) {
    stats.total += 1;
    f.pgo_entry_count = None;
    f.pgo_block_counts.clear();
    if f.layout.is_empty() || !profile.has_name(name) {
        stats.missing += 1;
        return;
    }
    let cfg = Cfg::compute(f);
    let rpo = reverse_postorder(f, &cfg);
    let hash = cfg_hash_with_rpo(f, &cfg, &rpo);
    let Some(entry) = profile.get(name, hash) else {
        stats.mismatched += 1;
        return;
    };
    if entry.counters.len() != entry.num_counters as usize {
        stats.mismatched += 1;
        return;
    }
    // With every measured edge at zero, flow conservation forces every tree
    // edge to zero too. Validate the counter shape without constructing the
    // spanning tree. A zero entry counter alone does not imply zero loop counts.
    if entry.counters.iter().all(|&c| c == 0) {
        if entry.num_counters != CfgMst::count_with_rpo(&cfg, &rpo).1 {
            stats.mismatched += 1;
            return;
        }
        f.pgo_entry_count = Some(0);
        f.pgo_block_counts.resize(f.blocks.len(), 0);
        stats.matched += 1;
        stats.cold += 1;
        return;
    }
    let dom = DomTree::compute_in_from_rpo(f, &cfg, &rpo, DomTree::default());
    drop(rpo);
    let mst = CfgMst::build_with_dom(f, &cfg, dom);
    if entry.num_counters != mst.num_counters {
        stats.mismatched += 1;
        return;
    }
    let (entry_count, mut block_counts, _) = mst.reconstruct_counts(f.blocks.len(), &entry.counters);
    for c in &mut block_counts {
        if *c == PGO_COUNT_UNKNOWN {
            *c = PGO_COUNT_MAX;
        }
    }
    f.pgo_entry_count = Some(entry_count);
    f.pgo_block_counts = block_counts;
    stats.matched += 1;
    if entry_count > 0 {
        stats.hot += 1;
    } else {
        stats.cold += 1;
    }
}

/// Matches `profile` against every defined function in `module`, reconstructing
/// and storing `pgo_entry_count` and `pgo_block_counts` on each matched `Function`.
pub fn apply_profile(module: &mut Module, profile: &PgoProfile) -> PgoApplyStats {
    let decls = &module.decls;
    let mut work: Vec<(&mut Function, &str)> = module
        .bodies
        .iter_mut()
        .enumerate()
        .filter_map(|(i, body)| body.as_deref_mut().map(|f| (f, decls.funcs[i].name.as_str())))
        .collect();
    if work.is_empty() {
        return PgoApplyStats::default();
    }
    let threads = forge_ir::threads::limit().min(work.len() / 16 + 1);
    if threads <= 1 {
        let mut stats = PgoApplyStats::default();
        for (f, name) in work {
            apply_profile_one(f, name, profile, &mut stats);
        }
        return stats;
    }
    // Largest first for load balance across worker threads; each function is
    // updated independently and per-thread stats are summed afterwards.
    work.sort_by_key(|(f, _)| Reverse(f.insts.len()));
    let queue = Mutex::new(work.into_iter());
    let total_stats = Mutex::new(PgoApplyStats::default());
    forge_ir::threads::run(threads, || {
        let mut local_stats = PgoApplyStats::default();
        let mut batch: SmallVec<[(&mut Function, &str); 16]> = SmallVec::new();
        loop {
            batch.clear();
            {
                let mut q = queue.lock().unwrap();
                if let Some(first) = q.next() {
                    let is_large = first.0.insts.len() >= 256;
                    batch.push(first);
                    if !is_large {
                        for _ in 1..16 {
                            match q.next() {
                                Some(item) => batch.push(item),
                                None => break,
                            }
                        }
                    }
                }
            }
            if batch.is_empty() {
                break;
            }
            for (f, name) in batch.drain(..) {
                apply_profile_one(f, name, profile, &mut local_stats);
            }
        }
        let mut s = total_stats.lock().unwrap();
        s.total += local_stats.total;
        s.matched += local_stats.matched;
        s.mismatched += local_stats.mismatched;
        s.missing += local_stats.missing;
        s.hot += local_stats.hot;
        s.cold += local_stats.cold;
    });
    total_stats.into_inner().unwrap()
}

// ------------------------------------------------------------------ C³/HFSort Function Layout

/// Maximum size (in estimated bytes) of a merged C³ hot cluster (256 KB).
const MAX_CLUSTER_SIZE: u64 = 256 * 1024;
/// Maximum allowed caller-cluster density degradation factor when merging a callee cluster.
const MAX_DENSITY_DEGRADATION: u128 = 8;

/// Computes C³ (Call-Chain Clustering / Ottoni & Maher HFSort) hot function ordering
/// and hot/cold section partitioning from `pgo_entry_count` and `pgo_block_counts`.
pub fn compute_c3_layout(module: &Module) -> PgoLayout {
    let n_decls = module.decls.funcs.len();
    let mut is_cold = vec![false; n_decls];

    // Functions referenced by constructors/destructors or explicit-section data
    // stay out of the cold section.
    let mut pinned_hot = vec![false; n_decls];
    for d in &module.decls.datas {
        if d.kind.is_macho_initializer() || d.section.is_some() {
            for r in &d.relocs {
                if let Symbol::Func(fid) = r.target {
                    pinned_hot[fid.index()] = true;
                }
            }
        }
    }

    let mut any_matched = false;
    let mut defined: Vec<FuncId> = Vec::new();
    for (i, body) in module.bodies.iter().enumerate() {
        if let Some(f) = body.as_ref() {
            defined.push(FuncId::new(i));
            if f.pgo_entry_count.is_some() {
                any_matched = true;
            }
        }
    }

    if !any_matched {
        return PgoLayout { order: defined, is_cold };
    }

    // Partition defined functions into Hot vs Cold.
    // Under an active matched profile, functions with `entry_count == Some(0)`
    // (and not pinned by init/fini/explicit sections) go to the Cold text section.
    let mut hot_ids: Vec<FuncId> = Vec::new();
    let mut cold_ids: Vec<FuncId> = Vec::new();
    let mut hot_slot = vec![u32::MAX; n_decls];

    for &id in &defined {
        let f = module.bodies[id.index()].as_ref().unwrap();
        let cold_by_pgo = f.pgo_entry_count == Some(0)
            || (f.pgo_entry_count.is_none() && module.decls.func(id).cold);
        if cold_by_pgo && !pinned_hot[id.index()] {
            is_cold[id.index()] = true;
            cold_ids.push(id);
        } else {
            hot_slot[id.index()] = hot_ids.len() as u32;
            hot_ids.push(id);
        }
    }

    let nh = hot_ids.len();
    if nh <= 1 {
        let mut order = hot_ids;
        order.extend(cold_ids);
        return PgoLayout { order, is_cold };
    }

    // Build weighted directed call graph over hot functions:
    // for each direct Call/Invoke to defined hot callee `g` in block `b` of caller `f`,
    // add `block_counts[b]` to edge `(f -> g)`.
    let mut incoming: Vec<FxHashMap<usize, u64>> = vec![FxHashMap::default(); nh];
    let mut total_in: Vec<u64> = vec![0; nh];

    for (caller_hi, &caller_id) in hot_ids.iter().enumerate() {
        let f = module.bodies[caller_id.index()].as_ref().unwrap();
        let fallback = f.pgo_entry_count.unwrap_or(0);
        for &b in &f.layout {
            let w = f.pgo_block_counts.get(b.index()).copied().unwrap_or(fallback);
            if w == 0 {
                continue;
            }
            for &inst in f.block_insts(b) {
                if let InstData::Call { callee, .. } = *f.inst(inst) {
                    let callee_slot = hot_slot[callee.index()];
                    if callee_slot != u32::MAX && callee_slot as usize != caller_hi {
                        let ci = callee_slot as usize;
                        let entry = incoming[ci].entry(caller_hi).or_insert(0);
                        *entry = entry.saturating_add(w);
                        total_in[ci] = total_in[ci].saturating_add(w);
                    }
                }
            }
        }
    }

    struct Cluster {
        funcs: Vec<usize>, // indices into `hot_ids`
        size: u64,
        samples: u64,
    }

    let mut clusters: Vec<Option<Cluster>> = Vec::with_capacity(nh);
    let mut cluster_of: Vec<usize> = (0..nh).collect();
    let mut samples_of: Vec<u64> = Vec::with_capacity(nh);

    for (hi, &id) in hot_ids.iter().enumerate() {
        let f = module.bodies[id.index()].as_ref().unwrap();
        let samples = f.pgo_entry_count.unwrap_or(0);
        let est_size = ((f.num_live_insts() as u64).saturating_mul(4)).max(16);
        samples_of.push(samples);
        clusters.push(Some(Cluster { funcs: vec![hi], size: est_size, samples }));
    }

    // Process hot functions in descending `entry_count` order (deterministic tie-break).
    let mut visit_order: Vec<usize> = (0..nh).collect();
    visit_order.sort_by_key(|&hi| (Reverse(samples_of[hi]), hot_ids[hi].0));

    for hi in visit_order {
        if samples_of[hi] == 0 {
            break;
        }
        let tot = total_in[hi];
        if tot == 0 {
            continue;
        }
        // Find the heaviest incoming caller with >= 10% share of incoming call weight.
        let mut best_caller: Option<(usize, u64)> = None;
        for (&caller_hi, &w) in &incoming[hi] {
            if u128::from(w) * 10 < u128::from(tot) {
                continue;
            }
            let better = match best_caller {
                None => true,
                Some((bc, bw)) => w > bw || (w == bw && hot_ids[caller_hi].0 < hot_ids[bc].0),
            };
            if better {
                best_caller = Some((caller_hi, w));
            }
        }
        let Some((caller_hi, _)) = best_caller else { continue };
        let c_pred = cluster_of[caller_hi];
        let c_cur = cluster_of[hi];
        if c_pred == c_cur {
            continue;
        }
        let (pred_size, pred_samples) = {
            let c = clusters[c_pred].as_ref().unwrap();
            (c.size, c.samples)
        };
        let (cur_size, cur_samples) = {
            let c = clusters[c_cur].as_ref().unwrap();
            (c.size, c.samples)
        };
        let new_size = pred_size.saturating_add(cur_size);
        if new_size > MAX_CLUSTER_SIZE {
            continue;
        }
        let new_samples = pred_samples.saturating_add(cur_samples);
        // Density guard: avoid merging a huge low-sample cluster into a dense caller cluster.
        // pred_density / new_density <= MAX_DENSITY_DEGRADATION
        // <=> pred_samples * new_size <= MAX_DENSITY_DEGRADATION * new_samples * pred_size
        if pred_samples > 0
            && u128::from(pred_samples) * u128::from(new_size)
                > MAX_DENSITY_DEGRADATION * u128::from(new_samples) * u128::from(pred_size)
        {
            continue;
        }

        // Merge `c_cur` immediately after `c_pred`.
        let cur_cluster = clusters[c_cur].take().unwrap();
        let pred_cluster = clusters[c_pred].as_mut().unwrap();
        for &member in &cur_cluster.funcs {
            cluster_of[member] = c_pred;
        }
        pred_cluster.funcs.extend(cur_cluster.funcs);
        pred_cluster.size = new_size;
        pred_cluster.samples = new_samples;
    }

    // Sort final hot clusters by descending density (`samples / size`),
    // with unprofiled/zero-sample hot clusters placed last in `__text`.
    let mut live_clusters: Vec<Cluster> = clusters.into_iter().flatten().collect();
    live_clusters.sort_by(|a, b| {
        let lhs = u128::from(b.samples) * u128::from(a.size);
        let rhs = u128::from(a.samples) * u128::from(b.size);
        lhs.cmp(&rhs)
            .then_with(|| b.samples.cmp(&a.samples))
            .then_with(|| hot_ids[a.funcs[0]].0.cmp(&hot_ids[b.funcs[0]].0))
    });

    let mut order = Vec::with_capacity(defined.len());
    for c in live_clusters {
        for hi in c.funcs {
            order.push(hot_ids[hi]);
        }
    }
    order.extend(cold_ids);

    PgoLayout { order, is_cold }
}

/// Applies `profile` to `module` and computes the C³/HFSort hot/cold layout.
pub fn apply_and_order(module: &mut Module, profile: &PgoProfile) -> (PgoApplyStats, PgoLayout) {
    let stats = apply_profile(module, profile);
    let layout = compute_c3_layout(module);
    (stats, layout)
}

// ------------------------------------------------------------------ Block Count Propagation

/// Sentinel value in `Function::pgo_block_counts` for a newly synthesized block
/// whose execution count has not been interpolated from its CFG neighbors yet.
pub const PGO_COUNT_UNKNOWN: u64 = u64::MAX;
/// Maximum valid reconstructed block count (reserves [`PGO_COUNT_UNKNOWN`]).
pub const PGO_COUNT_MAX: u64 = u64::MAX - 1;
/// How often a loop repeats each time it is entered, when nothing counted it:
/// what the register allocator takes for every loop without a profile
/// (`RegAllocator::find_loops` in forge-codegen).
const UNCOUNTED_LOOP_TURNS: u64 = 4;

/// Returns true if `f` has valid PGO block counts for a hot (executed) function.
#[inline]
pub fn has_hot_pgo(f: &Function) -> bool {
    f.pgo_entry_count.is_some_and(|c| c > 0) && !f.pgo_block_counts.is_empty()
}

/// What a block that runs `c` times sends along each of its edges `to` the
/// blocks without a count in `known`, the counts of the profile. A block with
/// a known count takes all of it if this edge is its only way in, and at most
/// that if not (so a panic that never ran takes nothing from the checks that
/// share it). The other edges share the rest evenly. (Every predecessor's
/// whole count would double a chain of new diamonds at each join: inlined
/// code without a profile of its own got counts many times its caller's.)
/// Known counts that take more than `c` are stale, and `c` is shared evenly
/// among all edges instead.
///
/// The share is rounded up: a count of 0 says that a block never runs, which
/// only the profile knows. So known counts that take all of `c` leave 0 only
/// if they and `c` (of the given `trust`) are exact. Also returns how far the
/// share can be trusted.
fn edge_share(f: &Function, known: &[u64], cfg: &Cfg, c: u64, mut trust: PgoTrust, to: impl Iterator<Item = Block>) -> (u64, PgoTrust) {
    let (mut edges, mut open, mut taken) = (0u64, 0u64, 0u64);
    let mut limits: SmallVec<[u64; 8]> = SmallVec::new();
    for s in to {
        edges += 1;
        match known[s.index()] {
            PGO_COUNT_UNKNOWN => open += 1,
            0 => {}
            k if cfg.preds(s).len() == 1 => {
                taken = taken.saturating_add(k);
                trust = trust.max(f.blocks[s.index()].pgo_trust);
            }
            k => {
                open += 1;
                limits.push(k);
            }
        }
    }
    let Some(mut rest) = c.checked_sub(taken) else {
        return (c.div_ceil(edges), PgoTrust::Guess);
    };
    let least = u64::from(c > 0 && trust != PgoTrust::Exact);
    if open > 1 {
        trust = PgoTrust::Guess;
    }
    limits.sort_unstable();
    for k in limits {
        if k >= rest.div_ceil(open) {
            break;
        }
        rest -= k;
        open -= 1;
    }
    (rest.div_ceil(open).max(least), trust)
}

/// Interpolates execution counts for newly created blocks (`b.index() >= pgo_block_counts.len()`
/// or equal to [`PGO_COUNT_UNKNOWN`]) from their CFG neighbors using Kirchhoff's
/// `min(sum_preds, sum_succs)` bound (a predecessor with several successors counting
/// for its share, see [`edge_share`]), without overwriting any existing count
/// (including genuine profiled `0` counts). An existing count that is a
/// [`PgoTrust::Guess`] stays, but is no more known than those of the new blocks.
/// Nothing says how often a new loop repeats, unless the pass that made it left a
/// guess in its header: it gets [`UNCOUNTED_LOOP_TURNS`] for each time it is entered.
/// All of its count reaches the edges that stay in the loop, and what entered it the
/// edges that leave. No block gets more than its immediate dominator, which runs
/// before it. Unknown blocks marked cold are assigned `0` before propagation. Any
/// blocks still unknown afterwards, such as unreachable or disconnected newly created
/// loops, fall back to the function entry count clamped to [`PGO_COUNT_MAX`].
pub fn repair_block_counts(f: &mut Function) {
    if f.pgo_entry_count.is_none() || f.pgo_block_counts.is_empty() || f.layout.is_empty() {
        return;
    }
    let nb = f.blocks.len();
    let needs_grow = f.pgo_block_counts.len() < nb;
    let has_unknown = needs_grow || f.pgo_block_counts.contains(&PGO_COUNT_UNKNOWN);
    if !has_unknown {
        return;
    }
    if needs_grow {
        f.pgo_block_counts.resize(nb, PGO_COUNT_UNKNOWN);
    }
    let cfg = Cfg::compute(f);
    let entry = f.entry_block().unwrap();
    if f.pgo_block_counts[entry.index()] == PGO_COUNT_UNKNOWN {
        f.pgo_block_counts[entry.index()] = f.pgo_entry_count.unwrap_or(0).min(PGO_COUNT_MAX);
    }

    // Statically cold newly-created blocks get count 0 immediately.
    for &b in &f.layout {
        let bi = b.index();
        if f.pgo_block_counts[bi] == PGO_COUNT_UNKNOWN && f.blocks[bi].cold {
            f.pgo_block_counts[bi] = 0;
        }
    }

    let mut known = f.pgo_block_counts.clone();
    for (k, b) in known.iter_mut().zip(&f.blocks) {
        if *k != 0 && b.pgo_trust == PgoTrust::Guess {
            *k = PGO_COUNT_UNKNOWN;
        }
    }

    // Iterate to fill chains of newly synthesized blocks from known predecessors & successors:
    // 1. Strict pass: resolve blocks whose predecessors are ALL known so a cold predecessor
    //    cannot prematurely assign `0` before a hot unknown predecessor has been resolved.
    // 2. Partial non-zero pass: resolve remaining cyclic blocks (e.g. newly synthesized hot
    //    loops with unknown backedges) from any known non-zero predecessor.
    // 3. Partial fallback pass: resolve remaining cyclic cold / disconnected blocks from
    //    partial zero predecessors or all-known successors.
    //
    // Walk in reverse post-order, not layout order: every predecessor but a back
    // edge comes first, so a chain resolves in one sweep however the layout orders
    // it. In layout order a chain placed behind its known head resolves one block
    // per round; past the round cap the blocks still unknown are connected, not
    // disconnected, and got the fallback (or a partial-predecessor underestimate).
    // Unreachable blocks are not in the RPO and keep their layout order after it.
    let mut order = reverse_postorder(f, &cfg);
    let dt = DomTree::compute_in_from_rpo(f, &cfg, &order, DomTree::default());
    let li = LoopInfo::compute(f, &cfg, &dt);
    // The loops the profile has no iterations of, neither in the header nor
    // in a block that goes back to it.
    let is_new = |b: Block| known[b.index()] == PGO_COUNT_UNKNOWN;
    let new_loops: Vec<bool> = li
        .loops
        .iter()
        .map(|l| is_new(l.header) && cfg.preds(l.header).iter().all(|&p| is_new(p) || !dt.dominates(l.header, p)))
        .collect();
    let new_loop = |b: Block| li.block_loop[b.index()].filter(|&l| new_loops[l as usize]);
    let in_loop = |l: u32, b: Block| {
        std::iter::successors(li.block_loop[b.index()], |&k| li.loops[k as usize].parent).any(|k| k == l)
    };
    {
        let mut listed = vec![false; nb];
        for &b in &order {
            listed[b.index()] = true;
        }
        for &b in &f.layout {
            if !listed[b.index()] {
                listed[b.index()] = true;
                order.push(b);
            }
        }
    }
    // The counts in a new loop have its turns: to know how often control gets
    // from `d` to `b`, look before the outermost new loop that `b` is not in.
    let mut before = vec![None; li.loops.len()];
    let before_loops = |before: &[Option<Block>], d: Block, b: Block| {
        std::iter::successors(li.block_loop[d.index()], |&l| li.loops[l as usize].parent)
            .take_while(|&l| !in_loop(l, b))
            .filter(|&l| new_loops[l as usize])
            .last()
            .and_then(|l| before[l as usize])
            .unwrap_or(d)
    };
    for &h in &order {
        if let Some(l) = new_loop(h).filter(|&l| li.loops[l as usize].header == h) {
            before[l as usize] = dt.idom(h).map(|d| before_loops(&before, d, h));
        }
    }
    // The share of the edges of a block that leave its new loop (or that are
    // not in one), and of those that stay in it. It is the same for all of them.
    let mut shares = vec![[(PGO_COUNT_UNKNOWN, PgoTrust::Exact); 2]; nb];
    let max_iters = f.layout.len().clamp(8, 64);
    let mut propagate = |f: &mut Function, allow_partial_nonzero: bool, allow_partial_any: bool| {
        for _ in 0..max_iters {
            let mut progress = false;
            let mut remaining = false;
            for &b in &order {
                let bi = b.index();
                if f.pgo_block_counts[bi] != PGO_COUNT_UNKNOWN {
                    continue;
                }
                let header_of = li.block_loop[bi].filter(|&l| li.loops[l as usize].header == b);
                let new_header_of = header_of.filter(|&l| new_loops[l as usize]);
                let turns = if new_header_of.is_some() { UNCOUNTED_LOOP_TURNS } else { 1 };
                let preds = cfg.preds(b);
                let succs = cfg.succs(b);
                let (mut pred_sum, mut trust) = (0u64, PgoTrust::Exact);
                let mut pred_any = false;
                let mut pred_all = !preds.is_empty();
                // The turns of a new loop stand for the ways back to its header.
                for &p in preds.iter().filter(|&&p| new_header_of.is_none_or(|l| !in_loop(l, p))) {
                    let c = f.pgo_block_counts[p.index()];
                    if c != PGO_COUNT_UNKNOWN {
                        let l = new_loop(p);
                        let stays = |s: Block| l.is_some_and(|l| in_loop(l, s));
                        let share = &mut shares[p.index()][usize::from(stays(b))];
                        if share.0 == PGO_COUNT_UNKNOWN {
                            let to = cfg.succs(p).iter().copied().filter(|&s| stays(s) == stays(b));
                            // The turns of a new loop are not counted: known
                            // counts that take all of `c` are no proof of a 0.
                            let of_c = if l.is_some() { PgoTrust::Guess } else { f.blocks[p.index()].pgo_trust };
                            *share = edge_share(f, &known, &cfg, c, of_c, to);
                        }
                        let most = f.pgo_block_counts[before_loops(&before, p, b).index()].max(1);
                        pred_sum = pred_sum.saturating_add(share.0.min(most)).min(PGO_COUNT_MAX);
                        trust = trust.max(share.1);
                        pred_any = true;
                    } else {
                        pred_all = false;
                    }
                }
                pred_sum = pred_sum.saturating_mul(turns).min(PGO_COUNT_MAX);
                let pred_bound = if pred_all
                    || (pred_any && ((allow_partial_nonzero && pred_sum > 0) || allow_partial_any))
                {
                    Some(pred_sum)
                } else {
                    None
                };
                let succ_bound = if succs.is_empty() {
                    None
                } else {
                    let mut sum = 0u64;
                    let mut all = true;
                    for &s in succs {
                        let c = f.pgo_block_counts[s.index()];
                        if c != PGO_COUNT_UNKNOWN {
                            sum = sum.saturating_add(c).min(PGO_COUNT_MAX);
                        } else {
                            all = false;
                        }
                    }
                    if all { Some(sum) } else { None }
                };
                let est = match (pred_bound, succ_bound) {
                    (Some(p), Some(s)) => Some(p.min(s)),
                    (Some(p), None) => Some(p),
                    (None, Some(s)) if allow_partial_any => Some(s),
                    _ => None,
                };
                if let Some(mut v) = est {
                    // Iterations the profile counted are not in the dominator's count.
                    if let Some(d) = dt.idom(b).filter(|_| header_of.is_none() || new_header_of.is_some()) {
                        v = v.min(f.pgo_block_counts[before_loops(&before, d, b).index()].max(1).saturating_mul(turns));
                    }
                    f.pgo_block_counts[bi] = v.min(PGO_COUNT_MAX);
                    let sure = pred_all && v == pred_sum && new_header_of.is_none();
                    f.blocks[bi].pgo_trust = if sure { trust } else { PgoTrust::Guess };
                    progress = true;
                } else {
                    remaining = true;
                }
            }
            if !remaining || !progress {
                break;
            }
        }
    };
    propagate(f, false, false);
    propagate(f, true, false);
    propagate(f, true, true);
    // Any still-unknown block (e.g., unreachable or disconnected newly-created loop) falls back cleanly.
    let fallback = f.pgo_entry_count.unwrap_or(0).min(PGO_COUNT_MAX);
    for (c, b) in f.pgo_block_counts.iter_mut().zip(&mut f.blocks) {
        if *c == PGO_COUNT_UNKNOWN {
            *c = fallback;
            b.pgo_trust = PgoTrust::Guess;
        }
    }
}

// ------------------------------------------------------------------ B3.3: PGO Hot-Case Switch Peeling

/// Minimum switch executions required before peeling dominant cases.
const MIN_SWITCH_PEEL_COUNT: u64 = 64;

/// Per-function optimization pass: peels one or two dominant contiguous case
/// ranges of a hot multi-way `Switch` into direct compare-and-branch checks
/// ahead of the jump table / binary search. Skips `OptSize::Size` (`-Os`) and
/// `OptSize::MinSize` (`-Oz`) functions to match `SIZE_SKIPPED`. Selection uses
/// execution-count lower bounds: a primary range needs 60% of the switch count,
/// then a second needs 32 executions and 50% of the remainder. Alternatively,
/// two ranges without a 60% primary need 60% combined and at least 25% / 20%
/// individually.
pub fn peel_hot_switches(f: &mut Function, _cx: &crate::PassCtx) -> bool {
    peel_hot_switches_func(f)
}

pub fn peel_hot_switches_func(f: &mut Function) -> bool {
    if !has_hot_pgo(f) || f.opt_size != OptSize::None || f.layout.len() < 2 {
        return false;
    }
    repair_block_counts(f);
    let cfg = Cfg::compute(f);
    let mut changed = false;

    for b in f.layout.clone() {
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Switch { arg, table } = *f.inst(t) else { continue };
        let sw_count = f.pgo_block_counts.get(b.index()).copied().unwrap_or(0);
        if sw_count < MIN_SWITCH_PEEL_COUNT {
            continue;
        }
        let arg = f.resolve(arg);
        let ty = f.value_type(arg);
        if !ty.is_int() || ty.bits() > 64 {
            continue;
        }
        let ty_mask = ty.mask();
        let sw = f.switches[table.index()].clone();
        // Small switches (< 4 cases) already lower to direct compare chains.
        if sw.cases.len() < 4 {
            continue;
        }

        // Deduplicate keys preserving Forge IR semantics (first key wins), and
        // skip keys outside `ty`'s bit-width or redirecting to `default`.
        let same_call = |f: &Function, a: &BlockCall, c: &BlockCall| {
            a.block == c.block && f.list(a.args) == f.list(c.args)
        };
        let mut seen_keys: rustc_hash::FxHashSet<u64> = rustc_hash::FxHashSet::default();
        let mut unique_cases: SmallVec<[(u64, BlockCall); 16]> = SmallVec::new();
        for &(k, bc) in &sw.cases {
            if k > ty_mask {
                continue;
            }
            if seen_keys.insert(k) {
                unique_cases.push((k, bc));
            }
        }
        if unique_cases.len() < 4 {
            continue;
        }

        // Group non-default keys by destination block.
        let mut by_block: FxHashMap<Block, (SmallVec<[u64; 4]>, BlockCall, bool)> = FxHashMap::default();
        for &(k, bc) in &unique_cases {
            if bc.block == sw.default.block {
                continue;
            }
            let entry = by_block.entry(bc.block).or_insert_with(|| (SmallVec::new(), bc, true));
            if !same_call(f, &entry.1, &bc) {
                entry.2 = false;
            }
            entry.0.push(k);
        }

        #[derive(Clone)]
        struct PeelCand {
            lo: u64,
            hi: u64,
            dest: BlockCall,
            count: u64,
        }

        let mut cands: SmallVec<[PeelCand; 8]> = SmallVec::new();
        for (target_blk, (mut keys, dest, uniform_args)) in by_block {
            if !uniform_args || keys.is_empty() {
                continue;
            }
            keys.sort_unstable();
            let lo = keys[0];
            let hi = *keys.last().unwrap();
            // Only peel a single key or a contiguous key range `[lo..=hi]`.
            // Use `hi - lo != keys.len() - 1` to avoid `u64` overflow when `lo == 0 && hi == u64::MAX`.
            if hi - lo != (keys.len() as u64) - 1 {
                continue;
            }
            let target_cnt = f.pgo_block_counts.get(target_blk.index()).copied().unwrap_or(0);
            if target_cnt == 0 {
                continue;
            }
            // Compute a sound lower bound on flow from `b -> target_blk` by
            // subtracting execution counts of all other predecessors of `target_blk`.
            let mut other_pred_flow = 0u64;
            for &p in cfg.preds(target_blk) {
                if p != b {
                    let pc = f.pgo_block_counts.get(p.index()).copied().unwrap_or(0);
                    other_pred_flow = other_pred_flow.saturating_add(pc);
                }
            }
            let edge_lb = target_cnt.saturating_sub(other_pred_flow).min(sw_count);
            if edge_lb > 0 {
                cands.push(PeelCand { lo, hi, dest, count: edge_lb });
            }
        }
        if cands.is_empty() {
            continue;
        }
        cands.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.lo.cmp(&b.lo)));

        // Decide whether to peel top 1 or top 2 cases:
        // - Top 1 alone >= 60% of executions: peel top 1, plus top 2 if top 2 >= 50% of remainder & >= 32.
        // - Otherwise, top 1 + top 2 >= 60% with top 1 >= 25% and top 2 >= 20%: peel both.
        let mut to_peel: SmallVec<[PeelCand; 2]> = SmallVec::new();
        let c1 = cands[0].count;
        if u128::from(c1) * 100 >= u128::from(sw_count) * 60 {
            to_peel.push(cands[0].clone());
            if cands.len() >= 2 {
                let rem = sw_count.saturating_sub(c1);
                let c2 = cands[1].count;
                if rem > 0 && c2 >= 32 && u128::from(c2) * 100 >= u128::from(rem) * 50 {
                    to_peel.push(cands[1].clone());
                }
            }
        } else if cands.len() >= 2 {
            let c2 = cands[1].count;
            let sum = c1.saturating_add(c2);
            if u128::from(sum) * 100 >= u128::from(sw_count) * 60
                && u128::from(c1) * 100 >= u128::from(sw_count) * 25
                && u128::from(c2) * 100 >= u128::from(sw_count) * 20
            {
                to_peel.push(cands[0].clone());
                to_peel.push(cands[1].clone());
            }
        }
        if to_peel.is_empty() {
            continue;
        }

        // Build remaining switch cases after removing peeled keys.
        let mut rem_cases: Vec<(u64, BlockCall)> = unique_cases
            .into_iter()
            .filter(|&(k, _)| !to_peel.iter().any(|p| k >= p.lo && k <= p.hi))
            .collect();
        // Ensure we don't leave a trivial duplicate of peeled work if all cases were peeled.
        rem_cases.retain(|&(_, bc)| !same_call(f, &bc, &sw.default));

        // Emit direct compare-and-branch checks in `b` (and a second check block if peeling 2 cases),
        // falling through to `rem_blk` containing the remaining `Switch` (or `Jump` to default).
        let mut cur_blk = b;
        let mut cur_count = sw_count;
        let mut rem_blk = b;
        for (idx, cand) in to_peel.iter().enumerate() {
            let next_blk = f.create_block();
            f.blocks[next_blk.index()].cold = f.blocks[b.index()].cold;
            let next_count = cur_count.saturating_sub(cand.count);
            if f.pgo_block_counts.len() <= next_blk.index() {
                f.pgo_block_counts.resize(next_blk.index() + 1, 0);
            }
            f.pgo_block_counts[next_blk.index()] = next_count;
            let insert_at = f.layout.iter().position(|&x| x == cur_blk).unwrap() + 1;
            f.layout.insert(insert_at, next_blk);

            let mut seq: SmallVec<[Inst; 5]> = SmallVec::new();
            let cond = if cand.lo == cand.hi {
                let (k_inst, k_val) = crate::util::make_const(f, ty, cand.lo as u128).unwrap();
                let cmp_inst = f.make_inst(InstData::Icmp { cc: IntCC::Eq, args: [arg, k_val] }, &[Type::I8]);
                seq.push(k_inst);
                seq.push(cmp_inst);
                f.first_result(cmp_inst)
            } else {
                let shifted = if cand.lo == 0 {
                    arg
                } else {
                    let (lo_inst, lo_val) = crate::util::make_const(f, ty, cand.lo as u128).unwrap();
                    let sub_inst = f.make_inst(InstData::Binary { op: BinaryOp::Isub, args: [arg, lo_val] }, &[ty]);
                    seq.push(lo_inst);
                    seq.push(sub_inst);
                    f.first_result(sub_inst)
                };
                let (span_inst, span_val) = crate::util::make_const(f, ty, (cand.hi - cand.lo) as u128).unwrap();
                let cmp_inst = f.make_inst(InstData::Icmp { cc: IntCC::Ule, args: [shifted, span_val] }, &[Type::I8]);
                seq.push(span_inst);
                seq.push(cmp_inst);
                f.first_result(cmp_inst)
            };

            let hit_args: SmallVec<[Value; 4]> = f.list(cand.dest.args).iter().copied().collect();
            let hit = f.block_call(cand.dest.block, &hit_args);
            let miss = f.block_call(next_blk, &[]);
            let br = f.make_inst(InstData::Brif { cond, then_dest: hit, else_dest: miss }, &[]);
            seq.push(br);

            if idx == 0 {
                let pos = f.blocks[cur_blk.index()].insts.len() - 1;
                f.blocks[cur_blk.index()].insts.splice(pos..pos + 1, seq);
            } else {
                for inst in seq {
                    f.append_inst(cur_blk, inst);
                }
            }
            cur_blk = next_blk;
            cur_count = next_count;
            rem_blk = next_blk;
        }

        // Populate `rem_blk` with the remaining switch (or jump to default if empty).
        let rem_term = if rem_cases.is_empty() {
            let dargs: SmallVec<[Value; 4]> = f.list(sw.default.args).iter().copied().collect();
            let dest = f.block_call(sw.default.block, &dargs);
            f.make_inst(InstData::Jump { dest }, &[])
        } else {
            let new_table = f.create_switch(SwitchData { cases: rem_cases, default: sw.default });
            f.make_inst(InstData::Switch { arg, table: new_table }, &[])
        };
        f.append_inst(rem_blk, rem_term);
        changed = true;
    }

    changed
}

// ------------------------------------------------------------------ Tests

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    /// Helper: simulate an execution trace over RPO blocks (sequence of block indices
    /// visited in a single call, or multiple calls) and verify Kirchhoff reconstruction
    /// recovers the EXACT execution count of every block and edge!
    fn verify_kirchhoff_traces(ir: &str, traces: &[&[usize]]) {
        let m = parse_module(ir).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mst = CfgMst::build(f);

        // Compute ground-truth block & edge counts from traces.
        let mut expected_blocks = vec![0u64; f.blocks.len()];
        let mut expected_edges = vec![0u64; mst.edges.len()];
        let mut counters = vec![0u64; mst.num_counters as usize];

        let find_edge = |src: usize, dst: usize| -> usize {
            mst.edges
                .iter()
                .position(|e| e.src == src && e.dst == dst)
                .unwrap_or_else(|| panic!("missing edge {src} -> {dst} in MST graph"))
        };

        for trace in traces {
            assert!(!trace.is_empty());
            let entry_blk = f.layout[trace[0]];
            let entry_rpo = mst.rpo_idx[entry_blk.index()] as usize;
            assert_eq!(entry_rpo, 0, "trace must start at entry block");
            let e0 = find_edge(mst.v_root, 0);
            expected_edges[e0] += 1;
            if let Some(ci) = mst.edges[e0].counter_idx {
                counters[ci as usize] += 1;
            }
            for (k, &layout_idx) in trace.iter().enumerate() {
                let blk = f.layout[layout_idx];
                expected_blocks[blk.index()] += 1;
                let u = mst.rpo_idx[blk.index()] as usize;
                let next_v = if k + 1 < trace.len() {
                    mst.rpo_idx[f.layout[trace[k + 1]].index()] as usize
                } else {
                    mst.v_root
                };
                let ei = find_edge(u, next_v);
                expected_edges[ei] += 1;
                if let Some(ci) = mst.edges[ei].counter_idx {
                    counters[ci as usize] += 1;
                }
            }
        }

        let (entry_count, block_counts, edge_counts) = mst.reconstruct_counts(f.blocks.len(), &counters);
        assert_eq!(entry_count, traces.len() as u64, "entry_count mismatch");
        assert_eq!(block_counts, expected_blocks, "block_counts mismatch");
        assert_eq!(edge_counts, expected_edges, "edge_counts mismatch");
    }

    #[test]
    fn kirchhoff_single_block() {
        let ir = r#"
func @single(i32) -> i32 export {
block0(v0: i32):
  return v0
}
"#;
        verify_kirchhoff_traces(ir, &[&[0], &[0], &[0]]);
        let m = parse_module(ir).unwrap();
        let mst = CfgMst::build(m.defined_funcs().next().unwrap().1);
        assert_eq!(mst.num_counters, 1);
    }

    #[test]
    fn kirchhoff_diamond() {
        let ir = r#"
func @diamond(i32) -> i32 export {
block0(v0: i32):
  brif v0, block1, block2
block1:
  v1 = iconst.i32 10
  jump block3(v1)
block2:
  v2 = iconst.i32 20
  jump block3(v2)
block3(v3: i32):
  return v3
}
"#;
        verify_kirchhoff_traces(ir, &[&[0, 1, 3], &[0, 1, 3], &[0, 2, 3]]);
        let m = parse_module(ir).unwrap();
        let mst = CfgMst::build(m.defined_funcs().next().unwrap().1);
        assert_eq!(mst.num_counters, 2);
    }

    #[test]
    fn kirchhoff_simple_and_nested_loops() {
        let ir = r#"
func @nested(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  jump block1(v0)
block1(i: i32):
  c1 = icmp sgt i, v1
  brif c1, block2, block5
block2:
  jump block3(v1)
block3(j: i32):
  c2 = icmp sgt j, v0
  brif c2, block4, block6
block4:
  j1 = iadd j, v1
  jump block3(j1)
block5:
  return v0
block6:
  i1 = iadd i, v0
  jump block1(i1)
}
"#;
        verify_kirchhoff_traces(
            ir,
            &[
                &[0, 1, 2, 3, 4, 3, 4, 3, 6, 1, 2, 3, 6, 1, 5],
                &[0, 1, 5],
            ],
        );
    }

    #[test]
    fn kirchhoff_switch_and_early_returns() {
        let ir = r#"
func @sw(i32) -> i32 export {
block0(v0: i32):
  switch v0, block4 [0: block1, 1: block2, 2: block3]
block1:
  v1 = iconst.i32 1
  return v1
block2:
  v2 = iconst.i32 2
  jump block4
block3:
  trap 0
block4:
  v4 = iconst.i32 4
  return v4
}
"#;
        verify_kirchhoff_traces(ir, &[&[0, 1], &[0, 2, 4], &[0, 2, 4], &[0, 4], &[0, 3]]);
    }

    #[test]
    fn kirchhoff_invoke_and_unwind() {
        let ir = r#"
decl @may_throw() import
func @with_invoke() -> i32 export {
block0:
  call @may_throw()
  invoke block1, unwind block2
block1:
  v1 = iconst.i32 1
  return v1
block2:
  lp = landingpad
  v2 = iconst.i32 2
  return v2
}
"#;
        verify_kirchhoff_traces(ir, &[&[0, 1], &[0, 1], &[0, 1], &[0, 2]]);
    }

    #[test]
    fn kirchhoff_self_loop_on_entry() {
        let ir = r#"
func @entry_loop(i32) -> i32 export {
block0(v0: i32):
  brif v0, block0(v0), block1
block1:
  return v0
}
"#;
        verify_kirchhoff_traces(ir, &[&[0, 0, 0, 1], &[0, 1]]);
    }

    #[test]
    fn instrument_module_verifies_with_critical_edges_and_invoke() {
        let ir = r#"
decl @may_throw() import
func @critical(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  brif v0, block1(v0), block2(v1)
block1(x: i32):
  brif v1, block2(x), block3(x)
block2(y: i32):
  call @may_throw()
  invoke block3(y), unwind block4
block3(z: i32):
  return z
block4:
  lp = landingpad
  z0 = iconst.i32 0
  return z0
}
"#;
        for target in [PgoTarget::MachO, PgoTarget::Elf, PgoTarget::Coff] {
            for atomic in [false, true] {
                let mut m = parse_module(ir).unwrap();
                m.decls.unwind = true;
                for body in m.bodies.iter_mut().flatten() {
                    forge_ir::unwind::split_unwind_edges(body);
                }
                let stats = instrument_module(&mut m, target, "/tmp/pgo-test", atomic);
                assert_eq!(stats.instrumented_funcs, 1);
                assert!(stats.total_counters >= 2);
                verify_module(&m).unwrap_or_else(|e| panic!("{target:?} atomic={atomic}: {e}"));
            }
        }
    }

    #[test]
    fn c3_hfsort_clusters_hot_caller_and_callee_and_separates_cold() {
        let ir = r#"
func @cold_a() -> i32 export {
block0:
  v0 = iconst.i32 0
  return v0
}
func @hot_callee() -> i32 local {
block0:
  v0 = iconst.i32 1
  return v0
}
func @warm_standalone() -> i32 export {
block0:
  v0 = iconst.i32 2
  return v0
}
func @hot_caller() -> i32 export {
block0:
  v0 = call @hot_callee()
  return v0
}
func @cold_b() -> i32 export {
block0:
  v0 = iconst.i32 3
  return v0
}
"#;
        let mut m = parse_module(ir).unwrap();
        let id = |name: &str| m.decls.func_by_name(name).unwrap();
        let (cold_a, hot_callee, warm, hot_caller, cold_b) = (
            id("cold_a"),
            id("hot_callee"),
            id("warm_standalone"),
            id("hot_caller"),
            id("cold_b"),
        );

        let set_count = |m: &mut Module, fid: FuncId, c: u64| {
            let f = m.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(c);
            f.pgo_block_counts = vec![c; f.blocks.len()];
        };
        set_count(&mut m, cold_a, 0);
        set_count(&mut m, hot_callee, 10_000);
        set_count(&mut m, warm, 50);
        set_count(&mut m, hot_caller, 10_000);
        set_count(&mut m, cold_b, 0);

        let layout = compute_c3_layout(&m);
        assert!(layout.is_cold[cold_a.index()]);
        assert!(layout.is_cold[cold_b.index()]);
        assert!(!layout.is_cold[hot_caller.index()]);
        assert!(!layout.is_cold[hot_callee.index()]);
        assert!(!layout.is_cold[warm.index()]);

        // Hot caller + hot callee must be clustered adjacent and precede warm & cold functions!
        let pos = |fid: FuncId| layout.order.iter().position(|&x| x == fid).unwrap();
        assert_eq!(pos(hot_caller), 0);
        assert_eq!(pos(hot_callee), 1);
        assert_eq!(pos(warm), 2);
        assert!(pos(cold_a) >= 3);
        assert!(pos(cold_b) >= 3);
    }

    #[test]
    fn apply_profile_zero_counts_match_full_reconstruction() {
        let m = parse_module(r#"
func @parallel(i32) -> i32 export {
block0(tag: i32):
  switch tag, block2 [0: block1, 1: block1]
block1:
  return tag
block2:
  return tag
block3:
  dead = iconst.i32 99
  return dead
}
func @forever() export {
block0:
  jump block1
block1:
  jump block1
}
"#).unwrap();
        for (_, original) in m.defined_funcs() {
            let mut f = original.clone();
            let mst = CfgMst::build(&f);
            assert!(mst.num_counters > 1);
            let n = mst.num_counters;
            let hash = forge_ir::pgo::cfg_hash(&f);
            let profile = |cfg_hash, num_counters, counters| {
                PgoProfile::from_entries(vec![forge_ir::pgo::FuncProfile {
                    name: "f".into(),
                    cfg_hash,
                    num_blocks: mst.rpo.len() as u32,
                    num_counters,
                    counters,
                }])
            };

            // Apply a partial trace first, then overwrite it with a cold profile.
            let zeros = vec![0; n as usize];
            let mut partial = zeros.clone();
            partial[n as usize - 1] = 7;
            for counters in [partial, zeros.clone()] {
                let (entry, blocks, _) = mst.reconstruct_counts(f.blocks.len(), &counters);
                let mut stats = PgoApplyStats::default();
                apply_profile_one(&mut f, "f", &profile(hash, n, counters), &mut stats);
                assert_eq!(stats, PgoApplyStats { total: 1, matched: 1, cold: 1, ..Default::default() });
                assert_eq!(f.pgo_entry_count, Some(entry));
                assert_eq!(f.pgo_block_counts, blocks);
            }

            for wrong in [
                profile(hash ^ 1, n, zeros.clone()),
                profile(hash, n, vec![0; n as usize - 1]),
                profile(hash, n - 1, vec![0; n as usize - 1]),
            ] {
                let mut stats = PgoApplyStats::default();
                apply_profile_one(&mut f, "f", &wrong, &mut stats);
                assert_eq!(stats, PgoApplyStats { total: 1, mismatched: 1, ..Default::default() });
                assert_eq!(f.pgo_entry_count, None);
                assert!(f.pgo_block_counts.is_empty());
            }
        }
    }

    #[test]
    fn apply_profile_skips_cfg_hash_mismatch() {
        let ir = r#"
func @f(i32) -> i32 export {
block0(v0: i32):
  return v0
}
"#;
        let mut m = parse_module(ir).unwrap();
        let wrong = PgoProfile::from_entries(vec![forge_ir::pgo::FuncProfile {
            name: "f".into(),
            cfg_hash: 0x1234_5678,
            num_blocks: 1,
            num_counters: 1,
            counters: vec![99],
        }]);
        let stats = apply_profile(&mut m, &wrong);
        assert_eq!(stats.total, 1);
        assert_eq!(stats.matched, 0);
        assert_eq!(stats.mismatched, 1);
        assert_eq!(m.defined_funcs().next().unwrap().1.pgo_entry_count, None);
    }

    #[test]
    fn pgo_switch_peel_dominant_cases_preserves_semantics_and_counts() {
        let ir = r#"
func @dispatch(i32) -> i32 export {
block0(tag: i32):
  switch tag, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]
block1:
  v1 = iconst.i32 10
  return v1
block2:
  v2 = iconst.i32 20
  return v2
block3:
  v3 = iconst.i32 30
  return v3
block4:
  v4 = iconst.i32 40
  return v4
block5:
  v5 = iconst.i32 50
  return v5
block6:
  v6 = iconst.i32 99
  return v6
}
"#;
        let mut m = parse_module(ir).unwrap();
        let eval_all = |m: &Module| -> Vec<i32> {
            let mut interp = forge_interp::Interpreter::new(m);
            (-1..=6)
                .map(|k| interp.call("dispatch", &[forge_interp::Val::i32(k)]).unwrap()[0].bits as i32)
                .collect()
        };
        let expected = eval_all(&m);

        {
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let blks = f.layout.clone();
            // Case 3 (block4 = blks[4]) dominates with 700/1000 (70%), case 1 (block2 = blks[2]) has 200/300.
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![0u64; f.blocks.len()];
            for (layout_i, cnt) in [(0, 1000), (1, 20), (2, 200), (3, 30), (4, 700), (5, 25), (6, 25)] {
                counts[blks[layout_i].index()] = cnt;
            }
            f.pgo_block_counts = counts;
            assert!(peel_hot_switches_func(f));
            // Entry block must now end in a direct `Brif` testing key 3!
            let entry = f.entry_block().unwrap();
            assert!(matches!(f.inst(f.terminator(entry).unwrap()), InstData::Brif { .. }));
            // Remaining switch must have only 3 cases left (0, 2, 4).
            let sw = f
                .layout
                .iter()
                .filter_map(|&b| match *f.inst(f.terminator(b)?) {
                    InstData::Switch { table, .. } => Some(&f.switches[table.index()]),
                    _ => None,
                })
                .next()
                .expect("remaining switch should exist");
            assert_eq!(sw.cases.len(), 3);
            assert!(sw.cases.iter().all(|&(k, _)| k != 3 && k != 1));
            // Remainder block PGO counts must be updated (1000 - 700 = 300, 300 - 200 = 100).
            assert!(f.pgo_block_counts.contains(&300));
            assert!(f.pgo_block_counts.contains(&100));
        }
        verify_module(&m).unwrap();
        assert_eq!(eval_all(&m), expected);
    }

    #[test]
    fn pgo_switch_peel_guards_small_switches_default_and_duplicate_keys() {
        // Duplicate key (first wins) + i8 high-bit unsigned key (200) + shared default.
        let ir = r#"
func @edge_sw(i8) -> i32 export {
block0(tag: i8):
  switch tag, block5 [200: block1, 200: block2, 1: block2, 2: block3, 3: block4, 4: block5]
block1:
  v1 = iconst.i32 111
  return v1
block2:
  v2 = iconst.i32 222
  return v2
block3:
  v3 = iconst.i32 333
  return v3
block4:
  v4 = iconst.i32 444
  return v4
block5:
  v5 = iconst.i32 555
  return v5
}
"#;
        let mut m = parse_module(ir).unwrap();
        let eval_all = |m: &Module| -> Vec<i32> {
            let mut interp = forge_interp::Interpreter::new(m);
            [0u8, 1, 2, 3, 4, 199, 200, 255]
                .into_iter()
                .map(|k| interp.call("edge_sw", &[forge_interp::Val::i8(k as i8)]).unwrap()[0].bits as i32)
                .collect()
        };
        let expected = eval_all(&m);
        {
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let blks = f.layout.clone();
            f.pgo_entry_count = Some(500);
            let mut counts = vec![0u64; f.blocks.len()];
            for (layout_i, cnt) in [(0, 500), (1, 400), (2, 25), (3, 25), (4, 25), (5, 25)] {
                counts[blks[layout_i].index()] = cnt;
            }
            f.pgo_block_counts = counts;
            assert!(peel_hot_switches_func(f));
        }
        verify_module(&m).unwrap();
        assert_eq!(eval_all(&m), expected);
    }

    #[test]
    fn pgo_inlining_boosts_hot_xcrate_suppresses_cold_and_preserves_counts() {
        let ir = r#"
func @xcrate_helper(i64) -> i64 local {
block0(x: i64):
  k1 = iconst.i64 3
  a = imul x, k1
  b = iadd a, k1
  c = bxor b, x
  d = imul c, k1
  e = iadd d, b
  f = bxor e, a
  g = imul f, k1
  h = iadd g, e
  i = bxor h, d
  j = imul i, k1
  k = iadd j, h
  brif k, block1, block2
block1:
  r1 = iadd k, x
  return r1
block2:
  r2 = isub k, x
  return r2
}
func @caller(i64, i8) -> i64 export {
block0(x: i64, hot: i8):
  brif hot, block1, block2
block1:
  v1 = call @xcrate_helper(x)
  return v1
block2:
  v2 = call @xcrate_helper(x)
  return v2
}
"#;
        let mut m = parse_module(ir).unwrap();
        let helper_id = m.decls.func_by_name("xcrate_helper").unwrap();
        let caller_id = m.decls.func_by_name("caller").unwrap();
        // Simulate LTO cross-crate pre_opt bodies from different crates.
        m.decls.home = vec![0; m.decls.funcs.len()];
        m.decls.home[helper_id.index()] = 1;
        m.decls.home[caller_id.index()] = 2;
        {
            let h = m.bodies[helper_id.index()].as_mut().unwrap();
            h.pre_opt = true;
            h.pgo_entry_count = Some(10_000);
            h.pgo_block_counts = vec![10_000, 10_000, 0];
        }
        {
            let c = m.bodies[caller_id.index()].as_mut().unwrap();
            c.pre_opt = true;
            c.pgo_entry_count = Some(10_000);
            // block1 is hot (10_000), block2 is cold (0).
            c.pgo_block_counts = vec![10_000, 10_000, 0];
        }
        let m_before = m.clone();
        crate::inline::optimize_module_with_inlining(&mut m, crate::OptLevel::O3);
        verify_module(&m).unwrap();

        let caller = m.body(caller_id).unwrap();
        // Hot call site (block1) was inlined (cost > XCRATE_THRESHOLD=8), while cold site (block2) stayed a call!
        let remaining_calls: Vec<Block> = caller
            .layout
            .iter()
            .copied()
            .filter(|&b| {
                caller.block_insts(b).iter().any(|&i| {
                    matches!(*caller.inst(i), InstData::Call { callee, .. } if callee == helper_id)
                })
            })
            .collect();
        assert_eq!(
            remaining_calls.len(),
            1,
            "expected exactly 1 call (the cold site) to remain; caller IR:\n{}",
            forge_ir::print::function_to_string(caller, Some(&m.decls))
        );
        let cold_call_blk = remaining_calls[0];
        assert_eq!(
            caller.pgo_block_counts.get(cold_call_blk.index()).copied(),
            Some(0),
            "remaining call must be in the zero-count cold block"
        );
        // Verify PGO counts were propagated into caller's hot blocks and preserved through compact!
        assert_eq!(caller.pgo_entry_count, Some(10_000));
        assert_eq!(caller.pgo_block_counts.len(), caller.blocks.len());
        assert!(caller.pgo_block_counts.contains(&10_000));

        // Semantic equivalence via interpreter.
        let mut i1 = forge_interp::Interpreter::new(&m_before);
        let mut i2 = forge_interp::Interpreter::new(&m);
        for (x, hot) in [(7, 1), (7, 0), (0, 1), (42, 0)] {
            let a = i1.call("caller", &[forge_interp::Val::i64(x), forge_interp::Val::i8(hot)]).unwrap();
            let b = i2.call("caller", &[forge_interp::Val::i64(x), forge_interp::Val::i8(hot)]).unwrap();
            assert_eq!(a, b);
        }
    }

    #[test]
    fn peel_hot_switches_handles_i64_zero_and_neg_one_without_overflow() {
        let ir = r#"
func @sw_i64_minmax(i64) -> i32 export {
block0(t: i64):
  switch t, block5 [0: block1, -1: block1, 1: block2, 2: block3, 3: block4]
block1:
  v1 = iconst.i32 1
  return v1
block2:
  v2 = iconst.i32 2
  return v2
block3:
  v3 = iconst.i32 3
  return v3
block4:
  v4 = iconst.i32 4
  return v4
block5:
  v5 = iconst.i32 5
  return v5
}
"#;
        let mut m = parse_module(ir).unwrap();
        verify_module(&m).unwrap();
        let eval_all = |m: &Module| -> Vec<i32> {
            let mut interp = forge_interp::Interpreter::new(m);
            [0i64, -1, 1, 2, 3, 42, i64::MIN, i64::MAX]
                .into_iter()
                .map(|k| interp.call("sw_i64_minmax", &[forge_interp::Val::i64(k)]).unwrap()[0].bits as i32)
                .collect()
        };
        let expected = eval_all(&m);
        {
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![0u64; f.blocks.len()];
            for (i, &b) in f.layout.iter().enumerate() {
                counts[b.index()] = [1000, 900, 25, 25, 25, 25][i];
            }
            f.pgo_block_counts = counts;
            // Keys {0, u64::MAX} are non-contiguous; must not overflow `hi - lo + 1`.
            let _ = peel_hot_switches_func(f);
        }
        verify_module(&m).unwrap();
        assert_eq!(eval_all(&m), expected);
    }

    #[test]
    fn repair_block_counts_shares_a_branch_among_its_edges() {
        // Twelve tests in a row, each either returning or going on, all
        // without a count of their own (as inlined code without a profile):
        // each join gets the share of each way in, so no block runs more
        // often than the function.
        let n = 12usize;
        let mut ir = String::from("func @tests(i64) -> i64 export {\nblock0(x: i64):\n  jump block1\n");
        for k in 1..=n {
            ir.push_str(&format!(
                "block{k}:\n  m{k} = iconst.i64 {k}\n  a{k} = band x, m{k}\n  brif a{k}, block{}, block{}\nblock{}:\n  return m{k}\n",
                100 + k,
                k + 1,
                100 + k
            ));
        }
        ir.push_str(&format!("block{}:\n  return x\n}}\n", n + 1));
        let mut m = parse_module(&ir).unwrap();
        verify_module(&m).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        f.pgo_entry_count = Some(1000);
        f.pgo_block_counts = vec![PGO_COUNT_UNKNOWN; f.blocks.len()];
        f.pgo_block_counts[f.layout[0].index()] = 1000;
        repair_block_counts(f);
        assert!(f.pgo_block_counts.iter().all(|&c| c <= 1000), "{:?}", f.pgo_block_counts);
        // Diamonds: both sides join again.
        let mut ir = String::from("func @joins(i64) -> i64 export {\nblock0(x: i64):\n  jump block1\n");
        for k in 0..n {
            let (j, l, r, next) = (1 + 3 * k, 2 + 3 * k, 3 + 3 * k, 4 + 3 * k);
            ir.push_str(&format!(
                "block{j}:\n  m{k} = iconst.i64 {k}\n  a{k} = band x, m{k}\n  brif a{k}, block{l}, block{r}\nblock{l}:\n  jump block{next}\nblock{r}:\n  jump block{next}\n"
            ));
        }
        ir.push_str(&format!("block{}:\n  return x\n}}\n", 1 + 3 * n));
        let mut m = parse_module(&ir).unwrap();
        verify_module(&m).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        f.pgo_entry_count = Some(1000);
        f.pgo_block_counts = vec![PGO_COUNT_UNKNOWN; f.blocks.len()];
        f.pgo_block_counts[f.layout[0].index()] = 1000;
        repair_block_counts(f);
        assert!(f.pgo_block_counts.iter().all(|&c| c <= 1000), "{:?}", f.pgo_block_counts);
        assert_eq!(f.pgo_block_counts[f.layout.last().unwrap().index()], 1000);
    }

    /// Runs `repair_block_counts` on the single function of `ir` with the
    /// given counts per layout position (`None` unknown) and returns the
    /// counts in layout order.
    fn repaired_in_layout(ir: &str, known: &[Option<u64>]) -> Vec<u64> {
        let mut m = parse_module(ir).unwrap();
        verify_module(&m).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        f.pgo_entry_count = Some(known[0].unwrap());
        f.pgo_block_counts = vec![PGO_COUNT_UNKNOWN; f.blocks.len()];
        for (&b, &k) in f.layout.iter().zip(known) {
            f.pgo_block_counts[b.index()] = k.unwrap_or(PGO_COUNT_UNKNOWN);
        }
        repair_block_counts(f);
        f.layout.iter().map(|b| f.pgo_block_counts[b.index()]).collect()
    }

    #[test]
    fn repair_block_counts_edge_share_known_sibling_and_stale_counts() {
        let ir = "func @f(i8) -> i64 export {\nblock0(c: i8):\n  brif c, block1, block2\nblock1:\n  v1 = iconst.i64 1\n  return v1\nblock2:\n  v2 = iconst.i64 2\n  return v2\n}\n";
        // The known side takes its 300; the new block gets the rest.
        assert_eq!(repaired_in_layout(ir, &[Some(1000), Some(300), None]), [1000, 300, 700]);
        // A known side that takes more than the branch runs is stale: the new
        // block gets half, not nothing.
        assert_eq!(repaired_in_layout(ir, &[Some(1000), Some(1500), None]), [1000, 1500, 500]);
        assert_eq!(repaired_in_layout(ir, &[Some(1000), Some(1000), None]), [1000, 1000, 0]);
        // A known side with another way in does not say what it takes from here.
        let ir = "func @f(i8) -> i64 export {\nblock0(c: i8):\n  brif c, block1, block3\nblock1:\n  brif c, block2, block3\nblock2:\n  v2 = iconst.i64 2\n  return v2\nblock3:\n  v3 = iconst.i64 3\n  return v3\n}\n";
        assert_eq!(repaired_in_layout(ir, &[Some(1000), None, None, Some(900)]), [1000, 500, 250, 900]);
    }

    #[test]
    fn repair_block_counts_edge_share_merged_edges() {
        // Both arms of a brif to one block are one edge: it gets everything.
        let ir = "func @f(i8) -> i64 export {\nblock0(c: i8):\n  brif c, block1, block1\nblock1:\n  v1 = iconst.i64 1\n  return v1\n}\n";
        assert_eq!(repaired_in_layout(ir, &[Some(1000), None]), [1000, 1000]);
        // Several switch cases to one block are one edge too; the known
        // single-entry case takes its 100 and the two others share the rest.
        let ir = "func @f(i64) -> i64 export {\nblock0(t: i64):\n  switch t, block3 [0: block1, 1: block1, 2: block2, 3: block1]\nblock1:\n  v1 = iconst.i64 1\n  return v1\nblock2:\n  v2 = iconst.i64 2\n  return v2\nblock3:\n  v3 = iconst.i64 3\n  return v3\n}\n";
        assert_eq!(repaired_in_layout(ir, &[Some(1000), None, Some(100), None]), [1000, 450, 100, 450]);
    }

    #[test]
    fn repair_block_counts_edge_share_new_loops_and_unreachable() {
        // A new loop (header, latch, self-looping inner block) and an
        // unreachable new block: every count resolves, and is the same on a
        // second run. Each loop has four turns, but passes on what entered it.
        let ir = "func @f(i8) -> i64 export {\nblock0(c: i8):\n  jump block1\nblock1:\n  brif c, block2, block4\nblock2:\n  brif c, block2, block3\nblock3:\n  jump block1\nblock4:\n  v4 = iconst.i64 4\n  return v4\nblock5:\n  jump block4\n}\n";
        let known = [Some(1000), None, None, None, None, None];
        let first = repaired_in_layout(ir, &known);
        assert_eq!(first, repaired_in_layout(ir, &known));
        assert_eq!(first, [1000, 4000, 16_000, 4000, 1000, 1000]);
    }

    #[test]
    fn repair_block_counts_shared_exit_takes_at_most_its_count() {
        // Twelve new tests that share one exit, as unrolled or inlined bounds
        // checks share a panic.
        let n = 12usize;
        let mut ir = String::from("func @f(i8) -> i64 export {\nblock0(c: i8):\n  jump block1\n");
        for k in 1..=n {
            ir.push_str(&format!("block{k}:\n  brif c, block{}, block{}\n", k + 1, n + 2));
        }
        ir.push_str(&format!(
            "block{}:\n  v1 = iconst.i64 1\n  return v1\nblock{}:\n  v2 = iconst.i64 2\n  return v2\n}}\n",
            n + 1,
            n + 2
        ));
        let repaired = |entry: u64, exit: u64| {
            let mut known = vec![None; n + 3];
            (known[0], known[n + 2]) = (Some(entry), Some(exit));
            repaired_in_layout(&ir, &known)
        };
        // It never ran: every test passes all it gets on.
        for entry in [1, 2, 1000] {
            let mut want = vec![entry; n + 3];
            want[n + 2] = 0;
            assert_eq!(repaired(entry, 0), want);
        }
        // It ran a little: each test keeps at most that much.
        let counts = repaired(1000, 10);
        assert_eq!(counts[2..5], [990, 980, 970]);
        assert_eq!(counts[n + 1], 880);
        // A shared exit that takes half of each test still leaves all of
        // them warm.
        assert!(repaired(1000, 1000).iter().all(|&c| c > 0));
    }

    #[test]
    fn repair_block_counts_vector_loop_of_a_function_that_runs_a_few_times() {
        // The shape the vectorizer makes: guards that go on to the vector loop
        // or to the scalar one, whose count is from the profile, and a middle
        // block that skips the scalar loop or enters it.
        for guards in 1..=3usize {
            let mut ir = String::from("func @f(i8) -> i64 export {\nblock0(c: i8):\n  jump block10\n");
            for g in 1..=guards {
                let next = if g == guards { 1 } else { 10 + g };
                ir.push_str(&format!("block{}:\n  brif c, block{next}, block5\n", 9 + g));
            }
            ir.push_str("block1:\n  jump block2\nblock2:\n  brif c, block2, block3\nblock3:\n  brif c, block6, block5\nblock5:\n  brif c, block5, block6\nblock6:\n  v1 = iconst.i64 1\n  return v1\n}\n");
            for entry in [1u64, 2, 3, 1000] {
                let mut known = vec![None; guards + 6];
                (known[0], known[guards + 4], known[guards + 5]) = (Some(entry), Some(100_000), Some(entry));
                let counts = repaired_in_layout(&ir, &known);
                // Half of what reaches a guard passes it, but never nothing.
                // All of it leaves the vector loop, which repeats.
                let mut want = vec![entry];
                want.extend((0..guards).map(|g| entry.div_ceil(1 << g)));
                let enters = entry.div_ceil(1 << guards);
                want.extend([enters, 4 * enters, enters]);
                want.extend([100_000, entry]);
                assert_eq!(counts, want, "{guards} guards, entered {entry} times");
            }
        }
    }

    #[test]
    fn repair_block_counts_new_loops_pass_all_they_get_on() {
        // Five new loops in a row, which test at the bottom, at the top, or at
        // the top with a second way out: what enters a loop leaves it, and
        // its own blocks run four times that, as without a profile.
        for shape in 0..3 {
            let mut ir = String::from("func @f(i8) -> i64 export {\nblock0(c: i8):\n  jump block1\n");
            for k in 0..5 {
                let (h, b, x) = (1 + 2 * k, 2 + 2 * k, 3 + 2 * k);
                ir.push_str(&match shape {
                    0 => format!("block{h}:\n  jump block{b}\nblock{b}:\n  brif c, block{b}, block{x}\n"),
                    1 => format!("block{h}:\n  brif c, block{b}, block{x}\nblock{b}:\n  jump block{h}\n"),
                    _ => format!("block{h}:\n  brif c, block{b}, block{x}\nblock{b}:\n  brif c, block{h}, block{x}\n"),
                });
            }
            ir.push_str("block11:\n  v1 = iconst.i64 1\n  return v1\n}\n");
            for entry in [1u64, 1000] {
                let mut known = [None; 12];
                known[0] = Some(entry);
                let want: Vec<u64> = (0..12)
                    .map(|b| if b % 2 == 0 && b > 0 || shape > 0 && b % 2 == 1 && b < 11 { 4 * entry } else { entry })
                    .collect();
                assert_eq!(repaired_in_layout(&ir, &known), want, "shape {shape}, entered {entry} times");
            }
        }
        // The iterations of a loop the profile knows are shared like any other
        // count: what does not go back leaves.
        let ir = "func @f(i8) -> i64 export {\nblock0(c: i8):\n  jump block1\nblock1:\n  brif c, block2, block3\nblock2:\n  jump block1\nblock3:\n  v3 = iconst.i64 3\n  return v3\n}\n";
        assert_eq!(repaired_in_layout(ir, &[Some(10), Some(1000), Some(990), None]), [10, 1000, 990, 10]);
        assert_eq!(repaired_in_layout(ir, &[Some(10), None, Some(990), Some(10)]), [10, 1000, 990, 10]);
    }

    #[test]
    fn repair_block_counts_join_runs_no_more_than_its_dominator() {
        // Each of the five ways gets at least 1, the join not 5.
        let ir = "func @f(i64) -> i64 export {\nblock0(t: i64):\n  switch t, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n  jump block6\nblock2:\n  jump block6\nblock3:\n  jump block6\nblock4:\n  jump block6\nblock5:\n  jump block6\nblock6:\n  return t\n}\n";
        assert_eq!(repaired_in_layout(ir, &[Some(1), None, None, None, None, None, None]), [1; 7]);
        assert_eq!(repaired_in_layout(ir, &[Some(1000), None, None, None, None, None, None]), [1000, 200, 200, 200, 200, 200, 1000]);
    }

    #[test]
    fn vector_loop_of_a_function_that_ran_once_stays_warm() {
        // From the profile to the end of the pipeline: a sum over a slice,
        // entered `entry` times for 100000 elements in all.
        let ir = r#"
decl @use(i64) import
func @sum(i64, i64) -> i32 export {
block0(p: i64, n: i64):
  zero = iconst.i64 0
  s0 = iconst.i32 0
  jump block1(zero, s0)
block1(i: i64, s: i32):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  two = iconst.i64 2
  o = ishl i, two
  a = iadd p, o
  x = load.i32 a
  s1 = iadd s, x
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1, s1)
block3:
  call @use(n)
  return s
}
"#;
        for entry in [1u64, 3] {
            let mut m = parse_module(ir).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            f.pgo_entry_count = Some(entry);
            f.pgo_block_counts = vec![entry, 100_000 + entry, 100_000, entry];
            crate::optimize_module_hooked_for_target(&mut m, crate::OptLevel::O3, None, "x86_64-unknown-linux-gnu", crate::InlinePolicy::Default);
            verify_module(&m).unwrap();
            let mut vector_blocks = 0;
            for (id, f) in m.defined_funcs() {
                for &b in &f.layout {
                    let vector = f.block_insts(b).iter().any(|&i| f.inst_results(i).any(|v| f.value_type(v).is_vector()));
                    if vector {
                        let name = &m.decls.func(id).name;
                        assert!(!name.contains(".cold."), "vector code in {name}");
                        assert!(!f.blocks[b.index()].cold, "{b} of {name} is cold, entered {entry} times");
                        assert_ne!(f.pgo_block_counts[b.index()], 0, "{b} of {name}, entered {entry} times");
                        vector_blocks += 1;
                    }
                }
            }
            assert!(vector_blocks > 0, "the loop is not vectorized");
        }
    }

    /// The counts of the vector loops of `m` (blocks with vector code that go
    /// back to themselves), from the most to the least.
    fn vector_loop_counts(m: &Module) -> Vec<u64> {
        let mut counts: Vec<u64> = m
            .defined_funcs()
            .flat_map(|(_, f)| f.layout.iter().map(move |&b| (f, b)))
            .filter(|&(f, b)| {
                let mut again = false;
                f.for_each_dest(f.terminator(b).unwrap(), |bc| again |= bc.block == b);
                again && f.block_insts(b).iter().any(|&i| f.inst_results(i).any(|v| f.value_type(v).is_vector()))
            })
            .map(|(f, b)| f.pgo_block_counts[b.index()])
            .collect();
        counts.sort_unstable_by(|a, b| b.cmp(a));
        counts
    }

    #[test]
    fn vector_loops_get_the_iterations_the_profile_counted() {
        // The register allocator serves the blocks with the highest counts
        // first, so a vector loop must not get less than the code around it.
        // `o[i] = x[i] * 3` and a sum of `x`, both for `n` words.
        let ir = |setup: &str, body: &str, params: &str, args: &str| {
            format!(
                "func @f(i64, i64, i64) -> i32 export {{\nblock0(o: i64, x: i64, n: i64):\n  z = iconst.i64 0\n  s0 = iconst.i32 0\n  jump block1({setup})\nblock1({params}):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  two = iconst.i64 2\n  d = ishl i, two\n  a = iadd x, d\n  v = load.i32 a\n{body}  one = iconst.i64 1\n  j = iadd i, one\n  jump block1({args})\nblock3:\n  return {}\n}}\n",
                if params.contains("s:") { "s" } else { "s0" }
            )
        };
        let store = ir("z", "  k = iconst.i32 3\n  w = imul v, k\n  b = iadd o, d\n  store w, b\n", "i: i64", "j");
        let sum = ir("z, s0", "  s1 = iadd s, v\n", "i: i64, s: i32", "j, s1");
        let counts = |ir: &str, triple: &str, entry: u64, turns: u64| {
            let mut m = parse_module(ir).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            f.pgo_entry_count = Some(entry);
            f.pgo_block_counts = vec![entry, entry * (turns + 1), entry * turns, entry];
            crate::optimize_module_hooked_for_target(&mut m, crate::OptLevel::O3, None, triple, crate::InlinePolicy::Default);
            verify_module(&m).unwrap();
            vector_loop_counts(&m)
        };
        for (entry, turns) in [(1, 1000), (1000, 1000), (1000, 2)] {
            // Eight words a trip.
            assert_eq!(counts(&store, "x86_64-unknown-linux-gnu", entry, turns), [entry * turns / 8], "{entry} x {turns}");
        }
        // 32 words a trip, then up to 7 trips of 4 words: nothing counted those.
        assert_eq!(counts(&sum, "aarch64-unknown-linux-gnu", 1000, 1000), [1000 * 1000 / 32, 2000]);
    }

    /// `@caller`, which ran `entry` times, with `@callee` inlined. `profile`
    /// is what the profile has on the blocks of `@callee` (first its entry).
    fn inlined(callee: &str, entry: u64, profile: Option<&[u64]>) -> Function {
        let ir = format!(
            "func @callee(i8) -> i64 local {{\nblock0(c: i8):\n{callee}}}\nfunc @caller(i8) -> i64 export {{\nblock0(c: i8):\n  r = call @callee(c)\n  return r\n}}\n"
        );
        let m = parse_module(&ir).unwrap();
        verify_module(&m).unwrap();
        let body = |name: &str| m.body(m.decls.func_by_name(name).unwrap()).unwrap().clone();
        let (mut callee, mut f) = (body("callee"), body("caller"));
        if let Some(counts) = profile {
            callee.pgo_entry_count = Some(counts[0]);
            callee.pgo_block_counts = vec![0; callee.blocks.len()];
            for (b, &count) in callee.layout.iter().zip(counts) {
                callee.pgo_block_counts[b.index()] = count;
            }
        }
        f.pgo_entry_count = Some(entry);
        f.pgo_block_counts = vec![entry];
        let b = f.layout[0];
        let call = f.block_insts(b)[0];
        let (blocks, cont) = crate::inline::inline_call(&mut f, b, 0, call, &callee);
        f.layout = std::iter::once(b).chain(blocks).chain([cont]).collect();
        f
    }

    /// Puts a new loop behind a new guard on the edge between the blocks at
    /// two places of the layout, as the vectorizer does. Returns both.
    fn guard_edge(f: &mut Function, from: usize, to: usize) -> [Block; 2] {
        let (from, to) = (f.layout[from], f.layout[to]);
        let cond = f.block_params(f.layout[0])[0];
        let (guard, body) = (f.append_block(), f.append_block());
        for b in [guard, body] {
            let (then_dest, else_dest) = (f.block_call(body, &[]), f.block_call(to, &[]));
            let t = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
            f.append_inst(b, t);
        }
        let t = f.terminator(from).unwrap();
        f.for_each_dest_mut(t, |bc| {
            if bc.block == to {
                bc.block = guard;
            }
        });
        [guard, body]
    }

    #[test]
    fn repair_block_counts_guesses_of_the_inliner_prove_no_zero() {
        // The caller is in the profile, the callee is not (new or edited since
        // the training run): each of its blocks gets the count of the call.
        // They do not add up, so what they leave of a count says nothing. A
        // loop, then a branch; layout: caller, block0 to block5, the rest.
        let callee = "  jump block1\nblock1:\n  brif c, block2, block3\nblock2:\n  jump block1\nblock3:\n  brif c, block4, block5\nblock4:\n  jump block5\nblock5:\n  v = iconst.i64 1\n  return v\n";
        for entry in [1u64, 2, 3, 1000, 1_000_000] {
            let mut f = inlined(callee, entry, None);
            let [after_loop, body] = guard_edge(&mut f, 2, 4);
            repair_block_counts(&mut f);
            let count = |f: &Function, b: Block| f.pgo_block_counts[b.index()];
            // All that enters the loop leaves it.
            assert_eq!([count(&f, after_loop), count(&f, body)], [entry, 4 * entry.div_ceil(2)]);
            // What a repair filled in is no more known to the next one.
            let [arm, body] = guard_edge(&mut f, 4, 6);
            repair_block_counts(&mut f);
            assert_eq!([count(&f, arm), count(&f, body)], [entry.div_ceil(2), 4 * entry.div_ceil(4)]);
            assert!(f.pgo_block_counts.iter().all(|&c| c > 0), "{:?}", f.pgo_block_counts);
        }
        // One estimate of a branch entered once takes nothing from the other.
        let mut m = parse_module("func @f(i8) -> i64 export {\nblock0(c: i8):\n  brif c, block1, block2\nblock1:\n  jump block3\nblock2:\n  jump block3\nblock3:\n  v = iconst.i64 1\n  return v\n}\n").unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        (f.pgo_entry_count, f.pgo_block_counts) = (Some(1), vec![1, PGO_COUNT_UNKNOWN, PGO_COUNT_UNKNOWN, 1]);
        repair_block_counts(f);
        guard_edge(f, 0, 2);
        repair_block_counts(f);
        assert_eq!(f.pgo_block_counts, [1, 1, 1, 1, 1, 4]);
    }

    #[test]
    fn repair_block_counts_scaled_counts_prove_a_zero_only_if_exact() {
        // Two ways that join; the new blocks are on the second.
        let callee = "  brif c, block1, block2\nblock1:\n  jump block3\nblock2:\n  jump block3\nblock3:\n  v = iconst.i64 1\n  return v\n";
        let new_blocks = |entry: u64, profile: [u64; 4]| {
            let mut f = inlined(callee, entry, Some(&profile));
            let new = guard_edge(&mut f, 1, 3);
            repair_block_counts(&mut f);
            new.map(|b| f.pgo_block_counts[b.index()])
        };
        // The profile of the callee has every run on the first way: no other
        // block of the second one can have run, at this call or at any.
        assert_eq!(new_blocks(1000, [1000, 1000, 0, 1000]), [0, 0]);
        assert_eq!(new_blocks(500, [1000, 1000, 0, 1000]), [0, 0]);
        // It has some on the second way, but this call has a small part of
        // them, and both sides round to the same count: not 0, and not much.
        assert_eq!(new_blocks(1, [1000, 999, 1, 1000]), [1, 4]);
        assert_eq!(new_blocks(100, [1000, 700, 300, 1000]), [30, 4 * 15]);
        assert_eq!(new_blocks(700, [999, 998, 1, 999]), [1, 4]);
    }

    /// The blocks of `m` that are cold or have a count of 0 although a call
    /// of `@f(p, n, k)`, with `n` words at `p`, runs them. (The interpreter
    /// stops at a trap put in the place of each.)
    fn cold_blocks_that_run(m: &Module, n: u64, k: i8) -> Vec<String> {
        let call = |m: &Module| {
            let mut i = forge_interp::Interpreter::new(m);
            let p = i.mem.malloc(4 * n).unwrap();
            for w in 0..n {
                i.mem.write_uint(p + 4 * w, 4, u128::from(w * 7)).unwrap();
            }
            i.call("f", &[forge_interp::Val::ptr(p), forge_interp::Val::u64(n), forge_interp::Val::i8(k)])
        };
        call(m).unwrap();
        let mut ran = Vec::new();
        for (id, f) in m.defined_funcs() {
            let name = &m.decls.func(id).name;
            for &b in &f.layout {
                let zero = f.pgo_block_counts.get(b.index()) == Some(&0);
                if !zero && !f.blocks[b.index()].cold && !name.contains(".cold.") {
                    continue;
                }
                let mut stop = m.clone();
                let g = stop.bodies[id.index()].as_mut().unwrap();
                let trap = g.make_inst(InstData::Trap { code: forge_ir::TrapCode(77) }, &[]);
                g.blocks[b.index()].insts = vec![trap];
                if matches!(call(&stop), Err(forge_interp::Trap::User(77))) {
                    let vector = f.block_insts(b).iter().any(|&i| f.inst_results(i).any(|v| f.value_type(v).is_vector()));
                    ran.push(format!("{b} of {name}{}", if vector { " (vector code)" } else { "" }));
                }
            }
        }
        ran
    }

    #[test]
    fn loops_inlined_without_a_profile_stay_warm() {
        // From the inliner to the end of the pipeline: the profile has the
        // caller, but not the callee. `@chain` has three loops in a row,
        // `@arms` one on each side of a branch, the last of a fixed length.
        let each = |n: &str, h: usize, next: &str, op: &str| {
            let (b, x) = (h + 1, h + 2);
            format!(
                "block{h}(i{h}: i64):\n  c{h} = icmp ult i{h}, {n}\n  brif c{h}, block{b}, block{x}\nblock{b}:\n  two{h} = iconst.i64 2\n  o{h} = ishl i{h}, two{h}\n  a{h} = iadd p, o{h}\n  x{h} = load.i32 a{h}\n  k{h} = iconst.i32 {b}\n  y{h} = {op} x{h}, k{h}\n  store y{h}, a{h}\n  one{h} = iconst.i64 1\n  j{h} = iadd i{h}, one{h}\n  jump block{h}(j{h})\nblock{x}:\n{next}"
            )
        };
        let chain = format!(
            "  z = iconst.i64 0\n  jump block1(z)\n{}{}{}",
            each("n", 1, "  jump block4(z)\n", "imul"),
            each("n", 4, "  jump block7(z)\n", "bxor"),
            each("n", 7, "  return\n", "iadd")
        );
        let arms = format!(
            "  z = iconst.i64 0\n  m = iconst.i64 64\n  brif k, block1(z), block4(z)\n{}{}block7:\n  return\n",
            each("n", 1, "  jump block7\n", "imul"),
            each("m", 4, "  jump block7\n", "iadd")
        );
        for (name, callee) in [("chain", &chain), ("arms", &arms)] {
            let ir = format!(
                "func @callee(i64, i64, i8) local {{\nblock0(p: i64, n: i64, k: i8):\n{callee}}}\nfunc @f(i64, i64, i8) export {{\nblock0(p: i64, n: i64, k: i8):\n  call @callee(p, n, k)\n  return\n}}\n"
            );
            for entry in [1u64, 3, 1000] {
                let mut m = parse_module(&ir).unwrap();
                verify_module(&m).unwrap();
                let f = m.decls.func_by_name("f").unwrap();
                let f = m.bodies[f.index()].as_mut().unwrap();
                (f.pgo_entry_count, f.pgo_block_counts) = (Some(entry), vec![entry]);
                crate::optimize_module_hooked_for_target(&mut m, crate::OptLevel::O3, None, "x86_64-unknown-linux-gnu", crate::InlinePolicy::Default);
                verify_module(&m).unwrap();
                let vector = m.defined_funcs().any(|(_, f)| f.values.iter().any(|v| v.ty.is_vector()));
                assert!(vector, "no loop of {name} is vectorized");
                // Nothing counted their turns, but they run more than once.
                let counts = vector_loop_counts(&m);
                assert!(!counts.is_empty() && counts.iter().all(|&c| c >= entry), "{name}, entered {entry} times: {counts:?}");
                for k in [0, 1] {
                    assert_eq!(cold_blocks_that_run(&m, 100, k), [""; 0], "{name}, entered {entry} times, k = {k}");
                }
            }
        }
    }

    #[test]
    fn repair_block_counts_waits_for_all_preds_before_assigning_zero() {
        // Layout places `block2` (merge, unknown) BEFORE `block3` (hot synth, unknown),
        // while `block1` (cold, 0) is already known. `block2` must NOT be poisoned with 0
        // before `block3` resolves to 1000 from `block0`.
        let ir = r#"
func @repair_order(i8) -> i64 export {
block0(c: i8):
  brif c, block3, block1
block1:
  v1 = iconst.i64 1
  jump block2(v1)
block2(r: i64):
  return r
block3:
  v3 = iconst.i64 3
  jump block2(v3)
}
"#;
        let mut m = parse_module(ir).unwrap();
        verify_module(&m).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let b0 = f.layout[0];
        let b1 = f.layout[1];
        let b2 = f.layout[2];
        let b3 = f.layout[3];
        f.pgo_entry_count = Some(1000);
        f.pgo_block_counts = vec![PGO_COUNT_UNKNOWN; f.blocks.len()];
        f.pgo_block_counts[b0.index()] = 1000;
        f.pgo_block_counts[b1.index()] = 0;
        // b2 (merge) and b3 (hot synthesized predecessor) are both PGO_COUNT_UNKNOWN.
        repair_block_counts(f);
        assert_eq!(f.pgo_block_counts[b3.index()], 1000);
        assert_eq!(
            f.pgo_block_counts[b2.index()],
            1000,
            "merge block must resolve to 1000 after hot pred resolves, not 0 from cold pred"
        );
    }

    #[test]
    fn emit_pgo_runtime_chunked_snapshot_verifies_across_boundaries() {
        let counts = [
            0u32,
            1,
            PGO_FLUSH_CHUNK_COUNTERS - 1,
            PGO_FLUSH_CHUNK_COUNTERS,
            PGO_FLUSH_CHUNK_COUNTERS + 1,
            PGO_FLUSH_CHUNK_COUNTERS * 2,
            PGO_FLUSH_CHUNK_COUNTERS * 2 + 17,
        ];
        for target in [PgoTarget::MachO, PgoTarget::Elf, PgoTarget::Coff] {
            for &total_counters in &counts {
                let mut m = Module::new();
                let mod_hash = 0x1234_5678_9abc_def0 ^ u64::from(total_counters);
                let tag = format!("{mod_hash:016x}");
                let counters_data = m.declare_data(
                    &format!("__forge_pgo_counters_{tag}"),
                    Linkage::Local,
                    DataKind::Zeroed,
                );
                m.decls.define_data(counters_data, 8, vec![0u8; (total_counters as usize) * 8], Vec::new());
                let meta_blob = build_meta_blob(&[], total_counters);
                let meta_len = meta_blob.len();
                let meta_data = declare_local_rodata(&mut m, &format!("__forge_pgo_meta_{tag}"), meta_blob, 8);

                emit_pgo_runtime(
                    &mut m,
                    target,
                    mod_hash,
                    "/tmp/pgo-chunk-test",
                    meta_data,
                    meta_len,
                    counters_data,
                    total_counters,
                );
                verify_module(&m).unwrap_or_else(|e| {
                    panic!("pre-opt verify failed for target={target:?} counters={total_counters}: {e}")
                });

                let flush_id = m.decls.func_by_name(&format!("__forge_pgo_flush_{tag}")).unwrap();
                let flush_fn = m.bodies[flush_id.index()].as_ref().unwrap();
                let has_atomic_load = flush_fn
                    .insts
                    .iter()
                    .any(|inst| matches!(inst, InstData::AtomicLoad { order: AtomicOrdering::Relaxed, .. }));
                assert_eq!(
                    has_atomic_load,
                    total_counters > 0,
                    "expected relaxed atomic counter snapshot load iff total_counters > 0"
                );
                // Ensure `fwrite` never directly receives the live `counters_data` symbol address.
                let cnt_sym_vals: Vec<Value> = flush_fn
                    .insts
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, inst)| match inst {
                        InstData::SymbolAddr { sym: Symbol::Data(d), .. } if *d == counters_data => {
                            Some(flush_fn.first_result(Inst::new(idx)))
                        }
                        _ => None,
                    })
                    .collect();
                let fwrite_id = m.decls.func_by_name("fwrite").unwrap();
                for inst in &flush_fn.insts {
                    if let InstData::Call { callee, args } = inst
                        && *callee == fwrite_id
                    {
                        let arg_list = flush_fn.list(*args);
                        assert!(
                            !cnt_sym_vals.contains(&arg_list[0]),
                            "fwrite must write from stack snapshot buffer, never live counters_data"
                        );
                    }
                }

                let triple = match target {
                    PgoTarget::MachO => "aarch64-apple-darwin",
                    PgoTarget::Elf => "x86_64-unknown-linux-gnu",
                    PgoTarget::Coff => "x86_64-pc-windows-msvc",
                };
                crate::optimize_module_hooked_for_target(
                    &mut m,
                    crate::OptLevel::O3,
                    None,
                    triple,
                    crate::InlinePolicy::Default,
                );
                verify_module(&m).unwrap_or_else(|e| {
                    panic!("post-O3 verify failed for target={target:?} counters={total_counters}: {e}")
                });
            }
        }
    }

    #[test]
    fn repair_block_counts_resolves_a_chain_that_the_layout_reverses() {
        // `blockM` is placed before a 250-block chain while its hot
        // predecessor is the last link of that chain: in layout order the
        // chain resolves one block per round and the round cap leaves
        // `blockM` with the 500 of its other predecessor instead of the
        // 500 + 500 of both (`blockC` takes 500 of `block0`'s 1000, the
        // chain the rest).
        let n = 250usize;
        let mut ir = String::from(
            "func @long_chain(i8) -> i64 export {\nblock0(c: i8):\n  brif c, block1, blockC\nblockM(r: i64):\n  return r\n",
        );
        for k in (1..=n).rev() {
            if k == n {
                ir.push_str(&format!("block{k}:\n  v{k} = iconst.i64 {k}\n  jump blockM(v{k})\n"));
            } else {
                ir.push_str(&format!("block{k}:\n  v{k} = iconst.i64 {k}\n  jump block{}\n", k + 1));
            }
        }
        ir.push_str("blockC:\n  vc = iconst.i64 7\n  jump blockM(vc)\n}\n");
        let mut m = parse_module(&ir).unwrap();
        verify_module(&m).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let (b0, bm, bc) = (f.layout[0], f.layout[1], *f.layout.last().unwrap());
        f.pgo_entry_count = Some(1000);
        f.pgo_block_counts = vec![PGO_COUNT_UNKNOWN; f.blocks.len()];
        f.pgo_block_counts[b0.index()] = 1000;
        f.pgo_block_counts[bc.index()] = 500;
        repair_block_counts(f);
        assert_eq!(
            f.pgo_block_counts[bm.index()],
            1000,
            "merge block must get both predecessor flows, not a partial 500"
        );

        // The counts only steer the passes: the program still refines.
        let before: Vec<_> = {
            let mut i1 = forge_interp::Interpreter::new(&m);
            [0i8, 1].iter().map(|&c| i1.call("long_chain", &[forge_interp::Val::i8(c)]).unwrap()).collect()
        };
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        let mut i2 = forge_interp::Interpreter::new(&m);
        for (k, &c) in [0i8, 1].iter().enumerate() {
            assert_eq!(i2.call("long_chain", &[forge_interp::Val::i8(c)]).unwrap(), before[k]);
        }
    }

    #[test]
    fn pgo_switch_peel_skips_minsize_functions_and_keeps_speed_functions() {
        let ir = r#"
decl @arm(i32) -> i32 import
func @dispatch(i32) -> i32 export {
block0(tag: i32):
  switch tag, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]
block1:
  v1 = iconst.i32 10
  r1 = call @arm(v1)
  return r1
block2:
  v2 = iconst.i32 20
  r2 = call @arm(v2)
  return r2
block3:
  v3 = iconst.i32 30
  r3 = call @arm(v3)
  return r3
block4:
  v4 = iconst.i32 40
  r4 = call @arm(v4)
  return r4
block5:
  v5 = iconst.i32 50
  r5 = call @arm(v5)
  return r5
block6:
  v6 = iconst.i32 99
  r6 = call @arm(v6)
  return r6
}
"#;
        let run_direct = |opt_size: forge_ir::OptSize| -> (bool, bool) {
            let mut m = parse_module(ir).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            f.opt_size = opt_size;
            let blks = f.layout.clone();
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![0u64; f.blocks.len()];
            for (layout_i, cnt) in [(0, 1000), (1, 20), (2, 200), (3, 30), (4, 700), (5, 25), (6, 25)] {
                counts[blks[layout_i].index()] = cnt;
            }
            f.pgo_block_counts = counts;
            let changed = peel_hot_switches_func(f);
            let entry = f.entry_block().unwrap();
            let entry_is_brif = matches!(f.inst(f.terminator(entry).unwrap()), InstData::Brif { .. });
            verify_module(&m).unwrap();
            (changed, entry_is_brif)
        };

        assert_eq!(
            run_direct(forge_ir::OptSize::None),
            (true, true),
            "OptSize::None hot switch must still be peeled"
        );
        assert_eq!(
            run_direct(forge_ir::OptSize::Size),
            (false, false),
            "OptSize::Size (-Os) hot switch must not be peeled"
        );
        assert_eq!(
            run_direct(forge_ir::OptSize::MinSize),
            (false, false),
            "OptSize::MinSize (-Oz) hot switch must not be peeled"
        );

        let mixed_ir = r#"
decl @arm0(i32) -> i32 import
decl @arm1(i32) -> i32 import
decl @arm2(i32) -> i32 import
decl @arm3(i32) -> i32 import
decl @arm4(i32) -> i32 import
decl @arm_def(i32) -> i32 import
func @dispatch_speed(i32) -> i32 export {
block0(tag: i32):
  switch tag, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]
block1:
  r1 = call @arm0(tag)
  return r1
block2:
  r2 = call @arm1(tag)
  return r2
block3:
  r3 = call @arm2(tag)
  return r3
block4:
  r4 = call @arm3(tag)
  return r4
block5:
  r5 = call @arm4(tag)
  return r5
block6:
  r6 = call @arm_def(tag)
  return r6
}
func @dispatch_size(i32) -> i32 export {
  opt_size s
block0(tag: i32):
  switch tag, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]
block1:
  r1 = call @arm0(tag)
  return r1
block2:
  r2 = call @arm1(tag)
  return r2
block3:
  r3 = call @arm2(tag)
  return r3
block4:
  r4 = call @arm3(tag)
  return r4
block5:
  r5 = call @arm4(tag)
  return r5
block6:
  r6 = call @arm_def(tag)
  return r6
}
func @dispatch_minsize(i32) -> i32 export {
  opt_size z
block0(tag: i32):
  switch tag, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]
block1:
  r1 = call @arm0(tag)
  return r1
block2:
  r2 = call @arm1(tag)
  return r2
block3:
  r3 = call @arm2(tag)
  return r3
block4:
  r4 = call @arm3(tag)
  return r4
block5:
  r5 = call @arm4(tag)
  return r5
block6:
  r6 = call @arm_def(tag)
  return r6
}
"#;
        let run_pipeline = |policy: crate::InlinePolicy| -> (bool, bool, bool) {
            let mut m = parse_module(mixed_ir).unwrap();
            for name in ["dispatch_speed", "dispatch_size", "dispatch_minsize"] {
                let fid = m.decls.func_by_name(name).unwrap();
                let f = m.bodies[fid.index()].as_mut().unwrap();
                let blks = f.layout.clone();
                f.pgo_entry_count = Some(1000);
                let mut counts = vec![0u64; f.blocks.len()];
                for (layout_i, cnt) in [(0, 1000), (1, 20), (2, 200), (3, 30), (4, 700), (5, 25), (6, 25)] {
                    counts[blks[layout_i].index()] = cnt;
                }
                f.pgo_block_counts = counts;
            }
            crate::optimize_module_hooked_for_target(
                &mut m,
                crate::OptLevel::O2,
                None,
                "x86_64-unknown-linux-gnu",
                policy,
            );
            verify_module(&m).unwrap();
            let entry_peeled = |name: &str| {
                let fid = m.decls.func_by_name(name).unwrap();
                let f = m.body(fid).unwrap();
                let entry = f.entry_block().unwrap();
                matches!(f.inst(f.terminator(entry).unwrap()), InstData::Brif { .. })
            };
            (
                entry_peeled("dispatch_speed"),
                entry_peeled("dispatch_size"),
                entry_peeled("dispatch_minsize"),
            )
        };

        assert_eq!(
            run_pipeline(crate::InlinePolicy::Default),
            (true, false, false),
            "mixed module at O2 must peel OptSize::None and skip OptSize::Size and OptSize::MinSize"
        );
        assert_eq!(
            run_pipeline(crate::InlinePolicy::Size),
            (false, false, false),
            "whole-module Size (-Os) must skip pgo_switch_peel on all functions"
        );
        assert_eq!(
            run_pipeline(crate::InlinePolicy::MinSize),
            (false, false, false),
            "whole-module MinSize (-Oz) must skip pgo_switch_peel on all functions"
        );
    }

    #[test]
    fn parallel_instrument_module_matches_single_threaded() {
        use std::fmt::Write as _;

        const CHILD: &str = "FORGE_TEST_PARALLEL_PGO_INSTRUMENT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let run_child = |threads: &str| {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "pgo::tests::parallel_instrument_module_matches_single_threaded",
                        "--nocapture",
                    ])
                    .env_remove("CARGO_MAKEFLAGS")
                    .env_remove("MAKEFLAGS")
                    .env_remove("MFLAGS")
                    .env("FORGE_CODEGEN_THREADS", threads)
                    .env(CHILD, threads)
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "threads={threads} failed: stderr={}",
                    String::from_utf8_lossy(&out.stderr)
                );
                String::from_utf8(out.stdout).unwrap()
            };
            let single = run_child("1");
            let multi = run_child("8");
            fn extract(s: &str) -> &str {
                let start = s.find("===BEGIN===").expect("missing BEGIN marker");
                let end = s.find("===END===").expect("missing END marker");
                &s[start..end]
            }
            assert_eq!(extract(&single), extract(&multi));
            return;
        }

        let expected_threads: usize = std::env::var(CHILD).unwrap().parse().unwrap();
        assert_eq!(forge_ir::threads::limit(), expected_threads);

        let mut src = String::from("decl @may_throw() import\n");
        // 160 defined functions (>= 128) mixing all CFG shapes and interleaved imports.
        for i in 0..160usize {
            if i % 20 == 0 {
                writeln!(src, "decl @imp_{i}(i64) -> i64 import").unwrap();
            }
            match i % 7 {
                0 => {
                    writeln!(
                        src,
                        "func @single_{i}(i64) -> i64 export {{\nblock0(x: i64):\n  c = iconst.i64 {i}\n  y = iadd x, c\n  return y\n}}"
                    )
                    .unwrap();
                }
                1 => {
                    writeln!(
                        src,
                        "func @diamond_{i}(i32, i32) -> i32 export {{\nblock0(a: i32, b: i32):\n  brif a, block1(a), block2(b)\nblock1(x: i32):\n  brif b, block2(x), block3(x)\nblock2(y: i32):\n  jump block3(y)\nblock3(z: i32):\n  return z\n}}"
                    )
                    .unwrap();
                }
                2 => {
                    writeln!(
                        src,
                        "func @loop_{i}(i64) -> i64 export {{\nblock0(n: i64):\n  z = iconst.i64 0\n  jump block1(z, z)\nblock1(k: i64, acc: i64):\n  cond = icmp slt k, n\n  brif cond, block2, block3\nblock2:\n  one = iconst.i64 1\n  k1 = iadd k, one\n  acc1 = iadd acc, k\n  jump block1(k1, acc1)\nblock3:\n  return acc\n}}"
                    )
                    .unwrap();
                }
                3 => {
                    writeln!(
                        src,
                        "func @sw_{i}(i32) -> i32 export {{\nblock0(v: i32):\n  switch v, block4 [0: block1, 1: block2, 2: block3]\nblock1:\n  r1 = iconst.i32 10\n  return r1\nblock2:\n  r2 = iconst.i32 20\n  jump block4\nblock3:\n  trap 0\nblock4:\n  r4 = iconst.i32 40\n  return r4\n}}"
                    )
                    .unwrap();
                }
                4 => {
                    // Function with unreachable block.
                    writeln!(
                        src,
                        "func @unreach_{i}(i32) -> i32 export {{\nblock0(v: i32):\n  brif v, block1, block2\nblock1:\n  a = iconst.i32 1\n  return a\nblock2:\n  b = iconst.i32 2\n  return b\nblock3:\n  dead = iconst.i32 99\n  return dead\n}}"
                    )
                    .unwrap();
                }
                5 => {
                    // Function with infinite loop (no exit block -> synthetic exit edge).
                    writeln!(
                        src,
                        "func @infloop_{i}(i32) -> i32 export {{\nblock0(v: i32):\n  jump block1(v)\nblock1(x: i32):\n  one = iconst.i32 1\n  nx = iadd x, one\n  jump block1(nx)\n}}"
                    )
                    .unwrap();
                }
                _ => {
                    // Function with invoke + landingpad.
                    writeln!(
                        src,
                        "func @inv_{i}(i32) -> i32 export {{\nblock0(v: i32):\n  call @may_throw()\n  invoke block1(v), unwind block2\nblock1(x: i32):\n  return x\nblock2:\n  lp = landingpad\n  z = iconst.i32 0\n  return z\n}}"
                    )
                    .unwrap();
                }
            }
        }

        let mut report = String::new();
        for atomic in [false, true] {
            let mut m = parse_module(&src).unwrap();
            m.decls.unwind = true;
            for body in m.bodies.iter_mut().flatten() {
                forge_ir::unwind::split_unwind_edges(body);
            }
            let stats = instrument_module(&mut m, PgoTarget::Elf, "/tmp/pgo-det", atomic);
            assert_eq!(stats.instrumented_funcs, 160);
            assert!(stats.total_counters > 160);
            verify_module(&m).unwrap();

            let tag = format!("{:016x}", stats.mod_hash);
            let meta_id = m.decls.data_by_name(&format!("__forge_pgo_meta_{tag}")).unwrap();
            let cnt_id = m.decls.data_by_name(&format!("__forge_pgo_counters_{tag}")).unwrap();
            let meta_bytes = &m.decls.datas[meta_id.index()].bytes;
            let cnt_len = m.decls.datas[cnt_id.index()].bytes.len();
            assert_eq!(cnt_len, (stats.total_counters as usize) * 8);

            writeln!(
                report,
                "atomic={atomic} funcs={} counters={} mod_hash={:016x} meta_len={} cnt_len={}",
                stats.instrumented_funcs, stats.total_counters, stats.mod_hash, meta_bytes.len(), cnt_len
            )
            .unwrap();
            for &b in meta_bytes {
                write!(report, "{b:02x}").unwrap();
            }
            writeln!(report, "\n{m}").unwrap();
        }
        println!("===BEGIN===\n{report}\n===END===");
    }

    #[test]
    fn streamed_instrument_and_apply_profile_round_trip_edge_cases() {
        // 1. Empty module (0 functions).
        let mut empty = Module::new();
        let empty_stats = instrument_module(&mut empty, PgoTarget::Elf, "/tmp/pgo-empty", false);
        assert_eq!(empty_stats, PgoInstrumentStats::default());
        assert!(empty.decls.datas.is_empty());
        assert!(empty.decls.funcs.is_empty());

        // 2. Import-only module (0 defined bodies).
        let mut import_only = parse_module("decl @ext_only(i64) -> i64 import\n").unwrap();
        let imp_stats = instrument_module(&mut import_only, PgoTarget::Elf, "/tmp/pgo-imp", false);
        assert_eq!(imp_stats, PgoInstrumentStats::default());
        assert!(import_only.decls.datas.is_empty());

        // 3. Multi-function module with diamond, loop, unreachable block, infinite loop
        // (synthetic exit edge), and switch with trap.
        let ir = r#"
decl @unused_ext(i32) import
func @diamond(i32) -> i32 export {
block0(c: i32):
  brif c, block1, block2
block1:
  v1 = iconst.i32 10
  jump block3(v1)
block2:
  v2 = iconst.i32 20
  jump block3(v2)
block3(r: i32):
  return r
}
func @loop_sum(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  jump block1(z, z)
block1(i: i32, acc: i32):
  cond = icmp slt i, n
  brif cond, block2, block3
block2:
  one = iconst.i32 1
  i1 = iadd i, one
  acc1 = iadd acc, i
  jump block1(i1, acc1)
block3:
  return acc
}
func @with_unreachable(i32) -> i32 export {
block0(c: i32):
  brif c, block1, block2
block1:
  v1 = iconst.i32 1
  return v1
block2:
  v2 = iconst.i32 2
  return v2
block3:
  dead = iconst.i32 99
  return dead
}
func @infinite_loop(i32) -> i32 export {
block0(x: i32):
  jump block1(x)
block1(y: i32):
  one = iconst.i32 1
  y1 = iadd y, one
  jump block1(y1)
}
func @switch_trap(i32) -> i32 export {
block0(tag: i32):
  switch tag, block3 [0: block1, 1: block2]
block1:
  v1 = iconst.i32 7
  return v1
block2:
  trap 0
block3:
  v3 = iconst.i32 9
  return v3
}
"#;
        let orig = parse_module(ir).unwrap();
        verify_module(&orig).unwrap();

        // Verify fast Pass 1 counter summary matches full CfgMst::build on every function.
        for (_, f) in orig.defined_funcs() {
            let mst = CfgMst::build(f);
            let cfg = Cfg::compute(f);
            let rpo = reverse_postorder(f, &cfg);
            let (nb, nc) = CfgMst::count_with_rpo(&cfg, &rpo);
            assert_eq!(mst.rpo, rpo);
            assert_eq!(cfg_hash_with_rpo(f, &cfg, &rpo), forge_ir::pgo::cfg_hash(f));
            assert_eq!(nb, mst.rpo.len() as u32, "num_blocks mismatch for {}", f.name);
            assert_eq!(nc, mst.num_counters, "num_counters mismatch for {}", f.name);
        }

        let mut inst_mod = orig.clone();
        let stats = instrument_module(&mut inst_mod, PgoTarget::Elf, "/tmp/pgo-rt", false);
        verify_module(&inst_mod).unwrap();
        assert_eq!(stats.instrumented_funcs, 5);

        // Verify semantic equivalence of terminating instrumented functions via interpreter.
        {
            let mut i_orig = forge_interp::Interpreter::new(&orig);
            let mut i_inst = forge_interp::Interpreter::new(&inst_mod);
            for c in [0i32, 1, 5] {
                assert_eq!(
                    i_orig.call("diamond", &[forge_interp::Val::i32(c)]).unwrap(),
                    i_inst.call("diamond", &[forge_interp::Val::i32(c)]).unwrap()
                );
                assert_eq!(
                    i_orig.call("loop_sum", &[forge_interp::Val::i32(c)]).unwrap(),
                    i_inst.call("loop_sum", &[forge_interp::Val::i32(c)]).unwrap()
                );
                assert_eq!(
                    i_orig.call("with_unreachable", &[forge_interp::Val::i32(c)]).unwrap(),
                    i_inst.call("with_unreachable", &[forge_interp::Val::i32(c)]).unwrap()
                );
            }
            for tag in [0i32, 2, 99] {
                assert_eq!(
                    i_orig.call("switch_trap", &[forge_interp::Val::i32(tag)]).unwrap(),
                    i_inst.call("switch_trap", &[forge_interp::Val::i32(tag)]).unwrap()
                );
            }
        }

        // Build a valid `.fprof` file from the embedded metadata blob + exact trace counters.
        let tag = format!("{:016x}", stats.mod_hash);
        let meta_id = inst_mod.decls.data_by_name(&format!("__forge_pgo_meta_{tag}")).unwrap();
        let cnt_id = inst_mod.decls.data_by_name(&format!("__forge_pgo_counters_{tag}")).unwrap();
        let meta_blob = &inst_mod.decls.datas[meta_id.index()].bytes;
        assert_eq!(inst_mod.decls.datas[cnt_id.index()].bytes.len(), (stats.total_counters as usize) * 8);

        // Helper to simulate MST non-tree counter increments for a set of block traces.
        let trace_counters = |f: &Function, traces: &[&[usize]]| -> Vec<u64> {
            let mst = CfgMst::build(f);
            let mut counters = vec![0u64; mst.num_counters as usize];
            let inc = |counters: &mut [u64], src: usize, dst: usize| {
                let ei = mst
                    .edges
                    .iter()
                    .position(|e| e.src == src && e.dst == dst)
                    .unwrap_or_else(|| panic!("missing edge {src}->{dst} in {}", f.name));
                if let Some(ci) = mst.edges[ei].counter_idx {
                    counters[ci as usize] += 1;
                }
            };
            for trace in traces {
                let first = mst.rpo_idx[trace[0]] as usize;
                inc(&mut counters, mst.v_root, first);
                for w in trace.windows(2) {
                    let u = mst.rpo_idx[w[0]] as usize;
                    let v = mst.rpo_idx[w[1]] as usize;
                    inc(&mut counters, u, v);
                }
                let last = mst.rpo_idx[*trace.last().unwrap()] as usize;
                inc(&mut counters, last, mst.v_root);
            }
            counters
        };

        let mut all_counters: Vec<u64> = Vec::new();
        // 1. diamond: 3 runs via block1, 1 run via block2.
        let f_diamond = orig.body(orig.decls.func_by_name("diamond").unwrap()).unwrap();
        all_counters.extend(trace_counters(
            f_diamond,
            &[&[0, 1, 3], &[0, 1, 3], &[0, 1, 3], &[0, 2, 3]],
        ));
        // 2. loop_sum: 2 runs (one with 3 iterations, one with 0 iterations).
        let f_loop = orig.body(orig.decls.func_by_name("loop_sum").unwrap()).unwrap();
        all_counters.extend(trace_counters(
            f_loop,
            &[&[0, 1, 2, 1, 2, 1, 2, 1, 3], &[0, 1, 3]],
        ));
        // 3. with_unreachable: 2 runs via block1, 1 run via block2 (block3 unreachable).
        let f_unreach = orig.body(orig.decls.func_by_name("with_unreachable").unwrap()).unwrap();
        all_counters.extend(trace_counters(f_unreach, &[&[0, 1], &[0, 1], &[0, 2]]));
        // 4. infinite_loop: entry counter = 2, back-edge counter = 50.
        let f_inf = orig.body(orig.decls.func_by_name("infinite_loop").unwrap()).unwrap();
        let inf_mst = CfgMst::build(f_inf);
        assert!(inf_mst.edges.iter().any(|e| e.is_synthetic_infinite_exit));
        let mut inf_counters = vec![0u64; inf_mst.num_counters as usize];
        for e in &inf_mst.edges {
            if let Some(ci) = e.counter_idx {
                if e.src == inf_mst.v_root && e.dst == 0 {
                    inf_counters[ci as usize] = 2;
                } else {
                    inf_counters[ci as usize] = 50;
                }
            }
        }
        all_counters.extend(inf_counters);
        // 5. switch_trap: 2 runs via block1, 1 via block2 (trap), 3 via block3.
        let f_sw = orig.body(orig.decls.func_by_name("switch_trap").unwrap()).unwrap();
        all_counters.extend(trace_counters(
            f_sw,
            &[&[0, 1], &[0, 1], &[0, 2], &[0, 3], &[0, 3], &[0, 3]],
        ));

        assert_eq!(all_counters.len(), stats.total_counters as usize);

        let mut fprof = meta_blob.clone();
        for &c in &all_counters {
            fprof.extend_from_slice(&c.to_le_bytes());
        }
        let checksum = forge_ir::pgo::fnv1a_u64_slice(&all_counters);
        fprof.extend_from_slice(&checksum.to_le_bytes());
        fprof.extend_from_slice(&FPROF_TRAILER_MAGIC.to_le_bytes());

        let profile = PgoProfile::read_bytes(&fprof).expect("valid .fprof round-trip");
        assert_eq!(profile.len(), 5);

        let mut applied = orig.clone();
        let apply_stats = apply_profile(&mut applied, &profile);
        assert_eq!(apply_stats.total, 5);
        assert_eq!(apply_stats.matched, 5);
        assert_eq!(apply_stats.mismatched, 0);
        assert_eq!(apply_stats.missing, 0);
        assert_eq!(apply_stats.hot, 5);
        assert_eq!(apply_stats.cold, 0);

        let check_counts = |name: &str, expected_entry: u64, expected_blocks: &[u64]| {
            let fid = applied.decls.func_by_name(name).unwrap();
            let f = applied.body(fid).unwrap();
            assert_eq!(f.pgo_entry_count, Some(expected_entry), "{name} entry count");
            assert_eq!(f.pgo_block_counts, expected_blocks, "{name} block counts");
        };
        check_counts("diamond", 4, &[4, 3, 1, 4]);
        check_counts("loop_sum", 2, &[2, 5, 3, 2]);
        check_counts("with_unreachable", 3, &[3, 2, 1, 0]);
        check_counts("infinite_loop", 2, &[2, 50]);
        check_counts("switch_trap", 6, &[6, 2, 1, 3]);
    }
}
