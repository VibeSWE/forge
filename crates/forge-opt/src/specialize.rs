//! Copies of a function for the constants its callers pass.
//!
//! ```text
//! walk(graph, trace: bool) {            walk.spec.1(graph, _) {
//!   while let Some(u) = queue.pop() {     while let Some(u) = queue.pop() {
//!     if trace { print(&u) }        =>
//!     for &v in graph[u] { .. }             for &v in graph[u] { .. }
//!   }                                     }
//! }                                     }
//! ```
//! A function too large to inline that its callers configure with a flag or
//! a mode tests it on every turn of its loops. The test itself costs little.
//! What it guards costs more: a call there makes the values of the loop
//! cross it, and an argument passed by address (`&u`, for a formatter) keeps
//! the variable in memory on the turns that never print it. The call site
//! knows the answer, so it gets a copy of the function without the test.
//!
//! Run once per module between inlining and the late pipeline (after what
//! inlining could do with the same constants is done), at O2 and O3, not for
//! size. The functions are taken callers first, so that a copy which hands
//! its constant on to another function is a call site of that one like any
//! other:
//! * the **candidates** are functions defined here for good (no weak or
//!   `comdat` definition, no copy of another object's body), not recursive
//!   ([`crate::inline::sccs`]), not variadic, called directly with constant
//!   integers;
//! * [`solve`] says which blocks are left of the body with the constants of
//!   a site, following them through arithmetic, compares and block
//!   parameters. Only the constants that decide a branch in a loop are in
//!   the signature of a copy: sites that differ in the others share it;
//! * the **gain** ([`weigh`]) counts, by the loops around them, the tests
//!   that go, the calls that go with them, and the stack slots whose address
//!   only those calls took. Some test has to go from a loop, one of the
//!   callee or one around the call. What is left of the body may cost
//!   [`COST_PER_GAIN`] for each unit of gain, up to a limit per level;
//! * a function gets at most [`MAX_CLONES`] copies, and all copies together
//!   are limited to a share of the module ([`MODULE_SHARE`]).
//!
//! A copy is a local function with the signature of the original (the
//! constant is still passed), its own name (`f.spec.1`) and its attributes:
//! one that must not be inlined stays a call. The original keeps its body,
//! its symbol and its address for every other use. It goes when nothing
//! uses it any more; a local function all of whose calls agree is
//! specialized where it is, without a copy.
//!
//! `FORGE_NO_SPECIALIZE=1` turns the pass off, `FORGE_PRINT_SPECIALIZE=1`
//! prints what it decides.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::pgo::PGO_COUNT_UNKNOWN;
use crate::util::{edge, iconst_of, inst_blocks, is_backend_intrinsic, mask, num_edges};
use crate::{OptLevel, PassCtx};

/// Copies of one function, at most.
const MAX_CLONES: usize = 3;
/// Combinations of constants looked at for one function, the ones with the
/// most call sites first.
const MAX_TRIED: usize = 8;
/// What a copy may cost ([`crate::inline::inline_cost`]) for each unit of
/// gain. A test in a single loop pays for a copy of a small body only, one
/// in an inner loop for one of 128, together with a call it guarded for 256.
const COST_PER_GAIN: usize = 16;
/// The largest copy, at O3 and at O2.
const MAX_COST: usize = 600;
const MAX_COST_O2: usize = 300;
/// All copies together: one part in this many of the module, or
/// [`MODULE_MIN`] if that is more.
const MODULE_SHARE: usize = 10;
const MODULE_MIN: usize = 1200;
/// Rounds over the blocks [`solve`] makes before it gives up.
const MAX_ROUNDS: usize = 8;

/// The parameters a copy fixes, with their values, by index.
type Consts = SmallVec<[(u16, u128); 4]>;

/// A direct call that passes constants.
struct Site {
    caller: FuncId,
    call: Inst,
    consts: Consts,
}

/// What [`run`] did.
pub(crate) struct Done {
    /// Functions whose body changed where it is.
    pub changed: Vec<FuncId>,
    /// Copies made: the last functions of the module.
    pub clones: usize,
}

fn disabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_NO_SPECIALIZE").is_ok_and(|v| v != "0"))
}

fn print_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_PRINT_SPECIALIZE").is_ok_and(|v| v != "0"))
}

/// The passes a specialized body goes through: the dead side of each test
/// goes, then what only it kept in memory.
const CLEANUP: &[&str] = &["cfg_simplify", "sroa", "instcombine", "cse", "memcpyopt", "dse", "eqprop", "dce", "jump_thread", "cfg_simplify", "instcombine", "dce", "cfg_simplify", "compact"];

/// The loop depth of every block of a caller, and where its calls are.
struct Places {
    block_of: Vec<Block>,
    depth: Vec<u32>,
}

impl Places {
    fn new(f: &Function) -> Places {
        Places { block_of: inst_blocks(f), depth: loop_depths(f) }
    }
}

fn loop_depths(f: &Function) -> Vec<u32> {
    let ana = crate::util::analyses_loops(f);
    let li = ana.li();
    li.block_loop.iter().map(|l| l.map_or(0, |l| li.loops[l as usize].depth)).collect()
}

/// Specializes the functions of `m` for their constant arguments, but
/// those in `waiting`: their wide slots stay in memory until the late
/// pipeline has inlined what takes them by address. `attrs` gives what is
/// known of the callees of a function.
pub(crate) fn run<'a>(m: &mut Module, level: OptLevel, waiting: &BitSet, attrs: &dyn Fn(FuncId) -> Option<crate::fnattr::AttrView<'a>>) -> Done {
    let mut done = Done { changed: Vec::new(), clones: 0 };
    if level < OptLevel::O2 || disabled() {
        return done;
    }
    let nf = m.decls.funcs.len();
    m.bodies.resize_with(nf, || None);
    // The call graph, and the calls with constants by callee.
    let mut succ: Vec<Vec<FuncId>> = vec![Vec::new(); nf];
    let mut recursive = BitSet::new(nf);
    let mut calls = vec![0u32; nf];
    let mut sites: Vec<Vec<Site>> = (0..nf).map(|_| Vec::new()).collect();
    let mut addr_taken = BitSet::new(nf);
    let seen = forge_ir::threads::par_map(nf, 64, |id| {
        let f = m.bodies[id].as_ref()?;
        let (mut next, mut itself) = (Vec::new(), false);
        let mut named: SmallVec<[FuncId; 4]> = SmallVec::new();
        for (_, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if callee.index() == id {
                        itself = true;
                    } else if m.bodies[callee.index()].is_some() && !next.contains(&callee) {
                        next.push(callee);
                    }
                }
                InstData::SymbolAddr { sym: Symbol::Func(g), .. } => named.push(g),
                _ => {}
            }
        }
        Some((next, itself, named, sites_of(f, FuncId::new(id), &m.decls), crate::inline::inline_cost(f)))
    });
    let mut module_cost = 0;
    for (id, x) in seen.into_iter().enumerate() {
        let Some((next, itself, named, found, cost)) = x else { continue };
        succ[id] = next;
        if itself {
            recursive.insert(id);
        }
        for g in named {
            addr_taken.insert(g.index());
        }
        add_sites(found, &mut calls, &mut sites);
        module_cost += cost;
    }
    if sites.iter().all(|s| s.is_empty()) {
        return done;
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                addr_taken.insert(g.index());
            }
        }
    }
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        addr_taken.insert(p.index());
    }
    let family = crate::inline::sccs(nf, &succ);
    let mut members = vec![0u32; nf];
    for &c in &family {
        members[c as usize] += 1;
    }
    // Callers first: a family is numbered after those it calls.
    let mut order: Vec<usize> = (0..nf).filter(|&g| !sites[g].is_empty()).collect();
    order.extend((0..nf).filter(|&g| sites[g].is_empty() && m.bodies[g].is_some()));
    order.sort_by_key(|&g| std::cmp::Reverse(family[g]));
    let mut budget = (module_cost / MODULE_SHARE).max(MODULE_MIN);
    let mut places: FxHashMap<FuncId, Places> = FxHashMap::default();
    for g in order {
        let gid = FuncId::new(g);
        if sites[g].is_empty() || waiting.contains(g) || recursive.contains(g) || members[family[g] as usize] > 1 {
            continue;
        }
        let Some(body) = m.bodies[g].as_ref().filter(|b| eligible(b, m.decls.func(gid), level)) else { continue };
        let branches = param_branches(body);
        if branches.is_empty() {
            continue;
        }
        // Where the sites are, and what each fixes of what a branch tests.
        let mut groups: Vec<Group> = Vec::new();
        let mut group_idx: FxHashMap<Consts, usize> = FxHashMap::default();
        for s in &sites[g] {
            let consts = deciding(&s.consts, &branches);
            if consts.is_empty() {
                continue;
            }
            let caller = m.bodies[s.caller.index()].as_ref().unwrap();
            let p = places.entry(s.caller).or_insert_with(|| Places::new(caller));
            let b = p.block_of[s.call.index()];
            let count = caller.pgo_block_counts.get(b.index()).copied().unwrap_or(PGO_COUNT_UNKNOWN);
            if caller.blocks[b.index()].cold || m.decls.func(s.caller).cold || count == 0 {
                continue;
            }
            let depth = p.depth[b.index()];
            if let Some(&idx) = group_idx.get(&consts) {
                groups[idx].sites += 1;
                groups[idx].depth = groups[idx].depth.max(depth);
            } else {
                group_idx.insert(consts.clone(), groups.len());
                groups.push(Group { consts, sites: 1, depth, gain: 0, cost: 0 });
            }
        }
        groups.sort_by_key(|x| std::cmp::Reverse(x.sites));
        groups.truncate(MAX_TRIED);
        let max_cost = if level >= OptLevel::O3 && crate::capped(level, body) >= OptLevel::O3 { MAX_COST } else { MAX_COST_O2 };
        let depth = if groups.is_empty() { Vec::new() } else { loop_depths(body) };
        let mut chosen: Vec<Group> = Vec::new();
        for mut x in groups {
            let Some(mut live) = solve(body, &x.consts) else { continue };
            // Only what decides a test in a loop is part of the signature.
            let used = used_params(&branches, &live, |b| weight(depth[b.index()] + x.depth) > 0);
            let given = x.consts.len();
            x.consts.retain(|&mut (k, _)| used >> k & 1 != 0);
            if x.consts.is_empty() {
                continue;
            }
            if x.consts.len() < given {
                let Some(l) = solve(body, &x.consts) else { continue };
                live = l;
            }
            if let Some(c) = chosen.iter_mut().find(|c| c.consts == x.consts) {
                c.sites += x.sites;
                continue;
            }
            (x.gain, x.cost) = weigh(body, &m.decls, &live, &depth, x.depth);
            let fits = x.gain > 0 && x.cost <= max_cost.min(x.gain.saturating_mul(COST_PER_GAIN));
            if print_enabled() {
                eprintln!("specialize: {} for {:?}: gain {} cost {} at {} sites{}", m.decls.func(gid).name, x.consts, x.gain, x.cost, x.sites, if fits { "" } else { ", left alone" });
            }
            if fits {
                chosen.push(x);
            }
        }
        chosen.sort_by_key(|x| std::cmp::Reverse(x.gain * x.sites as usize));
        chosen.truncate(MAX_CLONES);
        let mut taken = vec![false; sites[g].len()];
        for x in chosen {
            // Every call that passes these constants, the ones in cold
            // blocks too, takes the copy.
            let matching: Vec<usize> = (0..taken.len())
                .filter(|&k| !taken[k] && x.consts.iter().all(|c| sites[g][k].consts.contains(c)))
                .collect();
            if matching.is_empty() {
                continue;
            }
            let d = m.decls.func(gid);
            let in_place = d.linkage == Linkage::Local && !d.is_root() && !addr_taken.contains(g) && matching.len() == calls[g] as usize;
            if !in_place && x.cost > budget {
                continue;
            }
            let id = if in_place {
                places.remove(&gid);
                gid
            } else {
                budget -= x.cost;
                let count = site_count(m, &places, matching.iter().map(|&k| &sites[g][k]));
                let id = copy_of(m, gid, count);
                debug_assert_eq!(id.index(), calls.len());
                calls.push(0);
                sites.push(Vec::new());
                done.clones += 1;
                for &k in &matching {
                    taken[k] = true;
                    let s = &sites[g][k];
                    let InstData::Call { callee, .. } = m.bodies[s.caller.index()].as_mut().unwrap().inst_mut(s.call) else { unreachable!() };
                    *callee = id;
                }
                calls[g] -= matching.len() as u32;
                calls[id.index()] = matching.len() as u32;
                id
            };
            let mut f = m.bodies[id.index()].take().unwrap();
            if in_place {
                // Its calls are counted again once it is cleaned up.
                for (_, i) in f.layout_insts() {
                    if let InstData::Call { callee, .. } = *f.inst(i) {
                        calls[callee.index()] -= 1;
                        sites[callee.index()].retain(|s| s.caller != gid);
                    }
                }
                done.changed.push(gid);
            }
            fix_params(&mut f, &x.consts);
            let cx = PassCtx { decls: &m.decls, level: crate::capped(level, &f), attrs: attrs(gid) };
            crate::run_passes(CLEANUP, &mut f, &cx);
            add_sites(sites_of(&f, id, &m.decls), &mut calls, &mut sites);
            m.bodies[id.index()] = Some(f);
            if in_place {
                break;
            }
        }
    }
    if done.clones > 0 {
        crate::inline::remove_dead_functions(m);
    }
    if crate::options().verify_each && (done.clones > 0 || !done.changed.is_empty()) {
        forge_ir::verify::verify_module(m).unwrap_or_else(|e| panic!("specialize: {e}"));
    }
    done
}

/// Call sites that fix the same parameters to the same values.
struct Group {
    consts: Consts,
    sites: u32,
    /// The deepest loop of a caller one of them is in.
    depth: u32,
    gain: usize,
    cost: usize,
}

/// Adds what [`sites_of`] found in a function.
fn add_sites((called, passing): (Vec<FuncId>, Vec<(FuncId, Site)>), calls: &mut [u32], sites: &mut [Vec<Site>]) {
    for g in called {
        calls[g.index()] += 1;
    }
    for (g, s) in passing {
        sites[g.index()].push(s);
    }
}

/// The callee of every call of `f`, and the calls that pass constants to a
/// function with a body.
fn sites_of(f: &Function, id: FuncId, decls: &ModuleDecls) -> (Vec<FuncId>, Vec<(FuncId, Site)>) {
    let (mut called, mut passing) = (Vec::new(), Vec::new());
    for (_, i) in f.layout_insts() {
        let InstData::Call { callee, args } = *f.inst(i) else { continue };
        called.push(callee);
        let d = decls.func(callee);
        if callee == id || !d.linkage.is_strong_definition() || d.cold || d.noreturn {
            continue;
        }
        let args = f.list(args);
        if args.len() != d.sig.params.len() {
            continue;
        }
        let consts: Consts = args
            .iter()
            .zip(&d.sig.params)
            .enumerate()
            .take(64)
            .filter(|(_, (_, p))| matches!(p.purpose, ArgPurpose::Normal) && p.ty.is_int() && p.ty != Type::I128)
            .filter_map(|(k, (&a, p))| {
                let (ty, bits) = iconst_of(f, a)?;
                (ty == p.ty).then(|| (k as u16, mask(ty, bits)))
            })
            .collect();
        if !consts.is_empty() {
            passing.push((callee, Site { caller: id, call: i, consts }));
        }
    }
    (called, passing)
}

/// Whether the body may be copied for some of its callers.
fn eligible(f: &Function, d: &FuncDecl, level: OptLevel) -> bool {
    d.linkage.is_strong_definition()
        && d.comdat.is_none()
        && !d.cold
        && !d.noreturn
        && f.sig == d.sig
        && f.sig.variadic_from.is_none()
        && f.layout.len() > 1
        && f.entry_block().is_some_and(|e| f.block_params(e).len() == f.sig.params.len())
        && f.opt_size == OptSize::None
        && crate::capped(level, f) >= OptLevel::O2
        && f.pgo_entry_count != Some(0)
}

/// A branch whose condition is computed from parameters and constants.
struct ParamBranch {
    block: Block,
    /// The parameters it reads.
    params: u64,
    /// One of them may be enough (`trace & other`).
    partial: bool,
}

/// The [`ParamBranch`]es of `f`.
fn param_branches(f: &Function) -> Vec<ParamBranch> {
    let Some(entry) = f.entry_block() else { return Vec::new() };
    // Per value: the parameters it is computed from, if from nothing else
    // but constants, and whether some may be enough.
    let mut from: Vec<Option<(u64, bool)>> = vec![None; f.values.len()];
    for (k, &p) in f.block_params(entry).iter().enumerate().take(64) {
        if f.value_type(p).is_int() {
            from[p.index()] = Some((1 << k, false));
        }
    }
    let mut out = Vec::new();
    let get = |from: &[Option<(u64, bool)>], v: Value| {
        let v = f.resolve(v);
        from[v.index()].or_else(|| iconst_of(f, v).map(|_| (0, false)))
    };
    // (A definition comes before its uses in the layout, or the value is
    // not followed: nothing is lost but a candidate.)
    for (b, i) in f.layout_insts() {
        let both = |x: Option<(u64, bool)>, y: Option<(u64, bool)>| x.zip(y).map(|(x, y)| (x.0 | y.0, x.1 | y.1));
        let r = match *f.inst(i) {
            InstData::Binary { op: BinaryOp::Band | BinaryOp::Bor, args: [x, y] } => match (get(&from, x), get(&from, y)) {
                (Some(x), None) | (None, Some(x)) if x.0 != 0 => Some((x.0, true)),
                (x, y) => both(x, y),
            },
            InstData::Binary { op, args: [x, y] } if !op.is_float() => both(get(&from, x), get(&from, y)),
            InstData::Icmp { args: [x, y], .. } => both(get(&from, x), get(&from, y)),
            InstData::Unary { arg, ty, .. } if ty.is_int() => get(&from, arg),
            InstData::Select { cond, args: [x, y] } => both(get(&from, cond), both(get(&from, x), get(&from, y))),
            InstData::Brif { cond: v, .. } | InstData::Switch { arg: v, .. } => {
                if let Some((params, partial)) = get(&from, v)
                    && params != 0
                {
                    out.push(ParamBranch { block: b, params, partial });
                }
                None
            }
            _ => None,
        };
        if r.is_some() {
            from[f.first_result(i).index()] = r;
        }
    }
    out
}

/// The constants of a call that some branch of the callee may depend on
/// with nothing left unknown.
fn deciding(consts: &Consts, branches: &[ParamBranch]) -> Consts {
    let known = consts.iter().fold(0u64, |m, &(k, _)| m | 1 << k);
    let mut used = 0u64;
    for b in branches {
        if b.params & !known == 0 || b.partial {
            used |= b.params & known;
        }
    }
    consts.iter().copied().filter(|&(k, _)| used >> k & 1 != 0).collect()
}

/// The parameters tested by the branches of `counts` blocks that `live`
/// has one way out of.
fn used_params(branches: &[ParamBranch], live: &Live, counts: impl Fn(Block) -> bool) -> u64 {
    branches.iter().filter(|b| live.only[b.block.index()].is_some() && counts(b.block)).fold(0, |m, b| m | b.params)
}

/// What is left of a body once some parameters are constants.
struct Live {
    /// The blocks that can still run.
    blocks: BitSet,
    /// The one way out of a block whose branch is decided.
    only: Vec<Option<Block>>,
    /// The instructions left with a value that is not a constant.
    varies: BitSet,
}

#[derive(Clone, Copy, PartialEq)]
enum Known {
    Unseen,
    Const(u128),
    Varies,
}

impl Known {
    fn merge(&mut self, o: Known) -> bool {
        let n = match (*self, o) {
            (Known::Unseen, x) | (x, Known::Unseen) => x,
            (x, y) if x == y => x,
            _ => Known::Varies,
        };
        n != std::mem::replace(self, n)
    }
}

/// Sparse conditional constant propagation over `f` with `consts` for its
/// parameters. `None` if no branch of a block that can run is decided, or
/// after [`MAX_ROUNDS`] rounds over the blocks. (It only estimates: the
/// passes that clean the copy up fold it.)
fn solve(f: &Function, consts: &Consts) -> Option<Live> {
    let entry = f.entry_block()?;
    let mut vals = vec![Known::Unseen; f.values.len()];
    for (k, &p) in f.block_params(entry).iter().enumerate() {
        vals[p.index()] = consts.iter().find(|c| usize::from(c.0) == k).map_or(Known::Varies, |c| Known::Const(c.1));
    }
    let mut blocks = BitSet::new(f.blocks.len());
    blocks.insert(entry.index());
    let mut only: Vec<Option<Block>> = vec![None; f.blocks.len()];
    let mut order = f.layout.clone();
    if let Some(p) = order.iter().position(|&b| b == entry) {
        order.swap(0, p);
    }
    let get = |vals: &[Known], v: Value| {
        let v = f.resolve(v);
        match iconst_of(f, v) {
            Some((ty, bits)) => Known::Const(mask(ty, bits)),
            None => vals[v.index()],
        }
    };
    for round in 0.. {
        if round == MAX_ROUNDS {
            return None;
        }
        let mut changed = false;
        for &b in &order {
            if !blocks.contains(b.index()) {
                continue;
            }
            for &i in f.block_insts(b) {
                if f.num_results(i) == 0 {
                    continue;
                }
                let r = f.first_result(i);
                let n = result_of(f, i, &|v| get(&vals, v));
                changed |= vals[r.index()].merge(n);
                for r in f.inst_results(i).skip(1) {
                    changed |= vals[r.index()].merge(Known::Varies);
                }
            }
            let Some(t) = f.terminator(b) else { continue };
            let taken: Option<usize> = match *f.inst(t) {
                InstData::Brif { cond, .. } => match get(&vals, cond) {
                    Known::Const(c) => Some(usize::from(c == 0)),
                    Known::Unseen => continue,
                    Known::Varies => None,
                },
                InstData::Switch { arg, table } => match get(&vals, arg) {
                    Known::Const(c) => {
                        let d = &f.switches[table.index()];
                        let to = d.cases.iter().find(|x| x.0 as u128 == c).map_or(d.default, |x| x.1);
                        (0..num_edges(f, t)).find(|&e| edge(f, t, e) == to)
                    }
                    Known::Unseen => continue,
                    Known::Varies => None,
                },
                _ => None,
            };
            only[b.index()] = taken.map(|e| edge(f, t, e).block);
            for e in 0..num_edges(f, t) {
                if taken.is_some_and(|x| x != e) {
                    continue;
                }
                let to = edge(f, t, e);
                changed |= blocks.insert(to.block.index());
                for (&a, &p) in f.list(to.args).iter().zip(f.block_params(to.block)) {
                    let n = get(&vals, a);
                    changed |= vals[p.index()].merge(n);
                }
            }
        }
        if !changed {
            break;
        }
    }
    if only.iter().all(|o| o.is_none()) {
        return None;
    }
    let mut varies = BitSet::new(f.insts.len());
    for (_, i) in f.layout_insts() {
        if f.num_results(i) != 1 || !matches!(vals[f.first_result(i).index()], Known::Const(_)) {
            varies.insert(i.index());
        }
    }
    Some(Live { blocks, only, varies })
}

/// What `i` gives, for the operands `get` knows.
fn result_of(f: &Function, i: Inst, get: &dyn Fn(Value) -> Known) -> Known {
    use Known::*;
    // Unseen until every operand is, then what `fold` makes of constants.
    let two = |x: Value, y: Value, fold: &dyn Fn(u128, u128) -> Option<u128>| match (get(x), get(y)) {
        (Const(x), Const(y)) => fold(x, y).map_or(Varies, Const),
        (Varies, _) | (_, Varies) => Varies,
        _ => Unseen,
    };
    match *f.inst(i) {
        InstData::Iconst { ty, imm } => Const(mask(ty, imm as u128)),
        InstData::Binary { op, args: [x, y] } if !op.is_float() => {
            let ty = f.value_type(f.first_result(i));
            let absorbing = match op {
                BinaryOp::Band => Some(0),
                BinaryOp::Bor => Some(mask(ty, u128::MAX)),
                _ => None,
            };
            if absorbing.is_some_and(|a| get(x) == Const(a) || get(y) == Const(a)) {
                return Const(absorbing.unwrap());
            }
            two(x, y, &|x, y| crate::fold::binary(op, ty, x, y))
        }
        InstData::Icmp { cc, args: [x, y] } if f.value_type(x).is_int() => {
            let ty = f.value_type(x);
            two(x, y, &|x, y| Some(u128::from(crate::fold::icmp(cc, ty, x, y))))
        }
        InstData::Unary { op, ty, arg } if ty.is_int() && f.value_type(arg).is_int() && op != UnaryOp::NonNull => match get(arg) {
            Const(x) => crate::fold::unary(op, f.value_type(arg), ty, x).map_or(Varies, Const),
            x => x,
        },
        InstData::Select { cond, args: [x, y] } => match get(cond) {
            Const(c) => get(if c != 0 { x } else { y }),
            Unseen => Unseen,
            Varies => {
                let mut r = get(x);
                r.merge(get(y));
                r
            }
        },
        _ => Varies,
    }
}

/// How much more often a block runs than its function, as far as its loop
/// depth says, in units of gain: nothing is gained outside loops.
fn weight(depth: u32) -> usize {
    [0, 2, 8, 16][depth.min(3) as usize]
}

/// The gain of keeping only `live` of `f`, and what that costs. `depth` is
/// the loop depth of the blocks, `around` that of the call. The gain is 0
/// unless a test goes from a block that runs in a loop.
fn weigh(f: &Function, decls: &ModuleDecls, live: &Live, depth: &[u32], around: u32) -> (usize, usize) {
    let weight = |b: Block| weight(depth[b.index()] + around);
    let mut tests = 0;
    let mut gone_calls = 0;
    let mut cost = 0;
    // Per slot: whether what is left passes its address on, whether what
    // goes did, and the most often its memory is accessed in what is left.
    #[derive(Clone, Copy, Default)]
    struct Use {
        kept: bool,
        gone: bool,
        access: usize,
    }
    let mut slots = vec![Use::default(); f.slots.len()];
    let mut slot_of: FxHashMap<Value, StackSlot> = FxHashMap::default();
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::StackAddr { slot, .. } => {
                slot_of.insert(f.first_result(i), slot);
            }
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                if let Some(&s) = slot_of.get(&f.resolve(arg)) {
                    slot_of.insert(f.first_result(i), s);
                }
            }
            _ => {}
        }
    }
    for &b in &f.layout {
        let w = weight(b);
        let kept = live.blocks.contains(b.index());
        if kept && live.only[b.index()].is_some() && !f.blocks[b.index()].cold {
            tests += w;
        }
        for &i in f.block_insts(b) {
            if kept {
                let decided = live.only[b.index()].is_some() && f.inst(i).is_terminator();
                if live.varies.contains(i.index()) && !decided {
                    cost += crate::inline::inst_cost_with_decls(f, decls, i);
                }
            } else {
                match *f.inst(i) {
                    InstData::Call { callee, .. } if decls.func(callee).noreturn || is_backend_intrinsic(decls.func(callee)) => {}
                    InstData::Call { .. } | InstData::CallIndirect { .. } => gone_calls += w,
                    _ => {}
                }
            }
            let direct = match *f.inst(i) {
                InstData::Load { addr, .. } => Some((addr, None)),
                InstData::Store { addr, value, .. } => Some((addr, Some(value))),
                InstData::Unary { op: UnaryOp::NonNull, .. } => continue,
                _ => None,
            };
            f.for_each_arg(i, |v| {
                let Some(&s) = slot_of.get(&f.resolve(v)) else { return };
                let u = &mut slots[s.index()];
                match direct {
                    Some((addr, value)) if addr == v && value != Some(v) => {
                        if kept {
                            u.access = u.access.max(w);
                        }
                    }
                    _ if kept => u.kept = true,
                    _ => u.gone = true,
                }
            });
        }
    }
    if tests == 0 {
        return (0, cost);
    }
    let freed: usize = slots.iter().filter(|u| u.gone && !u.kept).map(|u| u.access).sum();
    (tests + gone_calls + freed, cost)
}

/// How often the calls `sites` run, when the profile says.
fn site_count<'a>(m: &Module, places: &FxHashMap<FuncId, Places>, sites: impl Iterator<Item = &'a Site>) -> Option<(u64, PgoTrust)> {
    let mut sum = 0u64;
    let mut trust = PgoTrust::Exact;
    for s in sites {
        let f = m.bodies[s.caller.index()].as_ref()?;
        let b = match places.get(&s.caller) {
            Some(p) => p.block_of[s.call.index()],
            None => f.layout.iter().copied().find(|&b| f.block_insts(b).contains(&s.call))?,
        };
        let c = f.pgo_block_counts.get(b.index()).copied().filter(|&c| c != PGO_COUNT_UNKNOWN)?;
        sum = sum.saturating_add(c);
        trust = trust.max(f.blocks[b.index()].pgo_trust);
    }
    Some((sum, trust))
}

/// Adds a copy of `g` with the profile of the specialized calls.
fn copy_of(m: &mut Module, g: FuncId, count: Option<(u64, PgoTrust)>) -> FuncId {
    let d = m.decls.func(g).clone();
    let name = (1..).map(|k| format!("{}.spec.{k}", d.name)).find(|n| m.decls.func_by_name(n).is_none()).unwrap();
    let mut f = m.bodies[g.index()].as_deref().unwrap().clone();
    f.name.clone_from(&name);
    if let (Some((count, trust)), Some(entry)) = (count, f.pgo_entry_count) {
        // Both shares depend on the sites as well as the original block.
        // As for inlining, a fractional count loses precision when scaled.
        let moved = count.min(entry);
        let share = |body: &mut Function, of: u64| {
            body.pgo_entry_count = Some(of);
            for (c, b) in body.pgo_block_counts.iter_mut().zip(&mut body.blocks) {
                b.pgo_trust = b.pgo_trust.max(trust);
                if of == 0 {
                    *c = 0;
                } else if !matches!(*c, 0 | PGO_COUNT_UNKNOWN) {
                    let product = u128::from(*c) * u128::from(of);
                    let scaled = (product / u128::from(entry)).clamp(1, u128::from(crate::pgo::PGO_COUNT_MAX));
                    if scaled * u128::from(entry) != product {
                        b.pgo_trust = b.pgo_trust.max(PgoTrust::Rounded);
                    }
                    *c = scaled as u64;
                }
            }
        };
        share(&mut f, moved);
        share(m.bodies[g.index()].as_mut().unwrap(), entry - moved);
    }
    let id = m.declare_func(&name, d.sig.clone(), Linkage::Local);
    m.decls.funcs[id.index()] = FuncDecl {
        name: name.clone(),
        linkage: Linkage::Local,
        wasm_import: None,
        addr_significant: false,
        used: false,
        ..d
    };
    if let Some(&home) = m.decls.home.get(g.index()) {
        m.decls.home.resize(id.index(), u32::MAX);
        m.decls.home.push(home);
    }
    if let Some(dbg) = m.decls.debug.as_deref_mut() {
        if let Some(e) = dbg.funcs.iter().find(|e| e.func == g) {
            let e = DebugFunc { func: id, linkage_name: name, ..e.clone() };
            dbg.funcs.push(e);
        }
        let mut cloned_vars = Vec::new();
        dbg.for_each_var(g, |v| cloned_vars.push(DebugVar { func: id, ..v.clone() }));
        dbg.vars.extend(cloned_vars);
    }
    m.define_func(id, f);
    id
}

/// Gives the uses of the parameters in `consts` their values. The
/// parameters stay, unused.
fn fix_params(f: &mut Function, consts: &Consts) {
    f.resolve_all_aliases();
    let Some(entry) = f.entry_block() else { return };
    let insts: Vec<Inst> = f.layout_insts().map(|(_, i)| i).collect();
    let mut known: SmallVec<[(Value, Value); 4]> = SmallVec::new();
    let mut defs: SmallVec<[Inst; 4]> = SmallVec::new();
    for &(k, bits) in consts {
        let p = f.block_params(entry)[usize::from(k)];
        let ty = f.value_type(p);
        let imm = crate::util::sext(ty, bits) as i64;
        let i = f.make_inst(InstData::Iconst { ty, imm }, &[ty]);
        defs.push(i);
        known.push((p, f.first_result(i)));
    }
    for i in insts {
        f.map_args(i, |v| known.iter().find(|x| x.0 == v).map_or(v, |x| x.1));
    }
    f.blocks[entry.index()].insts.splice(0..0, defs);
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};

    /// `@walk` keeps its position in a slot, whose address `@show` takes
    /// when `trace` is set. `@main` calls it once with the flag and in a
    /// loop without.
    const WALK: &str = r#"
decl @print(i64) import
func @show(i64) local noinline {
block0(p: i64):
  x = load.i64 p
  call @print(x)
  return
}
func @walk(i64, i8) -> i64 local noinline {
  ss0 = slot 8 align 8
block0(n: i64, trace: i8):
  p = stack_addr ss0
  z = iconst.i64 0
  one = iconst.i64 1
  store z, p
  jump block1(z)
block1(acc: i64):
  i = load.i64 p
  c = icmp ult i, n
  brif c, block2, block5
block2:
  brif trace, block3, block4
block3:
  call @show(p)
  jump block4
block4:
  j = load.i64 p
  acc2 = iadd acc, j
  next = iadd j, one
  store next, p
  jump block1(acc2)
block5:
  return acc
}
func @main(i64) -> i64 export {
block0(n: i64):
  on = iconst.i8 1
  off = iconst.i8 0
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  first = call @walk(three, on)
  jump block1(z, first)
block1(i: i64, sum: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  r = call @walk(i, off)
  next = iadd i, one
  sum2 = iadd sum, r
  jump block1(next, sum2)
block3:
  return sum
}
"#;

    /// Runs the pass on `src` and checks every exported function of one
    /// `i64` against the original for each argument.
    fn specialize_at(src: &str, args: &[i64], level: OptLevel) -> (Module, Done) {
        let orig = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
        let m = orig.clone();
        specialize_module(&orig, m, args, level)
    }

    fn specialize_module(orig: &Module, mut m: Module, args: &[i64], level: OptLevel) -> (Module, Done) {
        forge_ir::verify::verify_module(&m).unwrap();
        let done = run(&mut m, level, &BitSet::new(0), &|_| None);
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        assert_eq!(m.bodies.len(), m.decls.funcs.len());
        for (id, f) in orig.defined_funcs() {
            if orig.decls.func(id).linkage != Linkage::Export || f.sig.params.len() != 1 {
                continue;
            }
            for &n in args {
                let before = run_outcome(orig, id, &[Val::i64(n)], 200_000);
                let after = run_outcome(&m, id, &[Val::i64(n)], 200_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{}({n}): {e}\n{m}", f.name));
            }
        }
        (m, done)
    }

    fn specialize(src: &str, args: &[i64]) -> (Module, Done) {
        specialize_at(src, args, OptLevel::O3)
    }

    /// No copy, and no body touched.
    fn left_alone(src: &str) {
        let (m, done) = specialize(src, &[0, 3]);
        assert!(done.clones == 0 && done.changed.is_empty(), "{m}");
        assert!(!m.to_string().contains(".spec."), "{m}");
    }

    fn body(m: &Module, name: &str) -> String {
        let id = m.decls.func_by_name(name).unwrap_or_else(|| panic!("no @{name}\n{m}"));
        forge_ir::print::function_to_string(m.body(id).unwrap_or_else(|| panic!("@{name} is gone\n{m}")), Some(&m.decls))
    }

    fn edit(src: &str, from: &str, to: &str) -> String {
        assert!(src.contains(from), "{from}");
        src.replace(from, to)
    }

    /// `WALK` with the flag tested outside of its callers' reach: the call
    /// with the flag set passes what it read.
    fn one_constant() -> String {
        edit(WALK, "  first = call @walk(three, on)\n", "  big = icmp ugt n, three\n  first = call @walk(three, big)\n")
    }

    #[test]
    fn the_loop_without_the_flag_keeps_its_variable_in_a_register() {
        let (m, done) = specialize(&one_constant(), &[0, 1, 3, 5]);
        assert_eq!((done.clones, done.changed.len()), (1, 0), "{m}");
        let copy = body(&m, "walk.spec.1");
        assert_eq!(copy.matches("brif").count(), 1, "only the loop test is left\n{copy}");
        for gone in ["stack_addr", "slot", "load", "store", "call"] {
            assert!(!copy.contains(gone), "{gone}\n{copy}");
        }
        // The call that may trace goes to the original, as it was.
        let orig = forge_ir::parse::parse_module(&one_constant()).unwrap();
        assert_eq!(body(&m, "walk"), body(&orig, "walk"));
        let main = body(&m, "main");
        assert_eq!((main.matches("call @walk(").count(), main.matches("call @walk.spec.1(").count()), (1, 1), "{main}");
        let d = m.decls.func(m.decls.func_by_name("walk.spec.1").unwrap());
        assert!(d.linkage == Linkage::Local && d.inline == InlineHint::Never);
    }

    #[test]
    fn both_values_of_the_flag_leave_no_test() {
        // One copy, then the calls left agree: the function itself changes.
        let (m, done) = specialize(WALK, &[0, 1, 3, 5]);
        assert_eq!((done.clones, done.changed.len()), (1, 1), "{m}");
        for name in ["walk", "walk.spec.1"] {
            assert_eq!(body(&m, name).matches("brif").count(), 1, "{m}");
        }
        let traced = if body(&m, "walk").contains("call @show") { "walk" } else { "walk.spec.1" };
        assert!(body(&m, traced).contains("stack_addr"));
        let main = m.decls.func_by_name("main").unwrap();
        let log = run_outcome(&m, main, &[Val::i64(4)], 100_000).log;
        assert_eq!(log.len(), 3, "the traced call alone prints: {log:?}");
    }

    #[test]
    fn exported_function_keeps_its_body() {
        let src = edit(WALK, "func @walk(i64, i8) -> i64 local noinline", "func @walk(i64, i8) -> i64 export noinline");
        let (m, done) = specialize(&src, &[0, 3]);
        assert_eq!((done.clones, done.changed.len()), (2, 0), "{m}");
        let orig = forge_ir::parse::parse_module(&src).unwrap();
        assert_eq!(body(&m, "walk"), body(&orig, "walk"));
        assert_eq!(m.decls.func(m.decls.func_by_name("walk").unwrap()).linkage, Linkage::Export);
    }

    #[test]
    fn taken_address_still_names_the_original() {
        let src = edit(&one_constant(), "  z = iconst.i64 0\n  one = iconst.i64 1\n  three", "  fp = symbol_addr @walk\n  z = iconst.i64 0\n  one = iconst.i64 1\n  three");
        let src = edit(&src, "func @main(i64) -> i64 export {\n", "func @main(i64) -> i64 export {\n  sig0 = (i64, i8) -> i64\n");
        // The flag of the indirect call is a constant too: it is no site.
        let src = edit(&src, "first = call @walk(three, big)", "first = call_indirect sig0, fp(three, on)");
        let (m, done) = specialize(&src, &[0, 1, 5]);
        // Every direct call agrees, but the address may be called with
        // anything.
        assert_eq!((done.clones, done.changed.len()), (1, 0), "{m}");
        let orig = forge_ir::parse::parse_module(&src).unwrap();
        assert_eq!(body(&m, "walk"), body(&orig, "walk"));
        assert!(body(&m, "main").contains("symbol_addr @walk\n"));
        // Indirect calls alone give nothing.
        left_alone(&edit(&src, "r = call @walk(i, off)", "r = call_indirect sig0, fp(i, off)"));
        // Nor is a function in a table changed where it is.
        let table = edit(WALK, "walk(three, on)", "walk(three, off)") + "data @table export rodata align 8 zero 8 reloc 0 @walk\n";
        let (m, done) = specialize(&table, &[0, 3]);
        assert_eq!((done.clones, done.changed.len()), (1, 0), "{m}");
    }

    #[test]
    fn calls_that_agree_change_the_function_itself() {
        let (m, done) = specialize(&edit(WALK, "walk(three, on)", "walk(three, off)"), &[0, 1, 3, 5]);
        assert_eq!((done.clones, done.changed.len()), (0, 1), "{m}");
        let walk = body(&m, "walk");
        assert!(!walk.contains("stack_addr") && !walk.contains("call"), "{walk}");
    }

    #[test]
    fn recursive_functions_are_left_alone() {
        let own = edit(WALK, "  jump block1(acc2)\nblock5:", "  big = icmp ugt j, n\n  brif big, block6, block1(acc2)\nblock6:\n  deep = call @walk(one, trace)\n  jump block1(deep)\nblock5:");
        left_alone(&own);
        let through = edit(&own, "deep = call @walk(one, trace)", "deep = call @again(one, trace)")
            + "func @again(i64, i8) -> i64 local noinline {\nblock0(n: i64, t: i8):\n  r = call @walk(n, t)\n  return r\n}\n";
        left_alone(&through);
    }

    #[test]
    fn functions_that_wait_are_left_alone() {
        let mut m = forge_ir::parse::parse_module(WALK).unwrap();
        let mut waiting = BitSet::new(m.decls.funcs.len());
        waiting.insert(m.decls.func_by_name("walk").unwrap().index());
        let done = run(&mut m, OptLevel::O3, &waiting, &|_| None);
        assert!(done.clones == 0 && done.changed.is_empty(), "{m}");
    }

    #[test]
    fn what_gains_nothing_is_left_alone() {
        // The flag is tested once, before the loop, and no call is in one.
        left_alone(&edit(
            &edit(&edit(WALK, "  r = call @walk(i, off)\n", "  r = iadd i, first\n"), "  brif trace, block3, block4\nblock3:\n  call @show(p)\n  jump block4\n", "  jump block4\n"),
            "  store z, p\n  jump block1(z)",
            "  store z, p\n  brif trace, block3, block6\nblock3:\n  call @show(p)\n  jump block6\nblock6:\n  jump block1(z)",
        ));
        // The flag changes in the loop: the argument decides no test there.
        let src = edit(WALK, "jump block1(z)\nblock1(acc: i64):", "jump block1(z, trace)\nblock1(acc: i64, t: i8):");
        let src = edit(&src, "  brif trace, block3, block4", "  brif t, block3, block4");
        left_alone(&edit(&src, "  jump block1(acc2)\nblock5", "  odd = icmp ugt j, one\n  jump block1(acc2, odd)\nblock5"));
        // Cold code is not worth a copy.
        left_alone(&edit(&edit(WALK, "block2:\n  r = call", "block2: cold\n  r = call"), "  first = call @walk(three, on)\n", "  first = iconst.i64 0\n"));
        left_alone(&edit(WALK, "func @walk(i64, i8) -> i64 local noinline", "func @walk(i64, i8) -> i64 local noinline cold"));
        // A large body, for one test a turn.
        let mut work = String::from("  w0 = iadd i, one\n");
        for k in 0..MAX_COST {
            work += &format!("  w{} = bxor w{k}, n\n", k + 1);
        }
        left_alone(&edit(&edit(WALK, "  brif trace, block3", &format!("{work}  brif trace, block3")), "acc2 = iadd acc, j", &format!("acc2 = iadd acc, w{MAX_COST}")));
    }

    #[test]
    fn only_definitions_that_are_final_are_copied() {
        for linkage in ["weak", "weak_odr", "once_odr"] {
            let src = edit(WALK, "func @walk(i64, i8) -> i64 local", &format!("func @walk(i64, i8) -> i64 {linkage}"));
            if forge_ir::parse::parse_module(&src).is_ok() {
                left_alone(&src);
            }
        }
        let mut m = forge_ir::parse::parse_module(WALK).unwrap();
        let walk = m.decls.func_by_name("walk").unwrap();
        m.decls.funcs[walk.index()].linkage = Linkage::Weak;
        let orig = m.clone();
        let (m, done) = specialize_module(&orig, m, &[3], OptLevel::O3);
        assert_eq!((done.clones, done.changed.len()), (0, 0), "{m}");
    }

    #[test]
    fn not_for_size_nor_below_o2() {
        for size in [OptSize::Size, OptSize::MinSize] {
            let mut m = forge_ir::parse::parse_module(WALK).unwrap();
            let walk = m.decls.func_by_name("walk").unwrap();
            m.bodies[walk.index()].as_mut().unwrap().opt_size = size;
            let orig = m.clone();
            let (m, done) = specialize_module(&orig, m, &[3], OptLevel::O3);
            assert_eq!((done.clones, done.changed.len()), (0, 0), "{m}");
        }
        for (level, clones) in [(OptLevel::O0, 0), (OptLevel::O1, 0), (OptLevel::O2, 1)] {
            let (m, done) = specialize_at(&one_constant(), &[3], level);
            assert_eq!(done.clones, clones, "{m}");
        }
    }

    #[test]
    fn a_copy_hands_its_constant_on() {
        // `@outer` only passes the flag: known in its copy alone.
        let src = edit(&one_constant(), "func @main(", r#"func @outer(i64, i8) -> i64 export noinline {
block0(n: i64, trace: i8):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z)
block1(i: i64, sum: i64):
  c = icmp ult i, n
  brif c, block2, block5
block2:
  brif trace, block3, block4
block3:
  call @print(i)
  jump block4
block4:
  r = call @walk(i, trace)
  next = iadd i, one
  sum2 = iadd sum, r
  jump block1(next, sum2)
block5:
  return sum
}
func @main("#);
        let src = edit(&src, "r = call @walk(i, off)", "r = call @outer(i, off)");
        let (m, done) = specialize(&src, &[0, 1, 5]);
        assert_eq!(done.clones, 2, "{m}");
        assert!(body(&m, "outer.spec.1").contains("call @walk.spec.1("), "{m}");
        assert!(body(&m, "outer").contains("call @walk("), "{m}");
    }

    #[test]
    fn calls_that_differ_elsewhere_share_a_copy() {
        // `n` is a constant of every call, but no test is decided by it.
        let src = edit(&one_constant(), "  r = call @walk(i, off)\n", "  two = iconst.i64 2\n  r0 = call @walk(two, off)\n  r1 = call @walk(three, off)\n  r = iadd r0, r1\n");
        let (m, done) = specialize(&src, &[0, 1, 5]);
        assert_eq!(done.clones, 1, "{m}");
        assert_eq!(body(&m, "main").matches("call @walk.spec.1(").count(), 2, "{m}");
    }

    #[test]
    fn a_test_before_the_loops_is_not_in_the_signature() {
        // `n` is a constant too, and decides a test that runs once a call.
        let src = edit(&one_constant(), "  store z, p\n  jump block1(z)", "  store z, p\n  big = icmp ugt n, one\n  brif big, block6, block1(z)\nblock6:\n  jump block1(one)");
        let src = edit(&src, "block1(i: i64, sum: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  r = call @walk(i, off)\n", "block1(i: i64, sum: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  r = iadd i, one\n");
        let src = edit(&src, "block3:\n  return sum\n", "block3:\n  two = iconst.i64 2\n  nine = iconst.i64 9\n  r1 = call @walk(two, off)\n  r2 = call @walk(nine, off)\n  s1 = iadd sum, r1\n  s2 = iadd s1, r2\n  return s2\n");
        let (m, done) = specialize(&src, &[0, 1, 5]);
        assert_eq!(done.clones, 1, "{m}");
        assert_eq!(body(&m, "main").matches("call @walk.spec.1(").count(), 2, "{m}");
    }

    #[test]
    fn a_function_has_few_copies() {
        let mut calls = String::new();
        let mut last = "r0".to_string();
        for k in 0..6 {
            calls += &format!("  m{k} = iconst.i8 {k}\n  c{k} = call @walk(i, m{k})\n");
            if k > 0 {
                let prev = if k == 1 { "c0".to_string() } else { last.clone() };
                calls += &format!("  r{k} = iadd {prev}, c{k}\n");
                last = format!("r{k}");
            }
        }
        calls += &format!("  r = iadd {last}, z\n");
        let src = edit(&one_constant(), "  r = call @walk(i, off)\n", &calls);
        let src = edit(&src, "  brif trace, block3, block4", "  four = iconst.i8 4\n  low = icmp ult trace, four\n  odd = band trace, one8\n  both = band low, odd\n  brif both, block3, block4");
        let src = edit(&src, "block0(n: i64, trace: i8):\n", "block0(n: i64, trace: i8):\n  one8 = iconst.i8 1\n");
        let (m, done) = specialize(&src, &[0, 2, 4]);
        assert_eq!(done.clones, MAX_CLONES, "{m}");
    }

    #[test]
    fn both_profile_shares_keep_estimates_and_record_rounding() {
        use PgoTrust::{Exact, Guess, Rounded};
        let mut m = forge_ir::parse::parse_module(WALK).unwrap();
        let g = m.decls.func_by_name("walk").unwrap();
        let f = m.bodies[g.index()].as_mut().unwrap();
        f.pgo_entry_count = Some(10);
        f.pgo_block_counts = vec![10, 15, 20, 10, 0, PGO_COUNT_UNKNOWN];
        f.blocks[2].pgo_trust = Guess;
        f.blocks[3].pgo_trust = Rounded;
        let copy = copy_of(&mut m, g, Some((3, Exact)));
        for (id, counts) in [(g, [7, 10, 14, 7]), (copy, [3, 4, 6, 3])] {
            let f = m.body(id).unwrap();
            assert_eq!(f.pgo_block_counts[..4], counts);
            assert_eq!(f.pgo_block_counts[4..], [0, PGO_COUNT_UNKNOWN]);
            assert_eq!(f.blocks[..4].iter().map(|b| b.pgo_trust).collect::<Vec<_>>(), [Exact, Rounded, Guess, Rounded]);
        }
    }

    #[test]
    fn the_profile_is_shared_out() {
        let mut m = forge_ir::parse::parse_module(&one_constant()).unwrap();
        let orig = m.clone();
        let id = |n: &str| orig.decls.func_by_name(n).unwrap().index();
        let set = |f: &mut Function, entry: u64, counts: &[u64]| {
            f.pgo_entry_count = Some(entry);
            f.pgo_block_counts = counts.to_vec();
        };
        set(m.bodies[id("main")].as_mut().unwrap(), 1, &[1, 10, 9, 1]);
        m.bodies[id("main")].as_mut().unwrap().blocks[2].pgo_trust = PgoTrust::Guess;
        set(m.bodies[id("walk")].as_mut().unwrap(), 10, &[10, 110, 100, 10, 100, 10]);
        let (m, done) = specialize_module(&orig, m, &[0, 5], OptLevel::O3);
        assert_eq!(done.clones, 1, "{m}");
        let entry = |n: &str| m.body(m.decls.func_by_name(n).unwrap()).unwrap().pgo_entry_count;
        assert_eq!((entry("walk"), entry("walk.spec.1")), (Some(1), Some(9)));
        for name in ["walk", "walk.spec.1"] {
            let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
            assert_eq!(f.blocks[f.entry_block().unwrap().index()].pgo_trust, PgoTrust::Guess);
        }
        // Calls that never ran get no copy.
        let mut never = orig.clone();
        set(never.bodies[id("main")].as_mut().unwrap(), 1, &[1, 1, 0, 1]);
        let (m, done) = specialize_module(&orig, never, &[0, 5], OptLevel::O3);
        assert_eq!(done.clones, 0, "{m}");
    }

    #[test]
    fn unwinding_runs_the_same_cleanup() {
        // `@step` throws at 2: the copy has the edges of the original, and
        // the landing pad reads the variable that left the slot.
        let src = edit(&one_constant(), "decl @print(i64) import\n", r#"unwind
decl @print(i64) import
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(i64) import noreturn cold
func @step(i64) local noinline {
block0(x: i64):
  two = iconst.i64 2
  c = icmp eq x, two
  brif c, block1, block2
block1:
  call @__forge_test_throw(x)
  return
block2:
  return
}
"#);
        let src = edit(&src, "  j = load.i64 p\n", "  q = load.i64 p\n  call @step(q)\n  invoke block7, unwind block6\nblock6:\n  e = landingpad\n  at = load.i64 p\n  call @print(at)\n  call @_Unwind_Resume(e)\n  trap 1\nblock7:\n  j = load.i64 p\n");
        let (m, done) = specialize(&src, &[0, 1, 2, 3, 5]);
        assert_eq!(done.clones, 1, "{m}");
        let copy = body(&m, "walk.spec.1");
        assert!(copy.contains("landingpad") && copy.contains("call @print"), "{copy}");
        assert!(!copy.contains("stack_addr"), "{copy}");
    }

    #[test]
    fn whole_pipeline_makes_the_copy_and_runs_the_same() {
        let src = edit(&one_constant(), "func @walk(i64, i8) -> i64 local noinline", "func @walk(i64, i8) -> i64 export noinline");
        let orig = forge_ir::parse::parse_module(&src).unwrap();
        let main = orig.decls.func_by_name("main").unwrap();
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut m = orig.clone();
            crate::inline::optimize_module_with_inlining(&mut m, level);
            forge_ir::verify::verify_module(&m).unwrap();
            for n in [0, 1, 3, 4, 6] {
                let args = [Val::i64(n)];
                check_refines(&run_outcome(&orig, main, &args, 100_000), &run_outcome(&m, main, &args, 100_000)).unwrap_or_else(|e| panic!("main({n}): {e}\n{m}"));
            }
            let copies = m.defined_funcs().filter(|(_, f)| f.name.contains(".spec.")).count();
            assert_eq!(copies, usize::from(level >= OptLevel::O2), "{m}");
            if copies > 0 {
                let copy = body(&m, "walk.spec.1");
                assert!(!copy.contains("stack_addr") && !copy.contains("call"), "{copy}");
            }
        }
    }

    #[test]
    fn grow_on_stack_visits_specialized_functions() {
        // A live realloc wrapper makes growbuf scan every body, including
        // the copy of walk created after the initial call graph was built.
        let src = one_constant() + r#"
decl @__rust_realloc(i64, i64, i64, i64) -> i64 import nounwind
decl @__rust_dealloc(i64, i64, i64) import nounwind
func @grow(i64, i64, i64, i64) -> i64 export {
block0(p: i64, old: i64, align: i64, new: i64):
  q = call @__rust_realloc(p, old, align, new)
  return q
}
"#;
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            crate::inline::optimize_module_with_inlining(&mut m, level);
            forge_ir::verify::verify_module(&m).unwrap();
            assert!(body(&m, "main").contains("call @walk.spec.1("), "{m}");
            assert!(body(&m, "grow").contains("call @__rust_realloc("), "{m}");
        }
    }

    #[test]
    fn home_and_names_stay_unique() {
        let mut m = forge_ir::parse::parse_module(&(one_constant() + "func @walk.spec.1() export {\nblock0:\n  return\n}\n")).unwrap();
        m.decls.home = vec![7; m.decls.funcs.len()];
        let orig = m.clone();
        let (m, done) = specialize_module(&orig, m, &[0, 5], OptLevel::O3);
        assert_eq!(done.clones, 1, "{m}");
        let id = m.decls.func_by_name("walk.spec.2").unwrap();
        assert_eq!((m.decls.home.len(), m.decls.home[id.index()]), (m.decls.funcs.len(), 7));
        assert!(body(&m, "main").contains("call @walk.spec.2("), "{m}");
    }

    #[test]
    fn debug_vars_are_copied_to_specialized_clones() {
        let mut m = forge_ir::parse::parse_module(&one_constant()).unwrap();
        let walk = m.decls.func_by_name("walk").unwrap();
        m.decls.debug = Some(Box::new(DebugInfo {
            producer: "test".into(),
            name: "test.rs".into(),
            comp_dir: ".".into(),
            files: vec!["test.rs".into()],
            funcs: vec![DebugFunc { func: walk, name: "walk".into(), linkage_name: "walk".into(), file: 0, line: 1 }],
            vars: vec![
                DebugVar {
                    func: walk,
                    name: "n".into(),
                    type_name: "i64".into(),
                    type_size: 8,
                    type_kind: DebugTypeKind::Signed,
                    file: 0,
                    line: 1,
                    arg: true,
                    slot: None,
                    offset: 0,
                },
                DebugVar {
                    func: walk,
                    name: "pos".into(),
                    type_name: "i64".into(),
                    type_size: 8,
                    type_kind: DebugTypeKind::Signed,
                    file: 0,
                    line: 2,
                    arg: false,
                    slot: Some(0),
                    offset: 0,
                },
            ],
            level: DebugLevel::Full,
        }));
        let orig = m.clone();
        let (m, done) = specialize_module(&orig, m, &[0, 3], OptLevel::O3);
        assert_eq!(done.clones, 1, "{m}");
        let spec = m.decls.func_by_name("walk.spec.1").unwrap();
        let dbg = m.decls.debug.as_ref().unwrap();
        let mut names = Vec::new();
        dbg.for_each_var(spec, |v| names.push((v.name.clone(), v.arg, v.slot)));
        assert_eq!(names, vec![("n".into(), true, None), ("pos".into(), false, Some(0))]);
        assert!(dbg.vars.is_sorted_by_key(|v| v.func));
    }

    #[test]
    fn many_distinct_constants_respect_group_cap() {
        let mut calls = String::new();
        let mut last = "r0".to_string();
        for k in 0..24 {
            calls += &format!("  m{k} = iconst.i8 {k}\n  c{k} = call @walk(i, m{k})\n");
            if k > 0 {
                let prev = if k == 1 { "c0".to_string() } else { last.clone() };
                calls += &format!("  r{k} = iadd {prev}, c{k}\n");
                last = format!("r{k}");
            }
        }
        calls += &format!("  r = iadd {last}, z\n");
        let src = edit(&one_constant(), "  r = call @walk(i, off)\n", &calls);
        let src = edit(&src, "  brif trace, block3, block4", "  lim = iconst.i8 4\n  low = icmp ult trace, lim\n  odd = band trace, one8\n  both = band low, odd\n  brif both, block3, block4");
        let src = edit(&src, "block0(n: i64, trace: i8):\n", "block0(n: i64, trace: i8):\n  one8 = iconst.i8 1\n");
        let (m, done) = specialize(&src, &[0, 2]);
        assert_eq!(done.clones, MAX_CLONES, "{m}");
    }

    #[test]
    fn many_distinct_constants_keeps_most_used_groups() {
        // Place MAX_TRIED + 2 single-site constants before a repeated constant
        // so that only sorting before truncating to MAX_TRIED keeps it.
        let mut calls = String::new();
        let mut last = "c1".to_string();
        for k in 1..=(MAX_TRIED + 2) {
            calls += &format!("  m{k} = iconst.i8 {k}\n  c{k} = call @walk(i, m{k})\n");
            if k > 1 {
                calls += &format!("  r{k} = iadd {last}, c{k}\n");
                last = format!("r{k}");
            }
        }
        calls += &format!("  cz0 = call @walk(i, off)\n  cz1 = call @walk(i, off)\n  rz0 = iadd {last}, cz0\n  r = iadd rz0, cz1\n");
        let src = edit(&one_constant(), "  r = call @walk(i, off)\n", &calls);
        let (m, done) = specialize(&src, &[0, 2]);
        assert_eq!(done.clones, MAX_CLONES, "{m}");
        let spec1 = body(&m, "walk.spec.1");
        assert!(!spec1.contains("call @show") && !spec1.contains("stack_addr"), "{spec1}");
        assert_eq!(body(&m, "main").matches("call @walk.spec.1(").count(), 2, "{m}");
    }
}
