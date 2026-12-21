//! Constant offsets folded back into the accesses that use them.
//!
//! Loop-invariant code motion takes `t = p + C` out of a loop when `t` is
//! the base of a table read inside it (`r.tables[LITLEN_TABLE].fast_lookup
//! [i]` in `miniz_oxide`'s inflate loop: four tables at four offsets of one
//! struct). On AArch64 that saves an add per access (`[x, i, lsl #1]` has no
//! displacement); x86-64 addressing has one (`[p + i*2 + C]`), and every
//! such `t` held across the loop is a register the loop no longer has. Here
//! each access through `t` reads `p` plus the constant instead, when every
//! use of `t` is such an access (directly, or through `t + x` used only as
//! addresses), so `t` dies and only `p` stays live:
//!
//! ```text
//! t = iadd p, 512            ...
//! a = iadd i2, t        =>   a = iadd i2, p
//! v = load.i16 a             v = load.i16 a+512
//! ```
//! The same bytes are read and written: only how the address is spelled
//! changes.

use forge_ir::*;
use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use rustc_hash::FxHashMap;

#[derive(Clone, Copy)]
enum Base {
    Reg(Value),
    Data(DataId),
}

/// `t = p + C` (possibly behind a `nonnull`), or a data symbol
/// with a folded addend. Never reinterpret function or TLS addresses.
fn offset_base(f: &Function, t: Value) -> Option<(Base, i32)> {
    let mut v = f.resolve(t);
    if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
        v = f.resolve(arg);
    }
    if f.value_type(v) != Type::I64 {
        return None;
    }
    if let &InstData::SymbolAddr { sym: Symbol::Data(id), offset } = f.value_inst_data(v)? {
        return Some((Base::Data(id), offset));
    }
    let &InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = f.value_inst_data(v)? else { return None };
    let k = |x: Value| match f.value_inst_data(f.resolve(x)) {
        Some(&InstData::Iconst { imm, .. }) => Some(imm),
        _ => None,
    };
    let (p, c) = match (k(a), k(b)) {
        (None, Some(c)) => (a, c),
        (Some(c), None) => (b, c),
        _ => return None,
    };
    Some((Base::Reg(f.resolve(p)), i32::try_from(c).ok()?))
}

/// The address operand of a load or store, and its offset.
fn access(d: &InstData) -> Option<(Value, i32)> {
    match *d {
        InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } => Some((addr, offset)),
        _ => None,
    }
}

/// `func` with the accesses through such `t` rebased on `p`, or `None`
/// when there is none.
pub(crate) fn rebase(func: &Function) -> Option<Function> {
    let f = func;
    // Cheap test first: an access whose address is `t` or `t + x`.
    let through = |a: Value| -> Option<Value> {
        let a = f.resolve(a);
        if offset_base(f, a).is_some() {
            return Some(a);
        }
        let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(a)? else { return None };
        [x, y].into_iter().map(|v| f.resolve(v)).find(|&v| offset_base(f, v).is_some())
    };
    if !f.layout_insts().any(|(_, i)| access(f.inst(i)).is_some_and(|(a, _)| through(a).is_some())) {
        return None;
    }
    // Only collect the layout for the repeated scans below when there
    // is an address to investigate.
    let mut insts = Vec::with_capacity(f.insts.len());
    let nv = f.values.len();
    let mut uses = vec![0u32; nv];
    // Uses as the address of an access.
    let mut addr_uses = vec![0u32; nv];
    for (_, i) in f.layout_insts() {
        insts.push(i);
        f.for_each_arg(i, |v| uses[f.resolve(v).index()] += 1);
        if let Some((a, _)) = access(f.inst(i)) {
            let a = f.resolve(a);
            // A store of the address itself is no address use.
            if !matches!(*f.inst(i), InstData::Store { value, .. } if f.resolve(value) == a) {
                addr_uses[a.index()] += 1;
            }
        }
    }
    // `t` -> the uses that fold: direct accesses, plus each `t + x` whose
    // only uses are accesses.
    let mut folds = vec![0u32; nv];
    let mut sums: Vec<(Value, Value)> = Vec::new(); // (t + x, t)
    for &i in &insts {
        let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = *f.inst(i) else { continue };
        let a = f.first_result(i);
        if f.value_type(a) != Type::I64 || uses[a.index()] == 0 || addr_uses[a.index()] != uses[a.index()] {
            continue;
        }
        let (x, y) = (f.resolve(x), f.resolve(y));
        if x == y {
            continue;
        }
        if let Some(t) = [x, y].into_iter().find(|&v| offset_base(f, v).is_some()) {
            folds[t.index()] += 1;
            sums.push((a, t));
        }
    }
    for v in 0..nv {
        folds[v] += addr_uses[v];
    }
    // Every use of `t` folds, and `t` is the only use of the add behind a
    // `nonnull`.
    let rebased = |t: Value| -> Option<(Base, i32)> {
        let (p, c) = offset_base(f, t)?;
        if folds[t.index()] != uses[t.index()] {
            return None;
        }
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(t)
            && uses[f.resolve(arg).index()] != 1
        {
            return None;
        }
        Some((p, c))
    };
    // Every access through each rebased `t` must take the larger offset.
    // Wave29.rebase_eq: the encoded disp32 must sign-extend to the
    // mathematical sum. Never wrap or truncate that sum.
    let displacement = |o: i32, c: i32| i32::try_from(i64::from(o) + i64::from(c)).ok();
    let mut symbols = Vec::new();
    let mut ok = vec![true; nv];
    let sum_of: FxHashMap<Value, Value> = sums.iter().copied().collect();
    for &i in &insts {
        let Some((a, o)) = access(f.inst(i)) else { continue };
        let a = f.resolve(a);
        let t = sum_of.get(&a).copied().unwrap_or(a);
        if let Some((base, c)) = rebased(t) {
            if displacement(o, c).is_none() {
                ok[t.index()] = false;
            } else if let Base::Data(id) = base {
                symbols.push((i, t, id, c, a != t));
            }
        }
    }
    // A purely fixed-offset group can use RIP-relative addressing or
    // short-lived bases. Keeping a base across calls in a field visitor
    // costs spills. Require an indexed lookup (no RIP + index encoding)
    // and distinct offsets in the same natural loop.
    let mut share = FxHashMap::default();
    let mut placement = FxHashMap::default();
    if symbols.len() >= 2 {
        let cfg = Cfg::compute(f);
        let dt = DomTree::compute(f, &cfg);
        let li = LoopInfo::compute(f, &cfg, &dt);
        let mut groups = FxHashMap::default();
        let mut accesses = symbols.into_iter().peekable();
        for (b, i) in f.layout_insts() {
            let Some((_, t, id, c, indexed)) = accesses.next_if(|s| s.0 == i) else { continue };
            let Some(l) = li.block_loop[b.index()] else { continue };
            if ok[t.index()] {
                let group: &mut Vec<_> = groups.entry((id, l)).or_default();
                group.push((t, c, indexed));
            }
        }
        for ((id, _), group) in groups {
            if group.iter().any(|&(_, _, indexed)| indexed) && group.iter().any(|&(_, c, _)| c != group[0].1) {
                share.extend(group.iter().map(|&(t, _, _)| (t, id)));
            }
        }
        // Wave29.placement_eq: the base must reach every rewritten use,
        // including uses outside the qualifying loop. For an indexed
        // access the add needs the base, possibly well before the load.
        // Intersect dominators and remember the first use in that block.
        if !share.is_empty() {
            for (b, i) in f.layout_insts() {
                let t = match *f.inst(i) {
                    InstData::Binary { op: BinaryOp::Iadd, .. } => sum_of.get(&f.first_result(i)).copied(),
                    _ => access(f.inst(i)).map(|(a, _)| f.resolve(a)),
                };
                let Some(&id) = t.and_then(|t| share.get(&t)) else { continue };
                if !dt.is_reachable(b) {
                    continue;
                }
                let (at, before) = placement.entry(id).or_insert((b, Some(i)));
                while !dt.dominates(*at, b) {
                    *at = dt.idom(*at)?;
                    *before = None;
                }
                if *at == b && before.is_none() {
                    *before = Some(i);
                }
            }
            // Keep GOT materialization out of the loop but close to its
            // uses. In a preheader insert immediately before the branch.
            for (at, before) in placement.values_mut() {
                if let Some(l) = li.block_loop[at.index()]
                    && let Some(pre) = dt.idom(li.loops[l as usize].header)
                {
                    *at = pre;
                    *before = None;
                }
            }
        }
    }
    let plan = |t: Value| rebased(t).filter(|&(base, _)| ok[t.index()] && match base {
        Base::Reg(_) => true,
        Base::Data(id) => share.contains_key(&t) && placement.contains_key(&id),
    });
    if !insts.iter().any(|&i| {
        access(f.inst(i)).is_some_and(|(a, _)| {
            let a = f.resolve(a);
            plan(sum_of.get(&a).copied().unwrap_or(a)).is_some()
        })
    }) {
        return None;
    }
    let mut g = func.clone();
    // Preserve the symbol and let normal lowering choose PC-relative vs
    // GOT. Only the load/store displacement carries the original addend.
    let mut bases = FxHashMap::default();
    let mut base_reg = |g: &mut Function, base: Base| match base {
        Base::Reg(v) => v,
        Base::Data(id) => *bases.entry(id).or_insert_with(|| {
            let sym = Symbol::Data(id);
            let i = g.make_inst(InstData::SymbolAddr { sym, offset: 0 }, &[Type::I64]);
            let (at, before) = placement[&id];
            let insts = &mut g.blocks[at.index()].insts;
            let pos = before.map_or_else(|| insts.len() - 1, |use_| insts.iter().position(|&j| j == use_).unwrap());
            insts.insert(pos, i);
            g.first_result(i)
        }),
    };
    for &(a, t) in &sums {
        let Some((p, _)) = plan(t) else { continue };
        let p = base_reg(&mut g, p);
        let d = f.value_inst(a).expect("an add");
        g.map_args(d, |v| if f.resolve(v) == t { p } else { v });
    }
    for &i in &insts {
        let Some((a, _)) = access(f.inst(i)) else { continue };
        let a = f.resolve(a);
        let (t, sum) = match sum_of.get(&a) {
            Some(&t) => (t, true),
            None => (a, false),
        };
        let Some((p, c)) = plan(t) else { continue };
        let p = base_reg(&mut g, p);
        match g.insts[i.index()] {
            InstData::Load { ref mut addr, ref mut offset, .. } | InstData::Store { ref mut addr, ref mut offset, .. } => {
                if !sum {
                    *addr = p;
                }
                *offset = displacement(*offset, c).expect("checked by the plan");
            }
            _ => unreachable!(),
        }
    }
    Some(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLES: &str = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 512
  v3 = iadd v0, v2
  v4 = nonnull.i64 v3
  v5 = iadd v1, v4
  v6 = load.i16 v5
  v7 = load.i16 v4+2
  v8 = sext.i64 v6
  v9 = sext.i64 v7
  v10 = iadd v8, v9
  return v10
}
"#;

    fn rebased(src: &str) -> Option<String> {
        let m = forge_ir::parse::parse_module(src).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let g = rebase(f)?;
        Some(forge_ir::print::function_to_string(&g, Some(&m.decls)))
    }

    const SYMBOLS: &str = r#"
data @table local data align 8 = "0123456789abcdef"
data @other local data align 8 = "fedcba9876543210"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  s = symbol_addr @table+8
  t = symbol_addr @table+2
  p = iadd s, i
  x = load.i8 p-1
  y = load.i8 t+1
  store x, t
  a = uext.i64 x
  b = uext.i64 y
  c = iadd a, b
  d = iadd c, acc
  j = iadd i, one
  go = icmp ult j, n
  brif go, block1(j, d), block2
block2:
  return d
}
"#;

    #[test]
    fn shared_base_dominates_the_add_and_stays_close_to_the_loop() {
        let split = SYMBOLS.replace("  jump block1(z, z)", "  brif n, block3, block4
block4:
  return z
block3:
  jump block1(z, z)");
        // Move only the indexed add before the preheader. Its load still
        // belongs to the same loop as the other two accesses.
        let early = split.replace("  s = symbol_addr @table+8\n", "")
            .replace("  p = iadd s, i\n", "")
            .replace("  brif n,", "  s = symbol_addr @table+8\n  p = iadd s, n\n  brif n,");
        for (source, before_add) in [(split, false), (early, true)] {
            let mut m = forge_ir::parse::parse_module(&source).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            m.bodies[id.index()] = rebase(m.body(id).unwrap());
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let (b, sym) = f.layout_insts().find(|&(_, i)| matches!(
                f.inst(i), InstData::SymbolAddr { offset: 0, .. }
            )).unwrap();
            assert_eq!(Some(b) == f.entry_block(), before_add);
            let insts = f.block_insts(b);
            let next = insts[insts.iter().position(|&i| i == sym).unwrap() + 1];
            if before_add {
                assert!(matches!(f.inst(next), InstData::Binary { op: BinaryOp::Iadd, args } if args.contains(&f.first_result(sym))));
            } else {
                assert!(matches!(f.inst(next), InstData::Jump { .. }));
            }
        }
    }

    /// The first use in layout order need not dominate the rest: a use on
    /// a sibling exit path (A) or a loop body laid out before its
    /// preheader (B). The base must sit at the nearest common dominator,
    /// before its first use there.
    #[test]
    fn shared_base_is_placed_at_the_nearest_common_dominator() {
        let sibling = r#"
data @table local data align 8 = "0123456789abcdef"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  t = symbol_addr @table+2
  brif n, block3, block4
block4:
  w = load.i8 t+3
  r = uext.i64 w
  return r
block3:
  jump block1(z, z)
block1(i: i64, acc: i64):
  s = symbol_addr @table+8
  p = iadd s, i
  x = load.i8 p-1
  y = load.i8 t+1
  store x, t
  a = uext.i64 x
  b = uext.i64 y
  c = iadd a, b
  d = iadd c, acc
  j = iadd i, one
  go = icmp ult j, n
  brif go, block1(j, d), block2
block2:
  return d
}
"#;
        let body_first = r#"
data @table local data align 8 = "0123456789abcdef"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  brif n, block3, block4
block1(i: i64, acc: i64):
  t = symbol_addr @table+2
  y = load.i8 t+1
  x = load.i8 p-1
  store x, t
  a = uext.i64 x
  b = uext.i64 y
  c = iadd a, b
  d = iadd c, acc
  j = iadd i, one
  go = icmp ult j, n
  brif go, block1(j, d), block2
block3:
  s = symbol_addr @table+8
  p = iadd s, n
  jump block1(z, z)
block4:
  return z
block2:
  return d
}
"#;
        for (source, offsets) in [(sibling, vec![5, 7, 3, 2]), (body_first, vec![3, 7, 2])] {
            let mut m = forge_ir::parse::parse_module(source).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            m.bodies[id.index()] = rebase(m.body(id).unwrap());
            assert!(m.bodies[id.index()].is_some(), "{source}");
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let got: Vec<_> = f.layout_insts().filter_map(|(_, i)| access(f.inst(i)).map(|a| a.1)).collect();
            assert_eq!(got, offsets);
        }
    }

    #[test]
    fn share_table_displacements_only_for_address_uses_that_fit() {
        let m = forge_ir::parse::parse_module(SYMBOLS).unwrap();
        let mut opt = m.clone();
        let id = opt.decls.func_by_name("f").unwrap();
        opt.bodies[id.index()] = rebase(m.body(id).unwrap());
        forge_ir::verify::verify_module(&opt).unwrap();
        let f = opt.body(id).unwrap();
        let offsets: Vec<_> = f.layout_insts().filter_map(|(_, i)| access(f.inst(i)).map(|a| a.1)).collect();
        assert_eq!(offsets, [7, 3, 2]);
        let pre = f.block_insts(f.entry_block().unwrap());
        let base = f.first_result(pre[pre.len() - 2]);
        assert!(matches!(f.value_inst_data(base), Some(InstData::SymbolAddr { offset: 0, .. })));
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Iadd, args } if args.contains(&base))));
        for neg in [
            SYMBOLS.replace("  p = iadd s, i\n", "").replace("load.i8 p-1", "load.i8 s-1"),
            SYMBOLS.replace("@table+2", "@other+2"),
            SYMBOLS.replace("@table+2", "@table+8"),
            SYMBOLS.replace("store x, t", "store s, t"),
            SYMBOLS.replace("store x, t", "store p, t"),
            SYMBOLS.replace("t+1", "t+2147483647"),
            SYMBOLS.replace("p-1", "p+2147483647"),
            SYMBOLS.replace("brif go, block1(j, d), block2", "jump block2"),
        ] {
            assert_eq!(rebased(&neg), None, "{neg}");
        }
    }

    /// Both reads go through `p` with the offset in the access: `t` has no
    /// use left.
    #[test]
    fn table_reads_take_the_offset_in_their_displacement() {
        let t = rebased(TABLES).expect("rebased");
        assert!(t.contains("v5 = iadd v1, v0"), "{t}");
        assert!(t.contains("v6 = load.i16 v5+512"), "{t}");
        assert!(t.contains("v7 = load.i16 v0+514"), "{t}");
    }

    /// `t` is needed as a value anyway (stored, or added to something that
    /// is not only an address): nothing changes.
    #[test]
    fn a_base_with_other_uses_stays() {
        let stored = TABLES.replace("  return v10\n", "  store v4, v1\n  return v10\n");
        assert_eq!(rebased(&stored), None);
        let returned = TABLES.replace("  v10 = iadd v8, v9\n", "  v11 = iadd v8, v9\n  v10 = iadd v11, v5\n");
        assert_eq!(rebased(&returned), None);
    }
}
