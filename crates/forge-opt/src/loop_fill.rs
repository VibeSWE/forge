//! A fill in a counted loop that does other work is done before the loop
//! (`loop_fill`).
//!
//! ```text
//! p: jump h(0)                            p: memset a, 0, 64
//! h(i): store.i8 0, a + i                    jump h(0)
//!       n = load a+64                =>   h(i): n = load a+64
//!       store n + 1, a+64                       store n + 1, a+64
//!       brif (i == 63), e, h(i + 1)             brif (i == 63), e, h(i + 1)
//! ```
//! An array built one element at a time behind a guard that counts the
//! elements written so far (`core::array::from_fn`, the `ArrayBuilder` of
//! `generic-array`, an `ArrayVec` filled in a loop) stores to `a + i` and to
//! the count on every turn. The address of the element varies, so the
//! array stays in memory, and the count with it: `[0u8; 64]` built this
//! way costs 64 turns of a load, an add and two stores. [`crate::idiom`]
//! turns a loop into a `memset` only when the fill is all the loop does.
//! Here the loop stays, without the fill: `sroa` then takes the count out
//! of memory and `deadloop` removes what is left of the loop.
//!
//! A single-block loop `h` qualifies when:
//! * it is entered from one block, which ends in a jump to it, and it
//!   leaves by its own `brif` only: no call but a pure backend instruction,
//!   no atomic, fence, volatile access or instruction that may trap (where
//!   an access out of bounds is a trap the host observes, with 32-bit
//!   pointers, every access is `notrap` and there is no memory operation).
//!   Every turn the loop was going to make, it makes;
//! * the `brif` tests a value that gains a constant per turn against one
//!   that does not change, and the number of turns `t` is a constant: for
//!   `!=`, the distance between the two (constants, or addresses off one
//!   base) is a multiple of the step; for an ordered test, both are
//!   constants and the count is reached before the value wraps;
//! * some stores write one loop-invariant byte (an `i8` defined outside the
//!   loop, or a constant whose bytes are all equal) to addresses that gain
//!   `s` bytes per turn, and together they cover exactly `s` adjacent bytes
//!   on each turn (one `s`-byte store, or the word stores of an `s`-byte
//!   element): the loop writes the `t * s` bytes from where they start;
//! * no other load, store or memory operation of the loop may touch those
//!   bytes ([`AliasInfo`]), so nothing in the loop can tell when they are
//!   written.
//!
//! The stores then become one `memset` at the end of the entering block.
//! With a constant length, the bytes are in bounds of what the loop wrote
//! anyway, and a fill that the loop does not finish (a fault in the middle)
//! does not return either way.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, decompose, loc};
use crate::idiom::FillByte;
use crate::util::*;

/// Instructions of a loop that is looked at.
const MAX_BODY: usize = 256;
/// Bytes of a fill at most (a length that fits every offset computed here).
const MAX_FILL: u64 = 1 << 30;
/// Fills taken out of one loop per run (each recomputes the alias facts).
const MAX_FILLS: usize = 4;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // The fill becomes a `memset` call ([`ModuleDecls::no_builtins`]).
    if cx.decls.no_builtins {
        return false;
    }
    // Single-block loops that store: the terminator is a `brif` with one
    // side back to the block.
    let heads: SmallVec<[Block; 4]> = f
        .layout
        .iter()
        .copied()
        .filter(|&b| {
            let insts = f.block_insts(b);
            let Some(&t) = insts.last() else { return false };
            insts.len() <= MAX_BODY
                && matches!(*f.inst(t), InstData::Brif { then_dest, else_dest, .. } if (then_dest.block == b) != (else_dest.block == b))
                && insts.iter().any(|&i| matches!(f.inst(i), InstData::Store { .. }))
        })
        .collect();
    if heads.is_empty() {
        return false;
    }
    let mut changed: SmallVec<[Block; 4]> = SmallVec::new();
    for h in heads {
        for _ in 0..MAX_FILLS {
            let Some(fill) = find(f, cx, h) else { break };
            apply(f, h, &fill);
            if !changed.contains(&h) {
                changed.push(h);
            }
        }
    }
    if changed.is_empty() {
        return false;
    }
    // The addresses of the stores that went away: an unused `a + i` would
    // still keep the slot `a` in memory.
    let mut uses = f.use_counts();
    for h in changed {
        let insts = f.block_insts(h).to_vec();
        let mut dead: SmallVec<[Inst; 8]> = SmallVec::new();
        for &i in insts.iter().rev() {
            if f.inst(i).is_pure() && f.num_results(i) == 1 && uses[f.first_result(i).index()] == 0 {
                f.for_each_arg(i, |v| uses[f.resolve(v).index()] -= 1);
                dead.push(i);
            }
        }
        f.blocks[h.index()].insts.retain(|i| !dead.contains(i));
    }
    true
}

/// A value of the loop that is linear in the turns: `base + first` on the
/// first turn (`first` alone without a base), and `step` more on every turn
/// after it. All modulo the width of the value.
#[derive(Copy, Clone)]
struct Linear {
    base: Option<Value>,
    first: i64,
    step: i64,
}

struct Counted<'a> {
    h: Block,
    params: &'a [Value],
    /// What the loop passes itself for each param.
    back: &'a [Value],
    /// What the entering block passes.
    entry: &'a [Value],
}

impl Counted<'_> {
    fn in_loop(&self, f: &Function, v: Value) -> bool {
        match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, _) => b == self.h,
            ValueDef::Result(i, _) => f.block_insts(self.h).contains(&i),
            ValueDef::Alias(_) => true,
        }
    }

    fn linear(&self, f: &Function, v: Value, fuel: &mut u32) -> Option<Linear> {
        *fuel = fuel.checked_sub(1)?;
        let v = f.resolve(v);
        let konst = |v: Value| iconst_sext(f, v).map(|k| Linear { base: None, first: k, step: 0 });
        if let Some(k) = self.params.iter().position(|&p| p == v) {
            let step = crate::idiom::step_from(f, self.back[k], v)?;
            let e = f.resolve(self.entry[k]);
            return Some(konst(e).map_or(Linear { base: Some(e), first: 0, step }, |l| Linear { step, ..l }));
        }
        if let Some(l) = konst(v) {
            return Some(l);
        }
        if !self.in_loop(f, v) {
            return Some(Linear { base: Some(v), first: 0, step: 0 });
        }
        match *f.value_inst_data(v)? {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => self.linear(f, arg, fuel),
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                let (x, y) = (self.linear(f, x, fuel)?, self.linear(f, y, fuel)?);
                let base = match (x.base, y.base) {
                    (Some(_), Some(_)) => return None,
                    (b, None) | (None, b) => b,
                };
                Some(Linear { base, first: x.first.wrapping_add(y.first), step: x.step.wrapping_add(y.step) })
            }
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                let (x, y) = (self.linear(f, x, fuel)?, self.linear(f, y, fuel)?);
                y.base.is_none().then_some(Linear {
                    base: x.base,
                    first: x.first.wrapping_sub(y.first),
                    step: x.step.wrapping_sub(y.step),
                })
            }
            InstData::Binary { op: BinaryOp::Ishl, args: [x, c] } => {
                let c = iconst_of(f, f.resolve(c))?.1;
                let x = self.linear(f, x, fuel)?;
                (c < u128::from(f.value_type(v).bits()) && x.base.is_none()).then_some(Linear {
                    base: None,
                    first: x.first.wrapping_shl(c as u32),
                    step: x.step.wrapping_shl(c as u32),
                })
            }
            _ => None,
        }
    }
}

/// How many times a loop runs whose only exit is a test at its end: it
/// stays while `x cc y`, where `x` is `x0` on the first turn and gains
/// `step` per turn, and `y` does not change. `diff` is `y - x0` when it is
/// known (also for two addresses off one base); `consts` the two values
/// when they are constants. `None` when the count is not known, or when
/// `x` would wrap before the loop leaves.
fn trips(ty: Type, cc: IntCC, step: i64, diff: Option<i64>, consts: Option<(i64, i64)>) -> Option<u64> {
    if !ty.is_int() || ty.bits() > 64 || step == 0 {
        return None;
    }
    let step = sext(ty, step as u128);
    let mag = step.unsigned_abs();
    match cc {
        // It leaves on the turn `x == y`: the distance the steps cover up
        // to there, modulo the width, in the direction of the steps.
        IntCC::Ne => {
            let d = diff?;
            let ahead = mask(ty, if step > 0 { d as u128 } else { (d as u128).wrapping_neg() });
            ahead.is_multiple_of(mag).then(|| u64::try_from(ahead / mag + 1).ok())?
        }
        IntCC::Eq => None,
        _ => {
            let (x0, y) = consts?;
            let val = |k: i64| if cc.is_signed() { sext(ty, k as u128) } else { mask(ty, k as u128) as i128 };
            let (x0, y) = (val(x0), val(y));
            let (lo, hi) = if cc.is_signed() {
                let smax = crate::fold::signed_max_bits(ty) as i128;
                (-smax - 1, smax)
            } else {
                (0, mask(ty, u128::MAX) as i128)
            };
            // The first value that fails the test, `limit` in the direction
            // of the steps, must be reached without wrapping.
            let (up, limit) = match cc {
                IntCC::Ult | IntCC::Slt => (true, y),
                IntCC::Ule | IntCC::Sle => (true, y + 1),
                IntCC::Ugt | IntCC::Sgt => (false, y),
                IntCC::Uge | IntCC::Sge => (false, y - 1),
                IntCC::Eq | IntCC::Ne => unreachable!(),
            };
            if up != (step > 0) {
                return None;
            }
            let gap = if up { limit - x0 } else { x0 - limit };
            if gap <= 0 {
                return Some(1);
            }
            let more = (gap as u128).div_ceil(mag);
            let last = if up { x0 + (more * mag) as i128 } else { x0 - (more * mag) as i128 };
            (lo..=hi).contains(&last).then(|| u64::try_from(more + 1).ok())?
        }
    }
}

struct Fill {
    /// The entering block.
    pre: Block,
    stores: SmallVec<[Inst; 8]>,
    byte: FillByte,
    base: Value,
    /// Where the bytes start, from `base`.
    off: i64,
    len: u64,
}

fn find(f: &Function, cx: &PassCtx, h: Block) -> Option<Fill> {
    if f.entry_block() == Some(h) {
        return None;
    }
    let insts = f.block_insts(h);
    let (&term, body) = insts.split_last()?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return None };
    let (stay_true, back) = if then_dest.block == h { (true, then_dest) } else { (false, else_dest) };
    // One block enters, by a jump.
    let ana = analyses(f);
    let mut outside = ana.cfg.preds(h).iter().copied().filter(|&p| p != h);
    let pre = outside.next()?;
    if outside.any(|p| p != pre) {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(f.terminator(pre)?) else { return None };
    let params = f.block_params(h);
    let (back, entry) = (f.list(back.args), f.list(dest.args));
    if dest.block != h || back.len() != params.len() || entry.len() != params.len() {
        return None;
    }
    let lp = Counted { h, params, back, entry };
    // Nothing but the test ends the loop, and nothing in it waits on
    // another thread or is observed in the order it happens.
    let mut mem: SmallVec<[Inst; 16]> = SmallVec::new();
    for &i in body {
        match *f.inst(i) {
            InstData::Load { flags, .. } | InstData::Store { flags, .. } => {
                if flags.contains(MemFlags::VOLATILE) || (f.ptr_32 && !flags.contains(MemFlags::NOTRAP)) {
                    return None;
                }
                mem.push(i);
            }
            InstData::MemOp { .. } if !f.ptr_32 => mem.push(i),
            InstData::Call { callee, .. } if is_pure_backend_intrinsic(cx.decls.func(callee)) => {}
            ref d if d.is_pure() => {}
            _ => return None,
        }
    }
    // The number of turns.
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(f.resolve(cond))? else { return None };
    let cc = if stay_true { cc } else { cc.inverse() };
    let ty = f.value_type(x);
    let pty = f.ptr_ty();
    let count = [(x, y, cc), (y, x, cc.swap())].into_iter().find_map(|(x, y, cc)| {
        let mut fuel = 32;
        let (lx, ly) = (lp.linear(f, x, &mut fuel)?, lp.linear(f, y, &mut fuel)?);
        if lx.step == 0 || ly.step != 0 {
            return None;
        }
        // Where each is on the first turn: a constant, or an offset from
        // what its address is made of. Only pointer-typed bases go through
        // `decompose`, which normalises offsets to pointer width.
        let place = |l: Linear| match l.base {
            None => Some((None, l.first)),
            Some(b) if f.value_type(b) == pty => match decompose(f, b, l.first) {
                (Base::Unknown, _) => None,
                (base, off) => Some((Some(base), off)),
            },
            Some(b) => Some((Some(Base::Val(f.resolve(b))), l.first)),
        };
        let (px, py) = (place(lx)?, place(ly)?);
        let diff = (px.0 == py.0).then(|| py.1.wrapping_sub(px.1));
        let consts = (px.0.is_none() && py.0.is_none()).then_some((px.1, py.1));
        trips(ty, cc, lx.step, diff, consts)
    })?;
    // The stores of one byte to addresses that move up, by what they start
    // from, the byte and the distance per turn.
    struct Cand {
        inst: Inst,
        byte: FillByte,
        base: Value,
        step: i64,
        off: i64,
        size: i64,
    }
    let mut cands: SmallVec<[Cand; 8]> = SmallVec::new();
    for &i in &mem {
        let InstData::Store { value, addr, offset, .. } = *f.inst(i) else { continue };
        let vty = f.value_type(value);
        if !matches!(vty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            continue;
        }
        let Some(byte) = FillByte::from_store(f, value, !lp.in_loop(f, value)) else { continue };
        let mut fuel = 32;
        let Some(l) = lp.linear(f, addr, &mut fuel) else { continue };
        let step = sext(pty, l.step as u128) as i64;
        let (Some(base), true) = (l.base, step > 0) else { continue };
        let off = sext(pty, l.first.wrapping_add(i64::from(offset)) as u128) as i64;
        cands.push(Cand { inst: i, byte, base, step, off, size: i64::from(vty.bytes()) });
    }
    if cands.is_empty() {
        return None;
    }
    let alias = AliasInfo::compute_cx(f, cx);
    'groups: for k in 0..cands.len() {
        let c = &cands[k];
        let same = |o: &Cand| o.byte == c.byte && o.base == c.base && o.step == c.step;
        if cands[..k].iter().any(same) {
            continue;
        }
        // Together they write `step` adjacent bytes per turn.
        let mut group: SmallVec<[&Cand; 8]> = cands[k..].iter().filter(|o| same(o)).collect();
        group.sort_by_key(|o| o.off);
        let mut end = group[0].off;
        for o in &group {
            if o.off != end {
                continue 'groups;
            }
            end = o.off.checked_add(o.size)?;
        }
        let Some(len) = u64::try_from(c.step).ok().and_then(|s| s.checked_mul(count)).filter(|&n| n <= MAX_FILL) else { continue };
        if end - group[0].off != c.step || !(-(MAX_FILL as i64)..=MAX_FILL as i64).contains(&group[0].off) {
            continue;
        }
        let range = loc(f, c.base, group[0].off, len);
        if range.base == Base::Unknown {
            continue;
        }
        // Nothing else in the loop reads or writes those bytes. Another
        // fill off the same base covers, over all the turns, the bytes from
        // its first to the end of its last.
        let apart = |i: Inst, addr: Value, off: i64, size: u64| !alias.may_alias_at(h, i, &loc(f, addr, off, size), &range);
        let (lo, hi) = (i128::from(group[0].off), i128::from(group[0].off) + i128::from(len));
        let beside = |o: &Cand| {
            let (from, to) = (i128::from(o.off), i128::from(o.off) + i128::from(count - 1) * i128::from(o.step) + i128::from(o.size));
            o.base == c.base && (to <= lo || hi <= from) && to - from <= i128::from(MAX_FILL)
        };
        for &i in &mem {
            if group.iter().any(|o| o.inst == i) || cands.iter().any(|o| o.inst == i && beside(o)) {
                continue;
            }
            let ok = match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => apart(i, addr, i64::from(offset), u64::from(ty.bytes())),
                InstData::Store { value, addr, offset, .. } => apart(i, addr, i64::from(offset), u64::from(f.value_type(value).bytes())),
                InstData::MemOp { kind, args: [d, s, n] } => {
                    let n = iconst_of(f, f.resolve(n)).map_or(u64::MAX, |(_, k)| k as u64);
                    apart(i, d, 0, n) && (kind == MemOpKind::Set || apart(i, s, 0, n))
                }
                _ => unreachable!(),
            };
            if !ok {
                continue 'groups;
            }
        }
        return Some(Fill { pre, stores: group.iter().map(|o| o.inst).collect(), byte: c.byte, base: c.base, off: group[0].off, len });
    }
    None
}

fn apply(f: &mut Function, h: Block, fill: &Fill) {
    let pty = f.ptr_ty();
    let mut pre: Vec<Inst> = Vec::new();
    let byte = fill.byte.materialize(f, &mut pre);
    let konst = |f: &mut Function, pre: &mut Vec<Inst>, k: u64| {
        let (i, v) = make_const(f, pty, mask(pty, u128::from(k))).unwrap();
        pre.push(i);
        v
    };
    let dst = if fill.off == 0 {
        fill.base
    } else {
        let off = konst(f, &mut pre, fill.off as u64);
        let (i, v) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [fill.base, off] }, pty);
        pre.push(i);
        v
    };
    let len = konst(f, &mut pre, fill.len);
    pre.push(f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [dst, byte, len] }, &[]));
    let insts = &mut f.blocks[fill.pre.index()].insts;
    let term = insts.pop().unwrap();
    insts.extend(pre);
    insts.push(term);
    f.blocks[h.index()].insts.retain(|i| !fill.stores.contains(i));
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_module};

    /// `[0u8; 64]` written one byte per turn into `base`, behind a count of
    /// the bytes written so far that lives in memory.
    const BUILDER: &str = "decl @sink(i64) import nounwind
func @f(ptr, i8) -> i64 export {
  ss0 = slot 8 align 8
block0(base: ptr, byte: i8):
  zero = iconst.i64 0
  c64 = iconst.i64 64
  cnt = stack_addr ss0
  store notrap zero, cnt
  jump block1(zero)
block1(i: i64):
  k = iconst.i8 0
  addr = iadd base, i
  store notrap k, addr
  one = iconst.i64 1
  n = load.i64 notrap cnt
  n1 = iadd n, one
  store notrap n1, cnt
  last = iconst.i64 63
  done = icmp eq i, last
  next = iadd i, one
  brif done, block2, block1(next)
block2:
  r = load.i64 notrap cnt
  return r
}";

    /// The same array as eight-byte halves of a 16-byte element, behind a
    /// pointer that walks to the end of the array.
    const WALK: &str = "func @f(ptr, i8) -> i64 export {
  ss0 = slot 8 align 8
block0(base: ptr, byte: i8):
  cnt = stack_addr ss0
  zero = iconst.i64 0
  c64 = iconst.i64 64
  end = iadd base, c64
  store notrap zero, cnt
  jump block1(base)
block1(p: ptr):
  store notrap zero, p
  store notrap zero, p+8
  one = iconst.i64 1
  n = load.i64 notrap cnt
  n1 = iadd n, one
  store notrap n1, cnt
  c16 = iconst.i64 16
  q = iadd p, c16
  more = icmp ne q, end
  brif more, block1(q), block2
block2:
  r = load.i64 notrap cnt
  return r
}";

    fn pass(src: &str) -> (bool, Module) {
        let mut m = parse_module(src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let changed = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        (changed, m)
    }

    fn count(m: &Module, op: &str) -> usize {
        let f = m.bodies[m.decls.func_by_name("f").unwrap().index()].as_ref().unwrap();
        f.layout_insts().filter(|&(_, i)| f.inst(i).opcode_name() == op).count()
    }

    /// What `@f` returns and leaves in 160 bytes around `base`.
    fn observe(m: &Module, byte: u8) -> (u64, Vec<u8>) {
        let mut vm = Interpreter::new(m);
        let buf = vm.mem.malloc(160).unwrap();
        for (i, b) in vm.mem.slice_mut(buf, 160).unwrap().iter_mut().enumerate() {
            *b = 0x40 | i as u8 & 0x3f;
        }
        let r = vm.call("f", &[Val::ptr(buf + 32), Val::i8(byte as i8)]).unwrap()[0].as_u64();
        (r, vm.mem.slice(buf, 160).unwrap().to_vec())
    }

    /// The pass takes a fill of `len` bytes out of the loop of `src`, which
    /// then does what it did.
    fn filled(src: &str, len: u64) -> Module {
        let (changed, m) = pass(src);
        assert!(changed, "{src}");
        let f = m.bodies[m.decls.func_by_name("f").unwrap().index()].as_ref().unwrap();
        let lens: Vec<u128> = f
            .block_insts(f.layout[0])
            .iter()
            .filter_map(|&i| match *f.inst(i) {
                InstData::MemOp { kind: MemOpKind::Set, args: [_, _, n] } => Some(iconst_of(f, n).unwrap().1),
                _ => None,
            })
            .collect();
        assert_eq!(lens, [u128::from(len)], "{f}");
        let orig = parse_module(src).unwrap();
        for byte in [0, 0x5a, 0xff] {
            assert_eq!(observe(&orig, byte), observe(&m, byte), "{f}");
        }
        m
    }

    fn kept(src: &str) {
        assert!(!pass(src).0, "{src}");
    }

    /// `no_builtins` ([`ModuleDecls::no_builtins`]): the fill would be a
    /// `memset` call the crate may not make.
    #[test]
    fn no_builtins_crates_keep_the_fill_in_the_loop() {
        for src in [BUILDER, WALK] {
            filled(src, 64);
            kept(&format!("no_builtins\n{src}"));
        }
    }

    #[test]
    fn a_fill_leaves_the_loop_that_counts_its_elements() {
        let m = filled(BUILDER, 64);
        // The store and its address are gone from the loop; the count stays.
        assert_eq!((count(&m, "store"), count(&m, "load"), count(&m, "brif")), (2, 2, 1));
        assert_eq!(count(&m, "iadd"), 2);
        assert_eq!(observe(&m, 0).0, 64);
        // A byte that is the same on every turn, known only when it runs.
        filled(&BUILDER.replace("store notrap k, addr", "store notrap byte, addr"), 64);
        // Words that fill a 16-byte element, up to an end address.
        let m = filled(WALK, 64);
        assert_eq!(count(&m, "store"), 2);
        // The count just past the bytes that are filled.
        filled(&BUILDER.replace("cnt = stack_addr ss0", "cnt = iadd base, c64"), 64);
        // What is left is a loop that only counts: gone at O2.
        let mut m = parse_module(&BUILDER.replace("return r", "return zero")).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        verify_module(&m).unwrap();
        assert_eq!((count(&m, "brif"), count(&m, "load")), (0, 0));
        assert_eq!(observe(&m, 0), observe(&parse_module(&BUILDER.replace("return r", "return zero")).unwrap(), 0));
    }

    #[test]
    fn the_turns_come_from_the_test_that_ends_the_loop() {
        // `i + 1 < 10`, two bytes per turn at `base + 2 * i`.
        let scaled = BUILDER
            .replace("k = iconst.i8 0\n  addr = iadd base, i", "k = iconst.i16 0x0707\n  sh = iconst.i64 1\n  idx = ishl i, sh\n  addr = iadd base, idx")
            .replace("done = icmp eq i, last\n  next = iadd i, one\n  brif done, block2, block1(next)", "next = iadd i, one\n  ten = iconst.i64 10\n  more = icmp ult next, ten\n  brif more, block1(next), block2");
        filled(&scaled, 20);
        // A count that goes down to zero beside the pointer that goes up.
        let down = WALK
            .replace("jump block1(base)", "jump block1(base, c64)")
            .replace("block1(p: ptr):", "block1(p: ptr, left: i64):")
            .replace("more = icmp ne q, end\n  brif more, block1(q), block2", "c8 = iconst.i64 8\n  rest = isub left, c8\n  more = icmp ne rest, zero\n  brif more, block1(q, rest), block2");
        filled(&down, 128);
        // The fill starts where the walk does.
        filled(&WALK.replace("jump block1(base)", "c32 = iconst.i64 32\n  from = iadd base, c32\n  jump block1(from)"), 32);
        // A bound that is not known, a step that jumps over it, a test that
        // the first value already fails in the other direction.
        kept(&BUILDER.replace("  last = iconst.i64 63\n", "").replace("  jump block1(zero)", "  last = load.i64 notrap base+80\n  jump block1(zero)"));
        kept(&BUILDER.replace("next = iadd i, one", "two = iconst.i64 2\n  next = iadd i, two"));
        kept(&WALK.replace("end = iadd base, c64", "c60 = iconst.i64 60\n  end = iadd base, c60"));
        kept(&scaled.replace("icmp ult next, ten", "icmp ugt next, ten"));
        // An end address off another base.
        kept(&WALK.replace("end = iadd base, c64", "end = load.i64 notrap base+80"));
    }

    #[test]
    fn what_the_loop_could_observe_keeps_the_fill_in_it() {
        // The count overlaps the last bytes; it is behind a pointer that may
        // point anywhere.
        kept(&BUILDER.replace("cnt = stack_addr ss0", "c56 = iconst.i64 57\n  cnt = iadd base, c56"));
        kept(&BUILDER.replace("cnt = stack_addr ss0", "cnt = load.i64 notrap base+72"));
        // A read of the bytes, a copy out of them, a fill over them.
        kept(&BUILDER.replace("n1 = iadd n, one", "old = load.i8 notrap base+70\n  n1 = iadd n, one").replace("base+70", "base+63"));
        filled(&BUILDER.replace("n1 = iadd n, one", "old = load.i8 notrap base+70\n  n1 = iadd n, one"), 64);
        kept(&BUILDER.replace("n1 = iadd n, one", "memcpy cnt, base, one\n  n1 = iadd n, one"));
        kept(&BUILDER.replace("n1 = iadd n, one", "memset base, byte, n\n  n1 = iadd n, one"));
        // Volatile accesses happen when the program says.
        kept(&BUILDER.replace("store notrap k, addr", "store volatile k, addr"));
        kept(&BUILDER.replace("load.i64 notrap cnt\n  n1", "load.i64 volatile cnt\n  n1"));
        // A call may not return, or may look at the bytes; a division may trap.
        kept(&BUILDER.replace("n1 = iadd n, one", "call @sink(n)\n  n1 = iadd n, one"));
        kept(&BUILDER.replace("n1 = iadd n, one", "t = udiv n, i\n  n1 = iadd n, one"));
        // A second way into the loop, with part of the fill skipped.
        kept(&BUILDER.replace("jump block1(zero)", "brif byte, block1(zero), block1(c64)"));
    }

    #[test]
    fn stores_that_do_not_cover_every_byte_stay() {
        // One byte in two, a value that changes, halves that overlap, halves
        // with a hole between them.
        kept(&BUILDER.replace("addr = iadd base, i", "idx = ishl i, one0\n  addr = iadd base, idx").replace("  jump block1(zero)", "  one0 = iconst.i64 1\n  jump block1(zero)"));
        kept(&BUILDER.replace("store notrap k, addr", "store notrap i, addr"));
        kept(&WALK.replace("store notrap zero, p+8", "store notrap zero, p+4"));
        kept(&WALK.replace("store notrap zero, p+8", "store.i32 notrap zero32, p+12").replace("  jump block1(base)", "  zero32 = iconst.i32 0\n  jump block1(base)"));
        // Bytes of a constant that differ.
        kept(&WALK.replace("store notrap zero, p+8", "store notrap c64, p+8"));
        // Two fills of one loop, of different bytes: one `memset` each.
        let two = WALK.replace("store notrap zero, p+8", "store notrap ones, p+8").replace("  jump block1(base)", "  ones = iconst.i64 -1\n  jump block1(base)");
        kept(&two);
        let apart = BUILDER.replace("store notrap k, addr", "store notrap k, addr\n  store notrap byte, addr+64");
        let (changed, m) = pass(&apart);
        assert!(changed);
        assert_eq!((count(&m, "memset"), count(&m, "store")), (2, 2));
        for byte in [0, 0x5a] {
            assert_eq!(observe(&parse_module(&apart).unwrap(), byte), observe(&m, byte));
        }
    }

    #[test]
    fn ptr32_fills_need_accesses_that_cannot_trap() {
        let src = "ptr32
func @f(i32, i8) -> i32 export {
  ss0 = slot 4 align 4
block0(base: i32, byte: i8):
  cnt = stack_addr ss0
  zero = iconst.i32 0
  store notrap zero, cnt
  jump block1(zero)
block1(i: i32):
  addr = iadd base, i
  store notrap byte, addr-2
  one = iconst.i32 1
  n = load.i32 notrap cnt
  n1 = iadd n, one
  store notrap n1, cnt
  last = iconst.i32 15
  done = icmp eq i, last
  next = iadd i, one
  brif done, block2, block1(next)
block2:
  r = load.i32 notrap cnt
  return r
}";
        let (changed, m) = pass(src);
        assert!(changed);
        let f = m.bodies[0].as_ref().unwrap();
        let [dst, _, len] = f
            .layout_insts()
            .find_map(|(_, i)| match *f.inst(i) {
                InstData::MemOp { kind: MemOpKind::Set, args } => Some(args),
                _ => None,
            })
            .unwrap();
        assert_eq!((f.value_type(dst), f.value_type(len), iconst_of(f, len).unwrap().1), (Type::I32, Type::I32, 16));
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Iconst { ty: Type::I32, imm: 0xffff_fffe })), "{f}");
        kept(&src.replace("store notrap byte", "store byte"));
        kept(&src.replace("n = load.i32 notrap cnt", "n = load.i32 cnt"));
        // An offset that wraps around 2^32 aliases `base + i`; `beside` must
        // compare wrapped offsets rather than raw 64-bit sums.
        kept(
            "ptr32
func @f(i32, i8) -> i32 export {
  ss0 = slot 4 align 4
block0(base: i32, byte: i8):
  cnt = stack_addr ss0
  zero = iconst.i32 0
  store notrap zero, cnt
  jump block1(zero)
block1(i: i32):
  addr = iadd base, i
  min = iconst.i32 -2147483648
  far = iadd addr, min
  k = iconst.i8 0
  store notrap k, far-2147483648
  store notrap byte, addr-2
  one = iconst.i32 1
  n = load.i32 notrap cnt
  n1 = iadd n, one
  store notrap n1, cnt
  last = iconst.i32 15
  done = icmp eq i, last
  next = iadd i, one
  brif done, block2, block1(next)
block2:
  r = load.i32 notrap cnt
  return r
}",
        );
        // An i64 counter on ptr32 must not have its bound truncated to 32 bits.
        kept(
            "ptr32
func @f(i32, i64) export {
block0(base: i32, n: i64):
  delta = iconst.i64 4294967312
  bound = iadd n, delta
  jump block1(n, base)
block1(i: i64, p: i32):
  k = iconst.i8 0
  store notrap k, p
  one32 = iconst.i32 1
  p1 = iadd p, one32
  one64 = iconst.i64 1
  i1 = iadd i, one64
  done = icmp eq i, bound
  brif done, block2, block1(i1, p1)
block2:
  return
}",
        );
    }

    #[test]
    fn trip_counts() {
        use IntCC::*;
        let ne = |ty, step, diff| trips(ty, Ne, step, Some(diff), None);
        assert_eq!(ne(Type::I64, 1, 63), Some(64));
        assert_eq!(ne(Type::I64, 16, 48), Some(4));
        assert_eq!(ne(Type::I64, -1, -64), Some(65));
        assert_eq!(ne(Type::I64, 1, 0), Some(1));
        // The step never lands on the bound before it wraps.
        assert_eq!(ne(Type::I64, 2, 63), None);
        assert_eq!(ne(Type::I64, -16, 60), None);
        // `250u8` up to `4u8`, through zero.
        assert_eq!(ne(Type::I8, 1, 4 - 250), Some(11));
        assert_eq!(trips(Type::I64, Ne, 1, None, Some((0, 63))), None);
        let ord = |ty, cc, step, x0, y| trips(ty, cc, step, None, Some((x0, y)));
        assert_eq!(ord(Type::I64, Ult, 1, 1, 10), Some(10));
        assert_eq!(ord(Type::I64, Ult, 3, 0, 10), Some(5));
        assert_eq!(ord(Type::I64, Ule, 3, 0, 9), Some(5));
        assert_eq!(ord(Type::I64, Slt, 1, -3, 2), Some(6));
        assert_eq!(ord(Type::I64, Ugt, -1, 10, 0), Some(11));
        assert_eq!(ord(Type::I64, Sge, -2, 5, -5), Some(7));
        assert_eq!(ord(Type::I64, Ult, 1, 10, 5), Some(1));
        // The value wraps before the test fails, or never fails.
        assert_eq!(ord(Type::I8, Ult, 100, 0, 250), None);
        assert_eq!(ord(Type::I8, Ult, 100, 0, 150), Some(3));
        assert_eq!(ord(Type::I64, Ule, 1, 0, -1), None);
        assert_eq!(ord(Type::I8, Sle, 1, 0, 127), None);
        assert_eq!(ord(Type::I64, Uge, -1, 10, 0), None);
        assert_eq!(ord(Type::I8, Sgt, -100, 100, -120), None);
        // Steps away from the bound, no step, a test for equality.
        assert_eq!(ord(Type::I64, Ult, -1, 5, 10), None);
        assert_eq!(ord(Type::I64, Ugt, 1, 5, 0), None);
        assert_eq!(ord(Type::I64, Ult, 0, 0, 10), None);
        assert_eq!(trips(Type::I64, Eq, 1, Some(3), Some((0, 3))), None);
    }
}
