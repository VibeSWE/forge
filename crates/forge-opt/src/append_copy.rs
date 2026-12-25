//! Batch a counted element-copy loop when its input and destination have
//! room for every element. Keep the original loop for growth, short inputs
//! and forward copies whose writes feed subsequent reads.
//!
//! Two recognizers: [`recognize`] takes a buffer that a block fills in and
//! starts empty, [`plan_append`] a buffer that exists already (a
//! `&mut Vec<u8>` argument, or a local with a prefix in it).
//!
//! Wave 32 (Lean T2.1–T2.3, N2.1–N2.3): elements are any scalar of 1, 2, 4
//! or 8 bytes written at `ptr + (len << k)` (or `ptr + len * size`); the
//! buffer header may sit behind a `noalias` parameter dereferenceable over
//! its fields (`&mut Vec<T>`), not only in a stack slot; and the buffer may
//! already hold `len0` elements. The guard then is `len0 <= cap` and
//! `n <= cap - len0` (never `len0 + n <= cap`, which wraps), the copy goes
//! to `ptr + (len0 << k)` with `memmove` and a distance check whenever the
//! source may overlap it, and the original loop stays as the slow path.
use crate::{
    PassCtx,
    alias::{AliasInfo, Base, Loc, decompose, loc},
    util::*,
};
use forge_ir::*;
use smallvec::SmallVec;

#[derive(Clone, Copy)]
enum InputBound {
    /// Pointer-end slice iterator (`cursor == end`).
    End(Value),
    /// Countdown-bounded reader/slice (`rem != 0`, `rem -= 1` per byte).
    Rem(usize),
}

struct CopyLoop {
    header: Block,
    latch: Block,
    bound: InputBound,
    count: usize,
    len: usize,
    cursor: usize,
    slot: Value,
    cap_off: i32,
    ptr_off: i32,
    len_off: i32,
    len_flags: MemFlags,
    /// The element type (`I8`/`I16`/`I32`/`I64`/`F32`/`F64`).
    elem: Type,
}

/// `log2` of the size of a copyable element type.
fn elem_shift(ty: Type) -> Option<u32> {
    match ty {
        Type::I8 => Some(0),
        Type::I16 => Some(1),
        Type::I32 | Type::F32 => Some(2),
        Type::I64 | Type::F64 => Some(3),
        _ => None,
    }
}

/// `v` is `len` scaled to bytes for elements of `1 << k` bytes: `len`
/// itself (k = 0), `len << k` or `len * (1 << k)`.
fn scaled(f: &Function, v: Value, len: Value, k: u32) -> bool {
    let v = root(f, v);
    let len = root(f, len);
    if k == 0 && v == len {
        return true;
    }
    match f.value_inst_data(v) {
        Some(&InstData::Binary { op: BinaryOp::Ishl, args: [a, b] }) => root(f, a) == len && iconst_sext(f, b) == Some(k as i64),
        Some(&InstData::Binary { op: BinaryOp::Imul, args: [a, b] }) => {
            let esz = 1i64 << k;
            (root(f, a) == len && iconst_sext(f, b) == Some(esz)) || (root(f, b) == len && iconst_sext(f, a) == Some(esz))
        }
        _ => false,
    }
}

/// The buffer header is a stack slot, or an entry parameter that is
/// `noalias` (only `&mut`-like headers).
fn header_ok(f: &Function, slot: Value) -> bool {
    if matches!(f.value_inst_data(slot), Some(InstData::StackAddr { .. })) {
        return true;
    }
    let Some(entry) = f.entry_block() else { return false };
    f.block_params(entry)
        .iter()
        .position(|&p| p == slot)
        .is_some_and(|k| f.noalias_args.contains(&(k as u32)))
}

fn plain(f: &Function, b: Block) -> impl Iterator<Item = Inst> + '_ {
    f.block_insts(b)
        .iter()
        .copied()
        .filter(|&i| !matches!(f.inst(i), InstData::Iconst { .. } | InstData::Unary { op: UnaryOp::NonNull, .. }))
}

fn root(f: &Function, mut v: Value) -> Value {
    for _ in 0..4 {
        v = f.resolve(v);
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = arg;
        } else {
            break;
        }
    }
    v
}

fn other(args: [Value; 2], v: Value) -> Option<Value> {
    let [a, b] = args;
    if a == v { Some(b) } else { (b == v).then_some(a) }
}

fn stepped(f: &Function, v: Value, base: Value, step: i64) -> bool {
    let v = root(f, v);
    let base = root(f, base);
    let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(v) else {
        return false;
    };
    let (ra, rb) = (root(f, a), root(f, b));
    if ra == base && iconst_sext(f, b) == Some(step) {
        return true;
    }
    rb == base && iconst_sext(f, a) == Some(step)
}

fn recognize(f: &Function, h: Block) -> Option<CopyLoop> {
    // Every pointer, count and field is `usize` wide; the guards of
    // `expand` compare unsigned distances, which hold modulo 2^32 too.
    let pty = f.ptr_ty();
    let params = f.block_params(h);
    if !(params.len() == 3 || params.len() == 4) || params.iter().any(|&v| f.value_type(v) != pty) {
        return None;
    }
    let [test] = *f.block_insts(h) else { return None };
    let InstData::Brif { cond: count, then_dest, .. } = *f.inst(test) else { return None };
    let index = |v: Value| params.iter().position(|&p| p == root(f, v));
    let count_idx = index(count)?;
    let check = then_dest.block;
    let check_its: SmallVec<[Inst; 4]> = plain(f, check).collect();
    let (&check_term, check_rest) = check_its.split_last()?;

    let (bound, body, forced_cur_idx) = if params.len() == 3 {
        let [cmp] = *check_rest else { return None };
        let InstData::Icmp { cc: IntCC::Eq, args } = *f.inst(cmp) else { return None };
        let InstData::Brif { cond, else_dest, .. } = *f.inst(check_term) else { return None };
        if cond != f.first_result(cmp) {
            return None;
        }
        let cursor = args.into_iter().find(|&v| index(v).is_some() && root(f, v) != count)?;
        let end = other(args, cursor)?;
        (InputBound::End(end), else_dest.block, Some(index(cursor)?))
    } else {
        // Countdown-bounded input (`rem != 0`, `rem -= 1` per byte).
        if !check_rest.iter().all(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })) {
            return None;
        }
        let InstData::Brif { cond, then_dest, .. } = *f.inst(check_term) else { return None };
        let rem_idx = index(cond)?;
        if rem_idx == count_idx || !then_dest.args.is_empty() {
            return None;
        }
        (InputBound::Rem(rem_idx), then_dest.block, None)
    };

    let mut byte = None;
    let mut elem = Type::I8;
    let mut cur_idx = forced_cur_idx;
    let mut cap = None;
    for i in plain(f, body) {
        match *f.inst(i) {
            InstData::Load { ty, addr, offset: 0, flags }
                if byte.is_none()
                    && elem_shift(ty).is_some()
                    && !flags.contains(MemFlags::VOLATILE)
                    && index(addr).is_some() =>
            {
                let ci = index(addr)?;
                if let Some(prev) = cur_idx && prev != ci {
                    return None;
                }
                cur_idx = Some(ci);
                byte = Some(f.first_result(i));
                elem = ty;
            }
            InstData::Load { ty, addr, offset, flags } if ty == pty && cap.is_none() && !flags.contains(MemFlags::VOLATILE) => {
                cap = Some((f.first_result(i), addr, offset))
            }
            InstData::Binary { op: BinaryOp::Iadd, .. } | InstData::Icmp { .. } | InstData::Brif { .. } => {}
            _ => return None,
        }
    }
    let cur_idx = cur_idx?;
    let cursor = params[cur_idx];
    let (cap, slot, cap_off) = cap?;
    if !header_ok(f, slot) {
        return None;
    }
    let shift = elem_shift(elem)?;
    let InstData::Brif { cond, else_dest, .. } = *f.inst(f.terminator(body)?) else { return None };
    let &InstData::Icmp { cc: IntCC::Eq, args } = f.value_inst_data(cond)? else { return None };
    let len = other(args, cap)?;
    let len_idx = index(len)?;
    if count_idx == cur_idx || count_idx == len_idx || cur_idx == len_idx {
        return None;
    }
    if let InputBound::Rem(ri) = bound && (ri == cur_idx || ri == len_idx) {
        return None;
    }
    let latch = else_dest.block;
    let its: SmallVec<[Inst; 8]> = plain(f, latch).collect();
    // The scaling of `len` to bytes may sit in the latch, before the add.
    let (ptr, add, write, inc, save, jump) = match *its.as_slice() {
        [ptr, add, write, inc, save, jump] => (ptr, add, write, inc, save, jump),
        [ptr, scale, add, write, inc, save, jump] => {
            if !scaled(f, f.first_result(scale), len, shift) || shift == 0 {
                return None;
            }
            (ptr, add, write, inc, save, jump)
        }
        _ => return None,
    };
    let InstData::Load { ty, addr, offset: ptr_off, flags } = *f.inst(ptr) else { return None };
    if ty != pty || addr != slot || flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(add) else { return None };
    let pr = f.first_result(ptr);
    let addr_ok = (root(f, a0) == pr && scaled(f, a1, len, shift)) || (root(f, a1) == pr && scaled(f, a0, len, shift));
    if !addr_ok {
        return None;
    }
    let InstData::Store { addr, offset: 0, value, flags } = *f.inst(write) else { return None };
    if addr != f.first_result(add) || value != byte? || flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    if !matches!(f.inst(inc), InstData::Binary { op: BinaryOp::Iadd, .. }) {
        return None;
    }
    let next_len = f.first_result(inc);
    if !stepped(f, next_len, len, 1) {
        return None;
    }
    let InstData::Store { addr, value, offset: len_off, flags: len_flags } = *f.inst(save) else { return None };
    if addr != slot || value != next_len || len_flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(jump) else { return None };
    let next = f.list(dest.args);
    if dest.block != h
        || next.len() != params.len()
        || next[len_idx] != next_len
        || !stepped(f, next[count_idx], count, -1)
        || !stepped(f, next[cur_idx], cursor, 1i64 << shift)
    {
        return None;
    }
    if let InputBound::Rem(ri) = bound && !stepped(f, next[ri], params[ri], -1) {
        return None;
    }
    if [h, check, body, latch].iter().any(|&b| b != h && !f.block_params(b).is_empty()) {
        return None;
    }
    Some(CopyLoop { header: h, latch, bound, count: count_idx, cursor: cur_idx, len: len_idx, slot, cap_off, ptr_off, len_off, len_flags, elem })
}

fn expand(f: &mut Function, c: CopyLoop, cx: &PassCtx) -> Option<()> {
    let a = analyses_dom(f);
    let preds = a.cfg.preds(c.header);
    if preds.len() != 2 || !preds.contains(&c.latch) {
        return None;
    }
    let pre = *preds.iter().find(|&&p| p != c.latch)?;
    let term = f.terminator(pre)?;
    let InstData::Jump { dest } = *f.inst(term) else { return None };
    if dest.block != c.header {
        return None;
    }
    let pty = f.ptr_ty();
    let initial: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(dest.args));
    let expected = match c.bound {
        InputBound::End(_) => 3,
        InputBound::Rem(_) => 4,
    };
    if initial.len() != expected {
        return None;
    }
    let (n, src, len0) = (initial[c.count], initial[c.cursor], initial[c.len]);
    let shift = elem_shift(c.elem)?;
    // The three incoming stores supply the buffer fields. Non-volatile loads
    // inserted by loop promotion (e.g. cursor/remaining) cannot clobber them.
    let mut values = [None; 3];
    for &i in f.block_insts(pre).iter().rev().skip(1) {
        if f.inst(i).is_pure() {
            continue;
        }
        if let InstData::Load { flags, .. } = *f.inst(i) {
            if !flags.contains(MemFlags::VOLATILE) {
                continue;
            }
            break;
        }
        let InstData::Store { addr, flags, value, offset } = *f.inst(i) else { break };
        if addr != c.slot || f.value_type(value) != pty || flags.contains(MemFlags::VOLATILE) {
            break;
        }
        let k = [c.cap_off, c.ptr_off, c.len_off].iter().position(|&off| off == offset)?;
        if values[k].replace(value).is_some() {
            return None;
        }
        if values.iter().all(Option::is_some) {
            break;
        }
    }
    // (A stored `len` field does not matter: the loop writes at `len0`.)
    let [stored_cap, stored_dst, _] = values;
    let slot = loc(f, c.slot, 0, u64::MAX);
    let offsets = [c.cap_off, c.ptr_off, c.len_off];
    let word = f.ptr_bytes() as i32;
    if offsets.iter().enumerate().any(|(i, x)| offsets[i + 1..].iter().any(|y| x.abs_diff(*y) < word as u32)) {
        return None;
    }
    match slot.base {
        // A slot header is read only where its fields were just stored.
        Base::Slot(_) if stored_cap.is_some() && stored_dst.is_some() => {}
        // `&mut` header (Lean T2.2): `noalias`, and dereferenceable over
        // every field, so its fields can be read before the loop.
        Base::Val(v) => {
            let entry = f.entry_block()?;
            let k = f.block_params(entry).iter().position(|&p| p == v)? as u32;
            let lo = *offsets.iter().min()?;
            let hi = *offsets.iter().max()? + word;
            let deref = f.deref_args.iter().chain(&f.ro_args).any(|&(i, n)| i == k && lo >= 0 && hi as i64 <= i64::from(n));
            if !f.noalias_args.contains(&k) || !deref || slot.off != 0 {
                return None;
            }
        }
        _ => return None,
    }
    // For pointer-end loops, the endpoint must be available at the original entry.
    if let InputBound::End(end) = c.bound {
        let end_block = match f.value_def(end) {
            ValueDef::Param(b, _) => b,
            ValueDef::Result(i, _) => *inst_blocks(f).get(i.index())?,
            _ => return None,
        };
        if !a.dt().dominates(end_block, pre) {
            return None;
        }
    }
    let alias = AliasInfo::compute_cx(f, cx);
    let range = |v| loc(f, v, 0, u64::MAX);
    // A field not stored right before the loop is read there (a pointer the
    // analysis has not seen: check it at run time).
    let check_fields = [Some(src), stored_dst].map(|v| v.is_none_or(|v| alias.may_alias(&range(v), &slot)));
    let overlap = stored_dst.is_none_or(|d| alias.may_alias(&range(src), &range(d)));
    let fast = f.create_block();
    f.layout.push(fast);
    f.emit_order.clear();
    f.blocks[pre.index()].insts.pop();
    let emit = |f: &mut Function, b, d, ty| {
        let (i, v) = make1(f, d, ty);
        f.append_inst(b, i);
        v
    };
    let bin = |f: &mut Function, b, op, x, y| emit(f, b, InstData::Binary { op, args: [x, y] }, pty);
    let ule = |f: &mut Function, x, limit| emit(f, pre, InstData::Icmp { cc: IntCC::Ule, args: [x, limit] }, Type::I8);
    let and = |f: &mut Function, x, y| emit(f, pre, InstData::Binary { op: BinaryOp::Band, args: [x, y] }, Type::I8);
    let constant = |f: &mut Function, b, imm: i64| emit(f, b, const_data(pty, imm as u64 as u128).unwrap(), pty);
    let field = |f: &mut Function, off: i32| {
        emit(f, pre, InstData::Load { ty: pty, flags: MemFlags::NOTRAP, addr: c.slot, offset: off }, pty)
    };
    let zero = constant(f, pre, 0);
    let cap = match stored_cap {
        Some(v) => v,
        None => field(f, c.cap_off),
    };
    let ptr = match stored_dst {
        Some(v) => v,
        None => field(f, c.ptr_off),
    };
    // Byte counts: `n << k` and `len0 << k`.
    let (nbytes, dst) = if shift == 0 {
        (n, if f.iconst_value(len0) == Some(0) { ptr } else { bin(f, pre, BinaryOp::Iadd, ptr, len0) })
    } else {
        let k = constant(f, pre, i64::from(shift));
        let nb = bin(f, pre, BinaryOp::Ishl, n, k);
        let off = bin(f, pre, BinaryOp::Ishl, len0, k);
        (nb, bin(f, pre, BinaryOp::Iadd, ptr, off))
    };
    let available = match c.bound {
        InputBound::End(end) => {
            let bytes = bin(f, pre, BinaryOp::Isub, end, src);
            if shift == 0 {
                bytes
            } else {
                let k = constant(f, pre, i64::from(shift));
                bin(f, pre, BinaryOp::Ushr, bytes, k)
            }
        }
        InputBound::Rem(ri) => initial[ri],
    };
    let fits = ule(f, n, available);
    // Room for `n` more elements: `len0 <= cap && n <= cap - len0` (Lean N2.1).
    let has_len = ule(f, len0, cap);
    let free = bin(f, pre, BinaryOp::Isub, cap, len0);
    let room = ule(f, n, free);
    let mut ok = and(f, fits, has_len);
    ok = and(f, ok, room);
    // The growth path can expose the stack slot to an opaque call. If
    // alias analysis cannot separate the byte range from the fields,
    // check both unsigned distances, including when pointers wrap.
    if check_fields.contains(&true) {
        let lo = *offsets.iter().min()?;
        let hi = *offsets.iter().max()?;
        let fields = if lo == 0 {
            c.slot
        } else {
            let offset = constant(f, pre, i64::from(lo));
            bin(f, pre, BinaryOp::Iadd, c.slot, offset)
        };
        let span = constant(f, pre, i64::from(hi) - i64::from(lo) + i64::from(word));
        for (ptr, check) in [src, dst].into_iter().zip(check_fields) {
            if check {
                let before = bin(f, pre, BinaryOp::Isub, fields, ptr);
                let after = bin(f, pre, BinaryOp::Isub, ptr, fields);
                let no_head = ule(f, nbytes, before);
                let no_tail = ule(f, span, after);
                ok = and(f, ok, no_head);
                ok = and(f, ok, no_tail);
            }
        }
    }
    // A forward element loop reads what it wrote when `src < dst < src + n`:
    // copy only when `n << k <= dst - src` (unsigned, Lean N2.2), with
    // `memmove` for the other overlaps (`dst < src`), which the loop copies
    // like `memmove` does.
    if overlap {
        let distance = bin(f, pre, BinaryOp::Isub, dst, src);
        let safe = ule(f, nbytes, distance);
        ok = and(f, ok, safe);
    }
    let nonempty = emit(f, pre, InstData::Icmp { cc: IntCC::Ne, args: [n, zero] }, Type::I8);
    ok = and(f, ok, nonempty);
    let then_dest = f.block_call(fast, &[]);
    let guard = f.make_inst(InstData::Brif { cond: ok, then_dest, else_dest: dest }, &[]);
    f.append_inst(pre, guard);
    let kind = if overlap { MemOpKind::Move } else { MemOpKind::Copy };
    let copy = f.make_inst(InstData::MemOp { kind, args: [dst, src, nbytes] }, &[]);
    f.append_inst(fast, copy);
    let new_len = if f.iconst_value(len0) == Some(0) { n } else { bin(f, fast, BinaryOp::Iadd, len0, n) };
    let save = f.make_inst(InstData::Store { flags: c.len_flags, value: new_len, addr: c.slot, offset: c.len_off }, &[]);
    f.append_inst(fast, save);
    let mut done = initial;
    done[c.count] = zero;
    done[c.len] = new_len;
    done[c.cursor] = bin(f, fast, BinaryOp::Iadd, src, nbytes);
    if let InputBound::Rem(ri) = c.bound {
        done[ri] = bin(f, fast, BinaryOp::Isub, done[ri], n);
    }
    let dest = f.block_call(c.header, &done);
    let jump = f.make_inst(InstData::Jump { dest }, &[]);
    f.append_inst(fast, jump);
    Some(())
}

// ------------------------------------------------- append to an existing buffer

/// Fewest bytes a batched copy is worth its checks and its call for.
const MIN_BATCH: i64 = 8;

/// Most blocks of one turn of the loop: two counted exits, the capacity
/// test and the store.
const MAX_PATH: usize = 4;

/// An address or a count, `base + offset`; a constant without a base.
type Place = (Option<Base>, i64);

/// Leaves the loop once a header parameter plus `off` is at `limit`.
#[derive(Clone, Copy)]
struct Exit {
    param: usize,
    off: i64,
    limit: Place,
    /// Or already past it: the test is an unsigned bound, not an equality.
    ordered: bool,
}

/// A loop that stores one input byte a turn at `data + len`, then `len + 1`
/// in the header of the buffer, unless `len` is the capacity.
struct Append {
    /// The edge that enters the loop: a block and one of its successors.
    entry: (Block, usize),
    header: Block,
    /// What a turn adds to each parameter of `header` (-1, 0 or 1).
    steps: SmallVec<[i64; 4]>,
    len: usize,
    exits: SmallVec<[Exit; 2]>,
    /// The first input byte: a parameter (an address, or an index from the
    /// place) plus an offset.
    src: (usize, Option<Place>, i64),
    /// The capacity, data and length fields, at their offsets from `buf`.
    buf: Base,
    cap: (i64, MemFlags),
    data: (i64, MemFlags),
    save: (i64, MemFlags),
    /// The ranges alias analysis cannot tell apart.
    src_meets_fields: bool,
    dst_meets_fields: bool,
    src_meets_dst: bool,
}

fn place(f: &Function, v: Value) -> Place {
    match iconst_sext(f, v) {
        Some(k) => (None, k),
        None => {
            let (base, off) = decompose(f, v, 0);
            (Some(base), off)
        }
    }
}

/// The successor a turn continues to. Counted exits are equality tests, or
/// unsigned bounds that a rising counter is below.
fn continues(f: &Function, term: Inst) -> Option<BlockCall> {
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else {
        let InstData::Jump { dest } = *f.inst(term) else { return None };
        return Some(dest);
    };
    match f.value_inst_data(cond) {
        Some(InstData::Icmp { cc: IntCC::Eq | IntCC::Uge | IntCC::Ule, .. }) => Some(else_dest),
        Some(InstData::Icmp { cc: IntCC::Ne | IntCC::Ult | IntCC::Ugt, .. }) => Some(then_dest),
        Some(InstData::Icmp { .. }) => None,
        _ => Some(then_dest),
    }
}

/// The blocks of one turn of a loop, from its capacity test `b`: `b`
/// compares a loaded word and goes on to a block that stores a byte. For
/// every other block of a function this reads a terminator and its
/// condition.
fn append_path(f: &Function, b: Block) -> Option<SmallVec<[Block; MAX_PATH]>> {
    let term = f.terminator(b)?;
    let InstData::Brif { cond, .. } = *f.inst(term) else { return None };
    let &InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args } = f.value_inst_data(cond)? else { return None };
    if !args.iter().any(|&v| matches!(f.value_inst_data(v), Some(InstData::Load { .. }))) {
        return None;
    }
    let mut next = continues(f, term)?.block;
    let stores_byte = |&i: &Inst| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::I8);
    if !f.block_insts(next).iter().any(stores_byte) {
        return None;
    }
    let mut path = SmallVec::from_slice(&[b]);
    while next != b {
        if path.len() == MAX_PATH || path.contains(&next) {
            return None;
        }
        path.push(next);
        next = continues(f, f.terminator(next)?)?.block;
    }
    Some(path)
}

/// Proves that a turn through `path` appends one byte and does nothing
/// else. The other blocks of the loop, which grow the buffer, can do
/// anything: the batched copy stands for turns that do not reach them.
fn plan_append(f: &Function, path: &[Block], a: &Analyses, blocks: &[Block], alias: &AliasInfo) -> Option<Append> {
    let pty = f.ptr_ty();
    // One block of the path is entered from outside and has the state of
    // the loop as parameters.
    let mut heads = (0..path.len()).filter(|&k| !f.block_params(path[k]).is_empty());
    let head = heads.next()?;
    let header = path[head];
    let latch = path[(head + path.len() - 1) % path.len()];
    // Dominated by it, they read nothing that an earlier turn computed.
    let dt = a.dt();
    if heads.next().is_some()
        || f.blocks[header.index()].cold
        || !dt.is_reachable(header)
        || !path.iter().all(|&b| dt.dominates(header, b))
    {
        return None;
    }
    let pre = match *a.cfg.preds(header) {
        [p, q] if q == latch => p,
        [p, q] if p == latch => q,
        _ => return None,
    };
    let enter = f.terminator(pre)?;
    if !matches!(f.inst(enter), InstData::Jump { .. } | InstData::Brif { .. }) {
        return None;
    }
    let mut edges = (0..num_edges(f, enter)).filter(|&e| edge(f, enter, e).block == header);
    let entry = (pre, edges.next()?);
    if edges.next().is_some() {
        return None;
    }

    let params = f.block_params(header);
    let param = |base: Option<Base>| match base {
        Some(Base::Val(v)) => params.iter().position(|&p| p == v),
        _ => None,
    };
    // Known at the entry, and so the same in every turn: `header` and what
    // it dominates do not dominate `pre`.
    let fixed = |base: Option<Base>| match base {
        None | Some(Base::Slot(_) | Base::Sym(_)) => true,
        Some(Base::Val(v)) => {
            let b = match f.value_def(v) {
                ValueDef::Param(b, _) => b,
                ValueDef::Result(i, _) => blocks[i.index()],
                ValueDef::Alias(_) => return false,
            };
            b.is_valid() && dt.dominates(b, pre)
        }
        Some(Base::Tls(_) | Base::Unknown) => false,
    };
    let back = f.list(continues(f, f.terminator(latch)?)?.args);
    let mut steps: SmallVec<[i64; 4]> = SmallVec::new();
    for (&p, &v) in params.iter().zip(back) {
        let (base, step) = decompose(f, v, 0);
        if base != Base::Val(p) || !(step == 0 || (step.abs() == 1 && f.value_type(p) == pty)) {
            return None;
        }
        steps.push(step);
    }

    // A turn reads a byte and two words, and writes a byte and a word.
    let (mut words, mut input, mut output, mut save) = (SmallVec::<[Inst; 2]>::new(), None, None, None);
    for &i in path.iter().flat_map(|&b| f.block_insts(b)) {
        let ok = match *f.inst(i) {
            InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE) => false,
            InstData::Load { ty: Type::I8, .. } => input.replace(i).is_none(),
            InstData::Load { ty, .. } if ty == pty => {
                words.push(i);
                words.len() <= 2
            }
            InstData::Store { value, .. } if f.value_type(value) == Type::I8 => output.replace(i).is_none(),
            InstData::Store { value, .. } if f.value_type(value) == pty => save.replace(i).is_none(),
            InstData::Jump { .. } | InstData::Brif { .. } => true,
            ref d => d.is_pure(),
        };
        if !ok {
            return None;
        }
    }
    let (input, output, save) = (input?, output?, save?);

    // Its branches are one capacity test and the counted exits.
    let word = |v: Value| words.iter().copied().find(|&i| f.first_result(i) == f.resolve(v));
    let mut full = None;
    let mut exits: SmallVec<[Exit; 2]> = SmallVec::new();
    for &b in path {
        let InstData::Brif { cond, .. } = *f.inst(f.terminator(b)?) else { continue };
        let (x, y, ordered) = match f.value_inst_data(cond) {
            Some(&InstData::Icmp { args: [x, _], .. }) if f.value_type(x) != pty => return None,
            Some(&InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] }) => {
                if let Some((i, len)) = word(x).map(|i| (i, y)).or_else(|| word(y).map(|i| (i, x))) {
                    if full.replace((i, place(f, len))).is_some() {
                        return None;
                    }
                    continue;
                }
                let (x, y) = (place(f, x), place(f, y));
                if param(x.0).is_some() { (x, y, false) } else { (y, x, false) }
            }
            // `continues` goes on while the low side is below the other.
            Some(&InstData::Icmp { cc: IntCC::Ult | IntCC::Uge, args: [x, y] }) => (place(f, x), place(f, y), true),
            Some(&InstData::Icmp { cc: IntCC::Ugt | IntCC::Ule, args: [x, y] }) => (place(f, y), place(f, x), true),
            Some(InstData::Icmp { .. }) => return None,
            _ if f.value_type(cond) != pty => return None,
            _ => (place(f, cond), (None, 0), false),
        };
        let param = param(x.0)?;
        if steps[param] == 0 || (ordered && steps[param] != 1) || !fixed(y.0) {
            return None;
        }
        exits.push(Exit { param, off: x.1, limit: y, ordered });
    }
    let (cap, (len, 0)) = full? else { return None };
    let len = param(len)?;
    let data = words.into_iter().find(|&i| i != cap)?;
    if exits.is_empty() || steps[len] != 1 {
        return None;
    }

    // The three fields are apart, in one object.
    let field = |i: Inst| match *f.inst(i) {
        InstData::Load { addr, offset, flags, .. } | InstData::Store { addr, offset, flags, .. } => {
            let (base, off) = decompose(f, addr, i64::from(offset));
            i32::try_from(off).is_ok().then_some((base, (off, flags)))
        }
        _ => None,
    };
    let ((buf, cap), (data_buf, data_field), (save_buf, save_field)) = (field(cap)?, field(data)?, field(save)?);
    let word = i64::from(f.ptr_bytes());
    let apart = |x: i64, y: i64| x.abs_diff(y) >= word as u64;
    if buf != data_buf
        || buf != save_buf
        || !fixed(Some(buf))
        || !(apart(cap.0, data_field.0) && apart(cap.0, save_field.0) && apart(data_field.0, save_field.0))
    {
        return None;
    }
    let InstData::Store { value, .. } = *f.inst(save) else { return None };
    if place(f, value) != (Some(Base::Val(params[len])), 1) {
        return None;
    }

    // The sum of two places, for an address with an index in it.
    let sum = |v: Base| match v {
        Base::Val(v) => match *f.value_inst_data(v)? {
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => Some((place(f, x), place(f, y))),
            _ => None,
        },
        _ => None,
    };
    let InstData::Store { addr, offset, value, .. } = *f.inst(output) else { return None };
    let (base, off) = decompose(f, addr, i64::from(offset));
    let (x, y) = sum(base)?;
    let (x, y) = if param(x.0) == Some(len) { (y, x) } else { (x, y) };
    let data_ptr = Base::Val(f.first_result(data));
    if f.resolve(value) != f.first_result(input)
        || x.0 != Some(data_ptr)
        || param(y.0) != Some(len)
        || off.wrapping_add(x.1).wrapping_add(y.1) != 0
    {
        return None;
    }
    let InstData::Load { addr, offset, .. } = *f.inst(input) else { return None };
    let (base, off) = decompose(f, addr, i64::from(offset));
    let src = if let Some(p) = param(Some(base)) {
        (p, None, off)
    } else {
        let (x, y) = sum(base)?;
        let (x, y) = if param(x.0).is_some() { (y, x) } else { (x, y) };
        (param(y.0)?, Some(x), off.wrapping_add(y.1))
    };
    if steps[src.0] != 1 || src.1.is_some_and(|object| !fixed(object.0)) {
        return None;
    }

    let offsets = [cap.0, data_field.0, save_field.0];
    let (lo, hi) = (*offsets.iter().min()?, *offsets.iter().max()?);
    // `expand_append` checks the bytes from `lo` to the end of `hi` as one
    // range. With 32-bit addresses, the size of a longer one would wrap.
    if hi - lo > i64::from(i32::MAX) {
        return None;
    }
    let fields = Loc { base: buf, off: lo, size: (hi - lo + word) as u64 };
    let src_range = Loc { base, off, size: u64::MAX };
    let dst_range = Loc { base: data_ptr, off: 0, size: u64::MAX };
    Some(Append {
        entry,
        header,
        steps,
        len,
        exits,
        src,
        buf,
        cap,
        data: data_field,
        save: save_field,
        src_meets_fields: alias.may_alias(&src_range, &fields),
        dst_meets_fields: alias.may_alias(&dst_range, &fields),
        src_meets_dst: alias.may_alias(&src_range, &dst_range),
    })
}

/// Appends instructions to a block.
struct Emit<'a> {
    f: &'a mut Function,
    at: Block,
}

impl Emit<'_> {
    fn one(&mut self, d: InstData, ty: Type) -> Value {
        let (i, v) = make1(self.f, d, ty);
        self.f.append_inst(self.at, i);
        v
    }
    fn int(&mut self, k: i64) -> Value {
        let ty = self.f.ptr_ty();
        self.one(const_data(ty, k as u64 as u128).unwrap(), ty)
    }
    fn bin(&mut self, op: BinaryOp, x: Value, y: Value) -> Value {
        let ty = self.f.ptr_ty();
        self.one(InstData::Binary { op, args: [x, y] }, ty)
    }
    fn offset(&mut self, v: Value, k: i64) -> Value {
        if k == 0 {
            return v;
        }
        let k = self.int(k);
        self.bin(BinaryOp::Iadd, v, k)
    }
    fn place(&mut self, (base, off): Place) -> Value {
        let ty = self.f.ptr_ty();
        match base {
            None => self.int(off),
            Some(Base::Val(v)) => self.offset(v, off),
            Some(Base::Slot(slot)) => {
                let v = self.one(InstData::StackAddr { slot, offset: 0 }, ty);
                self.offset(v, off)
            }
            Some(Base::Sym(sym)) => {
                let v = self.one(InstData::SymbolAddr { sym, offset: 0 }, ty);
                self.offset(v, off)
            }
            Some(Base::Tls(_) | Base::Unknown) => unreachable!("not a fixed place"),
        }
    }
    /// `ok`, and `x <= y` unsigned.
    fn and_ule(&mut self, ok: Option<Value>, x: Value, y: Value) -> Option<Value> {
        let c = self.one(InstData::Icmp { cc: IntCC::Ule, args: [x, y] }, Type::I8);
        Some(match ok {
            Some(ok) => self.one(InstData::Binary { op: BinaryOp::Band, args: [ok, c] }, Type::I8),
            None => c,
        })
    }
    /// `ok`, and the ranges `x..x + m` and `y..y + n` have no byte in
    /// common. Each starts past the end of the other one, as a distance
    /// modulo the address width.
    fn and_apart(&mut self, ok: Option<Value>, (x, m): (Value, Value), (y, n): (Value, Value)) -> Option<Value> {
        let to_y = self.bin(BinaryOp::Isub, y, x);
        let to_x = self.bin(BinaryOp::Isub, x, y);
        let ok = self.and_ule(ok, m, to_y);
        self.and_ule(ok, n, to_x)
    }
    /// Goes on in a new block if `ok`, and to the loop as it was if not.
    fn check(&mut self, ok: Option<Value>, scalar: (Block, &[Value])) {
        let Some(cond) = ok else { return };
        let next = self.f.append_block();
        let then_dest = self.f.block_call(next, &[]);
        let else_dest = self.f.block_call(scalar.0, scalar.1);
        let i = self.f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
        self.f.append_inst(self.at, i);
        self.at = next;
    }
}

/// Puts the batched copy on the edge that enters the loop. It stands for
/// the `turns` that end at the back edge, then enters the loop with the
/// state they leave. The loop does the last turn itself, and so
/// everything that leaves it is as before.
fn expand_append(f: &mut Function, p: &Append) {
    let pty = f.ptr_ty();
    let (pre, side) = p.entry;
    let enter = f.terminator(pre).expect("a terminator");
    let first: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(edge(f, enter, side).args));
    let old_blocks = f.blocks.len();
    let start = f.append_block();
    let to_start = f.block_call(start, &[]);
    *edge_mut(f, enter, side) = to_start;
    f.emit_order.clear();
    let scalar = (p.header, first.as_slice());
    let mut e = Emit { f, at: start };

    let (mut ok, mut turns) = (None, None);
    for x in &p.exits {
        let from = e.offset(first[x.param], x.off);
        let limit = e.place(x.limit);
        if x.ordered {
            ok = e.and_ule(ok, from, limit);
        }
        let n = if p.steps[x.param] == 1 { e.bin(BinaryOp::Isub, limit, from) } else { e.bin(BinaryOp::Isub, from, limit) };
        turns = Some(match turns {
            None => n,
            Some(m) => {
                let cond = e.one(InstData::Icmp { cc: IntCC::Ult, args: [m, n] }, Type::I8);
                e.one(InstData::Select { cond, args: [m, n] }, pty)
            }
        });
    }
    let turns = turns.expect("a counted exit");
    let least = e.int(MIN_BATCH);
    ok = e.and_ule(ok, least, turns);
    e.check(ok, scalar);

    // The first turn reads the capacity on every path, but the data
    // pointer only if there is room: an empty buffer may have none yet.
    let buf = e.place((Some(p.buf), 0));
    let load = |(off, flags): (i64, MemFlags)| InstData::Load { ty: pty, flags, addr: buf, offset: off as i32 };
    let len = first[p.len];
    let cap = e.one(load(p.cap), pty);
    let room = e.bin(BinaryOp::Isub, cap, len);
    let ok = e.and_ule(None, len, cap);
    let ok = e.and_ule(ok, turns, room);
    e.check(ok, scalar);

    let data = e.one(load(p.data), pty);
    let dst = e.bin(BinaryOp::Iadd, data, len);
    let (param, object, off) = p.src;
    let mut src = e.offset(first[param], off);
    if let Some(object) = object {
        let object = e.place(object);
        src = e.bin(BinaryOp::Iadd, object, src);
    }
    let mut ok = None;
    if p.src_meets_dst {
        ok = e.and_apart(ok, (src, turns), (dst, turns));
    }
    if p.src_meets_fields || p.dst_meets_fields {
        let offsets = [p.cap.0, p.data.0, p.save.0];
        let (lo, hi) = offsets.iter().fold((i64::MAX, i64::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        let fields = e.offset(buf, lo);
        let size = e.int(hi - lo + i64::from(e.f.ptr_bytes()));
        for (range, meets) in [(src, p.src_meets_fields), (dst, p.dst_meets_fields)] {
            if meets {
                ok = e.and_apart(ok, (range, turns), (fields, size));
            }
        }
    }
    e.check(ok, scalar);

    let copy = e.f.make_inst(InstData::MemOp { kind: MemOpKind::Copy, args: [dst, src, turns] }, &[]);
    e.f.append_inst(e.at, copy);
    let after: SmallVec<[Value; 4]> = first
        .iter()
        .zip(&p.steps)
        .map(|(&v, &step)| match step {
            0 => v,
            1 => e.bin(BinaryOp::Iadd, v, turns),
            _ => e.bin(BinaryOp::Isub, v, turns),
        })
        .collect();
    let save = InstData::Store { flags: p.save.1, value: after[p.len], addr: buf, offset: p.save.0 as i32 };
    let save = e.f.make_inst(save, &[]);
    e.f.append_inst(e.at, save);
    let dest = e.f.block_call(p.header, &after);
    let jump = e.f.make_inst(InstData::Jump { dest }, &[]);
    e.f.append_inst(e.at, jump);
    // The batch runs as often as the loop is entered. Blocks of earlier
    // passes that have no count yet are left to `repair_block_counts`.
    if !f.pgo_block_counts.is_empty() {
        f.pgo_block_counts.resize(old_blocks, crate::pgo::PGO_COUNT_UNKNOWN);
        let count = f.pgo_block_counts[pre.index()];
        f.pgo_block_counts.resize(f.blocks.len(), count);
        let trust = f.blocks[pre.index()].pgo_trust;
        f.blocks[old_blocks..].iter_mut().for_each(|b| b.pgo_trust = trust);
    }
}

fn append_existing(f: &mut Function, cx: &PassCtx) -> bool {
    if f.opt_size != OptSize::None {
        return false;
    }
    let paths: SmallVec<[_; 2]> = f.layout.iter().filter_map(|&b| append_path(f, b)).collect();
    if paths.is_empty() {
        return false;
    }
    // All the loops are planned on the function as it is. A copy on the
    // edge into one loop changes nothing a plan says about another.
    let a = analyses_dom(f);
    let blocks = inst_blocks(f);
    let alias = AliasInfo::compute_cx(f, cx);
    let plans: SmallVec<[Append; 1]> = paths.iter().filter_map(|p| plan_append(f, p, &a, &blocks, &alias)).collect();
    for p in &plans {
        expand_append(f, p);
    }
    if !plans.is_empty() {
        pipe_fast_mark_cfg_dirty();
    }
    !plans.is_empty()
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // The batch is a `memcpy`/`memmove` call ([`ModuleDecls::no_builtins`]).
    if cx.decls.no_builtins {
        return false;
    }
    let mut changed = false;
    let mut seen: SmallVec<[Block; 4]> = SmallVec::new();
    loop {
        let cand = f
            .layout
            .iter()
            .copied()
            .filter(|b| !seen.contains(b))
            .find_map(|h| recognize(f, h));
        let Some(c) = cand else { break };
        seen.push(c.header);
        if expand(f, c, cx).is_some() {
            changed = true;
            crate::util::pipe_fast_mark_cfg_dirty();
        }
    }
    changed | append_existing(f, cx)
}

#[cfg(test)]
mod tests {
    use forge_interp::{Val, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module, *};

    /// `push32(hdr, src, n)`: pushes `n` `u32`s from `src` onto the
    /// `Vec<u32>` behind the `&mut` header `hdr` (`cap`, `ptr`, `len`),
    /// stopping when full; `drive` builds the header and buffers.
    const PUSH32: &str = r#"
func @push32(i64, i64, i64) local noinline {
  deref_args 0 24
  noalias_args 0
block0(hdr: i64, src: i64, n: i64):
  c4 = iconst.i64 4
  one = iconst.i64 1
  m1 = iconst.i64 -1
  two = iconst.i64 2
  len0 = load.i64 hdr+16
  bytes = ishl n, two
  end = iadd src, bytes
  jump block1(n, len0, src)
block1(cnt: i64, len: i64, cur: i64):
  brif cnt, block2, block5
block2:
  e = icmp eq cur, end
  brif e, block5, block3
block3:
  cnt1 = iadd cnt, m1
  x = load.i32 cur
  cur1 = iadd cur, c4
  cap = load.i64 hdr
  full = icmp eq len, cap
  brif full, block5, block4
block4:
  ptr = load.i64 hdr+8
  sc = ishl len, two
  dst = iadd ptr, sc
  store x, dst
  len1 = iadd len, one
  store len1, hdr+16
  jump block1(cnt1, len1, cur1)
block5:
  return
}

func @drive(i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 64 align 8
  ss2 = slot 64 align 8
block0(n: i64, len0: i64, cap: i64, srcoff: i64, alias: i64):
  h = stack_addr ss0
  b = stack_addr ss1
  s = stack_addr ss2
  k1 = iconst.i64 72623859790382856
  k2 = iconst.i64 -6799976246779207263
  z = iconst.i64 0
  store k1, s
  store k2, s+8
  store k1, s+16
  store k2, s+24
  store k1, s+32
  store k2, s+40
  store k1, s+48
  store k2, s+56
  store k2, b
  store k1, b+8
  store z, b+16
  store k2, b+24
  store z, b+32
  store k1, b+40
  store z, b+48
  store k2, b+56
  store cap, h
  store b, h+8
  store len0, h+16
  brif alias, block1, block2
block1:
  sa = iadd b, srcoff
  jump block3(sa)
block2:
  sb = iadd s, srcoff
  jump block3(sb)
block3(src: i64):
  call @push32(h, src, n)
  l = load.i64 h+16
  w0 = load.i64 b
  w1 = load.i64 b+8
  w2 = load.i64 b+16
  w3 = load.i64 b+24
  w4 = load.i64 b+32
  w5 = load.i64 b+40
  w6 = load.i64 b+48
  w7 = load.i64 b+56
  c3 = iconst.i64 3
  a0 = imul l, c3
  a1 = bxor a0, w0
  a2 = imul a1, c3
  a3 = bxor a2, w1
  a4 = imul a3, c3
  a5 = bxor a4, w2
  a6 = imul a5, c3
  a7 = bxor a6, w3
  a8 = imul a7, c3
  a9 = bxor a8, w4
  b0 = imul a9, c3
  b1 = bxor b0, w5
  b2 = imul b1, c3
  b3 = bxor b2, w6
  b4 = imul b3, c3
  b5 = bxor b4, w7
  return b5
}
"#;

    fn transform(src: &str) -> (Module, Module, bool) {
        let before = parse_module(src).unwrap();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let decls = after.decls.clone();
        let id = after.decls.func_by_name("push32").unwrap();
        let cx = crate::PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        let changed = super::run(after.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&after).unwrap_or_else(|e| panic!("verify: {e}\n{}", after.body(id).unwrap()));
        (before, after, changed)
    }

    fn same(before: &Module, after: &Module, args: [i64; 5]) {
        let id = before.decls.func_by_name("drive").unwrap();
        let a: Vec<Val> = args.iter().map(|&x| Val::i64(x)).collect();
        let (x, y) = (run_outcome(before, id, &a, 100_000), run_outcome(after, id, &a, 100_000));
        assert!(x.result.is_ok(), "{args:?}: {x:?}");
        assert_eq!(x, y, "{args:?}\n{}", after.body(after.decls.func_by_name("push32").unwrap()).unwrap());
    }

    fn memops(m: &Module, kind: MemOpKind) -> usize {
        let f = m.body(m.decls.func_by_name("push32").unwrap()).unwrap();
        f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::MemOp { kind: k, .. } if k == kind)).count()
    }

    #[test]
    fn wave32_u32_append_through_noalias_header_with_nonempty_len() {
        let (before, after, changed) = transform(PUSH32);
        assert!(changed, "u32 push loop through a `&mut Vec` header must batch");
        // The source may overlap the destination for the analysis: memmove with a distance guard.
        assert_eq!(memops(&after, MemOpKind::Move), 1);
        // (n, len0, cap, srcoff, alias): empty and non-empty buffers, full and
        // short capacity, every source offset class.
        for (n, len0, cap) in [(0, 0, 16), (4, 0, 16), (4, 3, 16), (8, 8, 16), (5, 14, 16), (16, 0, 16), (3, 2, 4), (2, 4, 4)] {
            // (Inputs stay inside the 64-byte source: reading past it is UB.)
            for srcoff in [0, 4, 8].into_iter().filter(|&o| o + 4 * n <= 64) {
                same(&before, &after, [n, len0, cap, srcoff, 0]);
            }
        }
    }

    #[test]
    fn wave32_u32_append_overlapping_source_matches_forward_loop() {
        let (before, after, changed) = transform(PUSH32);
        assert!(changed);
        // Source inside the destination buffer: a forward loop re-reads what it
        // wrote when `src < dst < src + n*4`; the fast path must not run then.
        for (n, len0, srcoff) in [(4, 2, 0), (4, 1, 0), (3, 4, 8), (4, 8, 4), (2, 0, 8), (4, 4, 0)] {
            same(&before, &after, [n, len0, 16, srcoff, 1]);
        }
    }

    #[test]
    fn wave32_append_room_guard_never_adds_len0_and_n() {
        let (_, after, changed) = transform(PUSH32);
        assert!(changed);
        let f = after.body(after.decls.func_by_name("push32").unwrap()).unwrap();
        // The room check is `len0 <= cap && n <= cap - len0` (Lean N2.1): an
        // `isub cap, len0` and no compare against a sum involving `len0`.
        let entry = f.layout[0];
        let params = f.block_params(f.layout[1]).to_vec();
        let len0 = f.list(match *f.inst(f.terminator(entry).unwrap()) {
            InstData::Brif { else_dest, .. } => else_dest.args,
            ref d => panic!("expected guard brif, got {d:?}\n{f}"),
        })[1];
        let len0 = f.resolve(len0);
        assert_eq!(params.len(), 3);
        let mut has_sub = false;
        let mut has_le = false;
        for &i in f.block_insts(entry) {
            match *f.inst(i) {
                InstData::Binary { op: BinaryOp::Isub, args: [_, b] } if f.resolve(b) == len0 => has_sub = true,
                InstData::Icmp { cc: IntCC::Ule, args: [a, _] } if f.resolve(a) == len0 => has_le = true,
                InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
                    let sum_of_len0 = f.resolve(a) == len0 || f.resolve(b) == len0;
                    let feeds_cmp = f.block_insts(entry).iter().any(|&j| {
                        matches!(*f.inst(j), InstData::Icmp { args, .. } if args.iter().any(|&x| f.resolve(x) == f.first_result(i)))
                    });
                    assert!(!(sum_of_len0 && feeds_cmp), "wrapping `len0 + n` guard emitted:\n{f}");
                }
                _ => {}
            }
        }
        assert!(has_sub && has_le, "expected `len0 <= cap` and `cap - len0`:\n{f}");
        // The original loop stays as the slow path (Lean N2.3).
        let loop_stores = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { .. })).count();
        assert!(loop_stores >= 3, "slow-path loop must remain:\n{f}");
    }

    #[test]
    fn wave32_append_rejects_header_without_noalias_or_deref() {
        let no_alias = PUSH32.replace("  noalias_args 0\n", "");
        let (_, _, changed) = transform(&no_alias);
        assert!(!changed, "a header that is not `noalias` must not batch");
        let short_deref = PUSH32.replace("  deref_args 0 24\n", "  deref_args 0 16\n");
        let (_, _, changed) = transform(&short_deref);
        assert!(!changed, "the header must be dereferenceable over every field");
        // An element load that is not stride-matched (`cur + 2` for u32).
        let stride = PUSH32.replace("  cur1 = iadd cur, c4\n", "  cur1 = iadd cur, two\n");
        let (_, _, changed) = transform(&stride);
        assert!(!changed, "cursor stride must equal the element size");
    }
}
