//! Batch a counted byte-copy loop when its input and destination have
//! room for every byte. Keep the original loop for growth, short inputs
//! and forward copies whose writes feed subsequent reads.
use crate::{
    PassCtx,
    alias::{AliasInfo, Base, loc},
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
    let mut cur_idx = forced_cur_idx;
    let mut cap = None;
    for i in plain(f, body) {
        match *f.inst(i) {
            InstData::Load { ty: Type::I8, addr, offset: 0, flags }
                if byte.is_none() && !flags.contains(MemFlags::VOLATILE) =>
            {
                let ci = index(addr)?;
                if let Some(prev) = cur_idx && prev != ci {
                    return None;
                }
                cur_idx = Some(ci);
                byte = Some(f.first_result(i));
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
    if !matches!(f.value_inst_data(slot), Some(InstData::StackAddr { .. })) {
        return None;
    }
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
    let its: SmallVec<[Inst; 6]> = plain(f, latch).collect();
    let &[ptr, add, write, inc, save, jump] = its.as_slice() else { return None };
    let InstData::Load { ty, addr, offset: ptr_off, flags } = *f.inst(ptr) else { return None };
    if ty != pty || addr != slot || flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(add) else { return None };
    if root(f, other(args, len)?) != f.first_result(ptr) {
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
        || !stepped(f, next[cur_idx], cursor, 1)
    {
        return None;
    }
    if let InputBound::Rem(ri) = bound && !stepped(f, next[ri], params[ri], -1) {
        return None;
    }
    if [h, check, body, latch].iter().any(|&b| b != h && !f.block_params(b).is_empty()) {
        return None;
    }
    Some(CopyLoop { header: h, latch, bound, count: count_idx, cursor: cur_idx, len: len_idx, slot, cap_off, ptr_off, len_off, len_flags })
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
    let (n, src, zero) = (initial[c.count], initial[c.cursor], initial[c.len]);
    if f.iconst_value(zero) != Some(0) {
        return None;
    }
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
    let [Some(cap), Some(dst), Some(old_len)] = values else { return None };
    if f.iconst_value(old_len) != Some(0) {
        return None;
    }
    let slot = loc(f, c.slot, 0, u64::MAX);
    if !matches!(slot.base, Base::Slot(_)) {
        return None;
    }
    let offsets = [c.cap_off, c.ptr_off, c.len_off];
    let word = f.ptr_bytes() as i32;
    if offsets.iter().enumerate().any(|(i, x)| offsets[i + 1..].iter().any(|y| x.abs_diff(*y) < word as u32)) {
        return None;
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
    let check_fields = [src, dst].map(|v| alias.may_alias(&range(v), &slot));
    let overlap = alias.may_alias(&range(src), &range(dst));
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
    let bound = |f: &mut Function, limit| emit(f, pre, InstData::Icmp { cc: IntCC::Ule, args: [n, limit] }, Type::I8);
    let and = |f: &mut Function, x, y| emit(f, pre, InstData::Binary { op: BinaryOp::Band, args: [x, y] }, Type::I8);
    let available = match c.bound {
        InputBound::End(end) => bin(f, pre, BinaryOp::Isub, end, src),
        InputBound::Rem(ri) => initial[ri],
    };
    let fits = bound(f, available);
    let room = bound(f, cap);
    let mut ok = and(f, fits, room);
    // The growth path can expose the stack slot to an opaque call. If
    // alias analysis cannot separate the byte range from the fields,
    // check both unsigned distances, including when pointers wrap.
    if check_fields.contains(&true) {
        let lo = *offsets.iter().min()?;
        let hi = *offsets.iter().max()?;
        let constant = |f: &mut Function, imm: i64| emit(f, pre, const_data(pty, imm as u64 as u128).unwrap(), pty);
        let fields = if lo == 0 {
            c.slot
        } else {
            let offset = constant(f, i64::from(lo));
            bin(f, pre, BinaryOp::Iadd, c.slot, offset)
        };
        let span = constant(f, i64::from(hi) - i64::from(lo) + i64::from(word));
        for (ptr, check) in [src, dst].into_iter().zip(check_fields) {
            if check {
                let before = bin(f, pre, BinaryOp::Isub, fields, ptr);
                let after = bin(f, pre, BinaryOp::Isub, ptr, fields);
                let no_head = bound(f, before);
                let no_tail = emit(f, pre, InstData::Icmp { cc: IntCC::Ule, args: [span, after] }, Type::I8);
                ok = and(f, ok, no_head);
                ok = and(f, ok, no_tail);
            }
        }
    }
    if overlap {
        let distance = bin(f, pre, BinaryOp::Isub, dst, src);
        let safe = bound(f, distance);
        ok = and(f, ok, safe);
    }
    let nonempty = emit(f, pre, InstData::Icmp { cc: IntCC::Ne, args: [n, zero] }, Type::I8);
    ok = and(f, ok, nonempty);
    let then_dest = f.block_call(fast, &[]);
    let guard = f.make_inst(InstData::Brif { cond: ok, then_dest, else_dest: dest }, &[]);
    f.append_inst(pre, guard);
    let kind = if overlap { MemOpKind::Move } else { MemOpKind::Copy };
    let copy = f.make_inst(InstData::MemOp { kind, args: [dst, src, n] }, &[]);
    f.append_inst(fast, copy);
    let save = f.make_inst(InstData::Store { flags: c.len_flags, value: n, addr: c.slot, offset: c.len_off }, &[]);
    f.append_inst(fast, save);
    let mut done = initial;
    done[c.count] = zero;
    done[c.len] = n;
    done[c.cursor] = bin(f, fast, BinaryOp::Iadd, src, n);
    if let InputBound::Rem(ri) = c.bound {
        done[ri] = bin(f, fast, BinaryOp::Isub, done[ri], n);
    }
    let dest = f.block_call(c.header, &done);
    let jump = f.make_inst(InstData::Jump { dest }, &[]);
    f.append_inst(fast, jump);
    Some(())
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
    changed
}
