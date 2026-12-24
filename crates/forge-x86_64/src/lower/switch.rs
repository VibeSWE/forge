//! Switch lowering: value tables for arms that only produce constants,
//! register bitmaps for membership tests, jump tables, compare trees.

use super::*;

/// Consecutive case values with the same destination.
#[derive(Clone, Copy)]
struct SwitchRange {
    lo: u64,
    hi: u64,
    dest: BlockCall,
}

#[derive(Clone, Copy)]
enum SwitchTest {
    Below(u64),
    BelowEq(u64),
    InRange(u64, u64),
}

#[derive(Clone, Copy)]
enum TreeNode {
    Cond { id: u32, test: SwitchTest, taken: u32, not_taken: u32 },
    Pivot { id: u32, pivot: u64, eq: u32, lt: u32, gt: u32 },
    JumpTable { id: u32, min: u64, span: u64, start: u32, len: u32, guard_miss: Option<u32> },
}

/// Minimum number of ranges for splitting a dense jump-table cluster out of
/// a sparse compare tree (below 8, a 2-3 level compare tree avoids an indirect
/// branch and jump table overhead).
const MIN_CLUSTER_RANGES: usize = 8;

/// Finds the largest contiguous dense jump-table cluster `ranges[a..b]`
/// (`b - a >= MIN_CLUSTER_RANGES`, `span < 3 * n`, `span < 1 << 16`).
fn find_dense_cluster(ranges: &[SwitchRange]) -> Option<(usize, usize)> {
    let m = ranges.len();
    if !(MIN_CLUSTER_RANGES..=512).contains(&m) {
        return None;
    }
    let mut pref = SmallVec::<[u128; 64]>::with_capacity(m + 1);
    pref.push(0);
    for r in ranges {
        let len = u128::from(r.hi - r.lo) + 1;
        pref.push(pref.last().unwrap() + len);
    }
    let mut best: Option<(usize, usize)> = None;
    let mut best_len = MIN_CLUSTER_RANGES - 1;
    for i in 0..m {
        if m - i <= best_len {
            break;
        }
        let lo = ranges[i].lo;
        for j in (i + best_len + 1..=m).rev() {
            let span = ranges[j - 1].hi - lo;
            if span >= (1 << 16) {
                continue;
            }
            let n = pref[j] - pref[i];
            if u128::from(span) < 3 * n {
                best = Some((i, j));
                best_len = j - i;
                break;
            }
        }
    }
    best
}

/// The switch in `inst` only selects arguments of `join` (results of the
/// function when None): its arms are not lowered as blocks.
#[derive(Clone)]
pub(super) struct ValueSwitch {
    pub inst: Inst,
    sel: Value,
    /// None: the default is never reached.
    default: Option<BlockCall>,
    join: Option<Block>,
    args: SmallVec<[TableArg; 2]>,
    lo: u64,
    span: u64,
}

#[derive(Clone, Copy)]
enum TableArg {
    Value(Value),
    Const(Type, u64),
    /// Range of `LowerCtx::table_values`.
    Table(Type, u32, u32),
}

impl ValueSwitch {
    pub fn successors(&self) -> impl Iterator<Item = Block> {
        self.default.map(|d| d.block).into_iter().chain(self.join)
    }

    /// The values that the lowered switch uses.
    pub fn args<'f>(&'f self, f: &'f Function) -> impl Iterator<Item = Value> + 'f {
        let default = self.default.map_or(&[][..], |d| f.list(d.args));
        let shared = self.args.iter().filter_map(|a| if let TableArg::Value(v) = a { Some(*v) } else { None });
        std::iter::once(self.sel).chain(default.iter().copied()).chain(shared)
    }

    /// Join-block parameters filled by a lookup table on a narrow integer type
    /// (`i8` / `i16`). `table_op` may choose a signed load such as `LoadOp::S8L`
    /// that sign-extends above the parameter's type, so these parameters cannot
    /// be assumed zero-extended.
    pub(super) fn narrow_table_join_params<'a>(&'a self, f: &'a Function) -> impl Iterator<Item = Value> + 'a {
        self.join.into_iter().flat_map(move |join| {
            f.block_params(join)
                .iter()
                .zip(&self.args)
                .filter_map(|(&par, arg)| matches!(arg, TableArg::Table(ty, ..) if ty.bits() < 32).then_some(par))
        })
    }
}

/// The narrowest load that gives every value of type `ty` (bits above the
/// type are undefined in a register).
fn table_op(ty: Type, values: &[u64]) -> LoadOp {
    let all = |ext: fn(u64) -> u64| values.iter().all(|&v| ext(v) & ty.mask() == v);
    let wide = ty.bits() == 64;
    if all(|v| u64::from(v as u8)) {
        LoadOp::U8
    } else if all(|v| v as i8 as u64) {
        if wide { LoadOp::S8Q } else { LoadOp::S8L }
    } else if all(|v| u64::from(v as u16)) {
        LoadOp::U16
    } else if all(|v| v as i16 as u64) {
        if wide { LoadOp::S16Q } else { LoadOp::S16L }
    } else if all(|v| u64::from(v as u32)) {
        LoadOp::U32
    } else if all(|v| v as i32 as u64) {
        LoadOp::S32Q
    } else {
        LoadOp::Q64
    }
}

/// Booleans for at most 64 keys are a bit test instead of a load.
fn table_bits(values: &[u64]) -> Option<u64> {
    (values.len() <= 64 && values.iter().all(|&v| v <= 1))
        .then(|| values.iter().enumerate().fold(0, |bits, (i, &v)| bits | v << i))
}

impl Lower<'_> {
    fn same_switch_arg(&self, a: Value, b: Value) -> bool {
        self.f.resolve(a) == self.f.resolve(b) || self.iconst(a).is_some_and(|v| self.iconst(b) == Some(v))
    }

    fn same_switch_edge(&self, a: BlockCall, b: BlockCall) -> bool {
        a.block == b.block
            && a.args.len() == b.args.len()
            && self.f.list(a.args).iter().zip(self.f.list(b.args)).all(|(&a, &b)| self.same_switch_arg(a, b))
    }

    fn discard_switch_edge(&mut self, edge: BlockCall) {
        for &v in self.f.list(edge.args) {
            self.consume(v);
        }
    }

    /// Sorts the cases into ranges and counts their keys; `discard` gets
    /// the edges that no range keeps.
    /// With `exp`, the keys inside the type (all powers of two) are
    /// replaced by their exponents.
    fn switch_ranges(&self, ty: Type, data: &SwitchData, exp: bool, mut discard: impl FnMut(BlockCall)) -> (SmallVec<[SwitchRange; 16]>, u64) {
        let mut cases: SmallVec<[(u64, BlockCall); 16]> = data.cases.iter().copied().collect();
        let mut key_mask = ty.mask();
        if exp {
            for c in cases.iter_mut().filter(|c| c.0 <= key_mask) {
                c.0 = u64::from(c.0.trailing_zeros());
            }
            key_mask = u64::from(ty.bits()) - 1;
        }
        // Stable: the first occurrence of a key still wins.
        cases.sort_by_key(|c| c.0);
        let mut prev = None;
        let mut ranges = SmallVec::<[SwitchRange; 16]>::new();
        let mut n = 0u64;
        for &(key, dest) in &cases {
            // The first occurrence wins. Out-of-width cases cannot match.
            let duplicate = prev == Some(key);
            prev = Some(key);
            if duplicate || key > key_mask || self.same_switch_edge(dest, data.default) {
                discard(dest);
                continue;
            }
            n += 1;
            if let Some(last) = ranges.last_mut()
                && last.hi.checked_add(1) == Some(key)
                && self.same_switch_edge(last.dest, dest)
            {
                last.hi = key;
                discard(dest);
            } else {
                ranges.push(SwitchRange { lo: key, hi: key, dest });
            }
        }
        (ranges, n)
    }

    /// The default only marks a point the program never reaches.
    fn unreachable_default(&self, default: BlockCall) -> bool {
        self.decls.unreachable_traps
            && default.args.is_empty()
            && matches!(*self.f.block_insts(default.block), [t] if matches!(*self.f.inst(t), InstData::Trap { code } if code.0 == 1))
    }

    /// Where an edge leads with which values, through a block that only
    /// makes constants: a join block, or a return (None).
    fn switch_exit(&self, bc: BlockCall) -> Option<(Option<Block>, ValueList)> {
        if !bc.args.is_empty() {
            return Some((Some(bc.block), bc.args));
        }
        let (&last, body) = self.f.block_insts(bc.block).split_last()?;
        if body.len() > 4 || !body.iter().all(|&i| matches!(self.f.inst(i), InstData::Iconst { .. })) {
            return None;
        }
        match *self.f.inst(last) {
            InstData::Jump { dest } if !dest.args.is_empty() && dest.block != bc.block => Some((Some(dest.block), dest.args)),
            InstData::Return { args } if !args.is_empty() => Some((None, args)),
            _ => None,
        }
    }

    /// Can `inst`, a terminator, be a lookup of its arms' values? Runs
    /// before anything is counted, so that dead arms are not lowered.
    pub(super) fn plan_value_switch(&mut self, inst: Inst) -> Option<ValueSwitch> {
        let f = self.f;
        let InstData::Switch { arg, table } = *f.inst(inst) else { return None };
        let data = &f.switches[table.index()];
        let exit = self.switch_exit(data.cases.first().filter(|_| data.cases.len() >= 3)?.1)?;
        let (join, len) = (exit.0, exit.1.len());
        let args_of = |bc| self.switch_exit(bc).filter(|e| e.0 == join && e.1.len() == len).map(|e| e.1);
        if !data.cases.iter().all(|c| args_of(c.1).is_some()) {
            return None;
        }
        let (ranges, n) = self.switch_ranges(self.ty(arg), data, false, |_| {});
        let (mut lo, hi) = (ranges.first()?.lo, ranges.last()?.hi);
        let span = hi - lo;
        if ranges.len() < 3 || (span >= 3 * n && span >= 64) || span >= 1 << 12 {
            return None;
        }
        let exhaustive = self.unreachable_default(data.default);
        let holes = span + 1 != n && !exhaustive;
        let mut edges: SmallVec<[&[Value]; 16]> = ranges.iter().map(|r| f.list(args_of(r.dest).unwrap())).collect();
        let shared = |edges: &[&[Value]], k: usize| edges.iter().all(|e| self.same_switch_arg(e[k], edges[0][k]));
        let table = |edges: &[&[Value]], k: usize| {
            let ty = self.ty(edges[0][k]);
            ty.is_int() && ty.bits() <= 64 && edges.iter().all(|e| self.iconst(e[k]).is_some())
        };
        let fits = |edges: &[&[Value]]| (0..len).all(|k| shared(edges, k) || table(edges, k));
        // Keys of the table without a case have the default's values.
        let mut default = None;
        if let Some(d) = args_of(data.default).filter(|_| !exhaustive) {
            edges.push(f.list(d));
            if fits(&edges) {
                default = edges.last().copied();
            } else {
                edges.pop();
            }
        }
        if (holes && default.is_none()) || !fits(&edges) {
            return None;
        }
        let tables: SmallVec<[usize; 2]> = (0..len).filter(|&k| !shared(&edges, k)).collect();
        if tables.is_empty() || tables.len() > 2 {
            return None;
        }
        let bits = hi < 64 && tables.iter().all(|&k| edges.iter().all(|e| self.iconst(e[k]).is_some_and(|v| v <= 1)));
        // A few more elements cost less than the subtraction.
        if default.is_some() && (bits || lo <= 3) {
            lo = 0;
        }
        let start = self.c.table_values.len();
        let mut bytes = 0;
        let mut args = SmallVec::new();
        for (k, &first) in edges[0].iter().enumerate() {
            let ty = self.ty(first);
            if !tables.contains(&k) {
                args.push(self.iconst(first).map_or(TableArg::Value(f.resolve(first)), |c| TableArg::Const(ty, c)));
                continue;
            }
            let at = self.c.table_values.len();
            let fill = default.map_or(0, |d| self.iconst(d[k]).unwrap());
            self.c.table_values.resize(at + (hi - lo) as usize + 1, fill);
            for (r, e) in ranges.iter().zip(&edges) {
                let v = self.iconst(e[k]).unwrap();
                self.c.table_values[at + (r.lo - lo) as usize..=at + (r.hi - lo) as usize].fill(v);
            }
            let values = &self.c.table_values[at..];
            // The same value for every key: nothing to look up, but the
            // default block may then be the only way to its own value.
            if values.iter().all(|v| *v == values[0]) {
                self.c.table_values.truncate(start);
                return None;
            }
            if table_bits(values).is_none() {
                bytes += values.len() * table_op(ty, values).bytes() as usize;
            }
            args.push(TableArg::Table(ty, at as u32, values.len() as u32));
        }
        // Against a jump table and one constant and jump per range.
        if (bytes > 0 && (ranges.len() < 4 || span >= 3 * n)) || bytes > 4 * (span as usize + 1) + 7 * ranges.len() {
            self.c.table_values.truncate(start);
            return None;
        }
        let default = (!exhaustive).then_some(data.default);
        Some(ValueSwitch { inst, sel: arg, default, join, args, lo, span: hi - lo })
    }

    /// Lowers the planned lookup `k`; returns the block-argument range of
    /// the block being lowered.
    pub(super) fn lower_value_switch(&mut self, k: usize) -> R<(u32, u32)> {
        let p = self.c.value_switches[k].clone();
        let (sel, sz) = self.switch_selector(p.sel);
        let idx = self.switch_index(sel, sz, p.lo);
        let guard = p.default.map(|d| self.switch_guard(idx, sz, p.span, d, false));
        let mut wide = None;
        let mut regs: SmallVec<[RetArg; 4]> = SmallVec::new();
        for &arg in &p.args {
            regs.push(match arg {
                TableArg::Value(v) => RetArg::Value(v),
                TableArg::Const(ty, c) => RetArg::Reg(self.load_const(op_sz(ty), c), ty),
                TableArg::Table(ty, start, len) => {
                    let rd = self.new_int();
                    let values = &self.c.table_values[start as usize..(start + len) as usize];
                    if let Some(bits) = table_bits(values) {
                        self.bit_test(bits, len - 1, idx);
                        self.emit(MInst::Setcc { cc: Cc::B, rd });
                    } else {
                        let op = table_op(ty, values);
                        let idx = *wide.get_or_insert_with(|| self.switch_index64(idx, sz));
                        self.emit(MInst::LoadTable { op, rd, idx, start, len });
                    }
                    RetArg::Reg(rd, ty)
                }
            });
        }
        let a0 = self.c.args_pool.len() as u32;
        if let Some(join) = p.join {
            let regs: SmallVec<[Reg; 4]> = regs
                .into_iter()
                .map(|a| match a {
                    RetArg::Value(v) => self.reg(v),
                    RetArg::Reg(r, _) => r,
                })
                .collect();
            self.c.args_pool.extend(regs.iter().map(|r| r.as_vreg().unwrap()));
            let target = self.mblock(join);
            self.emit(MInst::Jump { target });
        } else {
            self.emit_return(&regs)?;
        }
        let a1 = self.c.args_pool.len() as u32;
        if guard.is_some() {
            self.finish_switch_guard(guard, (a0, a1));
            return Ok((a1, a1));
        }
        Ok((a0, a1))
    }

    /// The selector zero extended to the size it is tested at.
    fn switch_selector(&mut self, arg: Value) -> (Reg, Sz) {
        let sz = op_sz(self.ty(arg));
        (if sz == Sz::Q { self.reg(arg) } else { self.ext32(arg, false) }, sz)
    }

    pub(super) fn lower_switch(&mut self, inst: Inst, arg: Value, table: SwitchRef) {
        let f = self.f;
        let data = &f.switches[table.index()];
        let default = data.default;
        let pow2 = self.pow2_switch(arg, data);
        let mut discarded = SmallVec::<[BlockCall; 16]>::new();
        let (ranges, n) = self.switch_ranges(self.ty(arg), data, pow2.is_some(), |d| discarded.push(d));
        for d in discarded {
            self.discard_switch_edge(d);
        }
        let Some(first) = ranges.first() else {
            self.consume(arg);
            if let Some(Pow2Sel::Count(n)) = pow2 {
                self.consume(n);
            }
            let target = self.edge_target(default);
            self.emit(MInst::Jump { target });
            return;
        };
        let exhaustive = self.unreachable_default(default);
        // Single-case switch (`x == k ? taken : default`): avoid `ext32` widening
        // on `i8`/`i16` selectors and fuse `Load` / `uext(i8|i16)` directly into
        // `CmpMemImm` / `CmpImm` / `Test` (`wave8_narrow_forward_and_bits.lean` §1).
        if !exhaustive && pow2.is_none() && ranges.len() == 1 && first.lo == first.hi {
            let ty = self.ty(arg);
            let k = first.lo;
            if ty.is_int() && ty.bits() <= 64 {
                let sz = nat_sz(ty);
                let fits_imm = sz != Sz::Q || (k as i64) == i64::from(k as i32);
                if fits_imm {
                    if let Some(d) = self.fusable(arg, inst)
                        && let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(d)
                        && lty == ty
                        && self.c.inst_color[d.index()] == self.c.inst_color[inst.index()]
                    {
                        self.fuse(d);
                        let mem = self.amode(addr, offset as i64, d);
                        let taken = self.edge_target(first.dest);
                        let not_taken = self.edge_target(default);
                        self.emit(MInst::CmpMemImm { sz, mem, imm: k as i32 });
                        self.emit(MInst::CondBr { cc: Cc::E, taken, not_taken });
                        return;
                    }
                    if matches!(ty, Type::I16 | Type::I32 | Type::I64)
                        && let Some(ext_d) = self.fusable(arg, inst)
                        && let InstData::Unary { op: UnaryOp::Uext, arg: src, .. } = *self.f.inst(ext_d)
                        && let src_ty = self.ty(src)
                        && matches!(src_ty, Type::I8 | Type::I16)
                        && src_ty.bits() < ty.bits()
                        && k <= src_ty.mask()
                    {
                        let nsz = nat_sz(src_ty);
                        if let Some(load_d) = self.fusable(src, ext_d)
                            && let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(load_d)
                            && lty == src_ty
                            && self.c.inst_color[load_d.index()] == self.c.inst_color[inst.index()]
                        {
                            self.fuse(ext_d);
                            self.fuse(load_d);
                            let mem = self.amode(addr, offset as i64, load_d);
                            let taken = self.edge_target(first.dest);
                            let not_taken = self.edge_target(default);
                            self.emit(MInst::CmpMemImm { sz: nsz, mem, imm: k as i32 });
                            self.emit(MInst::CondBr { cc: Cc::E, taken, not_taken });
                            return;
                        }
                        self.fuse(ext_d);
                        let rn = self.reg(src);
                        let taken = self.edge_target(first.dest);
                        let not_taken = self.edge_target(default);
                        if k == 0 {
                            self.emit(MInst::Test { sz: nsz, rn, rm: rn });
                        } else {
                            self.emit(MInst::CmpImm { sz: nsz, rn, imm: k as i32 });
                        }
                        self.emit(MInst::CondBr { cc: Cc::E, taken, not_taken });
                        return;
                    }
                    if matches!(ty, Type::I8 | Type::I16) {
                        let rn = self.reg(arg);
                        let taken = self.edge_target(first.dest);
                        let not_taken = self.edge_target(default);
                        if k == 0 {
                            self.emit(MInst::Test { sz, rn, rm: rn });
                        } else {
                            self.emit(MInst::CmpImm { sz, rn, imm: k as i32 });
                        }
                        self.emit(MInst::CondBr { cc: Cc::E, taken, not_taken });
                        return;
                    }
                }
            }
        }
        let (sel, sz) = match pow2 {
            Some(Pow2Sel::Count(count)) => {
                // `1 << n` is `2^k` exactly when `n` modulo the width is `k`.
                self.consume(arg);
                let rn = self.reg(count);
                let rd = self.new_int();
                let imm = self.ty(arg).bits() as i32 - 1;
                self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd, rn, imm });
                (rd, Sz::L)
            }
            Some(Pow2Sel::Ctz) => self.pow2_exponent(arg, exhaustive),
            None => self.switch_selector(arg),
        };
        let span = ranges.last().unwrap().hi - first.lo;
        let second = ranges.iter().position(|r| !self.same_switch_edge(r.dest, first.dest));
        let full = span.checked_add(1) == Some(n);
        if n >= 3
            && ranges.len() > 1
            && span < 64
            && second.is_none_or(|j| {
                ranges.len() > 2
                    && (full || exhaustive)
                    && ranges[j + 1..]
                        .iter()
                        .all(|r| self.same_switch_edge(r.dest, first.dest) || self.same_switch_edge(r.dest, ranges[j].dest))
            })
        {
            self.switch_bitmap(sel, sz, &ranges, second, default, exhaustive);
        } else if (ranges.len() >= 4 && span < 3 * n && span < 1 << 16)
            || (self.ty(arg) == Type::I8 && self.f.opt_size == OptSize::None && first.lo == 0 && span == 255 && n >= 24)
        {
            let full_i8 = self.ty(arg) == Type::I8 && first.lo == 0 && span == 255;
            let zext64 = sz == Sz::Q || pow2.is_some() || matches!(self.ty(arg), Type::I8 | Type::I16);
            self.switch_jump_table(sel, sz, &ranges, n, default, exhaustive || full_i8, zext64);
        } else {
            self.switch_tree(sel, sz, &ranges, default);
        }
    }

    /// A switch whose keys inside the type are all powers of two can go
    /// on their exponents, which are dense and small: a table or a bitmap
    /// instead of a tree of compares. On `1 << n` (an `ishl` in this
    /// block: `1 << bits.trailing_zeros()` matched against the variants of
    /// a flags enum, as `regex_syntax`'s `LookSet` does), on `n` modulo the
    /// width; on another value with enough keys to pay for the test of a
    /// single bit (`regex_automata`'s `match look { Look::Start => .. }`
    /// over 18 variants), on its trailing zeros. Only when the exponents
    /// are dense enough for a table. Counts the new use of `n`.
    fn pow2_switch(&mut self, arg: Value, data: &SwitchData) -> Option<Pow2Sel> {
        if pow2_switch_off() {
            return None;
        }
        let ty = self.ty(arg);
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            return None;
        }
        let mut keys: SmallVec<[u64; 16]> = SmallVec::new();
        for &(key, _) in data.cases.iter() {
            if key > ty.mask() {
                continue;
            }
            if !key.is_power_of_two() {
                return None;
            }
            keys.push(u64::from(key.trailing_zeros()));
        }
        keys.sort_unstable();
        keys.dedup();
        if keys.len() < 3 || keys[keys.len() - 1] - keys[0] >= 3 * keys.len() as u64 {
            return None;
        }
        let f = self.f;
        if let Some(d) = f.value_inst(f.resolve(arg))
            && self.c.inst_block[d.index()] == self.cur_block
            && !self.c.fused[d.index()]
            && let InstData::Binary { op: BinaryOp::Ishl, args: [one, n] } = *f.inst(d)
            && self.iconst(one) == Some(1)
            && matches!(self.ty(n), Type::I8 | Type::I16 | Type::I32 | Type::I64)
        {
            let n = f.resolve(n);
            self.c.uses[n.index()] += 1;
            return Some(Pow2Sel::Count(n));
        }
        (keys.len() >= pow2_ctz_min()).then_some(Pow2Sel::Ctz)
    }

    /// The exponent of `arg` when it has a single bit set, as a 32-bit
    /// index; another value (none or several bits) gets an index above
    /// every exponent, which the range check sends to the default. With no
    /// default, only powers of two get here: a bare `bsf`.
    fn pow2_exponent(&mut self, arg: Value, exhaustive: bool) -> (Reg, Sz) {
        let (x, sz) = self.switch_selector(arg);
        let k = self.new_int();
        if exhaustive {
            self.emit(MInst::Bit { op: BitOp::CtzNonZero, sz, rd: k, rn: x });
            return (k, Sz::L);
        }
        // `bsf` sets ZF for 0, whose index is then `~0`; `x & (x - 1)` is
        // not 0 for several bits. Never `tzcnt`, even with BMI1: its ZF is
        // set for 1, not for 0 (`docs/proofs/ctz_nonzero_tzcnt.lean` T8-T9).
        let m = self.load_const(Sz::L, u64::from(u32::MAX));
        self.emit(MInst::Bit { op: BitOp::CtzNonZero, sz, rd: k, rn: x });
        let k1 = self.new_int();
        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::E, rd: k1, rn: m, rm: k });
        let t = self.new_int();
        self.emit(MInst::Lea { sz, rd: t, mem: AMode::Base { base: x, disp: -1 } });
        self.emit(MInst::Test { sz, rn: t, rm: x });
        let rd = self.new_int();
        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::E, rd, rn: k1, rm: m });
        (rd, Sz::L)
    }

    /// Subtract the first key modulo the selector width, so a single
    /// unsigned comparison rejects keys on both sides of a range.
    fn switch_index(&mut self, sel: Reg, sz: Sz, base: u64) -> Reg {
        if base == 0 {
            return sel;
        }
        let rd = self.new_int();
        let neg = base.wrapping_neg() as i64;
        if sz == Sz::L || neg == i64::from(neg as i32) {
            self.emit(MInst::AluImm { op: AluOp::Add, sz, flags: false, rd, rn: sel, imm: neg as i32 });
        } else {
            let rm = self.load_const(sz, base);
            self.emit(MInst::Alu { op: AluOp::Sub, sz, flags: false, rd, rn: sel, rm });
        }
        rd
    }

    /// A fresh register with the index zero extended to 64 bits.
    fn switch_index64(&mut self, idx: Reg, sz: Sz) -> Reg {
        let rd = self.new_int();
        // (A copy when the index is known to be zero extended.)
        self.emit(if sz == Sz::Q {
            MInst::Mov { rd, rm: idx }
        } else {
            MInst::Ext { signed: false, from: Sz::L, to: Sz::L, rd, rn: idx }
        });
        rd
    }

    /// CF = bit `idx` of `bits`, `idx` at most `max`.
    fn bit_test(&mut self, bits: u64, max: u32, idx: Reg) {
        let sz = if max < 32 { Sz::L } else { Sz::Q };
        let rn = self.load_const(sz, bits);
        self.emit(MInst::Bt { sz, rn, rm: idx });
    }

    fn switch_bitmap(&mut self, sel: Reg, sz: Sz, ranges: &[SwitchRange], second: Option<usize>, default: BlockCall, exhaustive: bool) {
        let lo = ranges[0].lo;
        let hi = ranges.last().unwrap().hi;
        let mut mask = 0u64;
        for (i, r) in ranges.iter().enumerate() {
            if self.same_switch_edge(r.dest, ranges[0].dest) {
                mask |= (u64::MAX >> (63 - (r.hi - r.lo))) << (r.lo - lo);
            }
            if i != 0 && Some(i) != second {
                self.discard_switch_edge(r.dest);
            }
        }
        // An unshifted bitmap needs no subtraction. Its clear bits below
        // `lo` lead where the misses do: to the second arm only when no
        // selector gets there.
        let (base, mask) = if hi < 64 && (lo == 0 || second.is_none() || exhaustive) { (0, mask << lo) } else { (lo, mask) };
        let dest = self.edge_target(ranges[0].dest);
        let idx = self.switch_index(sel, sz, base);
        let guard = (!exhaustive).then(|| self.switch_guard(idx, sz, hi - base, default, second.is_none()));
        let miss = if let Some(j) = second {
            if exhaustive {
                self.discard_switch_edge(default);
            }
            self.edge_target(ranges[j].dest)
        } else {
            if guard.is_some() {
                self.dup_args(default);
            }
            self.edge_target_ex(default, guard.is_some())
        };
        self.bit_test(mask, (hi - base) as u32, idx);
        self.emit(MInst::CondBr { cc: Cc::B, taken: dest, not_taken: miss });
        self.finish_switch_guard(guard, (0, 0));
    }

    #[allow(clippy::too_many_arguments)]
    fn switch_jump_table(&mut self, sel: Reg, sz: Sz, ranges: &[SwitchRange], n: u64, default: BlockCall, exhaustive: bool, zext64: bool) {
        let min = ranges[0].lo;
        let span = ranges.last().unwrap().hi - min;
        let idx = self.switch_index(sel, sz, min);
        let holes = span + 1 != n;
        let guard = (!exhaustive).then(|| self.switch_guard(idx, sz, span, default, holes));
        let miss = if holes {
            if guard.is_some() {
                self.dup_args(default);
            }
            self.edge_target_ex(default, guard.is_some())
        } else {
            if exhaustive {
                self.discard_switch_edge(default);
            }
            NONE
        };
        let start = self.c.jt_targets.len();
        self.c.jt_targets.resize(start + span as usize + 1, miss);
        for r in ranges {
            let dest = self.edge_target(r.dest);
            self.c.jt_targets[start + (r.lo - min) as usize..=start + (r.hi - min) as usize].fill(dest);
        }
        let idx64 = if zext64 || min != 0 { idx } else { self.switch_index64(idx, sz) };
        let tmp = self.new_int();
        self.emit(MInst::JumpTable { idx: idx64, tmp, start: start as u32, len: span as u32 + 1 });
        self.finish_switch_guard(guard, (0, 0));
    }

    /// Split the bounds check from the indexed dispatch: a bit test wraps
    /// its index and table loads must stay within the table.
    fn switch_guard(&mut self, idx: Reg, sz: Sz, span: u64, default: BlockCall, split: bool) -> (u32, Vec<MInst>) {
        let taken = self.edge_target_ex(default, split);
        let dispatch = self.new_mblock_id();
        self.cmp_imm(idx, span, sz);
        self.emit(MInst::CondBr { cc: Cc::A, taken, not_taken: dispatch });
        (dispatch, std::mem::take(&mut self.c.cur))
    }

    fn finish_switch_guard(&mut self, guard: Option<(u32, Vec<MInst>)>, args: (u32, u32)) {
        if let Some((dispatch, cur)) = guard {
            self.push_aux(dispatch, args);
            self.c.cur = cur;
        }
    }

    fn cmp_imm(&mut self, rn: Reg, c: u64, sz: Sz) {
        let s = c as i64;
        if sz == Sz::L || s == i64::from(s as i32) {
            self.emit(MInst::CmpImm { sz, rn, imm: s as i32 });
        } else {
            let rm = self.load_const(sz, c);
            self.emit(MInst::Cmp { sz, rn, rm });
        }
    }

    /// Emits a binary/linear compare tree (with dense subrange jump tables) for
    /// `ranges`; the first test goes into the current (main) block, the others
    /// into auxiliary blocks.
    fn switch_tree(&mut self, sel: Reg, sz: Sz, ranges: &[SwitchRange], default: BlockCall) {
        let mut nodes = Vec::new();
        // With more than one leaf chain, several blocks fall back to default.
        let force = ranges.len() > 3;
        let mut ndef = 0;
        self.tree_nodes(ranges, default, force, Some(0), None, NONE, &mut nodes, &mut ndef);
        if ndef == 0 {
            self.discard_switch_edge(default);
        }
        for node in nodes {
            let id = match node {
                TreeNode::Cond { id, .. } | TreeNode::Pivot { id, .. } | TreeNode::JumpTable { id, .. } => id,
            };
            let saved = (id != NONE).then(|| std::mem::take(&mut self.c.cur));
            match node {
                TreeNode::Cond { test, taken, not_taken, .. } => {
                    let cc = self.switch_test(sel, sz, test);
                    self.emit(MInst::CondBr { cc, taken, not_taken });
                }
                TreeNode::Pivot { pivot, eq, lt, gt, .. } => {
                    self.cmp_imm(sel, pivot, sz);
                    self.emit(MInst::CmpBr3 { eq, lt, gt });
                }
                TreeNode::JumpTable { min, span, start, len, guard_miss, .. } => {
                    let idx = self.switch_index(sel, sz, min);
                    if let Some(miss) = guard_miss {
                        let dispatch = self.new_mblock_id();
                        self.cmp_imm(idx, span, sz);
                        self.emit(MInst::CondBr { cc: Cc::A, taken: miss, not_taken: dispatch });
                        let guard_cur = if id != NONE {
                            self.push_aux(id, (0, 0));
                            None
                        } else {
                            Some(std::mem::take(&mut self.c.cur))
                        };
                        let idx = self.switch_index64(idx, sz);
                        let tmp = self.new_int();
                        self.emit(MInst::JumpTable { idx, tmp, start, len });
                        self.push_aux(dispatch, (0, 0));
                        if let Some(main_cur) = guard_cur {
                            self.c.cur = main_cur;
                        } else if let Some(saved) = saved {
                            self.c.cur = saved;
                        }
                        continue;
                    }
                    let idx = self.switch_index64(idx, sz);
                    let tmp = self.new_int();
                    self.emit(MInst::JumpTable { idx, tmp, start, len });
                }
            }
            if let Some(saved) = saved {
                self.push_aux(id, (0, 0));
                self.c.cur = saved;
            }
        }
    }

    fn switch_test(&mut self, sel: Reg, sz: Sz, test: SwitchTest) -> Cc {
        let (reg, mut val, mut cc) = match test {
            SwitchTest::Below(val) => (sel, val, Cc::B),
            SwitchTest::BelowEq(val) => (sel, val, Cc::Be),
            SwitchTest::InRange(lo, hi) if lo == hi => (sel, lo, Cc::E),
            SwitchTest::InRange(lo, hi) => (self.switch_index(sel, sz, lo), hi - lo, Cc::Be),
        };
        if (cc == Cc::B && val == 1) || (cc == Cc::Be && val == 0) {
            self.emit(MInst::Test { sz, rn: reg, rm: reg });
            return Cc::E;
        }
        if cc == Cc::B && val == 128 && sz != Sz::B {
            val = 127;
            cc = Cc::Be;
        }
        self.cmp_imm(reg, val, sz);
        cc
    }

    #[allow(clippy::too_many_arguments)]
    fn tree_nodes(
        &mut self,
        ranges: &[SwitchRange],
        default: BlockCall,
        force: bool,
        lower_bound: Option<u64>,
        upper_bound: Option<u64>,
        id: u32,
        nodes: &mut Vec<TreeNode>,
        ndef: &mut u32,
    ) {
        if ranges.len() <= 3 {
            let mut cur_id = id;
            let mut lb = lower_bound;
            for (k, &r) in ranges.iter().enumerate() {
                let t = self.edge_target(r.dest);
                let next = if k + 1 == ranges.len() {
                    if *ndef > 0 {
                        self.dup_args(default);
                    }
                    *ndef += 1;
                    self.edge_target_ex(default, force)
                } else {
                    self.new_mblock_id()
                };
                let test = if lb == Some(r.lo) && r.lo < r.hi {
                    lb = r.hi.checked_add(1);
                    SwitchTest::BelowEq(r.hi)
                } else {
                    lb = if lb == Some(r.lo) && r.lo == r.hi { r.hi.checked_add(1) } else { None };
                    SwitchTest::InRange(r.lo, r.hi)
                };
                nodes.push(TreeNode::Cond { id: cur_id, test, taken: t, not_taken: next });
                cur_id = next;
            }
            return;
        }
        if let Some((a, b)) = find_dense_cluster(ranges) {
            if a == 0 && b == ranges.len() {
                let hi = ranges[b - 1].hi;
                let n: u128 = ranges.iter().map(|r| u128::from(r.hi - r.lo) + 1).sum();
                let mut min = ranges[0].lo;
                // A few leading holes cost less than subtracting `min` (and
                // drop the bounds check completely when `sel <= hi` is already proven).
                if lower_bound == Some(0) && min <= 3 && hi < (1 << 16) && u128::from(hi) < 3 * n {
                    min = 0;
                }
                let span = hi - min;
                let holes = u128::from(span) + 1 != n;
                let in_bounds = lower_bound.is_some_and(|lb| lb >= min) && upper_bound.is_some_and(|ub| ub <= hi);
                let guard_miss = if !in_bounds {
                    if *ndef > 0 {
                        self.dup_args(default);
                    }
                    *ndef += 1;
                    Some(self.edge_target_ex(default, force))
                } else {
                    None
                };
                let miss = if holes {
                    if *ndef > 0 {
                        self.dup_args(default);
                    }
                    *ndef += 1;
                    self.edge_target_ex(default, force)
                } else {
                    NONE
                };
                let start = self.c.jt_targets.len();
                self.c.jt_targets.resize(start + span as usize + 1, miss);
                for r in ranges {
                    let dest = self.edge_target(r.dest);
                    self.c.jt_targets[start + (r.lo - min) as usize..=start + (r.hi - min) as usize].fill(dest);
                }
                nodes.push(TreeNode::JumpTable { id, min, span, start: start as u32, len: span as u32 + 1, guard_miss });
                return;
            }
            let left = self.new_mblock_id();
            let right = self.new_mblock_id();
            if a == 0 {
                let hi = ranges[b - 1].hi;
                nodes.push(TreeNode::Cond { id, test: SwitchTest::BelowEq(hi), taken: left, not_taken: right });
                self.tree_nodes(&ranges[..b], default, force, lower_bound, Some(hi), left, nodes, ndef);
                self.tree_nodes(&ranges[b..], default, force, hi.checked_add(1), upper_bound, right, nodes, ndef);
            } else {
                let lo = ranges[a].lo;
                nodes.push(TreeNode::Cond { id, test: SwitchTest::Below(lo), taken: left, not_taken: right });
                self.tree_nodes(&ranges[..a], default, force, lower_bound, lo.checked_sub(1), left, nodes, ndef);
                self.tree_nodes(&ranges[a..], default, force, Some(lo), upper_bound, right, nodes, ndef);
            }
            return;
        }
        let mid = ranges.len() / 2;
        let left = self.new_mblock_id();
        let right = self.new_mblock_id();
        let pivot = ranges[mid];
        if pivot.lo == pivot.hi {
            let eq = self.edge_target(pivot.dest);
            nodes.push(TreeNode::Pivot { id, pivot: pivot.lo, eq, lt: left, gt: right });
            self.tree_nodes(&ranges[..mid], default, force, lower_bound, pivot.lo.checked_sub(1), left, nodes, ndef);
            self.tree_nodes(&ranges[mid + 1..], default, force, pivot.hi.checked_add(1), upper_bound, right, nodes, ndef);
        } else {
            nodes.push(TreeNode::Cond { id, test: SwitchTest::Below(pivot.lo), taken: left, not_taken: right });
            self.tree_nodes(&ranges[..mid], default, force, lower_bound, pivot.lo.checked_sub(1), left, nodes, ndef);
            self.tree_nodes(&ranges[mid..], default, force, Some(pivot.lo), upper_bound, right, nodes, ndef);
        }
    }
}

/// How a switch on powers of two finds the exponent of its selector.
#[derive(Copy, Clone)]
enum Pow2Sel {
    /// The selector is `1 << n`: `n` modulo the width.
    Count(Value),
    /// Its trailing zeros, when it has a single bit set.
    Ctz,
}

/// Keys a switch on powers of two needs to go on trailing zeros
/// (`FORGE_POW2_CTZ_MIN`, default 6).
fn pow2_ctz_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_POW2_CTZ_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(6))
}

/// `FORGE_NO_POW2_SWITCH=1`: no switch on the exponents of powers of two.
fn pow2_switch_off() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("FORGE_NO_POW2_SWITCH").is_some())
}
