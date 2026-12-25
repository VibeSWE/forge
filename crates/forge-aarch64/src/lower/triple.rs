//! Fold a complete three-stream byte permutation into LD3 or ST3.
use super::*;

pub(super) struct Triple {
    pub(super) anchor: Inst,
    load: bool,
    addr: Value,
    offset: i32,
    lanes: [Value; 3],
}

/// Match only a block with three vector loads followed by three vector
/// stores. No competing memory operations may cross the fused instruction.
/// The optimizer emits exactly two single-use shuffles per output. Check
/// their composition byte by byte without recursively walking a shuffle DAG.
pub(super) fn recognize(f: &Function, c: &mut LowerCtx, b: Block) -> Option<Triple> {
    let insts = f.block_insts(b);
    if c.fast || f.ptr_32 || insts.len() < 13 || !insts.iter().any(|&i| matches!(f.inst(i), InstData::Shuffle { .. })) {
        return None;
    }
    let mut mem = [Inst::INVALID; 6];
    let mut loc = [(Value::INVALID, 0i32); 6];
    let mut inputs = [Value::INVALID; 3];
    let mut outputs = [Value::INVALID; 3];
    let mut n = 0;
    let mut common = None;
    for &i in &insts[..insts.len() - 1] {
        let (flags, addr, offset) = match *f.inst(i) {
            InstData::Load { ty: Type::V128, flags, addr, offset } if n < 3 => {
                inputs[n] = f.first_result(i);
                (flags, addr, offset)
            }
            InstData::Store { flags, addr, offset, value } if (3..6).contains(&n) && f.value_type(value) == Type::V128 => {
                outputs[n - 3] = f.resolve(value);
                (flags, addr, offset)
            }
            ref d if d.is_pure() && !d.reads_memory() && !d.writes_memory() => continue,
            _ => return None,
        };
        if flags.contains(MemFlags::VOLATILE) || !flags.contains(MemFlags::NOTRAP)
            || *common.get_or_insert(flags) != flags || c.hoist_to[i.index()] != NONE || c.fused[i.index()]
        {
            return None;
        }
        mem[n] = i;
        loc[n] = (f.resolve(addr), offset);
        n += 1;
    }
    if n != 6 || inputs.iter().any(|v| c.uses[v.index()] != 3) {
        return None;
    }
    let shuffle = |v: Value| {
        let i = f.value_inst(v)?;
        if c.inst_block[i.index()] != b.0 || c.uses[v.index()] != 1 || c.hoist_to[i.index()] != NONE || c.fused[i.index()] {
            return None;
        }
        let InstData::Shuffle { args, idx } = *f.inst(i) else { return None };
        Some((i, args.map(|x| f.resolve(x)), idx))
    };
    let mut folded = [Inst::INVALID; 6];
    let mut split = true;
    let mut merge = true;
    for (k, &v) in outputs.iter().enumerate() {
        let (outer, [ab, z], hi) = shuffle(v)?;
        let (inner, [x, y], lo) = shuffle(ab)?;
        if [x, y, z] != inputs {
            return None;
        }
        folded[2 * k] = inner;
        folded[2 * k + 1] = outer;
        for (j, &idx) in hi.iter().enumerate() {
            let src = if idx < 16 { lo[idx as usize] as usize } else { 16 + idx as usize };
            split &= src == 3 * j + k;
            let g = 16 * k + j;
            merge &= src == 16 * (g % 3) + g / 3;
        }
    }
    let start = if split { 0 } else if merge { 3 } else { return None };
    let (addr, offset) = loc[start];
    if loc[start + 1] != (addr, offset.checked_add(16)?) || loc[start + 2] != (addr, offset.checked_add(32)?) {
        return None;
    }
    // All users of the replaced definitions are accounted for. Keep the
    // planar accesses in place and use the first contiguous access as anchor.
    for i in folded.into_iter().chain(mem[start + 1..start + 3].iter().copied()) {
        c.fused[i.index()] = true;
    }
    Some(Triple { anchor: mem[start], load: split, addr, offset, lanes: if split { outputs } else { inputs } })
}

impl Lower<'_> {
    pub(super) fn lower_vec_triple(&mut self, t: &Triple) {
        // Same consecutive scratch registers as lower_a64_ldst.
        const FIRST: u8 = 28;
        let rn = self.addr_reg(t.addr, i64::from(t.offset), 16, t.anchor);
        let word = 0x4c00_4000 | (u32::from(t.load) << 22);
        debug_assert!(crate::inst::ldst_valid(word) && crate::inst::ldst_regs(word) == 3);
        let op = MInst::VecLdSt { word, rn, first: FIRST };
        if t.load {
            self.emit(op);
            for (k, &v) in t.lanes.iter().enumerate() {
                let rd = self.vreg(v);
                self.emit(MInst::VMov { rd, rn: vr(FIRST + k as u8) });
            }
        } else {
            for (k, &v) in t.lanes.iter().enumerate() {
                let rn = self.reg(v);
                self.emit(MInst::VMov { rd: vr(FIRST + k as u8), rn });
            }
            self.emit(op);
        }
    }
}
