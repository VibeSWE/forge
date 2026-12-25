//! Lowering of non-terminator instructions.
//!
//! Operand discipline (keeps use counts exact): every IR operand reference
//! is turned into exactly one of `reg(v)`, `ext32/ext64(v)` or an absorbed
//! immediate (`consume(v)`), never two of them.
//!
//! The scalar operations are also available on plain registers
//! (`unary_rr`, `binary_rrr`): the lane-wise fallback of the vector
//! lowering reuses them.

use forge_codegen::{LibCall, TlsModel};

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyBase {
    Slot(u32),
    Reg(Value),
}

impl<'a> Lower<'a> {
    pub(super) fn lower_inst(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        match *f.inst(inst) {
            InstData::LandingPad => {
                // The unwinder enters the block with the exception pointer in rax.
                let r = f.first_result(inst);
                if self.c.uses[r.index()] > 0 {
                    let rd = self.vreg(r);
                    self.emit(MInst::Mov { rd, rm: rr(RAX) });
                }
            }
            InstData::Iconst { ty, imm } => {
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::MovImm { sz: op_sz(ty), rd, value: imm as u64 & ty.mask() });
            }
            InstData::Fconst { ty, bits } => {
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::FConst { sz: fsz(ty), rd, bits });
            }
            InstData::Unary { op, ty, arg } => self.lower_unary(inst, op, ty, arg)?,
            InstData::Binary { op, args } => self.lower_binary(inst, op, args[0], args[1])?,
            InstData::Overflow { op, args } => {
                let flag = f.result(inst, 1);
                let flag_used = self.c.uses[flag.index()] > 0;
                let cc = self.emit_overflow(inst, op, args[0], args[1]);
                if flag_used {
                    let rd = self.vreg(flag);
                    self.emit(MInst::Setcc { cc, rd });
                }
            }
            InstData::Icmp { cc, args } => {
                let rd = self.vreg(f.first_result(inst));
                let c = self.emit_icmp(cc, args[0], args[1], Some(inst), inst);
                self.emit(MInst::Setcc { cc: c, rd });
            }
            InstData::Fcmp { cc, args } => {
                let rd = self.vreg(f.first_result(inst));
                let c = self.emit_fcmp(cc, args[0], args[1], Some(inst), inst);
                self.emit(MInst::Setcc { cc: c, rd });
            }
            InstData::Select { cond, args } => self.lower_select(inst, cond, args[0], args[1])?,
            InstData::Load { ty, flags, addr, offset } => {
                if flags.contains(MemFlags::VOLATILE) {
                    self.c.has_volatile = true;
                }
                let rd = self.vreg(f.first_result(inst));
                self.lower_load(rd, ty, addr, offset, inst)?;
            }
            InstData::Store { .. } if self.pair_copy(inst) => {}
            InstData::Store { flags, value, addr, offset }
                if !flags.contains(MemFlags::VOLATILE) && self.store_update(inst, value, addr, offset) => {}
            InstData::Store { flags, value, addr, offset } => {
                if flags.contains(MemFlags::VOLATILE) {
                    self.c.has_volatile = true;
                }
                let ty = self.ty(value);
                // Keep volatile constants on the register-store path.
                // Like atomic stores they then stop zero-store merging
                // at this instruction, rather than for the whole function.
                if !flags.contains(MemFlags::VOLATILE)
                    && ty.is_int()
                    && let Some(imm) = self.imm(value)
                {
                    self.consume(value);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.emit(MInst::StoreImm { sz: nat_sz(ty), imm, mem });
                } else if !flags.contains(MemFlags::VOLATILE)
                    && let Some((bits, bytes)) = self.fconst_bits(value)
                    && (bytes == 4 || bits == 0)
                {
                    self.consume(value);
                    let mem = self.amode(addr, offset as i64, inst);
                    let sz = if bytes == 4 { Sz::L } else { Sz::Q };
                    self.emit(MInst::StoreImm { sz, imm: bits as u32 as i32, mem });
                } else if !flags.contains(MemFlags::VOLATILE)
                    && let Some(d) = self.fusable(value, inst)
                    && let InstData::Unary { op: UnaryOp::Bitcast, arg, .. } = *self.f.inst(d)
                    && matches!((self.ty(arg), ty), (Type::F32, Type::I32) | (Type::F64, Type::I64) | (Type::I32, Type::F32) | (Type::I64, Type::F64))
                {
                    // A bitcast changes only the register class, not the
                    // stored bytes. Use the original register's store and
                    // avoid a move between the XMM and integer files.
                    self.fuse(d);
                    let rs = self.reg(arg);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.emit(MInst::Store { op: store_op(self.ty(arg)), rs, mem });
                } else if self.foldable_tls_addr(addr, inst)
                    && let InstData::TlsAddr { data } = *self.f.inst(self.f.value_inst(self.f.resolve(addr)).unwrap())
                    && store_op(ty) == StoreOp::Q64
                {
                    self.consume(addr);
                    let rs = self.reg(value);
                    self.emit(MInst::TlsStore { rs, target: RelocTarget::Data(data), offset });
                } else if self.c.avx
                    && !flags.contains(MemFlags::VOLATILE)
                    && ty == Type::V128
                    && let Some((d, wide)) = self.sinkable_high_half(self.f.resolve(value))
                {
                    self.fuse(d);
                    let rn = self.reg(wide);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.emit(MInst::VHalfHiStore { rn, mem });
                } else if !flags.contains(MemFlags::VOLATILE)
                    && matches!(ty, Type::I64 | Type::I32)
                    && let Some(d_ext) = self.fusable(value, inst)
                    && let InstData::ExtractLane { shape, lane: 0, arg: vec_v } = *self.f.inst(d_ext)
                    && ((ty == Type::I64 && matches!(shape, VecShape::I64x2 | VecShape::I64x4))
                        || (ty == Type::I32 && matches!(shape, VecShape::I32x4 | VecShape::I32x8)))
                {
                    self.fuse(d_ext);
                    let rs = self.reg(vec_v);
                    let mem = self.amode(addr, offset as i64, inst);
                    let op = if ty == Type::I64 { StoreOp::F64 } else { StoreOp::F32 };
                    self.emit(MInst::Store { op, rs, mem });
                } else if self.c.features.movbe
                    && !flags.contains(MemFlags::VOLATILE)
                    && matches!(ty, Type::I16 | Type::I32 | Type::I64)
                    && let Some(d_bswap) = self.fusable(value, inst)
                    && let Some((src, extra_const)) = match *self.f.inst(d_bswap) {
                        InstData::Unary { op: UnaryOp::Bswap, ty: bty, arg } if bty == ty => Some((arg, None)),
                        InstData::Binary { op: BinaryOp::Rotl | BinaryOp::Rotr, args: [arg, k] }
                            if ty == Type::I16 && self.iconst(k).is_some_and(|v| v % 16 == 8) =>
                        {
                            Some((arg, Some(k)))
                        }
                        _ => None,
                    }
                {
                    self.fuse(d_bswap);
                    if let Some(k) = extra_const {
                        self.consume(k);
                    }
                    let rs = self.reg(src);
                    let mem = self.amode(addr, offset as i64, inst);
                    let op = match ty {
                        Type::I16 => StoreOp::Be16,
                        Type::I32 => StoreOp::Be32,
                        _ => StoreOp::Be64,
                    };
                    self.emit(MInst::Store { op, rs, mem });
                } else {
                    let rs = self.reg(value);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.emit(MInst::Store { op: store_op(ty), rs, mem });
                }
            }
            InstData::VariadicStart if crate::abi::uses_win64(&self.f.sig, self.c.win64) => {
                if self.f.sig.variadic_from.is_none() {
                    return Err(CodegenError::Abi("va_start outside variadic function".into()));
                }
                // The cursor starts at the first variadic argument's home slot:
                // argument positions, where an i128 takes two slots.
                let (home, _) = crate::abi::variadic_home(&self.f.sig, self.c.win64)?;
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::Lea { sz: Sz::Q, rd, mem: AMode::InArg { off: home as i32 } });
            }
            // System V: the `va_list` that `lower_params` initialized next
            // to the register save area.
            InstData::VariadicStart => {
                let Some(slot) = self.c.va_area else {
                    return Err(CodegenError::Abi("va_start outside variadic function".into()));
                };
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::StackAddr { rd, slot, off: crate::abi::VA_LIST_OFFSET });
            }
            InstData::StackAddr { slot, offset } => {
                let rd = self.vreg(f.first_result(inst));
                self.stack_addr(rd, slot, offset);
            }
            InstData::SymbolAddr { sym, offset } => {
                let rd = self.vreg(f.first_result(inst));
                let (target, got) = self.symbol_target(sym)?;
                if !got
                    && self.c.keep_sym_inst.get(inst.index()).copied().unwrap_or(false)
                    && let Some(v) = rd.as_vreg()
                {
                    self.c.remat_keep_across_call.push(v.0);
                }
                self.emit(MInst::SymbolAddr { rd, target, offset, got });
            }
            InstData::TlsAddr { data } if let Some(initial) = self.static_tls_block(data) => {
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::TlsExec { rd, target: RelocTarget::Data(data), initial });
            }
            InstData::TlsAddr { data } => {
                let rd = self.vreg(f.first_result(inst));
                // PE TLS reads the TEB using RAX and RCX. Other targets call
                // a TLS accessor and need the usual call-clobber set.
                let clobbers = if self.c.win64 {
                    PRegSet::EMPTY.with(RAX).with(RCX)
                } else {
                    self.c.has_calls = true;
                    call_clobbers(false)
                };
                let info = self.add_info(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY.with(RAX), clobbers, ..Default::default() });
                self.emit(MInst::TlsAddr { target: RelocTarget::Data(data), info });
                self.emit(MInst::Mov { rd, rm: rr(RAX) });
            }
            InstData::Call { callee, args } => {
                let args: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
                if callee == forge_codegen::legalize::libcall_func_id(forge_codegen::stack_protect::GUARD_CALL) {
                    self.lower_stack_guard(inst);
                } else if forge_codegen::legalize::func_id_libcall(callee).is_none()
                    && self.decls.func(callee).name.starts_with("__forge_is_constant")
                {
                    // `is_val_statically_known` not decided by the optimizer: false.
                    for a in &args {
                        self.consume(*a);
                    }
                    let rd = self.vreg(f.first_result(inst));
                    self.emit(MInst::MovImm { sz: Sz::L, rd, value: 0 });
                } else if let Some(lc) = forge_codegen::legalize::func_id_libcall(callee) {
                    let sig = forge_codegen::legalize::libcall_signature(lc);
                    if self.c.win64 && sig.params.iter().chain(&sig.returns).any(|p| p.ty == Type::I128) {
                        self.win64_wide_libcall(inst, lc, &sig, &args);
                    } else {
                        self.lower_call(inst, &sig, Ok(RelocTarget::LibCall(lc)), &args)?;
                    }
                } else if let Some(desc) = self.decls.func(callee).name.strip_prefix(crate::X86_ASM_PREFIX) {
                    self.lower_asm(inst, desc, &args)?;
                } else {
                    let sig = &self.decls.func(callee).sig;
                    self.lower_call(inst, sig, Ok(RelocTarget::Func(callee)), &args)?;
                }
            }
            InstData::CallIndirect { sig, callee, args } => {
                let sig = &f.sigs[sig.index()];
                let args: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
                self.lower_call(inst, sig, Err(callee), &args)?;
            }
            InstData::MemOp { kind, args } => self.lower_memop(inst, kind, args)?,
            InstData::AtomicLoad { ty, addr, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic load of {ty}"));
                }
                // x86 loads are acquire loads (TSO).
                let rd = self.vreg(f.first_result(inst));
                self.lower_load(rd, ty, addr, 0, inst)?;
            }
            InstData::AtomicStore { order, value, addr } => {
                let ty = self.ty(value);
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic store of {ty}"));
                }
                let rs = self.reg(value);
                let mem = self.amode(addr, 0, inst);
                if order == AtomicOrdering::SeqCst {
                    let rd = self.new_int();
                    self.emit(MInst::Xchg { sz: nat_sz(ty), rd, rs, mem });
                } else {
                    self.emit(MInst::Store { op: store_op(ty), rs, mem });
                }
            }
            InstData::AtomicRmw { op, ty, addr, value, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic rmw of {ty}"));
                }
                let rd = self.vreg(f.first_result(inst));
                let sz = nat_sz(ty);
                if self.c.uses[f.first_result(inst).index()] == 0
                    && let Some(imm) = self.imm(value)
                    && let Some(op) = match op {
                        AtomicRmwOp::Add => Some(AluOp::Add),
                        AtomicRmwOp::Sub => Some(AluOp::Sub),
                        AtomicRmwOp::And => Some(AluOp::And),
                        AtomicRmwOp::Or => Some(AluOp::Or),
                        AtomicRmwOp::Xor => Some(AluOp::Xor),
                        _ => None,
                    }
                {
                    self.consume(value);
                    let mem = self.amode(addr, 0, inst);
                    self.emit(MInst::AluMemImm { sz, op, mem, imm, locked: true });
                    return Ok(());
                }
                let rs = self.reg(value);
                let mem = self.amode(addr, 0, inst);
                let lop = match op {
                    AtomicRmwOp::Xchg => {
                        self.emit(MInst::Xchg { sz, rd, rs, mem });
                        return Ok(());
                    }
                    AtomicRmwOp::Add | AtomicRmwOp::Sub => {
                        self.emit(MInst::LockXadd { sz, sub: op == AtomicRmwOp::Sub, rd, rs, mem });
                        return Ok(());
                    }
                    AtomicRmwOp::And => RmwOp::And,
                    AtomicRmwOp::Nand => RmwOp::Nand,
                    AtomicRmwOp::Or => RmwOp::Or,
                    AtomicRmwOp::Xor => RmwOp::Xor,
                    AtomicRmwOp::Smin => RmwOp::Smin,
                    AtomicRmwOp::Smax => RmwOp::Smax,
                    AtomicRmwOp::Umin => RmwOp::Umin,
                    AtomicRmwOp::Umax => RmwOp::Umax,
                };
                self.emit(MInst::AtomicRmwLoop { op: lop, sz, mem, rs });
                self.emit(MInst::Mov { rd, rm: rr(RAX) });
            }
            InstData::AtomicCas { ty, addr, expected, replacement, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic cas of {ty}"));
                }
                let rd = self.vreg(f.first_result(inst));
                let rexp = self.reg(expected);
                let rnew = self.reg(replacement);
                let mem = self.amode(addr, 0, inst);
                self.emit(MInst::Mov { rd: rr(RAX), rm: rexp });
                self.emit(MInst::LockCmpxchg { sz: nat_sz(ty), mem, rnew });
                self.emit(MInst::Mov { rd, rm: rr(RAX) });
            }
            InstData::Fence { order } => {
                if order == AtomicOrdering::SeqCst {
                    self.emit(MInst::SeqCstFence);
                }
            }
            // Used by the frame layout (stack slot coloring) only.
            InstData::Lifetime { .. } => {}
            InstData::Vconst { .. }
            | InstData::Splat { .. }
            | InstData::ExtractLane { .. }
            | InstData::InsertLane { .. }
            | InstData::VUnary { .. }
            | InstData::VBinary { .. }
            | InstData::VIcmp { .. }
            | InstData::VFcmp { .. }
            | InstData::VSelect { .. }
            | InstData::Shuffle { .. }
            | InstData::VReduce { .. }
            | InstData::VBitmask { .. }
            | InstData::VConcat { .. }
            | InstData::VHalf { .. } => self.lower_vector(inst)?,
            InstData::Jump { .. }
            | InstData::Invoke { .. }
            | InstData::Brif { .. }
            | InstData::Switch { .. }
            | InstData::Return { .. }
            | InstData::Trap { .. } => {
                return Err(CodegenError::Invalid("terminator in the middle of a block".into()));
            }
        }
        Ok(())
    }

    /// Use the flags of an in-place increment/decrement when the updated
    /// word is used only by the store and its zero-tested branch.
    pub(super) fn lower_store_zero_branch(&mut self, cond: Value, branch: Inst) -> Option<Cc> {
        let f = self.f;
        let cmp = self.fusable(cond, branch).and_then(|i| {
            if let InstData::Icmp { cc: test @ (IntCC::Eq | IntCC::Ne), args: [mut value, mut zero] } = *f.inst(i) {
                if self.iconst(value) == Some(0) {
                    std::mem::swap(&mut value, &mut zero);
                }
                if self.iconst(zero) == Some(0) {
                    return Some((i, test, value, zero));
                }
            }
            None
        });
        let (test, value) = cmp.map_or((IntCC::Ne, cond), |(_, test, value, _)| (test, value));
        let value = f.resolve(value);
        let ty = self.ty(value);
        if !matches!(ty, Type::I32 | Type::I64) || self.c.uses[value.index()] != 2 {
            return None;
        }
        let insts = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
        let &[.., penultimate, last] = insts else { return None };
        let (pos, store) = if cmp.is_some_and(|(cmp, ..)| last == cmp) {
            (insts.len() - 2, penultimate)
        } else {
            (insts.len() - 1, last)
        };
        let InstData::Store { flags, value: stored, addr, offset } = *f.inst(store) else { return None };
        if flags.contains(MemFlags::VOLATILE) || f.resolve(stored) != value {
            return None;
        }
        let update = f.value_inst(value)?;
        if self.c.inst_block[update.index()] != self.cur_block
            || self.c.fused[update.index()]
            || self.c.hoist_to[update.index()] != NONE
        {
            return None;
        }
        let InstData::Binary { op, args: [mut lhs, mut rhs] } = *f.inst(update) else { return None };
        if op == BinaryOp::Iadd && self.iconst(lhs).is_some() {
            std::mem::swap(&mut lhs, &mut rhs);
        }
        let op = match (op, self.iconst(rhs)) {
            (BinaryOp::Iadd, Some(1)) => AluOp::Add,
            (BinaryOp::Isub, Some(1)) => AluOp::Sub,
            (BinaryOp::Iadd, Some(n)) if n == ty.mask() => AluOp::Sub,
            _ => return None,
        };
        let load = self.fusable(lhs, update)?;
        if insts[..pos].iter().rfind(|&&i| !f.inst(i).is_pure()).copied() != Some(load) {
            return None;
        }
        let InstData::Load { flags: load_flags, ty: from_ty, addr: from, offset: from_offset } = *f.inst(load) else {
            return None;
        };
        if load_flags.contains(MemFlags::VOLATILE) || from_ty != ty || from_offset != offset || f.resolve(from) != f.resolve(addr) {
            return None;
        }
        if let Some((cmp, _, _, zero)) = cmp {
            self.fuse(cmp);
            self.consume(zero);
        }
        self.fuse(store);
        self.fuse(update);
        self.fuse(load);
        self.consume(rhs);
        self.consume(from);
        let mem = self.amode(addr, i64::from(offset), store);
        self.emit(MInst::AluMemImm { sz: nat_sz(ty), op, mem, imm: 1, locked: false });
        Some(if test == IntCC::Eq { Cc::E } else { Cc::Ne })
    }

    fn store_update(&mut self, store: Inst, value: Value, addr: Value, offset: i32) -> bool {
        let f = self.f;
        let ty = self.ty(value);
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            return false;
        }
        let Some(update) = self.fusable(value, store) else { return false };
        let InstData::Binary { op, args: [a, b] } = *f.inst(update) else { return false };
        let op = match op {
            BinaryOp::Iadd => AluOp::Add,
            BinaryOp::Isub => AluOp::Sub,
            BinaryOp::Band => AluOp::And,
            BinaryOp::Bor => AluOp::Or,
            BinaryOp::Bxor => AluOp::Xor,
            _ => return false,
        };
        if op == AluOp::Add
            && (self.deferred_scale_mul(a, update).is_some() || self.deferred_scale_mul(b, update).is_some())
        {
            return false;
        }
        let last_impure = f.block_insts(Block(self.cur_block))[..self.cur_pos]
            .iter()
            .rev()
            .find(|&&i| !f.inst(i).is_pure())
            .copied();
        let matching_load = |v: Value| -> Option<(Inst, Value)> {
            let load = self.fusable(v, update)?;
            if Some(load) != last_impure {
                return None;
            }
            let InstData::Load { flags: lflags, ty: lty, addr: from, offset: off } = *f.inst(load) else { return None };
            (!lflags.contains(MemFlags::VOLATILE) && lty == ty && f.resolve(from) == f.resolve(addr) && off == offset)
                .then_some((load, from))
        };
        let Some((load, from, rhs)) = matching_load(a)
            .map(|(l, from)| (l, from, b))
            .or_else(|| op.commutes().then(|| matching_load(b).map(|(l, from)| (l, from, a))).flatten())
        else {
            return false;
        };
        // For a wide mask changing one bit, use a qword BTR/BTS/BTC
        // rather than materializing the mask in a register. Keep the full
        // access width: a byte store followed by a qword load can incur a
        // costly store-forwarding stall. The bit index is always <64, so
        // the memory operand cannot address a neighboring qword.
        let bit_update = if ty == Type::I64
            && self.imm(rhs).is_none()
            && matches!(*f.inst(load), InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP))
            && matches!(*f.inst(store), InstData::Store { flags, .. } if flags.contains(MemFlags::NOTRAP))
        {
            self.iconst(rhs).and_then(|k| {
                let (op, changed) = match op {
                    AluOp::And => (BitMemOp::Reset, !k),
                    AluOp::Or => (BitMemOp::Set, k),
                    AluOp::Xor => (BitMemOp::Complement, k),
                    _ => return None,
                };
                changed.is_power_of_two().then(|| (op, changed.trailing_zeros() as u8))
            })
        } else {
            None
        };
        self.fuse(update);
        self.fuse(load);
        self.consume(from);
        if let Some((op, bit)) = bit_update {
            self.consume(rhs);
            let mem = self.amode(addr, i64::from(offset), store);
            self.emit(MInst::BitMemImm { op, mem, bit });
        } else if let Some(imm) = self.imm(rhs) {
            self.consume(rhs);
            let mem = self.amode(addr, offset as i64, store);
            self.emit(MInst::AluMemImm { sz: nat_sz(ty), op, mem, imm, locked: false });
        } else {
            let rs = self.reg(rhs);
            let mem = self.amode(addr, offset as i64, store);
            self.emit(MInst::AluMemReg { sz: nat_sz(ty), op, mem, rs });
        }
        true
    }

    fn lower_load(&mut self, rd: Reg, ty: Type, addr: Value, offset: i32, inst: Inst) -> R<()> {
        let op = load_op(ty);
        // Any non-GOT symbol address is RIP-relative (`[rip + sym + offset]`):
        // fold it directly into the load instead of emitting a separate `lea`.
        if let Some(&InstData::SymbolAddr { sym, offset: base }) = self.f.value_inst_data(self.f.resolve(addr))
            && let Some(offset) = offset.checked_add(base)
            && let (target, false) = self.symbol_target(sym)?
        {
            self.consume(addr);
            self.emit(MInst::LoadSymbol { op, rd, target, offset });
        } else if self.foldable_tls_addr(addr, inst)
            && let InstData::TlsAddr { data } = *self.f.inst(self.f.value_inst(self.f.resolve(addr)).unwrap())
            && op == LoadOp::Q64
        {
            // The one use of a local-exec TLS address is this 64-bit load:
            // read it straight from the segment instead of materializing
            // the address with `mov r, fs:0; lea r, [r + disp32]`.
            self.consume(addr);
            self.emit(MInst::TlsLoad { rd, target: RelocTarget::Data(data), offset });
        } else {
            let mem = self.amode(addr, i64::from(offset), inst);
            self.emit(MInst::Load { op, rd, mem });
        }
        Ok(())
    }

    /// Is the address of a symbol with linkage `l` loaded from the GOT?
    /// On ELF a default-visibility definition can be preempted when it ends
    /// up in a shared object, so it goes through the GOT too (the linker
    /// relaxes the load to a `lea` when the symbol binds locally).
    fn through_got(&self, l: Linkage) -> bool {
        if self.c.win64 { return false; }
        matches!(l, Linkage::Import | Linkage::Weak) || (!self.darwin && matches!(l, Linkage::Export | Linkage::WeakImport))
    }

    /// Whether an imported ELF symbol name belongs to a statically linked Rust
    /// or runtime-shim function rather than a dynamic shared library.
    ///
    /// Calling locally-bound symbols through `call [rip + f@GOTPCREL]` (6
    /// bytes, `R_X86_64_GOTPCRELX`) forces linkers to relax them to 6-byte
    /// `addr32 call rel32` (`67 e8`) or `jmp rel32; nop` (`e9 ... 90`),
    /// inflating `.text` by 1 byte per call site and shifting loop alignment
    /// with zero runtime benefit. Plain 5-byte `call rel32` (`R_X86_64_PLT32`)
    /// is sound in every ELF relocation model (static, PIE, and PIC/DSO):
    /// linkers resolve it directly when non-preemptible and through a PLT stub
    /// if the symbol happens to be dynamically linked.
    fn is_rust_local_symbol(name: &str) -> bool {
        name.starts_with("_R")
            || name.starts_with("_ZN")
            || name.starts_with("__rust_")
            || name.starts_with("__rdl_")
            || name.starts_with("__rg_")
            || matches!(
                name,
                "rust_eh_personality" | "rust_begin_unwind" | "rust_oom" | "rust_panic" | "_Unwind_Resume"
            )
    }

    /// Is a direct call of `t` made through its GOT entry (see
    /// [`CallInfo::got`])? On ELF, only for hot calls to external C/FFI
    /// imports and libc memory routines that are likely resolved through a
    /// dynamic shared library.
    fn call_via_got(&self, t: RelocTarget) -> bool {
        if self.c.win64 || self.darwin || self.c.opt_size {
            return false;
        }
        if self.f.blocks.get(self.cur_block as usize).is_some_and(|b| b.cold) {
            return false;
        }
        if self.decls.func_by_name(&self.f.name).is_some_and(|id| self.decls.func(id).cold) {
            return false;
        }
        match t {
            RelocTarget::Func(id) => {
                let d = self.decls.func(id);
                d.linkage == Linkage::Import
                    && !d.cold
                    && !d.noreturn
                    && !d.drop_glue
                    && !d.name.starts_with(crate::X86_INTRINSIC_PREFIX)
                    && !Self::is_rust_local_symbol(&d.name)
            }
            // Only libc memory routines come from a dynamic shared library;
            // compiler-builtins (`__udivti3`, etc.) bind locally and
            // `__stack_chk_fail` is cold/noreturn.
            RelocTarget::LibCall(lc) => matches!(lc, LibCall::Memcpy | LibCall::Memmove | LibCall::Memset),
            _ => false,
        }
    }

    /// The stack-protector guard value (`forge_codegen::stack_protect`):
    /// `%fs:0x28` on Linux (the TCB's `stack_guard`, glibc and musl),
    /// `___stack_chk_guard` through the GOT on Darwin, `__security_cookie`
    /// (MSVC) or `__stack_chk_guard` (MinGW) on Windows.
    fn lower_stack_guard(&mut self, inst: Inst) {
        let rd = self.vreg(self.f.first_result(inst));
        if self.c.win64 {
            let target = if self.c.msvc { LibCall::SecurityCookie } else { LibCall::StackChkGuard };
            self.emit(MInst::LoadSymbol { op: LoadOp::Q64, rd, target: RelocTarget::LibCall(target), offset: 0 });
        } else if self.darwin {
            let addr = self.new_int();
            self.emit(MInst::SymbolAddr { rd: addr, target: RelocTarget::LibCall(LibCall::StackChkGuard), offset: 0, got: true });
            self.emit(MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Base { base: addr, disp: 0 } });
        } else {
            self.emit(MInst::LoadFs { rd, disp: 0x28 });
        }
    }

    /// Some(initial exec?) for an ELF thread-local in the static TLS block, `None` for `__tls_get_addr`.
    fn static_tls_block(&self, data: DataId) -> Option<bool> {
        match self.c.tls?.model_for(self.decls.data(data).linkage) {
            TlsModel::LocalExec => Some(false),
            TlsModel::InitialExec => Some(true),
            TlsModel::GeneralDynamic | TlsModel::LocalDynamic => None,
        }
    }

    /// `v` is a local-exec TLS address defined once, in this block, used
    /// only here: the access can carry the TLS offset itself.
    fn foldable_tls_addr(&self, v: Value, user: Inst) -> bool {
        let v = self.f.resolve(v);
        let Some(d) = self.f.value_inst(v) else { return false };
        self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && self.c.uses[v.index()] == 1
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE
            && matches!(*self.f.inst(d), InstData::TlsAddr { data } if self.static_tls_block(data) == Some(false))
    }

    pub(super) fn symbol_target(&self, sym: Symbol) -> R<(RelocTarget, bool)> {
        Ok(match sym {
            Symbol::Func(id) => {
                let l = self.decls.func(id).linkage;
                (RelocTarget::Func(id), self.through_got(l))
            }
            Symbol::Data(id) => {
                let d = self.decls.data(id);
                if d.kind == DataKind::ThreadLocal {
                    return Err(CodegenError::Invalid(format!("symbol_addr of thread-local @{}; use tls_addr", d.name)));
                }
                (RelocTarget::Data(id), self.through_got(d.linkage))
            }
        })
    }

    // ------------------------------------------------------------ helpers

    /// Compare the addresses that would be selected, without consuming a
    /// use or fusing a definition. Distinct stack_addr instructions can
    /// name consecutive fields of the same slot.
    fn copy_addr(&self, mut addr: Value, mut off: i32) -> (CopyBase, i32) {
        for _ in 0..4 {
            match self.f.value_inst_data(addr) {
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => addr = self.f.resolve(arg),
                Some(&InstData::Binary { op: BinaryOp::Iadd, args }) if self.ty(addr) == Type::I64 => {
                    let (x, k) = if self.iconst(args[1]).is_some() { (args[0], args[1]) } else { (args[1], args[0]) };
                    let Some(delta) = self.iconst(k).and_then(|c| i32::try_from(c as i64).ok()) else { break };
                    let Some(sum) = off.checked_add(delta) else { break };
                    addr = self.f.resolve(x);
                    off = sum;
                }
                _ => break,
            }
        }
        match self.frame_slot(addr, off) {
            Some((slot, off)) => (CopyBase::Slot(slot), off),
            None => (CopyBase::Reg(addr), off),
        }
    }

    /// 8-byte loads from `[s + o]`, `[s + o + 8]` stored only to `[d + p]`,
    /// `[d + p + 8]`: one 16-byte `movups` load and store (8 bytes of code
    /// instead of 16), as a copy of 16 bytes or more is.
    ///
    /// * A run of stores ending at `last`, each of a single-use load, all
    ///   loads before the first store with no memory write since: the
    ///   loads, then the stores, in pairs where the offsets allow.
    /// * A copy that alternates (load, store, load, store) where the first
    ///   store cannot overlap the second load.
    fn pair_copy(&mut self, last: Inst) -> bool {
        let f = self.f;
        let k = self.cur_pos;
        let insts = f.block_insts(Block(self.cur_block));
        if k == 0 || insts.get(k) != Some(&last) {
            return false;
        }
        let store = |me: &Self, i: Inst| match *f.inst(i) {
            InstData::Store { flags, value, addr, offset }
                if !flags.contains(MemFlags::VOLATILE) && !me.c.fused[i.index()] && me.c.hoist_to[i.index()] == NONE =>
            {
                Some((f.resolve(value), f.resolve(addr), offset))
            }
            _ => None,
        };
        let load = |me: &Self, v: Value| -> Option<(Inst, Type, Value, i32)> {
            let i = f.value_inst(v)?;
            match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset }
                    if (matches!(ty, Type::I64 | Type::F64)
                        || (ty == Type::V128 && me.c.avx && !me.c.min_size))
                        && !flags.contains(MemFlags::VOLATILE)
                        && me.c.uses[v.index()] == 1
                        && me.c.inst_block[i.index()] == me.cur_block
                        && !me.c.fused[i.index()]
                        && me.c.hoist_to[i.index()] == NONE =>
                {
                    Some((i, ty, f.resolve(addr), offset))
                }
                _ => None,
            }
        };
        let color = |me: &Self, i: Inst| me.c.inst_color[i.index()];
        let entry = f.entry_block();
        let can_use_noalias = entry.is_some_and(|e| f.block_params(e).len() == f.sig.params.len());
        let disjoint_bases = |a: CopyBase, b: CopyBase| -> bool {
            match (a, b) {
                // Distinct IR stack slots may be colored to the same frame
                // memory when their live ranges do not overlap, so never treat
                // `(Slot(s1), Slot(s2))` or non-param `(Slot(s), Reg(v))` as
                // disjoint (`wave27_memory_avx_memops_and_copies.lean` §3 `C3_2`).
                (CopyBase::Slot(_), CopyBase::Reg(v)) | (CopyBase::Reg(v), CopyBase::Slot(_)) => {
                    matches!(f.value_def(v), ValueDef::Param(pb, _) if Some(pb) == entry)
                }
                (CopyBase::Reg(v1), CopyBase::Reg(v2)) if v1 != v2 && can_use_noalias => {
                    match (f.value_def(v1), f.value_def(v2)) {
                        (ValueDef::Param(b1, p1), ValueDef::Param(b2, p2))
                            if Some(b1) == entry && Some(b2) == entry && p1 != p2 =>
                        {
                            f.noalias_args.contains(&u32::from(p1)) || f.noalias_args.contains(&u32::from(p2))
                        }
                        _ => false,
                    }
                }
                _ => false,
            }
        };
        let Some((v_last, d, o)) = store(self, last) else { return false };
        let Some((l2, ty2, la2, lo2)) = load(self, v_last) else { return false };
        let elem_bytes = i64::from(ty2.bytes());
        let (dst, o2) = self.copy_addr(d, o);
        let (src, lo2) = self.copy_addr(la2, lo2);
        // Address arithmetic and lifetime markers between stores emit no code
        // and do not advance `inst_color`, so skipping them here is sound
        // (and `disjoint_bases` never assumes distinct stack slots do not
        // share colored frame memory). Never skip an access, a call or a barrier.
        let prev = insts[..k].iter().rev().take(96).copied().filter(|&i| !matches!(f.inst(i),
            InstData::StackAddr { .. } | InstData::Iconst { .. } | InstData::Lifetime { .. }
            | InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd, .. }));
        let pair_step = |step: i64, a: i32, b: i32, c: i32, d: i32| {
            let delta = i64::from(c) - i64::from(a);
            delta.abs() == step && i64::from(d) - i64::from(b) == delta
        };
        #[derive(Clone, Copy)]
        struct CopyItem {
            st: Inst,
            ld: Inst,
            ty: Type,
            dst_off: i32,
            src_off: i32,
        }
        let mut run: SmallVec<[CopyItem; 8]> = SmallVec::new();
        run.push(CopyItem { st: last, ld: l2, ty: ty2, dst_off: o2, src_off: lo2 });
        for si in prev.clone().take(15) {
            let Some((v, sd, so)) = store(self, si) else { break };
            let Some((li, lty, ls, lo)) = load(self, v) else { break };
            if i64::from(lty.bytes()) != elem_bytes {
                break;
            }
            let (db, so) = self.copy_addr(sd, so);
            let (sb, lo) = self.copy_addr(ls, lo);
            if db != dst || sb != src {
                break;
            }
            run.push(CopyItem { st: si, ld: li, ty: lty, dst_off: so, src_off: lo });
        }
        run.reverse();
        let slot_has_narrow_store = |me: &Self, slot: u32, lo_off: i32, width: i64| -> bool {
            let Some(&m) = me.c.slot_narrow_mask.get(slot as usize) else { return false };
            if m == 0 {
                return false;
            }
            let lo = i64::from(lo_off);
            let hi = lo + width;
            if (lo < 0 || hi > 63 * 8) && (m & (1u64 << 63)) != 0 {
                return true;
            }
            if lo < 63 * 8 && hi > 0 {
                let g0 = (lo.max(0) / 8).min(62) as u32;
                let g1 = ((hi - 1).max(0) / 8).min(62) as u32;
                let mut q = 0u64;
                for g in g0..=g1 {
                    q |= 1u64 << g;
                }
                if (m & q) != 0 {
                    return true;
                }
            }
            false
        };
        // Refuse to widen loads into a `width`-byte (16 or 32) vector load when
        // a preceding narrower (`< width`) store to the same base overlaps
        // `[src + lo_off .. +width)`, preventing STLF stalls.
        let has_narrow_store_hazard = |me: &Self, lo_off: i32, width: i64, ld1: Inst, ld2: Inst| -> bool {
            let Some(p1) = insts[..=k].iter().rposition(|&i| i == ld1) else { return true };
            let Some(p2) = insts[..=k].iter().rposition(|&i| i == ld2) else { return true };
            let min_ld_pos = p1.min(p2);
            let l0 = i64::from(lo_off);
            let l1 = l0 + width;
            for &prev_inst in insts[..min_ld_pos].iter().rev().take(256) {
                match *f.inst(prev_inst) {
                    InstData::Call { .. }
                    | InstData::CallIndirect { .. }
                    | InstData::Invoke { .. }
                    | InstData::Fence { .. } => return false,
                    InstData::Store { value, addr, offset, .. } => {
                        let sbytes = i64::from(f.value_type(value).bytes());
                        let (sb, soff) = me.copy_addr(f.resolve(addr), offset);
                        if sb != src {
                            continue;
                        }
                        let s0 = i64::from(soff);
                        let s1 = s0 + sbytes;
                        if sbytes >= width {
                            if s0 <= l0 && s1 >= l1 {
                                return false;
                            }
                            continue;
                        }
                        if s1 <= l0 || l1 <= s0 {
                            continue;
                        }
                        return true;
                    }
                    InstData::AtomicStore { value, addr, .. }
                    | InstData::AtomicRmw { value, addr, .. }
                    | InstData::AtomicCas { replacement: value, addr, .. } => {
                        let sbytes = i64::from(f.value_type(value).bytes());
                        if sbytes < width {
                            let (sb, soff) = me.copy_addr(f.resolve(addr), 0);
                            if sb != src {
                                continue;
                            }
                            let s0 = i64::from(soff);
                            if s0 + sbytes <= l0 || l1 <= s0 {
                                continue;
                            }
                            return true;
                        }
                    }
                    InstData::MemOp { kind, args: [mdst, _, mlen] } => {
                        let Some(n) = me.iconst(mlen) else { return false };
                        if n == 0 {
                            continue;
                        }
                        let (sb, soff) = me.copy_addr(f.resolve(mdst), 0);
                        if sb != src {
                            continue;
                        }
                        let s0 = i64::from(soff);
                        let s1 = s0.saturating_add(n as i64);
                        if n >= width as u64 && n % (width as u64) == 0 {
                            if s0 <= l0 && s1 >= l1 {
                                return false;
                            }
                            continue;
                        }
                        if width == 16
                            && n >= 16
                            && matches!(kind, MemOpKind::Copy | MemOpKind::Move)
                            && matches!(n % 16, 1 | 2 | 4 | 8)
                        {
                            let tail_start = s0.saturating_add((n - n % 16) as i64);
                            if s1 <= l0 || l1 <= tail_start {
                                if s0 <= l0 && tail_start >= l1 {
                                    return false;
                                }
                                continue;
                            }
                            return true;
                        }
                        if s1 <= l0 || l1 <= s0 {
                            continue;
                        }
                        return true;
                    }
                    _ => {}
                }
            }
            if let CopyBase::Slot(slot) = src
                && slot_has_narrow_store(me, slot, lo_off, width)
            {
                return true;
            }
            false
        };
        let pairs = |me: &Self, run: &[CopyItem]| {
            let mut out: SmallVec<[(usize, Option<usize>); 8]> = SmallVec::new();
            let mut i = 0;
            while i < run.len() {
                if i + 1 < run.len()
                    && pair_step(elem_bytes, run[i].dst_off, run[i].src_off, run[i + 1].dst_off, run[i + 1].src_off)
                {
                    let (low, high) = if run[i].dst_off < run[i + 1].dst_off { (i, i + 1) } else { (i + 1, i) };
                    if !has_narrow_store_hazard(me, run[low].src_off, elem_bytes * 2, run[low].ld, run[high].ld) {
                        out.push((low, Some(high)));
                        i += 2;
                        continue;
                    }
                }
                out.push((i, None));
                i += 1;
            }
            out
        };
        let address = |i: Inst| match *f.inst(i) {
            InstData::Store { addr, offset, .. } | InstData::Load { addr, offset, .. } => (addr, i64::from(offset)),
            _ => unreachable!(),
        };
        let emit_interleaved = |me: &mut Self, run: &[CopyItem], groups: &[(usize, Option<usize>)], can_widen_32: bool| {
            let mut g = 0;
            while g < groups.len() {
                let (i, high) = groups[g];
                if elem_bytes == 16 && high.is_some() {
                    // Two contiguous 16B copies -> one 32B AVX `MemCopy256`
                    // (`wave27_memory_avx_memops_and_copies.lean` §3 `T3_2_run_pair_widen_sound`, `T3_3_pair_copy_32B_sound`).
                    let (la, loff) = address(run[i].ld);
                    let lmem = me.amode(la, loff, run[i].ld);
                    let (sa, soff) = address(run[i].st);
                    let smem = me.amode(sa, soff, run[i].st);
                    me.emit(MInst::MemCopy256 { dst: smem, src: lmem });
                    g += 1;
                    continue;
                }
                if elem_bytes == 8
                    && can_widen_32
                    && high.is_some()
                    && g + 1 < groups.len()
                    && groups[g + 1].1.is_some()
                {
                    let i2 = groups[g + 1].0;
                    if pair_step(16, run[i].dst_off, run[i].src_off, run[i2].dst_off, run[i2].src_off) {
                        let (lo_i, hi_i) = if run[i].dst_off < run[i2].dst_off { (i, i2) } else { (i2, i) };
                        let safe_32 = (src != dst || run[lo_i].dst_off.abs_diff(run[lo_i].src_off) >= 32)
                            && !has_narrow_store_hazard(me, run[lo_i].src_off, 32, run[lo_i].ld, run[hi_i].ld);
                        if safe_32 {
                            // Two adjacent 16B pairs (4x8B) -> one 32B AVX `MemCopy256`
                            // (`wave27_memory_avx_memops_and_copies.lean` §3 `T3_2_run_pair_widen_sound`, `T3_3_pair_copy_32B_sound`).
                            me.consume(address(run[hi_i].st).0);
                            me.consume(address(run[hi_i].ld).0);
                            let (la, loff) = address(run[lo_i].ld);
                            let lmem = me.amode(la, loff, run[lo_i].ld);
                            let (sa, soff) = address(run[lo_i].st);
                            let smem = me.amode(sa, soff, run[lo_i].st);
                            me.emit(MInst::MemCopy256 { dst: smem, src: lmem });
                            g += 2;
                            continue;
                        }
                    }
                }
                let (lop, sop, reg) = if high.is_some() {
                    (LoadOp::V128, StoreOp::V128, me.new_vec())
                } else {
                    let ty = run[i].ty;
                    let r = if matches!(ty, Type::F64 | Type::V128) { me.new_vec() } else { me.new_int() };
                    (load_op(ty), store_op(ty), r)
                };
                let (la, loff) = address(run[i].ld);
                let lmem = me.amode(la, loff, run[i].ld);
                me.emit(MInst::Load { op: lop, rd: reg, mem: lmem });
                let (sa, soff) = address(run[i].st);
                let smem = me.amode(sa, soff, run[i].st);
                me.emit(MInst::Store { op: sop, rs: reg, mem: smem });
                g += 1;
            }
        };
        if run.len() >= 2 {
            // Check whether every load in `run` can safely sink to `run[0].st`:
            // either no memory write occurred between any load and `run[0].st`,
            // or every intervening write is a non-volatile store provably
            // disjoint from all loads in `run` (e.g., a leading narrow tag store).
            let loads_sinkable = |me: &Self, run: &[CopyItem]| -> bool {
                let first_st = run[0].st;
                let st_col = color(me, first_st);
                if run.iter().all(|r| color(me, r.ld) + 1 == st_col) {
                    return true;
                }
                // Sinking loads past an intervening store requires every load
                // in the run to be non-trapping (either a stack slot or `notrap`).
                if !matches!(src, CopyBase::Slot(_))
                    && !run.iter().all(|r| matches!(*f.inst(r.ld), InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP)))
                {
                    return false;
                }
                let Some(st_pos) = insts[..=k].iter().rposition(|&i| i == first_st) else { return false };
                let mut min_ld_pos = st_pos;
                for r in run {
                    let Some(p) = insts[..st_pos].iter().rposition(|&i| i == r.ld) else { return false };
                    if p < min_ld_pos {
                        min_ld_pos = p;
                    }
                }
                let mut prev_col = color(me, insts[min_ld_pos]);
                for &mid in &insts[min_ld_pos + 1..st_pos] {
                    let mc = color(me, mid);
                    if mc == prev_col {
                        continue;
                    }
                    prev_col = mc;
                    let InstData::Store { flags, value, addr, offset } = *f.inst(mid) else { return false };
                    if flags.contains(MemFlags::VOLATILE) {
                        return false;
                    }
                    let (sb, soff) = me.copy_addr(f.resolve(addr), offset);
                    if disjoint_bases(sb, src) {
                        continue;
                    }
                    if sb == src {
                        let sbytes = i64::from(f.value_type(value).bytes());
                        let s0 = i64::from(soff);
                        let s1 = s0 + sbytes;
                        if run.iter().all(|r| {
                            let l0 = i64::from(r.src_off);
                            s1 <= l0 || l0 + elem_bytes <= s0
                        }) {
                            continue;
                        }
                    }
                    return false;
                }
                true
            };
            // Drop leading stores whose loads cannot sink to the start of the run.
            while run.len() >= 2 && !loads_sinkable(self, &run) {
                run.remove(0);
            }
            // Interleave load/store pairs when source and destination are
            // provably disjoint so only one vector register is live at a time.
            let interleave = disjoint_bases(src, dst)
                || (src == dst
                    && run.iter().all(|r1| {
                        let d0 = i64::from(r1.dst_off);
                        run.iter().all(|r2| {
                            let l0 = i64::from(r2.src_off);
                            d0 + elem_bytes <= l0 || l0 + elem_bytes <= d0
                        })
                    }));
            let groups = pairs(self, &run);
            if groups.iter().any(|g| g.1.is_some()) && (elem_bytes == 8 || interleave) {
                for r in &run {
                    self.fuse(r.ld);
                }
                for r in &run[..run.len() - 1] {
                    self.c.fused[r.st.index()] = true;
                }
                for &(_, high) in &groups {
                    if let Some(h) = high {
                        self.consume(address(run[h].st).0);
                        self.consume(address(run[h].ld).0);
                    }
                }
                if interleave {
                    let can_widen_32 = self.c.avx && !self.c.min_size;
                    emit_interleaved(self, &run, &groups, can_widen_32);
                } else {
                    let mut regs: SmallVec<[Reg; 8]> = SmallVec::new();
                    for &(i, high) in &groups {
                        let (op, rd) = if high.is_some() {
                            (LoadOp::V128, self.new_vec())
                        } else {
                            let ty = run[i].ty;
                            let r = if ty == Type::F64 { self.new_vec() } else { self.new_int() };
                            (load_op(ty), r)
                        };
                        let (a, off) = address(run[i].ld);
                        let mem = self.amode(a, off, run[i].ld);
                        self.emit(MInst::Load { op, rd, mem });
                        regs.push(rd);
                    }
                    for (&(i, high), &rs) in groups.iter().zip(&regs) {
                        let op = if high.is_some() { StoreOp::V128 } else { store_op(run[i].ty) };
                        let (a, off) = address(run[i].st);
                        let mem = self.amode(a, off, run[i].st);
                        self.emit(MInst::Store { op, rs, mem });
                    }
                }
                return true;
            }
        }
        // Alternating: load `l1`, store `s1`, load `l2` (right before `last`), `last`.
        // Merges 2x8B -> V128 or (under AVX, not `-Oz`) 2x16B -> `MemCopy256`
        // (`wave27_memory_avx_memops_and_copies.lean` §3 `T3_1_pair_copy_2w_sound`, `C3_1`, `C3_2`).
        let mut prev_alt = prev;
        if prev_alt.next() != Some(l2) {
            return false;
        }
        let Some(s1) = prev_alt.next() else { return false };
        let Some((v1, a1, o1)) = store(self, s1) else { return false };
        let Some((l1, lty1, la1, lo1)) = load(self, v1) else { return false };
        if i64::from(lty1.bytes()) != elem_bytes {
            return false;
        }
        let (db, do1) = self.copy_addr(a1, o1);
        let (sb, so1) = self.copy_addr(la1, lo1);
        if db != dst || sb != src || !pair_step(elem_bytes, do1, so1, o2, lo2) {
            return false;
        }
        // The second load moves above the first store.
        if color(self, l1) + 1 != color(self, s1) || color(self, l2) != color(self, s1) {
            return false;
        }
        let disjoint = (src == dst && lo2.abs_diff(do1) >= elem_bytes as u32) || disjoint_bases(src, dst);
        if !disjoint {
            return false;
        }
        let low_src_off = if do1 < o2 { so1 } else { lo2 };
        if has_narrow_store_hazard(self, low_src_off, elem_bytes * 2, l1, l2) {
            return false;
        }
        self.fuse(l1);
        self.fuse(l2);
        self.c.fused[s1.index()] = true;
        self.consume(la2);
        self.consume(d);
        let delta = if do1 < o2 { 0 } else { -elem_bytes };
        let lm = self.amode(la1, i64::from(lo1) + delta, l1);
        let sm = self.amode(a1, i64::from(o1) + delta, s1);
        if elem_bytes == 16 {
            self.emit(MInst::MemCopy256 { dst: sm, src: lm });
        } else {
            let x = self.new_vec();
            self.emit(MInst::Load { op: LoadOp::V128, rd: x, mem: lm });
            self.emit(MInst::Store { op: StoreOp::V128, rs: x, mem: sm });
        }
        true
    }

    /// Address mode for an access at `addr + offset`:
    /// `[base + index << shift + disp]`, folding constant offsets, stack
    /// slots, and one add with an optionally scaled index.
    pub(super) fn amode(&mut self, addr: Value, offset: i64, user: Inst) -> AMode {
        let mut a = self.f.resolve(addr);
        let mut disp = offset;
        let mut user = user;
        // a = x + const
        while let Some(d) = self.fusable(a, user)
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
        {
            let (x, k) = if self.iconst(args[1]).is_some() { (args[0], args[1]) } else { (args[1], args[0]) };
            let Some(c) = self.iconst(k) else { break };
            let Some(nd) = disp.checked_add(c as i64).filter(|&nd| i32::try_from(nd).is_ok()) else { break };
            if self.iconst(x).is_some() {
                break;
            }
            self.fuse(d);
            self.consume(k);
            disp = nd;
            a = self.f.resolve(x);
            user = d;
        }
        if disp != disp as i32 as i64 {
            let rn = self.reg(a);
            let c = self.load_const(Sz::Q, disp as u64);
            return AMode::Index { base: rn, index: c, shift: 0, disp: 0 };
        }
        let disp = disp as i32;
        if let Some((slot, off)) = self.frame_slot(a, disp) {
            self.consume(a);
            return AMode::Slot { slot, off };
        }
        if let Some(d) = self.fusable(a, user)
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
            // A constant beyond disp32 can be materialized as the SIB base.
            // Preserve the previous path for small immediates whose offset
            // sum overflowed, and for two constants.
            && (self.iconst(args[0]).is_none() || self.iconst(args[1]).is_none())
            && self.imm(args[0]).is_none()
            && self.imm(args[1]).is_none()
        {
            self.fuse(d);
            return self.add_amode(d, args[0], args[1], disp);
        }
        // `x + y` / `x + (y << k)` only used as the address of loads and
        // stores of its block: every one of them takes the indexed SIB mode
        // `[base + index*scale + disp]` and the add dies (its operands get
        // one more reader each).
        if self.ty(a) == Type::I64
            && self.c.other_uses[a.index()] == 0
            && let Some(d) = self.f.value_inst(a)
            && self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
            // A constant beyond disp32 can be materialized as the SIB base.
            // Preserve the previous path for small immediates whose offset
            // sum overflowed, and for two constants.
            && (self.iconst(args[0]).is_none() || self.iconst(args[1]).is_none())
            && self.imm(args[0]).is_none()
            && self.imm(args[1]).is_none()
        {
            self.consume(a);
            let (x, y) = (self.f.resolve(args[0]), self.f.resolve(args[1]));
            for (b, i) in [(x, y), (y, x)] {
                if b != i && let Some((_, src, _, shift, _)) = self.scaled_index(i, d) {
                    let s = self.f.resolve(src);
                    self.c.uses[b.index()] += 1;
                    self.c.uses[s.index()] += 1;
                    return self.indexed_amode(b, s, shift, disp);
                }
                if b != i && let Some(shift) = self.deferred_scale_mul(i, d) {
                    self.c.uses[b.index()] += 1;
                    self.c.uses[i.index()] += 1;
                    return self.indexed_amode(b, i, shift, disp);
                }
            }
            self.c.uses[x.index()] += 1;
            self.c.uses[y.index()] += 1;
            return self.indexed_amode(x, y, 0, disp);
        }
        let base = self.reg(a);
        AMode::Base { base, disp }
    }

    fn frame_slot(&self, addr: Value, disp: i32) -> Option<(u32, i32)> {
        let mut a = self.f.resolve(addr);
        while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = self.f.value_inst_data(a) {
            a = self.f.resolve(arg);
        }
        let InstData::StackAddr { slot, offset } = *self.f.value_inst_data(a)? else { return None };
        if self.c.win64 && self.f.slots[slot.index()].align > 16 {
            return None;
        }
        let off = offset.checked_add(disp)?;
        Self::fits_slot_disp(off).then_some((slot.0, off))
    }

    fn indexed_amode(&mut self, base: Value, index: Value, shift: u8, disp: i32) -> AMode {
        if let Some((slot, off)) = self.frame_slot(base, disp) {
            self.consume(base);
            AMode::SlotIndex { slot, off, index: self.reg(index), shift }
        } else if shift == 0 && let Some((slot, off)) = self.frame_slot(index, disp) {
            self.consume(index);
            AMode::SlotIndex { slot, off, index: self.reg(base), shift: 0 }
        } else {
            AMode::Index { base: self.reg(base), index: self.reg(index), shift, disp }
        }
    }

    /// A value computed as a SIB scale times an index (`idx << 1..=3` or
    /// `idx * (2|4|8)`). Returns `(def, index, scale, shift, single_use)`.
    ///
    /// Single-use values match at 32-bit (for `lea`) and 64-bit widths.
    /// Multi-use values match only at 64-bit pointer width and only when
    /// every use is a foldable 64-bit `iadd` (`non_scale_uses == 0`), so
    /// folding every user eliminates the shift/mul without keeping both the
    /// index and the scaled value live.
    fn scaled_index(&self, v: Value, user: Inst) -> Option<(Inst, Value, Value, u8, bool)> {
        let rv = self.f.resolve(v);
        let (d, single) = if let Some(d) = self.fusable(rv, user) {
            (d, true)
        } else if self.ty(rv) == Type::I64
            && self.c.non_scale_uses[rv.index()] == 0
            && let Some(d) = self.f.value_inst(rv)
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE
        {
            (d, false)
        } else {
            return None;
        };
        let InstData::Binary { op, args: [a, b] } = *self.f.inst(d) else { return None };
        let (index, scale, shift) = match op {
            BinaryOp::Ishl => (a, b, self.iconst(b)? % u64::from(self.ty(rv).bits())),
            BinaryOp::Imul => {
                let (index, scale) = if self.iconst(a).is_some() { (b, a) } else { (a, b) };
                let k = self.iconst(scale)?;
                if !k.is_power_of_two() { return None; }
                (index, scale, u64::from(k.trailing_zeros()))
            }
            _ => return None,
        };
        if self.iconst(index).is_some() {
            return None;
        }
        (1..=3).contains(&shift).then_some((d, index, scale, shift as u8, single))
    }

    /// True if `v = imul(idx, (3|5|9) << s)` (`s in 1..=3`) is lowered as
    /// `lea (idx, idx, m-1)` alone (deferring `<< s` into every SIB user).
    fn deferred_scale_mul(&self, v: Value, user: Inst) -> Option<u8> {
        let rv = self.f.resolve(v);
        if self.c.non_scale_uses[rv.index()] != 0 {
            return None;
        }
        let d = self.f.value_inst(rv)?;
        if self.c.inst_block[d.index()] != self.c.inst_block[user.index()]
            || self.c.fused[d.index()]
            || self.c.hoist_to[d.index()] != NONE
        {
            return None;
        }
        let (_, _, shift) = super::odd_shift_scale_def(self.f, rv)?;
        Some(shift)
    }

    fn scaled_add(&mut self, d: Inst, x: Value, y: Value, disp: i32) -> Option<AMode> {
        let (rx, ry) = (self.f.resolve(x), self.f.resolve(y));
        if rx == ry {
            return None;
        }
        for (base, scaled) in [(x, y), (y, x)] {
            if let Some((di, index, scale, shift, single)) = self.scaled_index(scaled, d) {
                if single {
                    self.fuse(di);
                    self.consume(scale);
                } else {
                    self.consume(scaled);
                    let s = self.f.resolve(index);
                    self.c.uses[s.index()] += 1;
                }
                return Some(self.indexed_amode(base, index, shift, disp));
            }
            // Fold `base + idx * ((3|5|9) << s)` for `s in 1..=3` (e.g. 6, 10, 12,
            // 18, 20, 24, 36, 40, 72) into a 1-cycle `lea (idx, idx, m-1), tmp`
            // plus free SIB scale `<< s` in `[base + tmp*2^s + disp]`.
            if self.ty(scaled) == Type::I64
                && let Some(di) = self.fusable(scaled, d)
                && let InstData::Binary { op: BinaryOp::Imul, args: [a, b] } = *self.f.inst(di)
            {
                let (index, scale) = if self.iconst(a).is_some() { (b, a) } else { (a, b) };
                if self.iconst(index).is_none()
                    && let Some(k) = self.iconst(scale)
                    && k > 0
                {
                    let shift = k.trailing_zeros();
                    let odd = k >> shift;
                    if (1..=3).contains(&shift) && matches!(odd, 3 | 5 | 9) {
                        self.fuse(di);
                        self.consume(scale);
                        let idx_r = self.reg(index);
                        let tmp = self.new_int();
                        let m_shift = (odd - 1).trailing_zeros() as u8;
                        self.emit(MInst::Lea {
                            sz: Sz::Q,
                            rd: tmp,
                            mem: AMode::Index { base: idx_r, index: idx_r, shift: m_shift, disp: 0 },
                        });
                        if let Some((slot, off)) = self.frame_slot(base, disp) {
                            self.consume(base);
                            return Some(AMode::SlotIndex { slot, off, index: tmp, shift: shift as u8 });
                        }
                        return Some(AMode::Index { base: self.reg(base), index: tmp, shift: shift as u8, disp });
                    }
                }
            }
            if let Some(shift) = self.deferred_scale_mul(scaled, d) {
                return Some(self.indexed_amode(base, scaled, shift, disp));
            }
        }
        None
    }

    fn add_amode(&mut self, d: Inst, x: Value, y: Value, disp: i32) -> AMode {
        if let Some(mem) = self.scaled_add(d, x, y, disp) {
            return mem;
        }
        self.indexed_amode(x, y, 0, disp)
    }

    /// The address of the load that reads `callee` (through `nonnull`),
    /// folded into the indirect call `call`: the load's one use, in its
    /// block, with no write to memory between them but the call's own.
    fn loaded_target(&mut self, callee: Value, call: Inst, tail: bool) -> Option<AMode> {
        // A tail jump reads its target after the epilogue frees the frame. A
        // slot's address held in a plain register (a block parameter, a
        // select, a Win64 slot aligned above 16) is no register the
        // emitter knows to read before it: such a function loads first.
        // Non-tail `CallIndMem` executes while the frame is still live.
        if tail && self.c.has_stack_addr {
            return None;
        }
        let f = self.f;
        let mut v = f.resolve(callee);
        let mut marker = None;
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            if self.c.uses[v.index()] != 1 {
                return None;
            }
            marker = Some(v);
            v = f.resolve(arg);
        }
        let d = f.value_inst(v)?;
        let InstData::Load { ty: Type::I64, flags, addr, offset } = *f.inst(d) else { return None };
        // A call starts a color of its own: the load's is the one before.
        let color = self.c.inst_color[call.index()] - u32::from(f.inst(call).writes_memory());
        if flags.contains(MemFlags::VOLATILE)
            || self.c.uses[v.index()] != 1
            || self.c.inst_block[d.index()] != self.c.inst_block[call.index()]
            || self.c.inst_color[d.index()] != color
            || self.c.fused[d.index()]
            || self.c.hoist_to[d.index()] != NONE
        {
            return None;
        }
        self.fuse(d);
        if let Some(m) = marker {
            self.consume(m);
        }
        Some(self.amode(addr, offset as i64, d))
    }

    /// A single-use load of type `ty` that can be folded into `user` as a
    /// memory operand.
    pub(super) fn mem_operand(&mut self, v: Value, user: Inst, ty: Type) -> Option<AMode> {
        self.mem_operand_at(v, user, ty, 0)
    }

    /// Like [`Self::mem_operand`], adding `extra_off` bytes to the load's
    /// displacement (checked against `i32` overflow before fusing the load).
    pub(super) fn mem_operand_at(&mut self, v: Value, user: Inst, ty: Type, extra_off: i32) -> Option<AMode> {
        let d = self.fusable(v, user)?;
        let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(d) else { return None };
        if lty != ty {
            return None;
        }
        let disp = offset.checked_add(extra_off)?;
        self.fuse(d);
        Some(self.amode(addr, disp as i64, d))
    }

    /// `uext(lo) | (uext(hi) << 32)` of two i32 loads of adjacent words
    /// (`a | b`, computed by `inst`) with no store since: the address of
    /// the 64-bit word they make up (forwarding rebuilt an 8-byte copy
    /// from its two fields; a load is one instruction, the shift and the
    /// or are two).
    fn halves_word(&mut self, inst: Inst, a: Value, b: Value) -> Option<AMode> {
        let f = self.f;
        let color = self.c.inst_color[inst.index()];
        let blk = self.c.inst_block[inst.index()];
        let load32 = |me: &Self, v: Value| -> Option<(Value, i32)> {
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.value_inst_data(f.resolve(v))? else { return None };
            let d = f.value_inst(f.resolve(arg))?;
            let InstData::Load { ty: Type::I32, flags, addr, offset } = *f.inst(d) else { return None };
            (!flags.contains(MemFlags::VOLATILE) && me.c.inst_block[d.index()] == blk && me.c.inst_color[d.index()] == color)
                .then(|| (f.resolve(addr), offset))
        };
        for (lo, hi) in [(a, b), (b, a)] {
            let Some((p, o)) = load32(self, lo) else { continue };
            let Some(&InstData::Binary { op: BinaryOp::Ishl, args: sa }) = f.value_inst_data(f.resolve(hi)) else { continue };
            if self.iconst(sa[1]) != Some(32) {
                continue;
            }
            let Some((p2, o2)) = load32(self, sa[0]) else { continue };
            if p2 != p || o.checked_add(4) != Some(o2) {
                continue;
            }
            self.consume(a);
            self.consume(b);
            self.c.uses[p.index()] += 1;
            return Some(self.amode(p, o as i64, inst));
        }
        None
    }

    // ------------------------------------------------------------- unary

    fn lower_unary(&mut self, inst: Inst, op: UnaryOp, ty: Type, arg: Value) -> R<()> {
        let f = self.f;
        let res = f.first_result(inst);
        let aty = self.ty(arg);
        if op == UnaryOp::Trunc || op == UnaryOp::NonNull || (op == UnaryOp::Uext && self.c.alias[res.index()] != NONE) {
            return Ok(()); // register alias, see `alias`
        }
        if forge_codegen::legalize::is_v128_split(f, inst) {
            // v128 -> (lo, hi) i64 halves (legalized `bitcast.i128`).
            let rn = self.reg(arg);
            let (lo, hi) = (f.result(inst, 0), f.result(inst, 1));
            if self.c.uses[lo.index()] > 0 {
                let rd = self.vreg(lo);
                self.emit(MInst::XmmToGpr { sz: Sz::Q, rd, rn });
            }
            if self.c.uses[hi.index()] > 0 {
                let rd = self.vreg(hi);
                self.emit(MInst::VExtr { size: 3, rd, rn, lane: 1 });
            }
            return Ok(());
        }
        if aty.is_vector() || ty.is_vector() {
            return unsupported(format!("{} from {aty} to {ty}", op.name()));
        }
        let rd = self.vreg(res);
        // The bits of a value read from memory (`f64::to_bits` of a field,
        // in every `total_cmp`): read them into the other kind of register,
        // instead of a load and a move between the two.
        if op == UnaryOp::Bitcast
            && ty.is_int() != aty.is_int()
            && matches!(ty, Type::I16 | Type::I32 | Type::I64 | Type::F16 | Type::F32 | Type::F64)
            && ty.bytes() == aty.bytes()
            && let Some(mem) = self.mem_operand(arg, inst, aty)
        {
            self.emit(MInst::Load { op: load_op(ty), rd, mem });
            return Ok(());
        }
        match op {
            UnaryOp::Sext | UnaryOp::Uext => {
                let signed = op == UnaryOp::Sext;
                let wide = ty.bits() == 64;
                // Extending loads.
                if let Some(d) = self.fusable(arg, inst)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *f.inst(d)
                {
                    let lop = match (lty, signed, wide) {
                        (Type::I8, false, _) => Some(LoadOp::U8),
                        (Type::I16, false, _) => Some(LoadOp::U16),
                        (Type::I32, false, _) => Some(LoadOp::U32),
                        (Type::I8, true, true) => Some(LoadOp::S8Q),
                        (Type::I8, true, false) => Some(LoadOp::S8L),
                        (Type::I16, true, true) => Some(LoadOp::S16Q),
                        (Type::I16, true, false) => Some(LoadOp::S16L),
                        (Type::I32, true, _) => Some(LoadOp::S32Q),
                        _ => None,
                    };
                    if let Some(lop) = lop {
                        self.fuse(d);
                        let mem = self.amode(addr, offset as i64, d);
                        self.emit(MInst::Load { op: lop, rd, mem });
                        return Ok(());
                    }
                }
                if !signed && self.known_zext(arg) {
                    let rn = self.reg(arg);
                    self.emit(MInst::Mov { rd, rm: rn });
                } else {
                    let rn = self.reg(arg);
                    self.emit(MInst::Ext { signed, from: nat_sz(aty), to: if wide && signed { Sz::Q } else { Sz::L }, rd, rn });
                }
            }
            // The lowest set bit of a nonzero operand is among its own
            // bits, whatever the bits above them hold: a narrow `ctz`
            // scans the 32-bit register as it is.
            UnaryOp::Ctz | UnaryOp::Clz if (aty.bits() >= 32 || op == UnaryOp::Ctz) && self.nonzero_at(inst, arg) => {
                let rn = self.reg(arg);
                let op = if op == UnaryOp::Ctz { self.ctz_op(true) } else { self.clz_op(true) };
                let sz = if aty.bits() >= 32 { op_sz(aty) } else { Sz::L };
                self.emit(MInst::Bit { op, sz, rd, rn });
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let signed = op == UnaryOp::SToF;
                let fb = aty.bits();
                let half = ty == Type::F16;
                let dst = if half { self.new_float() } else { rd };
                let fs = if half { FSz::S } else { fsz(ty) };
                if signed {
                    let rn = if fb < 32 { self.ext32(arg, true) } else { self.reg(arg) };
                    self.emit(MInst::IntToF { isz: Sz::op(fb), fsz: fs, rd: dst, rn });
                } else if fb < 32 {
                    let rn = self.ext32(arg, false);
                    self.emit(MInst::IntToF { isz: Sz::L, fsz: fs, rd: dst, rn });
                } else if fb == 32 {
                    let rn = self.ext64(arg, false);
                    self.emit(MInst::IntToF { isz: Sz::Q, fsz: fs, rd: dst, rn });
                } else {
                    let rn = self.reg(arg);
                    self.emit(MInst::U64ToF { fsz: fs, rd: dst, rn });
                }
                if half {
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: dst });
                }
            }
            // Big-endian 32/64-bit load fusion (`movbe r32/r64, m32/m64`).
            // Never fuse 16-bit loads: 16-bit `movbe r16, m16` preserves upper 48 bits!
            UnaryOp::Bswap
                if self.c.features.movbe
                    && matches!(ty, Type::I32 | Type::I64)
                    && let Some(mem) = self.mem_operand(arg, inst, ty) =>
            {
                let op = if ty == Type::I64 { LoadOp::Be64 } else { LoadOp::Be32 };
                self.emit(MInst::Load { op, rd, mem });
            }
            _ => {
                let rn = self.reg(arg);
                self.unary_rr(op, aty, ty, rd, rn)?;
            }
        }
        Ok(())
    }

    /// A `NonNull` marker, an `or` with a nonzero constant, or a unique
    /// incoming branch proved the input to this bit scan nonzero.
    fn nonzero_at(&self, inst: Inst, arg: Value) -> bool {
        let f = self.f;
        let arg = f.resolve(arg);
        match f.value_inst_data(arg) {
            Some(InstData::Unary { op: UnaryOp::NonNull, .. }) => return true,
            Some(&InstData::Binary { op: BinaryOp::Bor, args: [x, y] }) if self.iconst(x).or(self.iconst(y)).is_some_and(|c| c != 0) => {
                return true;
            }
            _ => {}
        }
        let b = Block(self.c.inst_block[inst.index()]);
        if Some(b) == f.entry_block() || self.c.in_edges[b.index()] != 1 { return false }
        let Some(t) = f.terminator(self.c.last_pred[b.index()]) else { return false };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return false };
        let cond = f.resolve(cond);
        if cond == arg { return then_dest.block == b }
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) else { return false };
        // Normalize to the predicate true on this edge, with arg on the
        // left. In particular, falling through `x < 128` proves x != 0.
        let cc = if else_dest.block == b { cc.inverse() } else { cc };
        let (cc, bound) = if f.resolve(x) == arg {
            (cc, y)
        } else if f.resolve(y) == arg {
            (cc.swap(), x)
        } else {
            return false;
        };
        match cc {
            IntCC::Ugt => true,
            IntCC::Uge | IntCC::Eq => self.iconst(bound).is_some_and(|k| k != 0),
            IntCC::Ne => self.iconst(bound) == Some(0),
            _ => false,
        }
    }

    fn clz_op(&self, nonzero: bool) -> BitOp {
        if self.c.features.lzcnt { BitOp::Lzcnt } else if nonzero { BitOp::ClzNonZero } else { BitOp::Clz }
    }

    fn ctz_op(&self, nonzero: bool) -> BitOp {
        // REP BSF decodes as TZCNT on BMI1 and BSF otherwise. A proven
        // nonzero scalar input has the same value in both cases. Do not
        // change raw CtzNonZero in the emitter: power-of-two switch
        // dispatch explicitly consumes BSF's zero-input ZF semantics.
        if self.c.features.bmi1 || nonzero { BitOp::Tzcnt } else { BitOp::Ctz }
    }

    /// `rd = op(rn)` on registers; `rn` holds a value of type `aty` (upper
    /// bits undefined), `rd` receives one of type `ty`.
    pub(super) fn unary_rr(&mut self, op: UnaryOp, aty: Type, ty: Type, rd: Reg, rn: Reg) -> R<()> {
        let bits = ty.bits();
        let sz = op_sz(ty);
        // The operand zero-extended to 32 bits when it is narrower.
        let zext32 = |me: &mut Self| {
            if aty.bits() >= 32 {
                rn
            } else {
                let t = me.new_int();
                me.emit(MInst::Ext { signed: false, from: nat_sz(aty), to: Sz::L, rd: t, rn });
                t
            }
        };
        match op {
            UnaryOp::Ineg => self.emit(MInst::Un { op: UnOp::Neg, sz, rd, rn }),
            UnaryOp::Bnot => self.emit(MInst::Un { op: UnOp::Not, sz, rd, rn }),
            UnaryOp::Clz => {
                if bits >= 32 {
                    self.emit(MInst::Bit { op: self.clz_op(false), sz, rd, rn });
                } else {
                    let t = zext32(self);
                    let c = self.new_int();
                    self.emit(MInst::Bit { op: self.clz_op(false), sz: Sz::L, rd: c, rn: t });
                    self.emit(MInst::AluImm { op: AluOp::Sub, sz: Sz::L, flags: false, rd, rn: c, imm: 32 - bits as i32 });
                }
            }
            UnaryOp::Ctz => {
                if bits >= 32 {
                    self.emit(MInst::Bit { op: self.ctz_op(false), sz, rd, rn });
                } else {
                    // The bit above the operand stops the scan at `bits` for
                    // a zero input, so the scan never sees zero: no fix-up.
                    let t = self.new_int();
                    self.emit(MInst::AluImm { op: AluOp::Or, sz: Sz::L, flags: false, rd: t, rn, imm: 1 << bits });
                    self.emit(MInst::Bit { op: self.ctz_op(true), sz: Sz::L, rd, rn: t });
                }
            }
            UnaryOp::Popcnt => {
                let t = zext32(self);
                self.emit(MInst::Bit { op: BitOp::Popcnt, sz, rd, rn: t });
            }
            UnaryOp::Bswap => match bits {
                64 | 32 => self.emit(MInst::Un { op: UnOp::Bswap, sz, rd, rn }),
                16 => self.emit(MInst::ShiftImm { op: ShOp::Rol, sz: Sz::W, rd, rn, amt: 8 }),
                _ => self.emit(MInst::Mov { rd, rm: rn }),
            },
            UnaryOp::Bitrev => {
                // Byte swap, then swap nibbles, bit pairs and bits.
                let wide = bits == 64;
                let mut t = self.new_int();
                self.emit(MInst::Un { op: UnOp::Bswap, sz, rd: t, rn });
                for (sh, mask) in [(4u8, 0x0F0F_0F0F_0F0F_0F0Fu64), (2, 0x3333_3333_3333_3333), (1, 0x5555_5555_5555_5555)] {
                    let (a, a2, b, b2, r) = (self.new_int(), self.new_int(), self.new_int(), self.new_int(), self.new_int());
                    self.emit(MInst::ShiftImm { op: ShOp::Shr, sz, rd: a, rn: t, amt: sh });
                    if wide {
                        let m = self.load_const(Sz::Q, mask);
                        self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd: a2, rn: a, rm: m });
                        self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd: b, rn: t, rm: m });
                    } else {
                        self.emit(MInst::AluImm { op: AluOp::And, sz, flags: false, rd: a2, rn: a, imm: mask as u32 as i32 });
                        self.emit(MInst::AluImm { op: AluOp::And, sz, flags: false, rd: b, rn: t, imm: mask as u32 as i32 });
                    }
                    self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd: b2, rn: b, amt: sh });
                    self.emit(MInst::Alu { op: AluOp::Or, sz, flags: false, rd: r, rn: a2, rm: b2 });
                    t = r;
                }
                if bits < 32 {
                    self.emit(MInst::ShiftImm { op: ShOp::Shr, sz: Sz::L, rd, rn: t, amt: (32 - bits) as u8 });
                } else {
                    self.emit(MInst::Mov { rd, rm: t });
                }
            }
            UnaryOp::Sext | UnaryOp::Uext => {
                let signed = op == UnaryOp::Sext;
                self.emit(MInst::Ext { signed, from: nat_sz(aty), to: if bits == 64 && signed { Sz::Q } else { Sz::L }, rd, rn });
            }
            UnaryOp::Trunc | UnaryOp::NonNull => self.emit(MInst::Mov { rd, rm: rn }),
            UnaryOp::Fneg | UnaryOp::Fabs => self.emit(MInst::FNegAbs { abs: op == UnaryOp::Fabs, sz: fsz(ty), rd, rn }),
            UnaryOp::Sqrt => {
                if ty == Type::F16 {
                    let src = self.promote_f16(rn);
                    let t = self.new_float();
                    self.emit(MInst::VUn { op: sse::SQRTSS, rd: t, rn: src });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let o = if ty == Type::F32 { sse::SQRTSS } else { sse::SQRTSD };
                    self.emit(MInst::VUn { op: o, rd, rn });
                }
            }
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                let imm = match op {
                    UnaryOp::Floor => 9,
                    UnaryOp::Ceil => 10,
                    UnaryOp::FTrunc => 11,
                    _ => 8,
                };
                if ty == Type::F16 {
                    let src = self.promote_f16(rn);
                    let t = self.new_float();
                    self.emit(MInst::VUnImm { op: sse::ROUNDSS, rd: t, rn: src, imm });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let o = if ty == Type::F32 { sse::ROUNDSS } else { sse::ROUNDSD };
                    self.emit(MInst::VUnImm { op: o, rd, rn, imm });
                }
            }
            UnaryOp::Round => {
                if ty == Type::F16 {
                    let src = self.promote_f16(rn);
                    let t = self.new_float();
                    self.emit(MInst::FRoundAway { sz: FSz::S, rd: t, rn: src });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    self.emit(MInst::FRoundAway { sz: fsz(ty), rd, rn });
                }
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let signed = op == UnaryOp::SToF;
                let fb = aty.bits();
                let half = ty == Type::F16;
                let dst = if half { self.new_float() } else { rd };
                let fs = if half { FSz::S } else { fsz(ty) };
                if fb == 64 && !signed {
                    self.emit(MInst::U64ToF { fsz: fs, rd: dst, rn });
                } else if signed {
                    let t = if fb < 32 {
                        let t = self.new_int();
                        self.emit(MInst::Ext { signed: true, from: nat_sz(aty), to: Sz::L, rd: t, rn });
                        t
                    } else {
                        rn
                    };
                    self.emit(MInst::IntToF { isz: Sz::op(fb), fsz: fs, rd: dst, rn: t });
                } else {
                    // Zero-extended (to 64 bits) and converted as signed.
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed: false, from: nat_sz(aty), to: Sz::L, rd: t, rn });
                    self.emit(MInst::IntToF { isz: if fb == 32 { Sz::Q } else { Sz::L }, fsz: fs, rd: dst, rn: t });
                }
                if half {
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: dst });
                }
            }
            UnaryOp::FToSSat | UnaryOp::FToUSat => {
                let signed = op == UnaryOp::FToSSat;
                let (rn, fs) = if aty == Type::F16 { (self.promote_f16(rn), FSz::S) } else { (rn, fsz(aty)) };
                if bits >= 32 {
                    self.emit(MInst::FToInt { signed, isz: sz, fsz: fs, rd, rn });
                } else {
                    let t = self.new_int();
                    self.emit(MInst::FToInt { signed, isz: Sz::L, fsz: fs, rd: t, rn });
                    if signed {
                        let hi = (1u64 << (bits - 1)) - 1;
                        let lo = (-(1i64 << (bits - 1))) as u64 & 0xffff_ffff;
                        let chi = self.load_const(Sz::L, hi);
                        let clo = self.load_const(Sz::L, lo);
                        let t1 = self.new_int();
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: chi });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::L, rd: t1, rn: t, rm: chi });
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t1, rm: clo });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::G, rd, rn: t1, rm: clo });
                    } else {
                        let m = self.load_const(Sz::L, (1u64 << bits) - 1);
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: m });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::B, rd, rn: t, rm: m });
                    }
                }
            }
            UnaryOp::FPromote => match (aty, ty) {
                (Type::F16, Type::F32) => self.emit(MInst::F16Cvt { kind: F16CvtKind::HToS, rd, rn }),
                (Type::F16, Type::F64) => {
                    let s = self.promote_f16(rn);
                    self.emit(MInst::VUn { op: sse::CVTSS2SD, rd, rn: s });
                }
                _ => self.emit(MInst::VUn { op: sse::CVTSS2SD, rd, rn }),
            },
            UnaryOp::FDemote => match (aty, ty) {
                (Type::F32, Type::F16) => self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn }),
                (Type::F64, Type::F16) => self.emit(MInst::F16Cvt { kind: F16CvtKind::DToH, rd, rn }),
                _ => self.emit(MInst::VUn { op: sse::CVTSD2SS, rd, rn }),
            },
            UnaryOp::Bitcast => {
                if ty.is_float() {
                    self.emit(MInst::GprToXmm { sz: Sz::from_bits(ty.bits()), rd, rn });
                } else {
                    self.emit(MInst::XmmToGpr { sz: Sz::from_bits(aty.bits()), rd, rn });
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ binary

    /// For x != 0, K - clz(x) = bsr(x) + (K - (width - 1)).
    /// Rust's `leading_zeros` truncates the count of an i64 to i32 first.
    fn bit_length(&mut self, inst: Inst, a: Value, b: Value, rd: Reg) -> Option<()> {
        let k = self.iconst(a)?;
        let d = self.fusable(b, inst)?;
        let scan = match *self.f.inst(d) {
            InstData::Unary { op: UnaryOp::Trunc, arg, .. } => self.fusable(arg, d)?,
            _ => d,
        };
        let InstData::Unary { op: UnaryOp::Clz, arg, .. } = *self.f.inst(scan) else { return None };
        let width = self.ty(arg).bits();
        let bias = i32::try_from(k).ok()?.checked_sub(width as i32 - 1)?;
        if !matches!(width, 32 | 64) || !self.nonzero_at(scan, arg) {
            return None;
        }
        self.consume(a);
        if d != scan {
            self.fuse(d);
        }
        self.fuse(scan);
        let rn = self.reg(arg);
        let index = if bias == 0 { rd } else { self.new_int() };
        self.emit(MInst::Bit { op: BitOp::Bsr, sz: op_sz(self.ty(arg)), rd: index, rn });
        if bias != 0 {
            self.emit(MInst::AluImm { op: AluOp::Add, sz: op_sz(self.ty(a)), flags: false, rd, rn: index, imm: bias });
        }
        Some(())
    }

    /// Count a disjunction without materializing either comparison. For
    /// unsigned k > 0, (v < k || p) is (p ? 0 : v) < k, even when both
    /// tests are true. The final compare feeds ADC directly.
    fn add_bounded_or(&mut self, inst: Inst, base: Value, ext: Inst, sel: Inst, rd: Reg) -> Option<()> {
        let f = self.f;
        let InstData::Select { cond, args: [one, other] } = *f.inst(sel) else { return None };
        if self.iconst(one) != Some(1) || !matches!(f.inst(self.fusable(other, sel)?), InstData::Icmp { .. }) {
            return None;
        }
        let test = self.fusable(cond, sel)?;
        let InstData::Icmp { cc: cc @ (IntCC::Ult | IntCC::Ule), args: [v, k] } = *f.inst(test) else { return None };
        let ty = self.ty(v);
        let limit = self.iconst(k)?.checked_add(u64::from(cc == IntCC::Ule))?;
        if limit == 0 || limit > ty.mask() || (ty == Type::I64 && limit as i32 as u64 != limit) {
            return None;
        }
        self.fuse(ext);
        self.fuse(sel);
        self.fuse(test);
        self.consume(one);
        self.consume(k);
        let rn = self.reg(base);
        let input = self.reg(v);
        let zero = self.load_const(Sz::L, 0);
        let selected = self.new_int();
        let cc = self.lower_cond(other, inst);
        self.emit(MInst::Cmov { sz: op_sz(ty), cc, rd: selected, rn: zero, rm: input });
        self.emit(MInst::CmpImm { sz: nat_sz(ty), rn: selected, imm: limit as i32 });
        self.emit(MInst::AluImm { op: AluOp::Adc, sz: op_sz(self.ty(base)), flags: false, rd, rn, imm: 0 });
        Some(())
    }

    fn lower_binary(&mut self, inst: Inst, op: BinaryOp, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.ty(a);
        let rd = self.vreg(f.first_result(inst));
        if op == BinaryOp::Band && let Some(rn) = self.c.rotated_payloads.remove(&inst) {
            self.consume(a);
            self.consume(b);
            self.emit(MInst::ShiftImm { op: ShOp::Shr, sz: Sz::Q, rd, rn, amt: 16 });
            return Ok(());
        }
        if forge_codegen::legalize::is_v128_concat(f, inst) {
            // (lo, hi) i64 halves -> v128 (legalized `bitcast.v128`).
            let lo = self.reg(a);
            if self.iconst(b) == Some(0) {
                self.consume(b);
                self.emit(MInst::GprToXmm { sz: Sz::Q, rd, rn: lo });
                return Ok(());
            }
            let hi = self.reg(b);
            let t = self.new_vec();
            self.emit(MInst::GprToXmm { sz: Sz::Q, rd: t, rn: lo });
            self.emit(MInst::VInsr { size: 3, rd, rn: t, rm: hi, lane: 1 });
            return Ok(());
        }
        if ty.is_vector() {
            return unsupported(format!("{} on {ty}", op.name()));
        }
        let bits = ty.bits();
        let sz = op_sz(ty);
        if bits >= 32 && matches!(op, BinaryOp::Imul | BinaryOp::Smulhi | BinaryOp::Umulhi) && self.mul_both_words(op, a, b, rd) {
            return Ok(());
        }
        if ty == Type::I32 && op == BinaryOp::Umulhi && self.umulhi32_const(a, b, rd, 0) {
            return Ok(());
        }
        match op {
            BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => {
                if op == BinaryOp::Band && matches!(bits, 32 | 64) && self.c.features.bmi2
                    && self.lower_bmi_and(inst, a, b, sz, rd)
                {
                    return Ok(());
                }
                if op == BinaryOp::Isub && bits >= 32 && self.bit_length(inst, a, b, rd).is_some() {
                    return Ok(());
                }
                if bits == 64 && matches!(op, BinaryOp::Iadd | BinaryOp::Isub) && self.deferred_scale_mul(a, inst).is_none() && self.deferred_scale_mul(b, inst).is_none() && self.add_with_carry(inst, op, a, b, rd) {
                    return Ok(());
                }
                if bits >= 32
                    && matches!(op, BinaryOp::Iadd | BinaryOp::Isub)
                    && self.deferred_scale_mul(a, inst).is_none()
                    && self.deferred_scale_mul(b, inst).is_none()
                    && self.bit_test_add_sub(inst, op, ty, a, b, rd)
                {
                    return Ok(());
                }
                let aop = match op {
                    BinaryOp::Iadd => AluOp::Add,
                    BinaryOp::Isub => AluOp::Sub,
                    BinaryOp::Band => AluOp::And,
                    BinaryOp::Bor => AluOp::Or,
                    _ => AluOp::Xor,
                };
                if op == BinaryOp::Bor
                    && ty == Type::I64
                    && let Some(mem) = self.halves_word(inst, a, b)
                {
                    self.emit(MInst::Load { op: load_op(ty), rd, mem });
                    return Ok(());
                }
                // A register BTS directly sets one dynamically selected bit.
                // Its index wraps modulo the operand width, exactly like IR ISHL.
                if op == BinaryOp::Bor && matches!(bits, 32 | 64) {
                    for (base, mask) in [(a, b), (b, a)] {
                        if let Some(d) = self.fusable(mask, inst)
                            && let InstData::Binary { op: BinaryOp::Ishl, args: [one, count] } = *self.f.inst(d)
                            && self.iconst(one) == Some(1)
                            && self.iconst(count).is_none()
                        {
                            self.fuse(d);
                            self.consume(one);
                            let count = self.shift_count(count, d, bits);
                            let rn = self.reg(base);
                            let rm = self.reg(count);
                            self.emit(MInst::Bts { sz, rd, rn, rm });
                            return Ok(());
                        }
                    }
                }
                if op == BinaryOp::Bor && bits >= 32 && self.double_shift(inst, rd, a, b) {
                    return Ok(());
                }
                if matches!(op, BinaryOp::Band | BinaryOp::Bxor) && self.lower_bmi1_bit_idiom(inst, op, ty, a, b, rd) {
                    return Ok(());
                }
                if op == BinaryOp::Band && self.lower_bmi2_bzhi(inst, ty, a, b, rd) {
                    return Ok(());
                }
                let (mut a, mut b) = (a, b);
                if aop.commutes() && self.iconst(a).is_some() && self.iconst(b).is_none() {
                    std::mem::swap(&mut a, &mut b);
                }
                if let Some(c) = self.iconst(b) {
                    // Algebraic identity ops surviving past late IR passes (e.g. `polyiv`):
                    // lower to a coalescible `Mov` instead of `add/sub/or/xor $0`
                    // (`wave16_upstream_licm_guard_polyiv_runroll.lean` T12, T14).
                    if c == 0
                        && matches!(op, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Bor | BinaryOp::Bxor)
                        && !self.c.fused[inst.index()]
                    {
                        self.consume(b);
                        let zext = ty == Type::I32 && !self.known_zext(a);
                        let rn = self.reg(a);
                        if zext {
                            // `known_zext` counts on a 32-bit result.
                            self.emit(MInst::Ext { signed: false, from: Sz::L, to: Sz::L, rd, rn });
                        } else {
                            self.emit(MInst::Mov { rd, rm: rn });
                        }
                        return Ok(());
                    }
                    // Single-bit 64-bit `or`/`and`/`xor` (bits 31..=63) and `add`/`sub`
                    // of `i64::MIN` (`1 << 63`): `bts`/`btr`/`btc r64, k` (5B, 1 insn,
                    // 0 extra regs) replaces 10B `movabs` + 3B ALU (13B)
                    // (`wave11_edit_fwd_memconst_and_bitmut.lean` §4, Theorems 15-22).
                    if ty == Type::I64
                        && self.imm(b).is_none()
                        && self.c.uses[b.index()] <= 3
                    {
                        let bit_op = match op {
                            BinaryOp::Bor if c.is_power_of_two() && c.trailing_zeros() >= 31 => {
                                Some((BitMutOp::Bts, c.trailing_zeros() as u8))
                            }
                            BinaryOp::Band if (!c).is_power_of_two() && (!c).trailing_zeros() >= 31 => {
                                Some((BitMutOp::Btr, (!c).trailing_zeros() as u8))
                            }
                            BinaryOp::Bxor if c.is_power_of_two() && c.trailing_zeros() >= 31 => {
                                Some((BitMutOp::Btc, c.trailing_zeros() as u8))
                            }
                            BinaryOp::Iadd | BinaryOp::Isub if c == (1u64 << 63) => {
                                Some((BitMutOp::Btc, 63))
                            }
                            _ => None,
                        };
                        if let Some((bop, bit)) = bit_op {
                            self.consume(b);
                            let rn = self.reg(a);
                            self.emit(MInst::BitMutImm { op: bop, rd, rn, bit });
                            return Ok(());
                        }
                    }
                    // A low mask wider than an immediate, `x & (2^n - 1)` for 32 < n < 63: `shl 64-n; shr 64-n`,
                    // One pair saves five bytes over movabs + and. For two masks, the register form is the
                    // same size (2 * 8 = 10 + 2 * 3), uses one fewer instruction, and replaces each pair's
                    // serial shift chain with an independent AND. Prefer it unless optimizing for size,
                    // where rematerialization and register pressure can favor the shift pairs.
                    // A constant with other uses is materialized anyway and stays an `and` (3 bytes).
                    // n = 63 keeps its form. The shifts set CF unlike `and`, so comparisons needing CF/OF keep their own flags.
                    // Uses are counted on the constant, through its `nonnull` / `trunc` aliases.
                    // When `x` is read again later in the block (the tag in its top bits), the shifts
                    // (which overwrite their register) need a copy of it first: `movabs t, mask; and t, x`
                    // is then one instruction fewer for two more bytes, and off the shift chain.
                    if op == BinaryOp::Band
                        && ty == Type::I64
                        && c > u32::MAX as u64
                        && c.leading_zeros() >= 2
                        && c & (c + 1) == 0
                        && self.const_root(b).is_some_and(|k| self.c.non_mask_uses[k.index()] == 0 && self.c.mask_uses[k.index()] <= if self.c.opt_size { 2 } else { 1 })
                    {
                        self.consume(b);
                        let rn = self.reg(a);
                        let t = self.new_int();
                        if !self.c.opt_size && self.c.uses[self.f.resolve(a).index()] > 1 && self.used_later_in_block(a, inst) {
                            self.emit(MInst::MovImm { sz: Sz::Q, rd: t, value: c });
                            self.emit(MInst::Alu { op: AluOp::And, sz: Sz::Q, flags: false, rd, rn: t, rm: rn });
                            return Ok(());
                        }
                        let amt = c.leading_zeros() as u8;
                        self.emit(MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: t, rn, amt });
                        self.emit(MInst::ShiftImm { op: ShOp::Shr, sz: Sz::Q, rd, rn: t, amt });
                        return Ok(());
                    }
                    // Zero-extending masks.
                    if op == BinaryOp::Band && matches!(c, 0xff | 0xffff | 0xffff_ffff) && c != ty.mask() {
                        self.consume(b);
                        if ty == Type::I64 && let Some(mem) = self.mem_operand(a, inst, Type::I64) {
                            let lop = match c {
                                0xff => LoadOp::U8,
                                0xffff => LoadOp::U16,
                                _ => LoadOp::U32,
                            };
                            self.emit(MInst::Load { op: lop, rd, mem });
                            return Ok(());
                        }
                        let rn = self.reg(a);
                        let from = Sz::from_bits(64 - c.leading_zeros());
                        self.emit(MInst::Ext { signed: false, from, to: Sz::L, rd, rn });
                        return Ok(());
                    }
                    let dword_mask = op == BinaryOp::Band && bits == 64 && c <= u64::from(u32::MAX);
                    if let Some(imm) = if dword_mask { Some(c as i32) } else { self.imm(b) } {
                        let sz = if dword_mask { Sz::L } else { sz };
                        self.consume(b);
                        if dword_mask && let Some(mem) = self.mem_operand(a, inst, Type::I64) {
                            let tmp = self.new_int();
                            self.emit(MInst::Load { op: LoadOp::U32, rd: tmp, mem });
                            self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd, rn: tmp, imm });
                            return Ok(());
                        }
                        // (y + (z << k)) ± disp, (z << 1..=3) ± disp, and (z * {2,3,4,5,8,9}) ± disp:
                        // fold into a single non-destructive `lea` (`wave6_perf_and_logic.lean` §4).
                        if matches!(op, BinaryOp::Iadd | BinaryOp::Isub)
                            && bits >= 32
                            && let Some(disp) = if op == BinaryOp::Isub { imm.checked_neg() } else { Some(imm) }
                            && let Some(d) = self.fusable(a, inst)
                        {
                            match *f.inst(d) {
                                InstData::Binary { op: BinaryOp::Iadd, args }
                                    if self.iconst(args[0]).is_none() && self.iconst(args[1]).is_none() =>
                                {
                                    self.fuse(d);
                                    let mem = self.add_amode(d, args[0], args[1], disp);
                                    self.emit(MInst::Lea { sz, rd, mem });
                                    return Ok(());
                                }
                                InstData::Binary { op: BinaryOp::Ishl, args }
                                    if self.iconst(args[0]).is_none()
                                        && let Some(k) = self.iconst(args[1])
                                        && (1..=3).contains(&k) =>
                                {
                                    self.fuse(d);
                                    self.consume(args[1]);
                                    let index = self.reg(args[0]);
                                    if k == 1 {
                                        self.emit(MInst::Lea {
                                            sz,
                                            rd,
                                            mem: AMode::Index { base: index, index, shift: 0, disp },
                                        });
                                    } else {
                                        self.emit(MInst::LeaIndex { sz, rd, index, shift: k as u8, disp });
                                    }
                                    return Ok(());
                                }
                                InstData::Binary { op: BinaryOp::Imul, args } => {
                                    let pair = match (self.iconst(args[0]), self.iconst(args[1])) {
                                        (None, Some(c)) => Some((args[0], args[1], c)),
                                        (Some(c), None) => Some((args[1], args[0], c)),
                                        _ => None,
                                    };
                                    if let Some((z, cv, c)) = pair && matches!(c, 2 | 3 | 4 | 5 | 8 | 9) {
                                        self.fuse(d);
                                        self.consume(cv);
                                        let index = self.reg(z);
                                        match c {
                                            2 => self.emit(MInst::Lea {
                                                sz,
                                                rd,
                                                mem: AMode::Index { base: index, index, shift: 0, disp },
                                            }),
                                            4 => self.emit(MInst::LeaIndex { sz, rd, index, shift: 2, disp }),
                                            8 => self.emit(MInst::LeaIndex { sz, rd, index, shift: 3, disp }),
                                            3 | 5 | 9 => {
                                                let shift = (c - 1).trailing_zeros() as u8;
                                                self.emit(MInst::Lea {
                                                    sz,
                                                    rd,
                                                    mem: AMode::Index { base: index, index, shift, disp },
                                                });
                                            }
                                            _ => unreachable!(),
                                        }
                                        return Ok(());
                                    }
                                }
                                _ => {}
                            }
                        }
                        let rn = self.reg(a);
                        if op == BinaryOp::Isub && imm != i32::MIN {
                            self.emit(MInst::AluImm { op: AluOp::Add, sz, flags: false, rd, rn, imm: imm.wrapping_neg() });
                        } else {
                            self.emit(MInst::AluImm { op: aop, sz, flags: false, rd, rn, imm });
                        }
                        return Ok(());
                    }
                }
                // x + (p <u q): the carry of `cmp p, q` (`adc x, 0`; for
                // `>=`, `sbb x, -1`).
                if op == BinaryOp::Iadd && bits >= 32 && self.deferred_scale_mul(a, inst).is_none() && self.deferred_scale_mul(b, inst).is_none() {
                    for (x, y) in [(a, b), (b, a)] {
                        if let Some(du) = self.fusable(y, inst)
                            && let InstData::Unary { op: UnaryOp::Uext, arg: c, .. } = *f.inst(du)
                            && let Some(dc) = self.fusable(c, du)
                            && f.resolve(x) != f.resolve(y)
                        {
                            if matches!(f.inst(dc), InstData::Select { .. }) && self.add_bounded_or(inst, x, du, dc, rd).is_some() {
                                return Ok(());
                            }
                            let InstData::Icmp { cc, args } = *f.inst(dc) else { continue };
                            if self.ty(args[0]).bits() > 64 {
                                continue;
                            }
                            let (p, q, lt) = match cc {
                                IntCC::Ult => (args[0], args[1], true),
                                IntCC::Ugt => (args[1], args[0], true),
                                IntCC::Uge => (args[0], args[1], false),
                                IntCC::Ule => (args[1], args[0], false),
                                _ => break,
                            };
                            // `emit_icmp` would swap a constant to the right,
                            // and reads the sign flag instead of the carry
                            // for a bound next to the sign bit.
                            if self.iconst(p).is_some() || self.sign_bit_test(if lt { IntCC::Ult } else { IntCC::Uge }, q).is_some() {
                                break;
                            }
                            self.fuse(du);
                            self.fuse(dc);
                            let rn = self.reg(x);
                            // Do not let emit_icmp fold a load by swapping the
                            // operands or narrow/rewrite the comparison: ADC/SBB
                            // needs the carry from p - q directly.
                            let got = self.emit_icmp_ex(if lt { IntCC::Ult } else { IntCC::Uge }, p, q, None, inst, true);
                            debug_assert!(got == if lt { Cc::B } else { Cc::Ae });
                            let (aop, imm) = if lt { (AluOp::Adc, 0) } else { (AluOp::Sbb, -1) };
                            self.emit(MInst::AluImm { op: aop, sz, flags: false, rd, rn, imm });
                            return Ok(());
                        }
                    }
                }
                // A conditional stride can be selected in parallel with a min/max
                // using the same flags. The LEA does not have to wait for SETcc.
                if op == BinaryOp::Iadd && bits == 64 {
                    for (base, scaled) in [(a, b), (b, a)] {
                        if let Some((di, index, scale, shift, true)) = self.scaled_index(scaled, inst)
                            && let Some(ext) = self.fusable(index, di)
                            && let InstData::Unary { op: UnaryOp::Uext, arg: cond, .. } = *f.inst(ext)
                            && let Some(cmp) = f.value_inst(f.resolve(cond))
                            && let InstData::Icmp { args, .. } = *f.inst(cmp)
                            && self.ty(args[0]).bits() <= 64
                            && self.c.inst_block[cmp.index()] == self.cur_block
                            && self.deferred_scale_mul(base, inst).is_none()
                        {
                            self.fuse(di);
                            self.fuse(ext);
                            self.consume(scale);
                            let rm = self.reg(base);
                            let rn = self.new_int();
                            self.emit(MInst::Lea { sz, rd: rn, mem: AMode::Base { base: rm, disp: 1 << shift } });
                            let cc = self.lower_cond(cond, inst);
                            self.emit(MInst::Cmov { sz, cc, rd, rn, rm });
                            return Ok(());
                        }
                    }
                }
                if op == BinaryOp::Iadd && bits >= 32 && let Some(mem) = self.scaled_add(inst, a, b, 0) {
                    self.emit(MInst::Lea { sz, rd, mem });
                    return Ok(());
                }
                // Memory operand (the register operand is evaluated first).
                if bits >= 32 {
                    for (x, y) in [(a, b), (b, a)] {
                        if (x == a || aop.commutes())
                            && f.resolve(x) != f.resolve(y)
                            && self.fusable(y, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty))
                        {
                            let rn = self.reg(x);
                            let mem = self.mem_operand(y, inst, ty).unwrap();
                            self.emit(MInst::AluMem { op: aop, sz, rd, rn, mem });
                            return Ok(());
                        }
                    }
                }
                // `x + stack address`: one `lea disp(%rsp, x)` instead of
                // materializing the slot address and adding. Memory accesses
                // already spell this address as a slot SIB; a value add (a
                // pointer kept, passed on, or the base of a further indexed
                // access) is the one place that address reached a register.
                if op == BinaryOp::Iadd
                    && bits == 64
                    && (self.frame_slot(a, 0).is_some() || self.frame_slot(b, 0).is_some())
                {
                    let mem = self.indexed_amode(a, b, 0, 0);
                    self.emit(MInst::Lea { sz, rd, mem });
                    return Ok(());
                }
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Alu { op: aop, sz, flags: false, rd, rn, rm });
            }
            BinaryOp::Imul => {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(c) = self.iconst(y) {
                        if c == 1 {
                            self.consume(y);
                            let rn = self.reg(x);
                            self.emit(MInst::Mov { rd, rm: rn });
                            return Ok(());
                        }
                        if c.is_power_of_two() {
                            self.consume(y);
                            let rn = self.reg(x);
                            self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn, amt: c.trailing_zeros() as u8 });
                            return Ok(());
                        }
                        if matches!(c, 3 | 5 | 9) && bits >= 32 {
                            self.consume(y);
                            let rn = self.reg(x);
                            let shift = (c - 1).trailing_zeros() as u8;
                            self.emit(MInst::Lea { sz, rd, mem: AMode::Index { base: rn, index: rn, shift, disp: 0 } });
                            return Ok(());
                        }
                        if bits >= 32 && c > 0 {
                            let tz = c.trailing_zeros();
                            let odd = c >> tz;
                            if (1..=3).contains(&tz) && matches!(odd, 3 | 5 | 9) {
                                self.consume(y);
                                let rn = self.reg(x);
                                let m_shift = (odd - 1).trailing_zeros() as u8;
                                if bits == 64
                                    && self.c.non_scale_uses[f.first_result(inst).index()] == 0
                                    && !self.c.fused[inst.index()]
                                    && self.c.hoist_to[inst.index()] == NONE
                                {
                                    self.emit(MInst::Lea { sz, rd, mem: AMode::Index { base: rn, index: rn, shift: m_shift, disp: 0 } });
                                    return Ok(());
                                }
                                let tmp = self.new_int();
                                self.emit(MInst::Lea { sz, rd: tmp, mem: AMode::Index { base: rn, index: rn, shift: m_shift, disp: 0 } });
                                self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn: tmp, amt: tz as u8 });
                                return Ok(());
                            }
                        }
                        if let Some(imm) = self.imm(y) {
                            self.consume(y);
                            if bits >= 32 && let Some(mem) = self.mem_operand(x, inst, ty) {
                                self.emit(MInst::ImulMemImm { sz, rd, mem, imm });
                                return Ok(());
                            }
                            let rn = self.reg(x);
                            self.emit(MInst::AluImm { op: AluOp::Imul, sz, flags: false, rd, rn, imm });
                            return Ok(());
                        }
                    }
                }
                if bits >= 32 {
                    for (x, y) in [(a, b), (b, a)] {
                        if self.fusable(y, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty)) {
                            let rn = self.reg(x);
                            let mem = self.mem_operand(y, inst, ty).unwrap();
                            self.emit(MInst::AluMem { op: AluOp::Imul, sz, rd, rn, mem });
                            return Ok(());
                        }
                    }
                }
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Alu { op: AluOp::Imul, sz, flags: false, rd, rn, rm });
            }
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                let count = self.shift_count(b, inst, bits);
                if ty == Type::I32 && op == BinaryOp::Ushr
                    && let Some(n) = self.iconst(count)
                    && let Some(mul) = self.fusable(a, inst)
                    && let InstData::Binary { op: BinaryOp::Umulhi, args: [x, y] } = *f.inst(mul)
                    && self.mul_partner(BinaryOp::Umulhi, x, y).is_none()
                    && self.umulhi32_const(x, y, rd, (n % 32) as u8)
                {
                    self.fuse(mul);
                    self.consume(count);
                    return Ok(());
                }
                let rn = self.reg(a);
                if let Some(k) = self.iconst(count) {
                    self.consume(count);
                    // A truncated, in-range slice cannot observe bits
                    // rotated in from the low end. The native emitter can
                    // choose RORX when the input register stays live.
                    let sh = if op == BinaryOp::Ushr && self.c.rotate_truncated.contains(f.first_result(inst).index()) {
                        BinaryOp::Rotr
                    } else {
                        op
                    };
                    self.shift_imm(sh, ty, rd, rn, (k % u64::from(bits)) as u8);
                } else {
                    let rm = self.reg(count);
                    self.binary_rrr(op, ty, rd, rn, rm)?;
                }
            }
            BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv => {
                let comm = matches!(op, BinaryOp::Fadd | BinaryOp::Fmul)
                    && (self.decls.commute_float_nans
                        || ((self.fprop(a) | self.fprop(b)) & F_NON_NAN) != 0
                        || self.is_known_non_nan_scalar(a)
                        || self.is_known_non_nan_scalar(b));
                if ty == Type::F16 {
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    let pa = self.promote_f16(rn);
                    let pb = self.promote_f16(rm);
                    let t = self.new_float();
                    let o = match op {
                        BinaryOp::Fadd => sse::ADDSS,
                        BinaryOp::Fsub => sse::SUBSS,
                        BinaryOp::Fmul => sse::MULSS,
                        _ => sse::DIVSS,
                    };
                    self.emit(MInst::VAlu { op: o, comm, rd: t, rn: pa, rm: pb });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let s = ty == Type::F32;
                    let o = match op {
                        BinaryOp::Fadd => if s { sse::ADDSS } else { sse::ADDSD },
                        BinaryOp::Fsub => if s { sse::SUBSS } else { sse::SUBSD },
                        BinaryOp::Fmul => if s { sse::MULSS } else { sse::MULSD },
                        _ => if s { sse::DIVSS } else { sse::DIVSD },
                    };
                    // Fold nonzero scalar `FConst` directly into a RIP-relative
                    // literal-pool memory operand (scalar SSE2 ops have no
                    // alignment requirement).
                    if let Some((bits, size)) = self.fconst_bits(b).filter(|&(bits, _)| bits != 0) {
                        self.consume(b);
                        let rn = self.reg(a);
                        self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                        return Ok(());
                    }
                    if comm && let Some((bits, size)) = self.fconst_bits(a).filter(|&(bits, _)| bits != 0) {
                        self.consume(a);
                        let rn = self.reg(b);
                        self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                        return Ok(());
                    }
                    let pairs: &[(Value, Value)] = if comm { &[(a, b), (b, a)] } else { &[(a, b)] };
                    for &(reg_v, mem_v) in pairs {
                        if f.resolve(reg_v) != f.resolve(mem_v)
                            && self.fusable(mem_v, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty))
                        {
                            let rn = self.reg(reg_v);
                            let mem = self.mem_operand(mem_v, inst, ty).unwrap();
                            self.emit(MInst::VAluMem { op: o, rd, rn, mem });
                            return Ok(());
                        }
                    }
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    self.emit(MInst::VAlu { op: o, comm, rd, rn, rm });
                }
            }
            BinaryOp::Fmin | BinaryOp::Fmax => {
                let max = op == BinaryOp::Fmax;
                let (pa, pb) = (self.fprop(a), self.fprop(b));
                let safe_rhs = |pl: u8, pr: u8| {
                    if max {
                        (pr & F_NON_NAN) != 0 && ((pr & F_NOT_NEG_ZERO) != 0 || (pl & F_NOT_POS_ZERO) != 0)
                    } else {
                        (pr & F_NON_NAN) != 0 && ((pr & F_NOT_POS_ZERO) != 0 || (pl & F_NOT_NEG_ZERO) != 0)
                    }
                };
                let (mut ab, mut ba) = (safe_rhs(pa, pb), safe_rhs(pb, pa));
                // Without an order of the zeros, only a NaN `rhs` is unsafe.
                // An exact form comes first: `compute_fprop` relies on it.
                if !ab && !ba && self.decls.unordered_float_zeros {
                    (ab, ba) = (pb & F_NON_NAN != 0, pa & F_NON_NAN != 0);
                }
                if ab || ba {
                    let (lhs, rhs) = if ab { (a, b) } else { (b, a) };
                    let comm = ab && ba;
                    if ty == Type::F16 {
                        let rn = self.reg(lhs);
                        let rm = self.reg(rhs);
                        let la = self.promote_f16(rn);
                        let lb = self.promote_f16(rm);
                        let t = self.new_float();
                        let o = if max { sse::MAXSS } else { sse::MINSS };
                        self.emit(MInst::VAlu { op: o, comm, rd: t, rn: la, rm: lb });
                        self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                    } else {
                        let o = match (ty == Type::F32, max) {
                            (true, false) => sse::MINSS,
                            (true, true) => sse::MAXSS,
                            (false, false) => sse::MINSD,
                            (false, true) => sse::MAXSD,
                        };
                        let pairs: &[(Value, Value)] = if comm { &[(lhs, rhs), (rhs, lhs)] } else { &[(lhs, rhs)] };
                        for &(reg_v, mem_v) in pairs {
                            if let Some((bits, size)) = self.fconst_bits(mem_v).filter(|&(bits, _)| bits != 0) {
                                self.consume(mem_v);
                                let rn = self.reg(reg_v);
                                self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                                return Ok(());
                            }
                        }
                        for &(reg_v, mem_v) in pairs {
                            if f.resolve(reg_v) != f.resolve(mem_v)
                                && self.fusable(mem_v, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty))
                            {
                                let rn = self.reg(reg_v);
                                let mem = self.mem_operand(mem_v, inst, ty).unwrap();
                                self.emit(MInst::VAluMem { op: o, rd, rn, mem });
                                return Ok(());
                            }
                        }
                        let rn = self.reg(lhs);
                        let rm = self.reg(rhs);
                        self.emit(MInst::VAlu { op: o, comm, rd, rn, rm });
                    }
                } else {
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    self.binary_rrr(op, ty, rd, rn, rm)?;
                }
            }
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem => {
                let signed = matches!(op, BinaryOp::Sdiv | BinaryOp::Srem);
                let is_div = matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv);
                let partner_op = match op {
                    BinaryOp::Sdiv => BinaryOp::Srem,
                    BinaryOp::Srem => BinaryOp::Sdiv,
                    BinaryOp::Udiv => BinaryOp::Urem,
                    BinaryOp::Urem => BinaryOp::Udiv,
                    _ => unreachable!(),
                };
                // Fuse an adjacent same-operand div/rem pair in the same block
                // into one hardware `div`/`idiv` (quotient in RAX, rem in RDX).
                let mut partner: Option<Inst> = None;
                let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
                let (ra, rb) = (f.resolve(a), f.resolve(b));
                for &pi in preceding.iter().rev() {
                    if self.c.fused[pi.index()] {
                        continue;
                    }
                    let d = f.inst(pi);
                    if let InstData::Binary { op: pop, args: [pa, pb] } = *d
                        && pop == partner_op
                        && f.resolve(pa) == ra
                        && f.resolve(pb) == rb
                    {
                        partner = Some(pi);
                        break;
                    }
                    if !d.is_pure() {
                        break;
                    }
                }
                let partner_rd = partner.and_then(|pi| {
                    let pr = f.first_result(pi);
                    if self.c.uses[pr.index()] == 0 {
                        return None;
                    }
                    // Ensure `pr` is not read between `pi` and `inst`, since we
                    // emit the fused division at `inst`.
                    let ppos = preceding.iter().position(|&x| x == pi)?;
                    let mut used_between = false;
                    for &mid in &preceding[ppos + 1..] {
                        if self.c.fused[mid.index()] {
                            continue;
                        }
                        f.for_each_arg(mid, |v| used_between |= f.resolve(v) == pr);
                        if used_between {
                            return None;
                        }
                    }
                    self.c.fused[pi.index()] = true;
                    self.consume(a);
                    self.consume(b);
                    Some(self.vreg(pr))
                });
                let rn = self.reg(a);
                let rm = self.reg(b);
                let ext = |me: &mut Self, r: Reg| -> Reg {
                    if bits >= 32 {
                        return r;
                    }
                    let t = me.new_int();
                    me.emit(MInst::Ext { signed, from: nat_sz(ty), to: Sz::L, rd: t, rn: r });
                    t
                };
                let (x, y) = (ext(self, rn), ext(self, rm));
                self.emit(MInst::Mov { rd: rr(RAX), rm: x });
                if signed {
                    self.emit(MInst::Cqo { sz });
                } else {
                    self.emit(MInst::MovImm { sz: Sz::L, rd: rr(RDX), value: 0 });
                }
                self.emit(MInst::Div { signed, sz, rm: y });
                let (res, other) = if is_div { (RAX, RDX) } else { (RDX, RAX) };
                self.emit(MInst::Mov { rd, rm: rr(res) });
                if let Some(prd) = partner_rd {
                    self.emit(MInst::Mov { rd: prd, rm: rr(other) });
                }
            }
            _ => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.binary_rrr(op, ty, rd, rn, rm)?;
            }
        }
        Ok(())
    }

    /// Compute the full unsigned product without tying up RAX and RDX.
    /// The low 64 bits of signed and unsigned multiplication agree, but
    /// imul sign-extends imm32, so larger constants need a 32-bit move.
    fn umulhi32_const(&mut self, a: Value, b: Value, rd: Reg, shift: u8) -> bool {
        for (x, y) in [(a, b), (b, a)] {
            let Some(k) = self.iconst(y) else { continue };
            let rn = self.ext64(x, false);
            let product = self.new_int();
            self.consume(y);
            if let Ok(imm) = i32::try_from(k) {
                self.emit(MInst::AluImm { op: AluOp::Imul, sz: Sz::Q, flags: false, rd: product, rn, imm });
            } else {
                let rm = self.load_const(Sz::L, k);
                self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::Q, flags: false, rd: product, rn, rm });
            }
            self.emit(MInst::ShiftImm { op: ShOp::Shr, sz: Sz::Q, rd, rn: product, amt: 32 + shift });
            return true;
        }
        false
    }

    /// BMI1 bit-manipulation idioms (gated on `features.bmi1`):
    /// * `x & (x - 1)` / `x & (x + -1)` -> `blsr rd, x` (8/16/32/64-bit)
    /// * `x & -x` / `x & (0 - x)` -> `blsi rd, x` (8/16/32/64-bit)
    /// * `x ^ (x - 1)` / `x ^ (x + -1)` -> `blsmsk rd, x` (32/64-bit only)
    /// * `~a & b` / `b & ~a` / `(a ^ -1) & b` -> `andn rd, a, b` (8/16/32/64-bit)
    ///
    /// Wave 25.3 (`wave25_regalloc_store_bmi1.lean` T18–T24): `blsr`/`blsi`/`andn`
    /// are exact modulo `2^W` on `i8`/`i16` when run at 32-bit `Sz::L`, provided
    /// neither `Band` operand is an `iconst` (so `known_zext` on constant-masked
    /// narrow `Band` in `lower.rs` is preserved). Narrow `blsmsk` stays disabled
    /// because at `x == 0` it produces `0xFFFF_FFFF`, breaking upper-bit
    /// cleanliness even on clean inputs (T24).
    fn lower_bmi1_bit_idiom(&mut self, inst: Inst, op: BinaryOp, ty: Type, a: Value, b: Value, rd: Reg) -> bool {
        if !self.c.features.bmi1 {
            return false;
        }
        if ty.bits() < 32
            && (op != BinaryOp::Band
                || !matches!(ty, Type::I8 | Type::I16)
                || self.iconst(a).is_some()
                || self.iconst(b).is_some())
        {
            return false;
        }
        let sz = op_sz(ty);
        let f = self.f;
        let mask = ty.mask();
        let is_minus_one = |c: u64| (c & mask) == mask;

        // `blsr` (`x & (x - 1)`) and `blsmsk` (`x ^ (x - 1)`), including `x + (-1)` form.
        for (x, y) in [(a, b), (b, a)] {
            if let Some(d) = self.fusable(y, inst) {
                let matched = match *f.inst(d) {
                    InstData::Binary { op: BinaryOp::Isub, args: [p, q] }
                        if f.resolve(p) == f.resolve(x) && self.iconst(q) == Some(1) =>
                    {
                        Some((p, q))
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [u0, u1] } => {
                        if f.resolve(u0) == f.resolve(x) && self.iconst(u1).is_some_and(is_minus_one) {
                            Some((u0, u1))
                        } else if f.resolve(u1) == f.resolve(x) && self.iconst(u0).is_some_and(is_minus_one) {
                            Some((u1, u0))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((p, q)) = matched {
                    self.fuse(d);
                    self.consume(p);
                    self.consume(q);
                    let rn = self.reg(x);
                    let bop = if op == BinaryOp::Band { BmiUnOp::Blsr } else { BmiUnOp::Blsmsk };
                    self.emit(MInst::BmiUn { op: bop, sz, rd, rn });
                    return true;
                }
            }
        }

        if op != BinaryOp::Band {
            return false;
        }

        // `blsi`: `x & -x` or `x & (0 - x)`.
        for (x, y) in [(a, b), (b, a)] {
            if let Some(d) = self.fusable(y, inst) {
                match *f.inst(d) {
                    InstData::Unary { op: UnaryOp::Ineg, arg: p, .. } if f.resolve(p) == f.resolve(x) => {
                        self.fuse(d);
                        self.consume(p);
                        let rn = self.reg(x);
                        self.emit(MInst::BmiUn { op: BmiUnOp::Blsi, sz, rd, rn });
                        return true;
                    }
                    InstData::Binary { op: BinaryOp::Isub, args: [z, p] }
                        if self.iconst(z) == Some(0) && f.resolve(p) == f.resolve(x) =>
                    {
                        self.fuse(d);
                        self.consume(z);
                        self.consume(p);
                        let rn = self.reg(x);
                        self.emit(MInst::BmiUn { op: BmiUnOp::Blsi, sz, rd, rn });
                        return true;
                    }
                    _ => {}
                }
            }
        }

        // `andn`: `~x & other`, `other & ~x`, or `(x ^ -1) & other`.
        for (inv_val, other) in [(a, b), (b, a)] {
            if let Some(d) = self.fusable(inv_val, inst) {
                match *f.inst(d) {
                    InstData::Unary { op: UnaryOp::Bnot, arg: x, .. } => {
                        self.fuse(d);
                        let rn = self.reg(x);
                        let rm = self.reg(other);
                        self.emit(MInst::Bmi { op: BmiOp::Andn, sz, rd, rn, rm });
                        return true;
                    }
                    InstData::Binary { op: BinaryOp::Bxor, args: [u0, u1] } => {
                        let pair = if self.iconst(u1).is_some_and(is_minus_one) {
                            Some((u0, u1))
                        } else if self.iconst(u0).is_some_and(is_minus_one) {
                            Some((u1, u0))
                        } else {
                            None
                        };
                        if let Some((x, m)) = pair {
                            self.fuse(d);
                            self.consume(m);
                            let rn = self.reg(x);
                            let rm = self.reg(other);
                            self.emit(MInst::Bmi { op: BmiOp::Andn, sz, rd, rn, rm });
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }

        false
    }

    /// True if the unsigned value of `v` (hence its low 8 bits `v[7:0]`) is
    /// statically proven `< bound` (`bound <= 64`).
    fn known_lt_u8(&self, v: Value, bound: u64) -> bool {
        let f = self.f;
        let v = f.resolve(v);
        let ty = self.ty(v);
        let Some(d) = f.value_inst(v) else { return false };
        match *f.inst(d) {
            InstData::Binary { op: BinaryOp::Band, args: [x, y] } => {
                let m = ty.mask();
                self.iconst(x).is_some_and(|c| (c & m) < bound)
                    || self.iconst(y).is_some_and(|c| (c & m) < bound)
            }
            InstData::Binary { op: BinaryOp::Ushr, args: [_, s] } => {
                self.iconst(s).is_some_and(|k| {
                    let sh = k % u64::from(ty.bits());
                    (ty.mask() >> sh) < bound
                })
            }
            InstData::Unary { op: UnaryOp::Uext, arg, .. } => self.known_lt_u8(arg, bound),
            _ => false,
        }
    }

    /// Wave 19.2: BMI2 `bzhi` lowering for `x & ((1 << n) - 1)` (32/64-bit,
    /// gated on `features.bmi2`, proved in `wave19_edge_hoist_bzhi_xmm_eq.lean`
    /// §2 T9–T16):
    /// - When `n` is proven `< bits` (`T9`, `T11`): emits 1-instruction `bzhi rd, x, n`.
    /// - Otherwise (`T10`, `T12`, avoiding the `n >= bits` divergence `T15`–`T16`):
    ///   masks `n & (bits - 1)` first (`and $(bits-1), tmp; bzhi rd, x, tmp`),
    ///   saving 2 instructions and eliminating the live `$1` GPR vs `mov 1; shlx; dec; and`.
    fn lower_bmi2_bzhi(&mut self, inst: Inst, ty: Type, a: Value, b: Value, rd: Reg) -> bool {
        if !self.c.features.bmi2 || ty.bits() < 32 {
            return false;
        }
        let bits = ty.bits();
        let sz = op_sz(ty);
        let mask = ty.mask();
        let f = self.f;
        let is_minus_one = |c: u64| (c & mask) == mask;

        for (x, m) in [(a, b), (b, a)] {
            let Some(d_sub) = self.fusable(m, inst) else { continue };
            let sub_match = match *f.inst(d_sub) {
                InstData::Binary { op: BinaryOp::Isub, args: [sh, one] } if self.iconst(one) == Some(1) => {
                    Some((sh, one))
                }
                InstData::Binary { op: BinaryOp::Iadd, args: [u0, u1] } => {
                    if self.iconst(u1).is_some_and(is_minus_one) {
                        Some((u0, u1))
                    } else if self.iconst(u0).is_some_and(is_minus_one) {
                        Some((u1, u0))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let Some((sh, one_sub)) = sub_match else { continue };
            let Some(d_shl) = self.fusable(sh, d_sub) else { continue };
            let InstData::Binary { op: BinaryOp::Ishl, args: [one_shl, cnt] } = *f.inst(d_shl) else {
                continue;
            };
            if self.iconst(one_shl) != Some(1) || self.iconst(cnt).is_some() {
                continue;
            }
            self.fuse(d_sub);
            self.fuse(d_shl);
            self.consume(one_sub);
            self.consume(one_shl);
            let rx = self.reg(x);
            let rc = self.reg(cnt);
            let idx = if self.known_lt_u8(cnt, u64::from(bits)) {
                rc
            } else {
                let masked = self.new_int();
                self.emit(MInst::AluImm {
                    op: AluOp::And,
                    sz: Sz::L,
                    flags: false,
                    rd: masked,
                    rn: rc,
                    imm: (bits - 1) as i32,
                });
                masked
            };
            self.emit(MInst::Bmi { op: BmiOp::Bzhi, sz, rd, rn: rx, rm: idx });
            return true;
        }
        false
    }

    /// Both words of a product from one `mul`/`imul` (or BMI2 `mulx` for unsigned):
    /// this multiply and one of the same two operands just before it in the block,
    /// one the low word (`imul`) and the other the high word (`umulhi`/`smulhi`), as
    /// i128 legalization leaves them. The one-operand form writes the low
    /// word to RAX and the high word to RDX, and the low word is the same
    /// signed or unsigned.
    fn mul_both_words(&mut self, op: BinaryOp, a: Value, b: Value, rd: Reg) -> bool {
        let Some((pi, pop)) = self.mul_partner(op, a, b) else { return false };
        let low = op == BinaryOp::Imul;
        let pr = self.f.first_result(pi);
        let prd = self.vreg(pr);
        self.c.fused[pi.index()] = true;
        self.consume(a);
        self.consume(b);
        let high_op = if low { pop } else { op };
        let (lo, hi) = if low { (rd, prd) } else { (prd, rd) };
        let rn = self.reg(a);
        let rm = self.reg(b);
        if high_op == BinaryOp::Umulhi && self.c.features.bmi2 {
            self.emit(MInst::Mov { rd: rr(RDX), rm: rn });
            self.emit(MInst::Mulx { sz: op_sz(self.ty(a)), hi, lo: Some(lo), rm });
        } else {
            self.emit(MInst::Mov { rd: rr(RAX), rm: rn });
            self.emit(MInst::Mul1 { signed: high_op == BinaryOp::Smulhi, sz: op_sz(self.ty(a)), rm });
            self.emit(MInst::Mov { rd: lo, rm: rr(RAX) });
            self.emit(MInst::Mov { rd: hi, rm: rr(RDX) });
        }
        true
    }

    fn mul_partner(&self, op: BinaryOp, a: Value, b: Value) -> Option<(Inst, BinaryOp)> {
        /// Instructions before this one that are searched for its partner.
        const WINDOW: usize = 8;
        let f = self.f;
        let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
        let (ra, rb) = (f.resolve(a), f.resolve(b));
        let low = op == BinaryOp::Imul;
        let mut found = None;
        for (at, &pi) in preceding.iter().enumerate().rev().take(WINDOW) {
            let d = f.inst(pi);
            if !d.is_pure() {
                break;
            }
            if self.c.fused[pi.index()] || self.c.hoist_to[pi.index()] != NONE {
                continue;
            }
            if let InstData::Binary { op: pop, args: [pa, pb] } = *d
                && (if low { matches!(pop, BinaryOp::Smulhi | BinaryOp::Umulhi) } else { pop == BinaryOp::Imul })
                && ((f.resolve(pa), f.resolve(pb)) == (ra, rb) || (f.resolve(pa), f.resolve(pb)) == (rb, ra))
            {
                found = Some((at, pi, pop));
                break;
            }
        }
        let (at, pi, pop) = found?;
        let pr = f.first_result(pi);
        if self.c.uses[pr.index()] == 0 {
            return None;
        }
        // The partner is computed here, at this multiply: nothing in between may
        // read it, fused instructions included. When this multiply is sunk into
        // a jump (`cur_pos` is the jump), the jump arguments sunk ahead of it are
        // fused and emitted before it.
        let mut read = false;
        for &mid in &preceding[at + 1..] {
            f.for_each_arg(mid, |v| read |= f.resolve(v) == pr);
        }
        if read {
            return None;
        }
        Some((pi, pop))
    }

    /// Combine complementary constant shifts, or the zero-count-safe
    /// variable carry from i128 legalization, into one SHLD/SHRD.
    fn double_shift(&mut self, user: Inst, rd: Reg, a: Value, b: Value) -> bool {
        let f = self.f;
        let bits = u64::from(self.ty(a).bits());
        for (word, carry) in [(a, b), (b, a)] {
            let (Some(w), Some(c)) = (self.fusable(word, user), self.fusable(carry, user)) else { continue };
            let InstData::Binary { op, args: [x, n] } = *f.inst(w) else { continue };
            let InstData::Binary { op: cross, args: [mut y, m] } = *f.inst(c) else { continue };
            if !matches!((op, cross), (BinaryOp::Ishl, BinaryOp::Ushr) | (BinaryOp::Ushr, BinaryOp::Ishl)) { continue; }
            let amt = if let (Some(k), Some(j)) = (self.iconst(n), self.iconst(m)) {
                if k % bits + j % bits != bits { continue; }
                self.consume(n);
                Some((k % bits) as u8)
            } else {
                // (x << n) | ((y >> 1) >> !n), and its right-shift mirror.
                // At n % bits == 0 the carry is zero, as required by x86.
                let Some(&InstData::Unary { op: UnaryOp::Bnot, arg, .. }) = f.value_inst_data(f.resolve(m)) else { continue };
                if f.resolve(arg) != f.resolve(n) { continue; }
                let Some(first) = self.fusable(y, c) else { continue };
                let InstData::Binary { op: first_op, args: [src, one] } = *f.inst(first) else { continue };
                if first_op != cross || self.iconst(one) != Some(1) { continue; }
                self.fuse(first);
                self.consume(one);
                y = src;
                None
            };
            self.fuse(w);
            self.fuse(c);
            self.consume(m);
            let rn = self.reg(x);
            let rm = self.reg(y);
            if amt.is_none() {
                let count = self.reg(n);
                self.emit(MInst::Mov { rd: rr(RCX), rm: count });
            }
            self.emit(MInst::DoubleShift { left: op == BinaryOp::Ishl, sz: op_sz(self.ty(a)), rd, rn, rm, amt });
            return true;
        }
        false
    }

    /// x86 and the narrow-shift expansion below only observe the low
    /// log2(width) bits. Strip single-use masks and extensions preserving them.
    pub(super) fn shift_count(&mut self, mut count: Value, mut user: Inst, bits: u32) -> Value {
        let needed = u64::from(bits - 1);
        while let Some(d) = self.fusable(count, user) {
            count = match *self.f.inst(d) {
                InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, arg, .. } => arg,
                InstData::Binary { op: BinaryOp::Band, args: [a, b] } => {
                    let (src, mask) = if self.iconst(a).is_some() { (b, a) } else { (a, b) };
                    if !self.iconst(mask).is_some_and(|k| k & needed == needed) { break; }
                    self.consume(mask);
                    src
                }
                _ => break,
            };
            self.fuse(d);
            user = d;
        }
        count
    }

    /// The legalized high word is (a +/- b) +/- uext(carry), with the
    /// unsigned low-word overflow operation in the same block. Keep CF in
    /// flags from ADD/SUB to ADC/SBB. The low result may still be live.
    fn add_with_carry(&mut self, inst: Inst, op: BinaryOp, a: Value, b: Value, rd: Reg) -> bool {
        let f = self.f;
        let add = op == BinaryOp::Iadd;
        for (base, carry) in [(a, b), (b, a)] {
            if !add && carry != b { break; }
            let Some(ext) = self.fusable(carry, inst) else { continue };
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.inst(ext) else { continue };
            let flag = f.resolve(arg);
            let ValueDef::Result(low, 1) = f.value_def(flag) else { continue };
            let InstData::Overflow { op: low_op @ (OverflowOp::Uadd | OverflowOp::Usub), args } = *f.inst(low) else { continue };
            if self.c.uses[flag.index()] != 1 || self.c.fused[low.index()] { continue; }
            let high = self.fusable(base, inst).and_then(|i| match *f.inst(i) {
                InstData::Binary { op: high_op, args }
                    if high_op == op
                        && self.deferred_scale_mul(args[0], i).is_none()
                        && self.deferred_scale_mul(args[1], i).is_none() =>
                {
                    Some((i, args))
                }
                _ => None,
            });
            // Sinking the low operation past a use of its value would break
            // SSA. Only the instructions replaced here and constants may lie
            // between it and the new carry reader.
            let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
            let previous = preceding.iter().rev().find(|&&i| {
                i != ext && high.is_none_or(|(h, _)| h != i) && !matches!(f.inst(i), InstData::Iconst { .. })
            });
            if previous != Some(&low) { continue; }

            self.fuse(ext);
            self.c.fused[low.index()] = true;
            self.c.uses[flag.index()] = 0;
            let (rn, rhs) = if let Some((i, [mut x, mut y])) = high {
                self.fuse(i);
                if add && self.imm(x).is_some() { std::mem::swap(&mut x, &mut y); }
                (self.reg(x), Some(y))
            } else {
                (self.reg(base), None)
            };
            let op = if add { AluOp::Adc } else { AluOp::Sbb };
            let high_imm = |imm| MInst::AluImm { op, sz: Sz::Q, flags: false, rd, rn, imm };
            let reader = if let Some(y) = rhs {
                if let Some(imm) = self.imm(y) {
                    self.consume(y);
                    high_imm(imm)
                } else {
                    MInst::Alu { op, sz: Sz::Q, flags: false, rd, rn, rm: self.reg(y) }
                }
            } else {
                high_imm(0)
            };
            self.emit_overflow(low, low_op, args[0], args[1]);
            self.emit(reader);
            return true;
        }
        false
    }

    /// Wave 20.2: Lowers `x + ((bits >> k) & 1)` -> `bt bits, k; adc $0, x` and
    /// `x - ((bits >> k) & 1)` -> `bt bits, k; sbb $0, x` (for 32/64-bit `x` and
    /// 32/64-bit `bits`, across `Ushr`/`Sshr`, optional single-use `Trunc`/`Uext`
    /// above or below `& 1`, and constant `BtImm` or runtime `Bt`), eliminating
    /// a temporary GPR and shrinking 3 instructions (12B) to 2 instructions (7B)
    /// (`wave20_bt_adc_bmi2_loadext.lean` §2 T5–T15).
    fn bit_test_add_sub(&mut self, inst: Inst, op: BinaryOp, ty: Type, a: Value, b: Value, rd: Reg) -> bool {
        let f = self.f;
        let add = op == BinaryOp::Iadd;
        let sz = op_sz(ty);

        for (x, bit_val) in [(a, b), (b, a)] {
            if !add && bit_val != b {
                break;
            }
            // Optional outer single-use `Trunc` or `Uext` wrapping `Band(_, 1)`.
            let mut outer_cast: Option<Inst> = None;
            let mut cur_val = bit_val;
            let mut cur_user = inst;
            if let Some(d_cast) = self.fusable(cur_val, cur_user)
                && let InstData::Unary { op: UnaryOp::Trunc | UnaryOp::Uext, arg, .. } = *f.inst(d_cast)
            {
                outer_cast = Some(d_cast);
                cur_val = arg;
                cur_user = d_cast;
            }
            let Some(d_band) = self.fusable(cur_val, cur_user) else {
                continue;
            };
            let InstData::Binary { op: BinaryOp::Band, args: [u0, u1] } = *f.inst(d_band) else {
                continue;
            };
            let Some((sh_in, one_val)) = (if self.iconst(u1) == Some(1) {
                Some((u0, u1))
            } else if self.iconst(u0) == Some(1) {
                Some((u1, u0))
            } else {
                None
            }) else {
                continue;
            };
            // Optional inner single-use `Trunc` or `Uext` between `Ushr`/`Sshr` and `Band(_, 1)`.
            let mut inner_cast: Option<Inst> = None;
            let mut sh_val = sh_in;
            let mut sh_user = d_band;
            if let Some(d_ic) = self.fusable(sh_val, sh_user)
                && let InstData::Unary { op: UnaryOp::Trunc | UnaryOp::Uext, arg, .. } = *f.inst(d_ic)
            {
                inner_cast = Some(d_ic);
                sh_val = arg;
                sh_user = d_ic;
            }
            let Some(d_shr) = self.fusable(sh_val, sh_user) else {
                continue;
            };
            let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [bits_val, cnt_val] } =
                *f.inst(d_shr)
            else {
                continue;
            };
            let bits_ty = self.ty(bits_val);
            // Mandatory width guard (`T14`): hardware `BT` masks bit index mod 32 or 64.
            if bits_ty.bits() < 32 {
                continue;
            }
            if let Some(d) = outer_cast {
                self.fuse(d);
            }
            self.fuse(d_band);
            self.consume(one_val);
            if let Some(d) = inner_cast {
                self.fuse(d);
            }
            self.fuse(d_shr);
            let r_bits = self.reg(bits_val);
            let r_x = self.reg(x);
            if let Some(c) = self.iconst(cnt_val) {
                self.consume(cnt_val);
                let bit = (c % u64::from(bits_ty.bits())) as u8;
                self.emit(MInst::BtImm { rn: r_bits, bit });
            } else {
                let r_k = self.reg(cnt_val);
                self.emit(MInst::Bt { sz: nat_sz(bits_ty), rn: r_bits, rm: r_k });
            }
            let aop = if add { AluOp::Adc } else { AluOp::Sbb };
            self.emit(MInst::AluImm { op: aop, sz, flags: false, rd, rn: r_x, imm: 0 });
            return true;
        }
        false
    }

    /// Fold scalar bit-mask idioms only when their intermediate values are
    /// local single-use pure instructions. BZHI saturates rather than wraps
    /// its count, so retain the IR's modulo-width shift semantics explicitly.
    fn lower_bmi_and(&mut self, inst: Inst, a: Value, b: Value, sz: Sz, rd: Reg) -> bool {
        let f = self.f;
        for (x, y) in [(a, b), (b, a)] {
            let Some(d) = self.fusable(y, inst) else { continue };
            let data = *f.inst(d);
            if self.c.features.bmi2
                && let InstData::Binary { op: op @ (BinaryOp::Isub | BinaryOp::Iadd), args: [shift, k] } = data
                && self.iconst(k) == Some(if op == BinaryOp::Isub { 1 } else { self.ty(y).mask() })
                && let Some(ds) = self.fusable(shift, d)
                && let InstData::Binary { op: BinaryOp::Ishl, args: [one, count] } = *f.inst(ds)
                && self.iconst(one) == Some(1)
                && self.iconst(count).is_none()
            {
                self.fuse(d);
                self.fuse(ds);
                self.consume(k);
                self.consume(one);
                let rn = self.reg(x);
                let width = sz.bits();
                let rm = if self.bmi_count_in_range(count, width) {
                    self.reg(count)
                } else {
                    let count = self.shift_count(count, ds, width);
                    let r = self.reg(count);
                    let t = self.new_int();
                    self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: t, rn: r, imm: width as i32 - 1 });
                    t
                };
                self.emit(MInst::Bmi { op: BmiOp::Bzhi, sz, rd, rn, rm });
                return true;
            }
        }
        false
    }

    /// BZHI uses the low byte of its count, not the low log2(width) bits.
    /// Only a proven in-range value may bypass the explicit width mask.
    fn bmi_count_in_range(&self, mut count: Value, width: u32) -> bool {
        loop {
            match self.f.value_inst_data(self.f.resolve(count)).copied() {
                Some(InstData::Unary { op: UnaryOp::Uext | UnaryOp::NonNull, arg, .. }) => count = arg,
                Some(InstData::Binary { op: BinaryOp::Band, args: [a, b] }) => {
                    return self.iconst(a).or_else(|| self.iconst(b)).is_some_and(|mask| mask < u64::from(width));
                }
                _ => return false,
            }
        }
    }

    /// `rd = rn op k` for a shift/rotate by the constant `k < bits`.
    fn shift_imm(&mut self, op: BinaryOp, ty: Type, rd: Reg, rn: Reg, k: u8) {
        let bits = ty.bits();
        let sz = op_sz(ty);
        if k == 0 {
            self.emit(MInst::Mov { rd, rm: rn });
            return;
        }
        match op {
            BinaryOp::Ishl => self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn, amt: k }),
            BinaryOp::Ushr | BinaryOp::Sshr => {
                let signed = op == BinaryOp::Sshr;
                let sop = if signed { ShOp::Sar } else { ShOp::Shr };
                if bits < 32 {
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed, from: nat_sz(ty), to: Sz::L, rd: t, rn });
                    self.emit(MInst::ShiftImm { op: sop, sz: Sz::L, rd, rn: t, amt: k });
                } else {
                    self.emit(MInst::ShiftImm { op: sop, sz, rd, rn, amt: k });
                }
            }
            _ => {
                if self.c.features.bmi2 && bits >= 32 {
                    let amt = if op == BinaryOp::Rotl {
                        (bits as u8).wrapping_sub(k) & (bits as u8 - 1)
                    } else {
                        k
                    };
                    self.emit(MInst::Rorx { sz, rd, rn, amt });
                } else {
                    let sop = if op == BinaryOp::Rotl { ShOp::Rol } else { ShOp::Ror };
                    self.emit(MInst::ShiftImm { op: sop, sz: nat_sz(ty), rd, rn, amt: k });
                }
            }
        }
    }

    /// `rd = rn op rm` on registers holding values of type `ty` (upper bits
    /// undefined).
    pub(super) fn binary_rrr(&mut self, op: BinaryOp, ty: Type, rd: Reg, rn: Reg, rm: Reg) -> R<()> {
        let bits = ty.bits();
        let sz = op_sz(ty);
        let nsz = nat_sz(ty);
        // Operands extended to 32 bits when narrower.
        let ext = |me: &mut Self, r: Reg, signed: bool| {
            if bits >= 32 {
                r
            } else {
                let t = me.new_int();
                me.emit(MInst::Ext { signed, from: nsz, to: Sz::L, rd: t, rn: r });
                t
            }
        };
        match op {
            BinaryOp::Sqdmulh | BinaryOp::Sqrdmulh | BinaryOp::Swizzle => {
                return Err(CodegenError::Invalid(format!("{op:?} is a vector-only operation (AArch64 NEON)")));
            }
            BinaryOp::Iadd => self.emit(MInst::Alu { op: AluOp::Add, sz, flags: false, rd, rn, rm }),
            BinaryOp::Isub => self.emit(MInst::Alu { op: AluOp::Sub, sz, flags: false, rd, rn, rm }),
            BinaryOp::Imul => self.emit(MInst::Alu { op: AluOp::Imul, sz, flags: false, rd, rn, rm }),
            BinaryOp::Band => self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd, rn, rm }),
            BinaryOp::Bor => self.emit(MInst::Alu { op: AluOp::Or, sz, flags: false, rd, rn, rm }),
            BinaryOp::Bxor => self.emit(MInst::Alu { op: AluOp::Xor, sz, flags: false, rd, rn, rm }),
            BinaryOp::Smulhi | BinaryOp::Umulhi => {
                let signed = op == BinaryOp::Smulhi;
                if bits >= 32 {
                    if !signed && self.c.features.bmi2 {
                        self.emit(MInst::Mov { rd: rr(RDX), rm: rn });
                        self.emit(MInst::Mulx { sz, hi: rd, lo: None, rm });
                    } else {
                        self.emit(MInst::Mov { rd: rr(RAX), rm: rn });
                        self.emit(MInst::Mul1 { signed, sz, rm });
                        self.emit(MInst::Mov { rd, rm: rr(RDX) });
                    }
                } else {
                    let (x, y) = (ext(self, rn, signed), ext(self, rm, signed));
                    let t = self.new_int();
                    self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::L, flags: false, rd: t, rn: x, rm: y });
                    let sop = if signed { ShOp::Sar } else { ShOp::Shr };
                    self.emit(MInst::ShiftImm { op: sop, sz: Sz::L, rd, rn: t, amt: bits as u8 });
                }
            }
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem => {
                let signed = matches!(op, BinaryOp::Sdiv | BinaryOp::Srem);
                let (x, y) = (ext(self, rn, signed), ext(self, rm, signed));
                self.emit(MInst::Mov { rd: rr(RAX), rm: x });
                if signed {
                    self.emit(MInst::Cqo { sz });
                } else {
                    self.emit(MInst::MovImm { sz: Sz::L, rd: rr(RDX), value: 0 });
                }
                self.emit(MInst::Div { signed, sz, rm: y });
                let res = if matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv) { RAX } else { RDX };
                self.emit(MInst::Mov { rd, rm: rr(res) });
            }
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                let rot = matches!(op, BinaryOp::Rotl | BinaryOp::Rotr);
                let (sop, signed) = match op {
                    BinaryOp::Ishl => (ShOp::Shl, false),
                    BinaryOp::Ushr => (ShOp::Shr, false),
                    BinaryOp::Sshr => (ShOp::Sar, true),
                    BinaryOp::Rotl => (ShOp::Rol, false),
                    _ => (ShOp::Ror, false),
                };
                // The hardware masks the count to 5 (6) bits: enough for
                // 32/64-bit shifts and for rotates of any width.
                let cnt = if bits < 32 && !rot {
                    let t = self.new_int();
                    self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: t, rn: rm, imm: bits as i32 - 1 });
                    t
                } else {
                    rm
                };
                let x = if matches!(op, BinaryOp::Ushr | BinaryOp::Sshr) { ext(self, rn, signed) } else { rn };
                if self.c.features.bmi2 && !rot {
                    let op = match sop {
                        ShOp::Shl => BmiOp::Shlx,
                        ShOp::Shr => BmiOp::Shrx,
                        ShOp::Sar => BmiOp::Sarx,
                        _ => unreachable!(),
                    };
                    self.emit(MInst::Bmi { op, sz, rd, rn: x, rm: cnt });
                } else {
                    self.emit(MInst::Mov { rd: rr(RCX), rm: cnt });
                    self.emit(MInst::Shift { op: sop, sz: if rot { nsz } else { sz }, rd, rn: x });
                }
            }
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
                let cc = match op {
                    BinaryOp::Smin => Cc::L,
                    BinaryOp::Smax => Cc::G,
                    BinaryOp::Umin => Cc::B,
                    _ => Cc::A,
                };
                self.emit(MInst::Cmp { sz: nsz, rn, rm });
                self.emit(MInst::Cmov { sz, cc, rd, rn, rm });
            }
            BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv => {
                let comm = matches!(op, BinaryOp::Fadd | BinaryOp::Fmul) && self.decls.commute_float_nans;
                if ty == Type::F16 {
                    let a = self.promote_f16(rn);
                    let b = self.promote_f16(rm);
                    let t = self.new_float();
                    let o = match op {
                        BinaryOp::Fadd => sse::ADDSS,
                        BinaryOp::Fsub => sse::SUBSS,
                        BinaryOp::Fmul => sse::MULSS,
                        _ => sse::DIVSS,
                    };
                    self.emit(MInst::VAlu { op: o, comm, rd: t, rn: a, rm: b });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let s = ty == Type::F32;
                    let o = match op {
                        BinaryOp::Fadd => if s { sse::ADDSS } else { sse::ADDSD },
                        BinaryOp::Fsub => if s { sse::SUBSS } else { sse::SUBSD },
                        BinaryOp::Fmul => if s { sse::MULSS } else { sse::MULSD },
                        _ => if s { sse::DIVSS } else { sse::DIVSD },
                    };
                    self.emit(MInst::VAlu { op: o, comm, rd, rn, rm });
                }
            }
            BinaryOp::Fmin | BinaryOp::Fmax => {
                if ty == Type::F16 {
                    let a = self.promote_f16(rn);
                    let b = self.promote_f16(rm);
                    let t = self.new_float();
                    self.emit(MInst::FMinMax { max: op == BinaryOp::Fmax, any_zero: self.decls.unordered_float_zeros, sz: FSz::S, rd: t, rn: a, rm: b });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    self.emit(MInst::FMinMax { max: op == BinaryOp::Fmax, any_zero: self.decls.unordered_float_zeros, sz: fsz(ty), rd, rn, rm });
                }
            }
            BinaryOp::Fcopysign => self.emit(MInst::FCopysign { sz: fsz(ty), rd, rn, rm }),
        }
        Ok(())
    }

    /// Emits an overflow op; defines its value result (if used) and returns
    /// the condition that is true on overflow. The flags are valid right
    /// after the returned instruction sequence.
    pub(super) fn emit_overflow(&mut self, inst: Inst, op: OverflowOp, a: Value, b: Value) -> Cc {
        let f = self.f;
        let val = f.result(inst, 0);
        let ty = self.ty(a);
        let bits = ty.bits();
        let val_used = self.c.uses[val.index()] > 0;
        let vd = if val_used { self.vreg(val) } else { self.new_int() };
        match op {
            OverflowOp::Uadd | OverflowOp::Sadd | OverflowOp::Usub | OverflowOp::Ssub => {
                // Native-width add/sub: the flags are exact for every width.
                let sz = nat_sz(ty);
                let add = matches!(op, OverflowOp::Uadd | OverflowOp::Sadd);
                let aop = if add { AluOp::Add } else { AluOp::Sub };
                let (mut a, mut b) = (a, b);
                if add && self.iconst(a).is_some() && self.iconst(b).is_none() {
                    std::mem::swap(&mut a, &mut b);
                }
                let rn = self.reg(a);
                if let Some(imm) = self.imm(b) {
                    self.consume(b);
                    self.emit(MInst::AluImm { op: aop, sz, flags: true, rd: vd, rn, imm });
                } else {
                    let rm = self.reg(b);
                    self.emit(MInst::Alu { op: aop, sz, flags: true, rd: vd, rn, rm });
                }
                match op {
                    OverflowOp::Uadd | OverflowOp::Usub => Cc::B,
                    _ => Cc::O,
                }
            }
            OverflowOp::Smul if bits >= 32 => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Alu { op: AluOp::Imul, sz: op_sz(ty), flags: true, rd: vd, rn, rm });
                Cc::O
            }
            OverflowOp::Umul if bits >= 32 => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Mov { rd: rr(RAX), rm: rn });
                self.emit(MInst::Mul1 { signed: false, sz: op_sz(ty), rm });
                self.emit(MInst::Mov { rd: vd, rm: rr(RAX) });
                Cc::O
            }
            _ => {
                // 8/16-bit multiply: exact in 32 bits.
                let signed = op == OverflowOp::Smul;
                let rn = self.ext32(a, signed);
                let rm = self.ext32(b, signed);
                self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::L, flags: false, rd: vd, rn, rm });
                if signed {
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed: true, from: nat_sz(ty), to: Sz::L, rd: t, rn: vd });
                    self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: vd });
                } else {
                    self.emit(MInst::TestImm { sz: Sz::L, rn: vd, imm: !(ty.mask() as u32) as i32 });
                }
                Cc::Ne
            }
        }
    }

    // ------------------------------------------------------------ select

    /// A lexicographic unsigned comparison needs only the borrow from
    /// comparing the low fields. Subtracting the high fields with that
    /// borrow sets CF iff x < y or (x == y and low_x < low_y).
    fn lexicographic_cmp(&mut self, inst: Inst, cond: Value, a: Value, b: Value, rd: Reg) -> Option<()> {
        let f = self.f;
        let test = self.fusable(cond, inst)?;
        let InstData::Icmp { cc, args: [x, y] } = *f.inst(test) else { return None };
        let (high, low) = match cc {
            IntCC::Eq => (b, a),
            IntCC::Ne => (a, b),
            _ => return None,
        };
        let hi = self.fusable(high, inst)?;
        let lo = self.fusable(low, inst)?;
        let InstData::Icmp { cc: hc, args: [mut p, mut q] } = *f.inst(hi) else { return None };
        let InstData::Icmp { cc: lc, args: [u, v] } = *f.inst(lo) else { return None };
        let same = |a, b| f.resolve(a) == f.resolve(b);
        if !matches!(self.ty(p), Type::I32 | Type::I64) || self.ty(u).bits() > 64
            || !(same(x, p) && same(y, q) || same(x, q) && same(y, p))
        {
            return None;
        }
        // The high comparison runs only on inequality. The low one
        // determines strictness. Implement <= as the inverse of >.
        match hc {
            IntCC::Ult | IntCC::Ule => {}
            IntCC::Ugt | IntCC::Uge => std::mem::swap(&mut p, &mut q),
            _ => return None,
        }
        let (lhs, rhs, cc) = match lc {
            IntCC::Ult => (u, v, Cc::B),
            IntCC::Ugt => (v, u, Cc::B),
            IntCC::Uge => (u, v, Cc::Ae),
            IntCC::Ule => (v, u, Cc::Ae),
            _ => return None,
        };
        if cc == Cc::Ae {
            std::mem::swap(&mut p, &mut q);
        }
        self.fuse(test);
        self.fuse(hi);
        self.fuse(lo);
        self.consume(x);
        self.consume(y);
        let (rn, rm) = (self.reg(p), self.reg(q));
        let (left, right) = (self.reg(lhs), self.reg(rhs));
        let tmp = self.new_int();
        self.emit(MInst::Cmp { sz: nat_sz(self.ty(u)), rn: left, rm: right });
        self.emit(MInst::Alu { op: AluOp::Sbb, sz: nat_sz(self.ty(p)), flags: true, rd: tmp, rn, rm });
        self.emit(MInst::Setcc { cc, rd });
        Some(())
    }

    fn lower_select(&mut self, inst: Inst, cond: Value, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.ty(a);
        if ty.is_vector() {
            return unsupported(format!("select on {ty}"));
        }
        let rd = self.vreg(f.first_result(inst));
        if f.resolve(a) == f.resolve(b) {
            self.consume(cond);
            self.consume(b);
            let rn = self.reg(a);
            self.emit(copy_inst(ty, rd, rn));
            return Ok(());
        }
        if ty.is_float() {
            if let Some((max, x, y)) = select_min_max(f, cond, a, b) {
                self.lower_select_min_max(inst, ty, rd, max, x, y);
                return Ok(());
            }
            if let Some((lhs, rhs, imm, val, _z)) = select_fcmp_zero(f, cond, a, b) {
                let rlhs = self.reg(lhs);
                let rrhs = self.reg(rhs);
                let rval = self.reg(val);
                let mask = self.new_vec();
                let cmp = if ty == Type::F32 { sse::CMPSS } else { sse::CMPSD };
                self.emit(MInst::VAluImm { op: cmp, rd: mask, rn: rlhs, rm: rrhs, imm });
                self.emit(MInst::VAlu { op: sse::ANDPS, comm: true, rd, rn: mask, rm: rval });
                return Ok(());
            }
            let rn = self.reg(a);
            let rm = self.reg(b);
            let cc = self.lower_cond(cond, inst);
            self.emit(MInst::FCmov { cc, rd, rn, rm });
            return Ok(());
        }
        if ty == Type::I8 && self.lexicographic_cmp(inst, cond, a, b, rd).is_some() {
            return Ok(());
        }
        match (self.iconst(a), self.iconst(b)) {
            (Some(1), Some(0)) | (Some(0), Some(1)) => {
                let one_first = self.iconst(a) == Some(1);
                self.consume(a);
                self.consume(b);
                let cc = self.lower_cond(cond, inst);
                self.emit(MInst::Setcc { cc: if one_first { cc } else { cc.invert() }, rd });
            }
            _ if self.lower_select_branchless(inst, ty, rd, cond, a, b) => {}
            _ => {
                let (rn, rm) = match self.zero_arm_source(cond, a, b, ty) {
                    // The zero arm is the tested value itself, which is zero
                    // when that arm is taken: no zero register.
                    Some((x, true)) => {
                        self.consume(a);
                        (self.reg(x), self.reg(b))
                    }
                    Some((x, false)) => {
                        self.consume(b);
                        (self.reg(a), self.reg(x))
                    }
                    None => (self.reg(a), self.reg(b)),
                };
                let cc = self.lower_cond(cond, inst);
                self.emit(MInst::Cmov { sz: op_sz(ty), cc, rd, rn, rm });
            }
        }
        Ok(())
    }

    /// Branchless `sar`/`sbb`/`adc` idioms for 32/64-bit integer `select`:
    /// - Sign masks: `select(x <s 0, -1, 0)` -> `sar rd, x, W-1` (`>=s 0` -> `sar + not`).
    /// - Carry masks: `select(cond_cf, -1, 0)` -> `cmp/neg; sbb rd, rd`.
    /// - Unit-step selects: `select(cond_cf, k+1, k)` and `select(cond_cf, x±1, x)`
    ///   via `cmp; adc/sbb` (`bits >= 32` so 32-bit `adc`/`sbb` cannot leak upper bits).
    fn lower_select_branchless(&mut self, inst: Inst, ty: Type, rd: Reg, cond: Value, a: Value, b: Value) -> bool {
        let bits = ty.bits();
        if bits < 32 {
            return false;
        }
        let sz = op_sz(ty);
        let mask = ty.mask();
        let (ca, cb) = (self.iconst(a), self.iconst(b));

        // Helper: inspect whether `cond` can set `CF` via a single non-destructive `cmp`.
        // Returns `Some((plan, cf_is_cond))`.
        enum CfPlan {
            /// `cmp p, q` (`p <u q` -> CF=1), fusing `icmp` instruction `d`.
            Ult { d: Inst, p: Value, q: Value },
            /// `cmp x, 1` (`x == 0` -> CF=1), optionally fusing `icmp` instruction `d` and zero `z`.
            Cmp1 { d: Option<Inst>, x: Value, z: Option<Value> },
        }
        let plan_cf = |me: &Self| -> Option<(CfPlan, bool)> {
            if let Some(d) = me.fusable(cond, inst) {
                let InstData::Icmp { cc, args: [p, q] } = *me.f.inst(d) else { return None };
                if me.ty(p).bits() > 64 {
                    return None;
                }
                match cc {
                    IntCC::Ult if me.iconst(p).is_none() => return Some((CfPlan::Ult { d, p, q }, true)),
                    IntCC::Uge if me.iconst(p).is_none() => return Some((CfPlan::Ult { d, p, q }, false)),
                    IntCC::Ugt if me.iconst(q).is_none() => return Some((CfPlan::Ult { d, p: q, q: p }, true)),
                    IntCC::Ule if me.iconst(q).is_none() => return Some((CfPlan::Ult { d, p: q, q: p }, false)),
                    IntCC::Eq | IntCC::Ne => {
                        let (x, z) = if me.iconst(q) == Some(0) {
                            (p, q)
                        } else if me.iconst(p) == Some(0) {
                            (q, p)
                        } else {
                            return None;
                        };
                        let keep_test = me.fusable(x, d).is_some_and(|xd| {
                            matches!(
                                me.f.inst(xd),
                                InstData::Binary { op: BinaryOp::Band | BinaryOp::Bxor | BinaryOp::Isub, .. }
                                    | InstData::VReduce { .. }
                            )
                        });
                        if keep_test {
                            return None;
                        }
                        return Some((CfPlan::Cmp1 { d: Some(d), x, z: Some(z) }, cc == IntCC::Eq));
                    }
                    _ => return None,
                }
            }
            let cv = me.f.resolve(cond);
            if !me.ty(cv).is_int() || me.ty(cv).bits() > 64 {
                return None;
            }
            let same_blk_special = me.f.value_inst(cv).is_some_and(|d| {
                me.c.inst_block[d.index()] == me.cur_block
                    && matches!(
                        me.f.inst(d),
                        InstData::Icmp { .. }
                            | InstData::Fcmp { .. }
                            | InstData::Overflow { .. }
                            | InstData::Binary { op: BinaryOp::Band | BinaryOp::Bxor | BinaryOp::Isub, .. }
                            | InstData::VReduce { .. }
                    )
            });
            if same_blk_special {
                return None;
            }
            // Raw integer `cond` (`cond != 0`): `cmp cond, 1` sets `CF = (cond == 0) = !cond`.
            Some((CfPlan::Cmp1 { d: None, x: cond, z: None }, false))
        };
        let emit_cf = |me: &mut Self, plan: CfPlan| {
            match plan {
                CfPlan::Ult { d, p, q } => {
                    me.fuse(d);
                    let got = me.emit_icmp_ex(IntCC::Ult, p, q, None, inst, true);
                    debug_assert_eq!(got, Cc::B);
                }
                CfPlan::Cmp1 { d, x, z } => {
                    if let Some(d) = d {
                        me.fuse(d);
                    }
                    if let Some(z) = z {
                        me.consume(z);
                    }
                    let rx = me.reg(x);
                    me.emit(MInst::CmpImm { sz: nat_sz(me.ty(x)), rn: rx, imm: 1 });
                }
            }
        };

        // 1. All-ones / zero mask selects: `select(cond, -1, 0)` or `select(cond, 0, -1)`.
        if (ca == Some(mask) && cb == Some(0)) || (ca == Some(0) && cb == Some(mask)) {
            let ones_if_true = ca == Some(mask);
            // 1a. Sign-mask extraction: `select(x <s 0, -1, 0)` -> `sar rd, x, W-1`
            // (and `>=s 0` -> `sar + not`) when `x` has the same width as `ty`.
            if let Some(d) = self.fusable(cond, inst)
                && let InstData::Icmp { cc, args: [p, q] } = *self.f.inst(d)
                && self.ty(p) == ty
            {
                let norm = if let Some(k) = self.iconst(q) {
                    self.iconst(p).is_none().then_some((p, q, k, cc))
                } else {
                    self.iconst(p).map(|k| (q, p, k, cc.swap()))
                };
                if let Some((x, k_val, k, norm_cc)) = norm {
                    let eff_cc = if ones_if_true { norm_cc } else { norm_cc.inverse() };
                    if (eff_cc == IntCC::Slt && k == 0) || (eff_cc == IntCC::Sle && k == mask) {
                        self.fuse(d);
                        self.consume(a);
                        self.consume(b);
                        self.consume(k_val);
                        let rn = self.reg(x);
                        self.emit(MInst::ShiftImm { op: ShOp::Sar, sz, rd, rn, amt: bits as u8 - 1 });
                        return true;
                    }
                    if (eff_cc == IntCC::Sge && k == 0) || (eff_cc == IntCC::Sgt && k == mask) {
                        self.fuse(d);
                        self.consume(a);
                        self.consume(b);
                        self.consume(k_val);
                        let rn = self.reg(x);
                        let tmp = self.new_int();
                        self.emit(MInst::ShiftImm { op: ShOp::Sar, sz, rd: tmp, rn, amt: bits as u8 - 1 });
                        self.emit(MInst::Un { op: UnOp::Not, sz, rd, rn: tmp });
                        return true;
                    }
                }
            }
            // 1b. Carry-flag mask: `sbb rd, rd` yields `CF ? -1 : 0`.
            if let Some((plan, cf_is_cond)) = plan_cf(self) {
                if cf_is_cond == ones_if_true {
                    self.consume(a);
                    self.consume(b);
                    emit_cf(self, plan);
                    self.emit(MInst::SbbMask { sz, rd });
                    return true;
                }
                if let CfPlan::Cmp1 { d, x, z } = plan {
                    // Want `CF = (x != 0)` -> `neg tmp, x; sbb rd, rd`.
                    self.consume(a);
                    self.consume(b);
                    if let Some(d) = d {
                        self.fuse(d);
                    }
                    if let Some(z) = z {
                        self.consume(z);
                    }
                    let rx = self.reg(x);
                    let tmp = self.new_int();
                    self.emit(MInst::Un { op: UnOp::NegFlags, sz: nat_sz(self.ty(x)), rd: tmp, rn: rx });
                    self.emit(MInst::SbbMask { sz, rd });
                    return true;
                }
            }
            return false;
        }

        // 2. Constant unit-step select: `select(cond_cf, k+1, k)` or `select(cond_cf, k, k+1)`.
        if let (Some(va), Some(vb)) = (ca, cb) {
            let step = if va == (vb.wrapping_add(1) & mask) {
                Some((vb, va, true))
            } else if vb == (va.wrapping_add(1) & mask) {
                Some((va, vb, false))
            } else {
                None
            };
            if let Some((k, k_plus_1, add_if_true)) = step
                && let Some((plan, cf_is_cond)) = plan_cf(self)
            {
                self.consume(a);
                self.consume(b);
                if cf_is_cond == add_if_true {
                    let rn = self.load_const(sz, k);
                    emit_cf(self, plan);
                    self.emit(MInst::AluImm { op: AluOp::Adc, sz, flags: false, rd, rn, imm: 0 });
                } else {
                    let rn = self.load_const(sz, k_plus_1);
                    emit_cf(self, plan);
                    self.emit(MInst::AluImm { op: AluOp::Sbb, sz, flags: false, rd, rn, imm: 0 });
                }
                return true;
            }
            return false;
        }

        // 3. Non-constant unit-step select: `select(cond_cf, x ± 1, x)` / `select(cond_cf, x, x ± 1)`.
        let match_step = |step_arm: Value, base_arm: Value| -> Option<(Inst, Value, Value, i8)> {
            let d = self.fusable(step_arm, inst)?;
            let base = self.f.resolve(base_arm);
            match *self.f.inst(d) {
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    for (var, k_val) in [(x, y), (y, x)] {
                        if self.f.resolve(var) == base {
                            if self.iconst(k_val) == Some(1) {
                                return Some((d, var, k_val, 1));
                            }
                            if self.iconst(k_val) == Some(mask) {
                                return Some((d, var, k_val, -1));
                            }
                        }
                    }
                    None
                }
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if self.f.resolve(x) == base => {
                    if self.iconst(y) == Some(1) {
                        Some((d, x, y, -1))
                    } else if self.iconst(y) == Some(mask) {
                        Some((d, x, y, 1))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        let found = match_step(a, b)
            .map(|r| (r, b, true))
            .or_else(|| match_step(b, a).map(|r| (r, a, false)));
        if let Some(((d_step, x, k_val, delta), base_arm, step_on_true)) = found
            && let Some((plan, cf_is_cond)) = plan_cf(self)
        {
            self.fuse(d_step);
            self.consume(k_val);
            self.consume(base_arm);
            let rn = self.reg(x);
            emit_cf(self, plan);
            let step_when_cf = cf_is_cond == step_on_true;
            let (aop, imm) = match (delta, step_when_cf) {
                (1, true) => (AluOp::Adc, 0),
                (1, false) => (AluOp::Sbb, -1),
                (-1, true) => (AluOp::Sbb, 0),
                (-1, false) => (AluOp::Adc, -1),
                _ => unreachable!(),
            };
            self.emit(MInst::AluImm { op: aop, sz, flags: false, rd, rn, imm });
            return true;
        }
        false
    }

    /// `rd = x min y` (`max`: `x max y`) with SSE semantics, from a select
    /// [`select_min_max`] recognized: `x < y ? x : y` (`x > y ? x : y`).
    /// The operands swap only when that cannot change the result: neither
    /// is a NaN, and one is not a zero.
    fn lower_select_min_max(&mut self, inst: Inst, ty: Type, rd: Reg, max: bool, x: Value, y: Value) {
        let f = self.f;
        let o = match (ty == Type::F32, max) {
            (true, false) => sse::MINSS,
            (true, true) => sse::MAXSS,
            (false, false) => sse::MINSD,
            (false, true) => sse::MAXSD,
        };
        let nonzero = |p: u8| p & (F_NOT_POS_ZERO | F_NOT_NEG_ZERO) == F_NOT_POS_ZERO | F_NOT_NEG_ZERO;
        let (px, py) = (self.fprop(x), self.fprop(y));
        let comm = px & py & F_NON_NAN != 0 && (nonzero(px) || nonzero(py));
        let pairs: &[(Value, Value)] = if comm { &[(x, y), (y, x)] } else { &[(x, y)] };
        for &(reg_v, mem_v) in pairs {
            if let Some((bits, size)) = self.fconst_bits(mem_v).filter(|&(bits, _)| bits != 0) {
                self.consume(mem_v);
                let rn = self.reg(reg_v);
                self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                return;
            }
        }
        for &(reg_v, mem_v) in pairs {
            if self.fusable(mem_v, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty)) {
                let rn = self.reg(reg_v);
                let mem = self.mem_operand(mem_v, inst, ty).unwrap();
                self.emit(MInst::VAluMem { op: o, rd, rn, mem });
                return;
            }
        }
        let rn = self.reg(x);
        let rm = self.reg(y);
        self.emit(MInst::VAlu { op: o, comm, rd, rn, rm });
    }

    /// `select x, a, 0`, `select (x != 0), a, 0` or `select (x == 0), 0, b`:
    /// the zero arm is taken exactly when `x` is zero, so `x`'s register can
    /// stand for the constant (as LLVM selects `cmove r, x`), when its low
    /// `ty` bits are then zero: `x` at least as wide as `ty`, or known
    /// zero-extended. Returns `x` and whether the zero arm is `a`. The use
    /// of `x` is counted, so the condition does not fold `x` into a memory
    /// or flag operand.
    fn zero_arm_source(&mut self, cond: Value, a: Value, b: Value, ty: Type) -> Option<(Value, bool)> {
        let f = self.f;
        let cv = f.resolve(cond);
        let (x, zero_first) = match f.value_inst_data(cv) {
            Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args }) => {
                let x = match (self.iconst(args[0]), self.iconst(args[1])) {
                    (_, Some(0)) => args[0],
                    (Some(0), _) => args[1],
                    _ => return None,
                };
                (f.resolve(x), cc == IntCC::Eq)
            }
            // Conditions the flags come from without the value itself.
            Some(
                InstData::Icmp { .. }
                | InstData::Fcmp { .. }
                | InstData::Overflow { .. }
                | InstData::VReduce { .. }
                | InstData::Binary { op: BinaryOp::Band | BinaryOp::Bor, .. },
            ) => return None,
            _ => (cv, false),
        };
        let (zero, other) = if zero_first { (a, b) } else { (b, a) };
        let xt = self.ty(x);
        if self.iconst(zero) != Some(0)
            || self.iconst(other).is_some()
            || !xt.is_int()
            || !ty.is_int()
            || xt.bits() > 64
            || (xt.bits() < ty.bits() && !self.known_zext(x))
        {
            return None;
        }
        self.c.uses[x.index()] += 1;
        Some((x, zero_first))
    }

    // ------------------------------------------------------------- calls

    /// Lowers a call. `args` are flattened: an `i128` parameter of `sig`
    /// takes two consecutive (lo, hi) values; same for `i128` results.
    fn lower_call(&mut self, inst: Inst, sig: &Signature, target: Result<RelocTarget, Value>, args: &[Value]) -> R<()> {
        if let Ok(RelocTarget::Func(id)) = target
            && let Some((spec, imm)) = crate::lookup_x86_intrinsic(&self.decls.func(id).name)
            && self.lower_x86_intrinsic(inst, sig, spec, imm, args)?
        {
            return Ok(());
        }
        // A variadic call may omit parameters its signature lists after
        // `...` (the verifier only requires the fixed ones). Classify the
        // parameters the flattened arguments cover, and the leftover
        // arguments as anonymous ones of the types the call passes.
        let Some((nparams, nflat)) = crate::abi::covered_params(sig, args.len()) else {
            return Err(CodegenError::Invalid("call arguments do not match the signature".into()));
        };
        let extra: SmallVec<[Type; 4]> = args[nflat..].iter().map(|&a| self.ty(a)).collect();
        let abi = crate::abi::classify_prefix(sig, nparams, &extra, self.c.win64)?;
        let win64 = crate::abi::uses_win64(sig, self.c.win64);
        let tail = self.c.tail_call == Some(inst);
        self.c.has_calls |= !tail;
        if !tail {
            self.c.outgoing_size = self.c.outgoing_size.max(abi.stack_size);
            self.c.outgoing_align = self.c.outgoing_align.max(abi.stack_align);
        }
        // Expand pair locations: (location, value, param index).
        let mut locs: SmallVec<[(ArgLoc, Value, usize); 12]> = SmallVec::new();
        let mut ai = 0;
        for (k, loc) in abi.args.iter().copied().enumerate() {
            match loc {
                ArgLoc::RegPair(a, b) => {
                    locs.push((ArgLoc::Reg(a), args[ai], k));
                    locs.push((ArgLoc::Reg(b), args[ai + 1], k));
                    ai += 2;
                }
                ArgLoc::RegStack(a, off) => {
                    locs.push((ArgLoc::Reg(a), args[ai], k));
                    locs.push((ArgLoc::Stack(off), args[ai + 1], k));
                    ai += 2;
                }
                ArgLoc::StackPair(off) => {
                    locs.push((ArgLoc::Stack(off), args[ai], k));
                    locs.push((ArgLoc::Stack(off + 8), args[ai + 1], k));
                    ai += 2;
                }
                l => {
                    locs.push((l, args[ai], k));
                    ai += 1;
                }
            }
        }
        if ai != args.len() {
            return Err(CodegenError::Invalid("call arguments do not match the signature".into()));
        }
        let arg_reg = |me: &mut Self, a: Value, k: usize| {
            let ty = me.ty(a);
            let ext = if k < nparams { sig.params[k].ext } else { ArgExt::None };
            if win64
                && k < nparams
                && let Some(ArgPurpose::ByVal { size, align }) = sig.params.get(k).map(|p| p.purpose)
            {
                // The callee reads and may write a private copy, so hand it the
                // address of one. Win64 has no byval stack slot of its own: the
                // pointer travels in the argument position like any pointer, and
                // the Microsoft x64 ABI requires the caller-allocated temporary
                // to be 16-byte aligned.
                let slot = me.scratch_slot(size, align.max(16));
                let dst = me.new_int();
                me.emit(MInst::Lea { sz: Sz::Q, rd: dst, mem: AMode::Slot { slot, off: 0 } });
                let src = me.reg(a);
                if size <= 64 {
                    me.emit(MInst::MemInline { kind: MemKind::Copy, dst, src, len: size });
                } else {
                    let len = me.load_const(Sz::Q, u64::from(size));
                    me.mem_libcall(LibCall::Memcpy, dst, src, len);
                }
                let ptr = me.new_int();
                me.emit(MInst::Lea { sz: Sz::Q, rd: ptr, mem: AMode::Slot { slot, off: 0 } });
                return ptr;
            }
            if win64 && ty == Type::V128 {
                let slot = me.scratch_slot(16, 16);
                let mem = AMode::Slot { slot, off: 0 };
                let value = me.reg(a);
                me.emit(MInst::Store { op: store_op(ty), rs: value, mem });
                let ptr = me.new_int();
                me.emit(MInst::Lea { sz: Sz::Q, rd: ptr, mem });
                return ptr;
            }
            if win64 && ty == Type::V256 {
                // Win64 frames keep 16-byte stack alignment; allocate 48 bytes
                // and round `(slot + 16) & -32` for a 32-byte-aligned by-ref
                // temporary without realigning the frame.
                let slot = me.scratch_slot(48, 16);
                let base = me.new_int();
                me.emit(MInst::StackAddr { rd: base, slot, off: 16 });
                let ptr = me.new_int();
                me.emit(MInst::AluImm { op: AluOp::And, sz: Sz::Q, flags: false, rd: ptr, rn: base, imm: -32 });
                let value = me.reg(a);
                me.emit(MInst::Store { op: StoreOp::V256, rs: value, mem: AMode::Base { base: ptr, disp: 0 } });
                return ptr;
            }
            if win64 && ty == Type::V512 {
                // The same for a 64-byte-aligned temporary: 112 bytes on
                // 16-byte alignment always hold one, at `(slot + 48) & -64`.
                let slot = me.scratch_slot(112, 16);
                let base = me.new_int();
                me.emit(MInst::StackAddr { rd: base, slot, off: 48 });
                let ptr = me.new_int();
                me.emit(MInst::AluImm { op: AluOp::And, sz: Sz::Q, flags: false, rd: ptr, rn: base, imm: -64 });
                let value = me.reg(a);
                me.emit(MInst::Store { op: StoreOp::V512, rs: value, mem: AMode::Base { base: ptr, disp: 0 } });
                return ptr;
            }
            if ty.is_int() && ty.bits() < 32 && ext != ArgExt::None { me.ext32(a, ext == ArgExt::Sext) } else { me.reg(a) }
        };
        // Stack arguments (8-byte slots; integers are stored whole).
        for &(loc, a, k) in &locs {
            if let ArgLoc::StackValue { off, size } = loc {
                let dst = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: dst, mem: AMode::OutArg { off: off as i32 } });
                let src = self.reg(a);
                if size <= 64 {
                    self.emit(MInst::MemInline { kind: MemKind::Copy, dst, src, len: size });
                } else {
                    let len = self.load_const(Sz::Q, u64::from(size));
                    self.mem_libcall(LibCall::Memcpy, dst, src, len);
                }
            } else if let ArgLoc::Stack(off) = loc {
                let ty = self.ty(a);
                let mem = AMode::OutArg { off: off as i32 };
                let ext = if k < nparams { sig.params[k].ext } else { ArgExt::None };
                let is_win64_byval = win64
                    && k < nparams
                    && matches!(sig.params[k].purpose, ArgPurpose::ByVal { .. });
                if ty.is_int()
                    && !is_win64_byval
                    && let Some(c) = self.iconst(a)
                    && (ty.bits() >= 32 || ext != ArgExt::Sext)
                    && c as i64 == c as i64 as i32 as i64
                {
                    self.consume(a);
                    self.emit(MInst::StoreImm { sz: Sz::Q, imm: c as i32, mem });
                    continue;
                }
                let rs = arg_reg(self, a, k);
                let op = if ty.is_int() || (win64 && ty.is_vector()) { StoreOp::Q64 } else { store_op(ty) };
                self.emit(MInst::Store { op, rs, mem });
            }
        }
        // Register arguments: compute values first, then move into place.
        let mut moves: SmallVec<[(Reg, Reg, Type); 8]> = SmallVec::new();
        let mut uses = PRegSet::EMPTY;
        for &(loc, a, k) in &locs {
            let ArgLoc::Reg(p) = loc else { continue };
            let ty = self.ty(a);
            let r = arg_reg(self, a, k);
            if win64 && sig.variadic_from.is_some() && ty.is_float() {
                let bits = self.new_int();
                self.emit(MInst::XmmToGpr { sz: Sz::from_bits(ty.bits()), rd: bits, rn: r });
                let gp = crate::abi::WIN_ARGS[hw(p) as usize];
                moves.push((rr(gp), bits, Type::I64));
                uses.insert(gp);
            }
            let carrier = if win64 && ty.is_vector() { Type::PTR } else { ty };
            moves.push((Reg::preg(p), r, carrier));
            uses.insert(p);
        }
        // An indirect call (tail or non-tail) to what a load just read calls/jumps through memory.
        let callee_mem = match target {
            Err(v) => self.loaded_target(v, inst, tail),
            _ => None,
        };
        let callee = match target {
            Err(v) if callee_mem.is_none() => Some(self.reg(v)),
            _ => None,
        };
        for (p, r, ty) in moves {
            self.emit(copy_inst(ty, p, r));
        }
        let mut defs = PRegSet::EMPTY;
        let rets = self.ret_regs(&abi)?;
        for &p in &rets {
            defs.insert(p);
        }
        let keeps_ymm =
            !win64 && locs.iter().any(|&(loc, a, _)| matches!(loc, ArgLoc::Reg(_)) && matches!(self.ty(a), Type::V256 | Type::V512));
        let returns_ymm = sig.returns.iter().any(|r| matches!(r.ty, Type::V256 | Type::V512));
        if sig.returns.iter().any(|r| r.ty == Type::V256) {
            self.c.has_v256_call_ret = true;
        }
        if sig.returns.iter().any(|r| r.ty == Type::V512) {
            self.c.has_v512_call_ret = true;
        }
        let got = target.is_ok_and(|t| self.call_via_got(t));
        if tail {
            let info = self.add_info(CallInfo { uses, keeps_ymm, returns_ymm, got, ..Default::default() });
            match (target, callee, callee_mem) {
                (Ok(t), ..) => self.emit(MInst::TailCall { target: t, info }),
                (Err(_), _, Some(mem)) => self.emit(MInst::TailCallIndMem { mem, info }),
                (Err(_), Some(rn), None) => self.emit(MInst::TailCallInd { rn, info }),
                _ => unreachable!(),
            }
            return Ok(());
        }
        let vararg_xmm = sig.variadic_from.filter(|_| !win64).map(|_| abi.num_xmm);
        let nounwind = matches!(target, Ok(RelocTarget::Func(id)) if self.decls.func(id).nounwind);
        // On ELF/Mach-O, an unwinding `invoke` passes through the SysV unwinder
        // (libgcc / libunwind), which clobbers SysV-volatile registers (`rsi`,
        // `rdi`, `xmm6..15`) even when the invoked callee itself uses Win64.
        let unwinder_is_sysv = !self.c.win64 && self.c.invoke_call == Some(inst);
        let info = self.add_info(CallInfo {
            uses,
            defs,
            clobbers: call_clobbers(win64 && !unwinder_is_sysv),
            vararg_xmm,
            nounwind,
            keeps_ymm,
            returns_ymm,
            got,
        });
        match (target, callee, callee_mem) {
            (Ok(RelocTarget::Func(id)), ..) if self.decls.func(id).name.starts_with(crate::X86_INTRINSIC_PREFIX) => {
                let kind = match crate::lookup_x86_intrinsic(&self.decls.func(id).name) {
                    Some((spec, _)) if spec.kind == crate::X86IntrinsicKind::RawCall => match spec.name {
                        "cpuid" => 0,
                        "xgetbv" => 1,
                        _ => return unsupported("x86 instruction intrinsic"),
                    },
                    _ => return unsupported("x86 instruction intrinsic"),
                };
                self.emit(MInst::RawCall { kind, win64_args: win64, info });
            }
            (Ok(t), ..) => self.emit(MInst::Call { target: t, info }),
            (Err(_), _, Some(mem)) => self.emit(MInst::CallIndMem { mem, info }),
            (Err(_), Some(rn), None) => self.emit(MInst::CallInd { rn, info }),
            _ => unreachable!(),
        }
        if self.c.invoke_call == Some(inst) {
            // The results are picked up on the normal edge.
            self.c.invoke_call = None;
        } else {
            self.emit_call_results(inst, &rets);
        }
        Ok(())
    }

    /// Lowers an inline `__forge_x86_*` pseudo-op resolved via [`crate::X86_INTRINSICS`].
    /// Returns `Ok(false)` when the op must continue through the ABI call path
    /// (e.g. `RawCall` ops like `cpuid`/`xgetbv`).
    fn lower_x86_intrinsic(
        &mut self,
        inst: Inst,
        sig: &Signature,
        spec: &crate::X86IntrinsicSpec,
        imm: Option<u8>,
        args: &[Value],
    ) -> R<bool> {
        use crate::X86IntrinsicKind as K;
        match spec.kind {
            K::RawCall => return Ok(false),
            K::Avx2Binary256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit binary intrinsic signature");
                }
                let (op, swap) = match spec.name {
                    "vpaddsb_256" => (sse::PADDSB, false),
                    "vpaddsw_256" => (sse::PADDSW, false),
                    "vpaddusb_256" => (sse::PADDUSB, false),
                    "vpaddusw_256" => (sse::PADDUSW, false),
                    "vpsubsb_256" => (sse::PSUBSB, false),
                    "vpsubsw_256" => (sse::PSUBSW, false),
                    "vpsubusb_256" => (sse::PSUBUSB, false),
                    "vpsubusw_256" => (sse::PSUBUSW, false),
                    "vpavgb_256" => (sse::PAVGB, false),
                    "vpavgw_256" => (sse::PAVGW, false),
                    "vpsignb_256" => (sse::PSIGNB, false),
                    "vpsignw_256" => (sse::PSIGNW, false),
                    "vpsignd_256" => (sse::PSIGND, false),
                    "vpmulhw_256" => (sse::PMULHW, false),
                    "vpmulhuw_256" => (sse::PMULHUW, false),
                    "vpmulhrsw_256" => (sse::PMULHRSW, false),
                    "vpmuludq_256" => (sse::PMULUDQ, false),
                    "vpmuldq_256" => (sse::PMULDQ, false),
                    "vpmaddwd_256" => (sse::PMADDWD, false),
                    "vpmaddubsw_256" => (sse::PMADDUBSW, false),
                    "vpsadbw_256" => (sse::PSADBW, false),
                    "vphaddw_256" => (sse::PHADDW, false),
                    "vphaddd_256" => (sse::PHADDD, false),
                    "vphaddsw_256" => (sse::PHADDSW, false),
                    "vphsubw_256" => (sse::PHSUBW, false),
                    "vphsubd_256" => (sse::PHSUBD, false),
                    "vphsubsw_256" => (sse::PHSUBSW, false),
                    "vpsllvd_256" => (sse::VPSLLVD, false),
                    "vpsllvq_256" => (sse::VPSLLVQ, false),
                    "vpsrlvd_256" => (sse::VPSRLVD, false),
                    "vpsrlvq_256" => (sse::VPSRLVQ, false),
                    "vpsravd_256" => (sse::VPSRAVD, false),
                    "vpshufb_256" => (sse::PSHUFB, false),
                    "vpacksswb_256" => (sse::PACKSSWB, false),
                    "vpackssdw_256" => (sse::PACKSSDW, false),
                    "vpackuswb_256" => (sse::PACKUSWB, false),
                    "vpackusdw_256" => (sse::PACKUSDW, false),
                    "vpunpcklbw_256" => (sse::PUNPCKLBW, false),
                    "vpunpcklwd_256" => (sse::PUNPCKLWD, false),
                    "vpunpckldq_256" => (sse::PUNPCKLDQ, false),
                    "vpunpcklqdq_256" => (sse::PUNPCKLQDQ, false),
                    "vpunpckhbw_256" => (sse::PUNPCKHBW, false),
                    "vpunpckhwd_256" => (sse::PUNPCKHWD, false),
                    "vpunpckhdq_256" => (sse::PUNPCKHDQ, false),
                    "vpunpckhqdq_256" => (sse::PUNPCKHQDQ, false),
                    // Hardware `vpermd/vpermps ymm1, ymm2(idx), ymm3(src)` take indices in
                    // VEX.vvvv; the pseudo-ops match LLVM's `(src, idx)` parameter order.
                    "vpermd_256" => (sse::VPERMD, true),
                    "vpermps_256" => (sse::VPERMPS, true),
                    _ => return unsupported(format!("AVX2 256-bit binary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                if op == sse::PSHUFB && self.try_lower_const_vpshufb_256(args[0], args[1], rd) {
                    return Ok(true);
                }
                if op == sse::VPERMD
                    && let Some(imm) = self.vpermd_to_vpermq_imm(args[1])
                {
                    self.consume(args[1]);
                    let rn = self.reg(args[0]);
                    self.emit(MInst::VexUnImm256 { op: sse::VPERMQ, rd, rn, imm });
                    return Ok(true);
                }
                if op == sse::VPERMD
                    && let Some(src) = self.vpermd_low_half_source(args[0], args[1], inst)
                {
                    let idx = self.reg(args[1]);
                    self.emit(MInst::VexAlu256 { op, rd, rn: idx, rm: src });
                    return Ok(true);
                }
                let a = self.reg(args[0]);
                let b = self.reg(args[1]);
                let (rn, rm) = if swap { (b, a) } else { (a, b) };
                self.emit(MInst::VexAlu256 { op, rd, rn, rm });
            }
            K::Avx2BinaryImm256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit binary immediate intrinsic signature");
                }
                let imm = imm.unwrap();
                let op = match spec.name {
                    "vpalignr_256" => sse::PALIGNR,
                    "vpblendw_256" => sse::PBLENDW,
                    "vpblendd_256" => sse::VPBLENDD,
                    "vperm2i128_256" => sse::VPERM2I128,
                    "vmpsadbw_256" => sse::MPSADBW,
                    _ => return unsupported(format!("AVX2 256-bit binary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                if op == sse::PALIGNR && self.try_lower_vpalignr_256_edge(args[0], args[1], imm, rd) {
                    return Ok(true);
                }
                // `vpalignr` of a value with itself by whole dwords rotates
                // the dwords of each 128-bit lane: `vpshufd` does the same
                // from one input, in 1 cycle where `vpalignr` takes 2 on
                // Zen 4 (both take 1 elsewhere).
                if let Some(sel) = palignr_self_dword_rotation(op, imm)
                    && self.f.resolve(args[0]) == self.f.resolve(args[1])
                {
                    self.consume(args[1]);
                    let rn = self.reg(args[0]);
                    self.emit(MInst::VexUnImm256 { op: sse::PSHUFD, rd, rn, imm: sel });
                    return Ok(true);
                }
                // A dword blend with zero keeps the dwords of the other input
                // under a mask: `vpand`, which has an `EVEX` form (so may take
                // `ymm16..ymm31`; `vpblendd` has none), and no register holds
                // the zero.
                let zero = |v: Value| self.zero_vector(v) == Some(Type::V256);
                let with_zero = match (op == sse::VPBLENDD, zero(args[0]), zero(args[1])) {
                    (true, true, _) => Some((args[0], args[1], true)),
                    (true, false, true) => Some((args[1], args[0], false)),
                    _ => None,
                };
                if let Some((z, x, zero_first)) = with_zero {
                    self.consume(z);
                    let rn = self.reg(x);
                    let idx = self.const256_idx(blend_zero_mask(imm, zero_first));
                    self.emit(MInst::VexAluPool256 { op: sse::PAND, rd, rn, idx });
                    return Ok(true);
                }
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAluImm256 { op, rd, rn, rm, imm });
            }
            K::Vpclmulqdq256 => {
                // `VEX.256.66.0F3A.WIG 44 /r ib` is its own CPUID bit: AVX2
                // does not provide it, and it does not need AVX2.
                if !self.c.vpclmulqdq {
                    return unsupported(format!(
                        "VPCLMULQDQ intrinsic `{}` requires the `vpclmulqdq` target feature",
                        spec.name
                    ));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("VPCLMULQDQ 256-bit intrinsic signature");
                }
                // Bits 0 and 4 select the qword of each operand in every
                // 128-bit lane; the processor ignores the others.
                let imm = imm.unwrap() & 0x11;
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAluImm256 { op: sse::PCLMULQDQ, rd, rn, rm, imm });
            }
            K::Avx2ShiftCount256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params[0].ty != Type::V256
                    || sig.params[1].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit shift-count intrinsic signature");
                }
                let op = match spec.name {
                    "vpsllw_256" => sse::PSLLW,
                    "vpslld_256" => sse::PSLLD,
                    "vpsllq_256" => sse::PSLLQ,
                    "vpsrlw_256" => sse::PSRLW,
                    "vpsrld_256" => sse::PSRLD,
                    "vpsrlq_256" => sse::PSRLQ,
                    "vpsraw_256" => sse::PSRAW,
                    "vpsrad_256" => sse::PSRAD,
                    _ => return unsupported(format!("AVX2 256-bit shift-count intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAlu256 { op, rd, rn, rm });
            }
            K::Avx2ShiftImm256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit shift-imm intrinsic signature");
                }
                let amt = imm.unwrap();
                let ext = match spec.name {
                    "vpslldq_256" => 7,
                    "vpsrldq_256" => 3,
                    _ => return unsupported(format!("AVX2 256-bit shift-imm intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                if amt < 16
                    && let Some(d_and) = self.fusable(args[0], inst)
                    && let InstData::VBinary { op: BinaryOp::Band, args: [ba, bb], .. } = *self.f.inst(d_and)
                {
                    let mask_and_data = self
                        .const_qwords(bb)
                        .map(|q| (q, ba, bb))
                        .or_else(|| self.const_qwords(ba).map(|q| (q, bb, ba)));
                    if let Some((q, data, mask_v)) = mask_and_data
                        && q.len() == 4
                        && q[0] == q[2]
                        && q[1] == q[3]
                    {
                        let mut bytes = [0u8; 16];
                        bytes[..8].copy_from_slice(&q[0].to_le_bytes());
                        bytes[8..].copy_from_slice(&q[1].to_le_bytes());
                        if bytes.iter().all(|&b| b == 0 || b == 0xff) {
                            let mut shuf = [0x80u8; 16];
                            for (j, dst) in shuf.iter_mut().enumerate() {
                                let src = if ext == 3 {
                                    j + amt as usize
                                } else if j >= amt as usize {
                                    j - amt as usize
                                } else {
                                    16
                                };
                                if src < 16 && bytes[src] == 0xff {
                                    *dst = src as u8;
                                }
                            }
                            let lo = u64::from_le_bytes(shuf[..8].try_into().unwrap());
                            let hi = u64::from_le_bytes(shuf[8..].try_into().unwrap());
                            self.fuse(d_and);
                            self.consume(mask_v);
                            let rn = self.reg(data);
                            self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd, rn, bits: [lo, hi], wide: true });
                            return Ok(true);
                        }
                    }
                }
                let rn = self.reg(args[0]);
                self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext, rd, rn, amt });
            }
            K::Avx2Unary256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit unary intrinsic signature");
                }
                let op = match spec.name {
                    "vpabsb_256" => sse::PABSB,
                    "vpabsw_256" => sse::PABSW,
                    "vpabsd_256" => sse::PABSD,
                    _ => return unsupported(format!("AVX2 256-bit unary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUn256 { op, rd, rn });
            }
            K::Avx2UnaryImm256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit unary immediate intrinsic signature");
                }
                let imm = imm.unwrap();
                let op = match spec.name {
                    "vpshufd_256" => sse::PSHUFD,
                    "vpshufhw_256" => sse::PSHUFHW,
                    "vpshuflw_256" => sse::PSHUFLW,
                    "vpermq_256" => sse::VPERMQ,
                    _ => return unsupported(format!("AVX2 256-bit unary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUnImm256 { op, rd, rn, imm });
            }
            K::Avx2Widen128To256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 128-to-256 widen intrinsic signature");
                }
                let op = match spec.name {
                    "vpbroadcastb_256" => sse::VPBROADCASTB,
                    "vpbroadcastw_256" => sse::VPBROADCASTW,
                    "vpbroadcastd_256" => sse::VPBROADCASTD,
                    "vpbroadcastq_256" => sse::VPBROADCASTQ,
                    "vpmovsxbw_256" => sse::PMOVSXBW,
                    "vpmovsxbd_256" => sse::PMOVSXBD,
                    "vpmovsxbq_256" => sse::PMOVSXBQ,
                    "vpmovsxwd_256" => sse::PMOVSXWD,
                    "vpmovsxwq_256" => sse::PMOVSXWQ,
                    "vpmovsxdq_256" => sse::PMOVSXDQ,
                    "vpmovzxbw_256" => sse::PMOVZXBW,
                    "vpmovzxbd_256" => sse::PMOVZXBD,
                    "vpmovzxbq_256" => sse::PMOVZXBQ,
                    "vpmovzxwd_256" => sse::PMOVZXWD,
                    "vpmovzxwq_256" => sse::PMOVZXWQ,
                    "vpmovzxdq_256" => sse::PMOVZXDQ,
                    _ => return unsupported(format!("AVX2 128-to-256 widen intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                if let Some(read_bytes) = Self::pmovzx_read_bytes_256(op) {
                    if let Some(mem) = self.pmovzx_mem_operand(args[0], inst, read_bytes) {
                        self.emit(MInst::VexUnMem256 { op, rd, mem });
                        return Ok(true);
                    }
                    if let Some(mem) = self.pmovzx_half_mem_operand(args[0], inst, read_bytes) {
                        self.emit(MInst::VUnMem { op, rd, mem });
                        return Ok(true);
                    }
                    let src = self.pmovzx_unwrap_low64(args[0], inst, read_bytes);
                    let rn = self.reg(src);
                    self.emit(MInst::VexUn256 { op, rd, rn });
                    return Ok(true);
                }
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUn256 { op, rd, rn });
            }
            K::Avx2Insert128 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params[0].ty != Type::V256
                    || sig.params[1].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 vinserti128 intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAluImm256 { op: sse::VINSERTI128, rd, rn, rm, imm: imm.unwrap() & 1 });
            }
            K::Avx2Blendv256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 vpblendvb intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let mask = self.reg(args[2]);
                self.emit(MInst::VexBlendv256 { op: sse::VPBLENDVB, rd, rn, rm, mask });
            }
            K::AvxPtest256 => {
                if !self.c.avx {
                    return unsupported(format!("AVX intrinsic `{}` requires the `avx` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::I32
                {
                    return unsupported("AVX vptest intrinsic signature");
                }
                let cc = match spec.name {
                    "vptestz_256" => Cc::E,
                    "vptestc_256" => Cc::B,
                    "vptestnzc_256" => Cc::A,
                    _ => return unsupported(format!("AVX vptest intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexPtest256 { cc, rd, rn, rm });
            }
            K::Avx2Binary128 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("AVX2 128-bit binary intrinsic signature");
                }
                let op = match spec.name {
                    "vpsllvd_128" => sse::VPSLLVD,
                    "vpsllvq_128" => sse::VPSLLVQ,
                    "vpsrlvd_128" => sse::VPSRLVD,
                    "vpsrlvq_128" => sse::VPSRLVQ,
                    "vpsravd_128" => sse::VPSRAVD,
                    _ => return unsupported(format!("AVX2 128-bit binary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
            }
            K::Fence => {
                if !args.is_empty() || !sig.params.is_empty() || !sig.returns.is_empty() {
                    return unsupported("fence intrinsic signature");
                }
                let mi = match spec.name {
                    "mfence" => MInst::Mfence,
                    "lfence" => MInst::Lfence,
                    "sfence" => MInst::Sfence,
                    _ => return unsupported(format!("fence intrinsic {}", spec.name)),
                };
                self.emit(mi);
            }
            K::Prefetch => {
                if args.len() != 4
                    || sig.params.iter().map(|p| p.ty).collect::<Vec<_>>() != [Type::PTR, Type::I32, Type::I32, Type::I32]
                    || !sig.returns.is_empty()
                {
                    return unsupported("prefetch intrinsic signature");
                }
                // Hint expressions are normally constant after optimization.
                // At O0 an unresolved hint may conservatively use T0: prefetch
                // locality, read/write intent, and cache type are advisory.
                let locality = self.iconst(args[2]).filter(|&k| k < 4).unwrap_or(3) as usize;
                let instruction_cache = self.iconst(args[3]) == Some(0);
                for &hint in &args[1..] {
                    self.consume(hint);
                }
                if instruction_cache {
                    self.consume(args[0]);
                } else {
                    let base = self.reg(args[0]);
                    self.emit(MInst::Prefetch { hint: [0, 3, 2, 1][locality], mem: AMode::Base { base, disp: 0 } });
                }
            }
            K::SseBinaryImm => {
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE binary immediate intrinsic signature");
                }
                let raw_imm = imm.unwrap();
                let (op, imm) = match spec.name {
                    "pclmulqdq" => (sse::PCLMULQDQ, raw_imm & 0x11),
                    "sha1rnds4" => (sse::SHA1RNDS4, raw_imm),
                    "roundss" => (sse::ROUNDSS, raw_imm),
                    "roundsd" => (sse::ROUNDSD, raw_imm),
                    "insertps" => (sse::INSERTPS, raw_imm),
                    "dpps" => (sse::DPPS, raw_imm),
                    "dppd" => (sse::DPPD, raw_imm),
                    "mpsadbw" => (sse::MPSADBW, raw_imm),
                    "cmpps" => (sse::CMPPS, raw_imm),
                    "cmpss" => (sse::CMPSS, raw_imm),
                    "cmppd" => (sse::CMPPD, raw_imm),
                    "cmpsd" => (sse::CMPSD, raw_imm),
                    _ => return unsupported(format!("SSE binary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VAluImm { op, rd, rn, rm, imm });
            }
            K::SseEstimate => {
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE estimate intrinsic signature");
                }
                let (op, scalar) = match spec.name {
                    "rcpps" => (sse::RCPPS, false),
                    "rcpss" => (sse::RCPSS, true),
                    "rsqrtps" => (sse::RSQRTPS, false),
                    "rsqrtss" => (sse::RSQRTSS, true),
                    _ => return unsupported(format!("SSE estimate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                if scalar {
                    // RCPSS/RSQRTSS leave the destination's upper lanes alone;
                    // LLVM requires the source's upper lanes in the result.
                    self.emit(MInst::VAlu { op, comm: false, rd, rn, rm: rn });
                } else {
                    self.emit(MInst::VUn { op, rd, rn });
                }
            }
            K::SseConvert => {
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE conversion intrinsic signature");
                }
                let op = match spec.name {
                    "cvtps2dq" => sse::CVTPS2DQ,
                    "cvttps2dq" => sse::CVTTPS2DQ,
                    "cvtpd2dq" => sse::CVTPD2DQ,
                    "cvttpd2dq" => sse::CVTTPD2DQ,
                    _ => return unsupported(format!("SSE conversion intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                // Native conversion honors MXCSR and returns integer-indefinite
                // on invalid inputs. The double forms also clear the upper lanes.
                self.emit(MInst::VUn { op, rd, rn });
            }
            K::SseScalarCvtToSi => {
                let (truncate, isz, fsz) = match spec.name {
                    "cvtss2si" => (false, Sz::L, FSz::S),
                    "cvttss2si" => (true, Sz::L, FSz::S),
                    "cvtss2si64" => (false, Sz::Q, FSz::S),
                    "cvttss2si64" => (true, Sz::Q, FSz::S),
                    "cvtsd2si" => (false, Sz::L, FSz::D),
                    "cvttsd2si" => (true, Sz::L, FSz::D),
                    "cvtsd2si64" => (false, Sz::Q, FSz::D),
                    "cvttsd2si64" => (true, Sz::Q, FSz::D),
                    _ => return unsupported(format!("SSE scalar conversion intrinsic {}", spec.name)),
                };
                let ret_ty = if isz == Sz::Q { Type::I64 } else { Type::I32 };
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != ret_ty
                {
                    return unsupported("SSE scalar float-to-int intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::CvtFToSi { truncate, isz, fsz, rd, rn });
            }
            K::SseBinary => {
                if args.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.params.len() != 2
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE binary intrinsic signature");
                }
                let op = match spec.name {
                    "pmulhw" => sse::PMULHW,
                    "pmulhuw" => sse::PMULHUW,
                    "pmaddubsw" => sse::PMADDUBSW,
                    "psignb" => sse::PSIGNB,
                    "psignw" => sse::PSIGNW,
                    "psignd" => sse::PSIGND,
                    "pmulhrsw" => sse::PMULHRSW,
                    "packusdw" => sse::PACKUSDW,
                    "pshufb" => sse::PSHUFB,
                    "pavgb" => sse::PAVGB,
                    "pavgw" => sse::PAVGW,
                    "pmaddwd" => sse::PMADDWD,
                    "psadbw" => sse::PSADBW,
                    "packsswb" => sse::PACKSSWB,
                    "packssdw" => sse::PACKSSDW,
                    "packuswb" => sse::PACKUSWB,
                    "minps" => sse::MINPS,
                    "maxps" => sse::MAXPS,
                    "minss" => sse::MINSS,
                    "maxss" => sse::MAXSS,
                    "minpd" => sse::MINPD,
                    "maxpd" => sse::MAXPD,
                    "minsd" => sse::MINSD,
                    "maxsd" => sse::MAXSD,
                    "psllw" => sse::PSLLW,
                    "pslld" => sse::PSLLD,
                    "psllq" => sse::PSLLQ,
                    "psrlw" => sse::PSRLW,
                    "psrld" => sse::PSRLD,
                    "psrlq" => sse::PSRLQ,
                    "psraw" => sse::PSRAW,
                    "psrad" => sse::PSRAD,
                    "aesenc" => sse::AESENC,
                    "aesenclast" => sse::AESENCLAST,
                    "aesdec" => sse::AESDEC,
                    "aesdeclast" => sse::AESDECLAST,
                    "sha1nexte" => sse::SHA1NEXTE,
                    "sha1msg1" => sse::SHA1MSG1,
                    "sha1msg2" => sse::SHA1MSG2,
                    "sha256msg1" => sse::SHA256MSG1,
                    "sha256msg2" => sse::SHA256MSG2,
                    _ => return unsupported(format!("SSE binary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                if op == sse::PSHUFB && self.try_lower_const_pshufb_128(args[0], args[1], rd) {
                    return Ok(true);
                }
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                // Operand order matters for shifts, NaNs and signed zero. Scalar forms
                // also retain the upper lanes of the first operand.
                self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
            }
            K::SseUnary => {
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE unary intrinsic signature");
                }
                let op = match spec.name {
                    "aesimc" => sse::AESIMC,
                    "phminposuw" => sse::PHMINPOSUW,
                    _ => return unsupported(format!("SSE unary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VUn { op, rd, rn });
            }
            K::SseUnaryImm => {
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE unary immediate intrinsic signature");
                }
                let op = match spec.name {
                    "aeskeygenassist" => sse::AESKEYGENASSIST,
                    "roundps" => sse::ROUNDPS,
                    "roundpd" => sse::ROUNDPD,
                    _ => return unsupported(format!("SSE unary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VUnImm { op, rd, rn, imm: imm.unwrap() });
            }
            K::Sha256Rnds2 => {
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SHA256RNDS2 intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let rk = self.reg(args[2]);
                self.emit(MInst::VMov { rd: rr(xmm(0)), rn: rk });
                self.emit(MInst::Sha256Rnds2 { rd, rn, rm });
            }
            K::Bmi => {
                let (op, sz, ty) = match spec.name {
                    "bextr_32" => (BmiOp::Bextr, Sz::L, Type::I32),
                    "bextr_64" => (BmiOp::Bextr, Sz::Q, Type::I64),
                    "bzhi_32" => (BmiOp::Bzhi, Sz::L, Type::I32),
                    "bzhi_64" => (BmiOp::Bzhi, Sz::Q, Type::I64),
                    "pdep_32" => (BmiOp::Pdep, Sz::L, Type::I32),
                    "pdep_64" => (BmiOp::Pdep, Sz::Q, Type::I64),
                    "pext_32" => (BmiOp::Pext, Sz::L, Type::I32),
                    "pext_64" => (BmiOp::Pext, Sz::Q, Type::I64),
                    _ => return unsupported(format!("BMI1/BMI2 intrinsic {}", spec.name)),
                };
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params[0].ty != ty
                    || sig.params[1].ty != ty
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != ty
                {
                    return unsupported("BMI1/BMI2 intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::Bmi { op, sz, rd, rn, rm });
            }
            K::Crc32 => {
                let (sz, acc_ty, src_ty) = match spec.name {
                    "crc32_8" => (Sz::B, Type::I32, Type::I8),
                    "crc32_16" => (Sz::W, Type::I32, Type::I16),
                    "crc32_32" => (Sz::L, Type::I32, Type::I32),
                    "crc32_64" => (Sz::Q, Type::I64, Type::I64),
                    _ => return unsupported(format!("SSE4.2 CRC32 intrinsic {}", spec.name)),
                };
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params[0].ty != acc_ty
                    || sig.params[1].ty != src_ty
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != acc_ty
                {
                    return unsupported("SSE4.2 CRC32 intrinsic signature");
                }
                // Fold a single-use exact-width non-volatile load into `crc32`'s
                // memory operand (`wave28_affine_range_bce.lean`: `crc32_fold_refines`).
                // `fusable` enforces same-block, single-use, non-volatile, and
                // `inst_color[d] == inst_color[inst]` (no intervening store, impure
                // call, memop, trap, or sync barrier); the scan below additionally
                // forbids intervening volatile/atomic loads and, for trapping loads,
                // any intervening trapping instruction so fault ordering is exact.
                let can_fold = self.f.resolve(args[0]) != self.f.resolve(args[1])
                    && self.fusable(args[1], inst).is_some_and(|d| {
                        let InstData::Load { ty: lty, flags, .. } = *self.f.inst(d) else {
                            return false;
                        };
                        if lty != src_ty || flags.contains(MemFlags::VOLATILE) {
                            return false;
                        }
                        let notrap = flags.contains(MemFlags::NOTRAP);
                        let insts = self.f.block_insts(Block(self.cur_block));
                        let mut k = self.cur_pos;
                        while k > 0 {
                            k -= 1;
                            let mid = insts[k];
                            if mid == d {
                                return true;
                            }
                            match *self.f.inst(mid) {
                                InstData::Load { flags: mf, .. } => {
                                    if mf.contains(MemFlags::VOLATILE)
                                        || (!notrap && !mf.contains(MemFlags::NOTRAP))
                                    {
                                        return false;
                                    }
                                }
                                InstData::AtomicLoad { .. } | InstData::Trap { .. } => return false,
                                InstData::Binary {
                                    op: BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem,
                                    ..
                                } if !notrap => return false,
                                _ => {}
                            }
                        }
                        false
                    });
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                if can_fold && let Some(mem) = self.mem_operand(args[1], inst, src_ty) {
                    self.emit(MInst::Crc32Mem { sz, rd, rn, mem });
                } else {
                    let rm = self.reg(args[1]);
                    self.emit(MInst::Crc32 { sz, rd, rn, rm });
                }
            }
            K::Fma => {
                if !self.c.fma {
                    return unsupported("FMA3 instructions require the `fma` target feature on x86-64");
                }
                let (mut op, kind, ty) = match spec.name {
                    "vfmadd_ss" => (FmaOp::Fmadd, FmaKind::Ss, Type::F32),
                    "vfmadd_sd" => (FmaOp::Fmadd, FmaKind::Sd, Type::F64),
                    "vfmsub_ss" => (FmaOp::Fmsub, FmaKind::Ss, Type::F32),
                    "vfmsub_sd" => (FmaOp::Fmsub, FmaKind::Sd, Type::F64),
                    "vfnmadd_ss" => (FmaOp::Fnmadd, FmaKind::Ss, Type::F32),
                    "vfnmadd_sd" => (FmaOp::Fnmadd, FmaKind::Sd, Type::F64),
                    "vfnmsub_ss" => (FmaOp::Fnmsub, FmaKind::Ss, Type::F32),
                    "vfnmsub_sd" => (FmaOp::Fnmsub, FmaKind::Sd, Type::F64),
                    "vfmadd_ps_128" => (FmaOp::Fmadd, FmaKind::Ps128, Type::V128),
                    "vfmadd_pd_128" => (FmaOp::Fmadd, FmaKind::Pd128, Type::V128),
                    "vfmsub_ps_128" => (FmaOp::Fmsub, FmaKind::Ps128, Type::V128),
                    "vfmsub_pd_128" => (FmaOp::Fmsub, FmaKind::Pd128, Type::V128),
                    "vfnmadd_ps_128" => (FmaOp::Fnmadd, FmaKind::Ps128, Type::V128),
                    "vfnmadd_pd_128" => (FmaOp::Fnmadd, FmaKind::Pd128, Type::V128),
                    "vfnmsub_ps_128" => (FmaOp::Fnmsub, FmaKind::Ps128, Type::V128),
                    "vfnmsub_pd_128" => (FmaOp::Fnmsub, FmaKind::Pd128, Type::V128),
                    "vfmaddsub_ps_128" => (FmaOp::Fmaddsub, FmaKind::Ps128, Type::V128),
                    "vfmaddsub_pd_128" => (FmaOp::Fmaddsub, FmaKind::Pd128, Type::V128),
                    "vfmsubadd_ps_128" => (FmaOp::Fmsubadd, FmaKind::Ps128, Type::V128),
                    "vfmsubadd_pd_128" => (FmaOp::Fmsubadd, FmaKind::Pd128, Type::V128),
                    "vfmadd_ps_256" => (FmaOp::Fmadd, FmaKind::Ps256, Type::V256),
                    "vfmadd_pd_256" => (FmaOp::Fmadd, FmaKind::Pd256, Type::V256),
                    "vfmsub_ps_256" => (FmaOp::Fmsub, FmaKind::Ps256, Type::V256),
                    "vfmsub_pd_256" => (FmaOp::Fmsub, FmaKind::Pd256, Type::V256),
                    "vfnmadd_ps_256" => (FmaOp::Fnmadd, FmaKind::Ps256, Type::V256),
                    "vfnmadd_pd_256" => (FmaOp::Fnmadd, FmaKind::Pd256, Type::V256),
                    "vfnmsub_ps_256" => (FmaOp::Fnmsub, FmaKind::Ps256, Type::V256),
                    "vfnmsub_pd_256" => (FmaOp::Fnmsub, FmaKind::Pd256, Type::V256),
                    "vfmaddsub_ps_256" => (FmaOp::Fmaddsub, FmaKind::Ps256, Type::V256),
                    "vfmaddsub_pd_256" => (FmaOp::Fmaddsub, FmaKind::Pd256, Type::V256),
                    "vfmsubadd_ps_256" => (FmaOp::Fmsubadd, FmaKind::Ps256, Type::V256),
                    "vfmsubadd_pd_256" => (FmaOp::Fmsubadd, FmaKind::Pd256, Type::V256),
                    _ => return unsupported(format!("FMA3 intrinsic {}", spec.name)),
                };
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params.iter().any(|p| p.ty != ty)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != ty
                {
                    return unsupported("FMA3 intrinsic signature");
                }
                let (mut a, mut b, mut c) = (args[0], args[1], args[2]);
                // Fuse single-use `fneg` on inputs of `vfmadd_*` into `vfmsub`/`vfnmadd`/`vfnmsub`.
                if op == FmaOp::Fmadd {
                    let expected_shape = match kind {
                        FmaKind::Ps128 => Some(VecShape::F32x4),
                        FmaKind::Pd128 => Some(VecShape::F64x2),
                        FmaKind::Ps256 => Some(VecShape::F32x8),
                        FmaKind::Pd256 => Some(VecShape::F64x4),
                        FmaKind::Ss | FmaKind::Sd => None,
                    };
                    let strip_fneg = |me: &mut Self, v: Value| -> Option<Value> {
                        let d = me.fusable(v, inst)?;
                        let inner = match *me.f.inst(d) {
                            InstData::Unary { op: UnaryOp::Fneg, arg, .. } if expected_shape.is_none() => arg,
                            InstData::VUnary { op: UnaryOp::Fneg, shape, arg } if expected_shape == Some(shape) => arg,
                            _ => return None,
                        };
                        me.fuse(d);
                        Some(inner)
                    };
                    let mut neg_prod = false;
                    let mut neg_acc = false;
                    if let Some(inner) = strip_fneg(self, a) {
                        a = inner;
                        neg_prod = !neg_prod;
                    }
                    if let Some(inner) = strip_fneg(self, b) {
                        b = inner;
                        neg_prod = !neg_prod;
                    }
                    if let Some(inner) = strip_fneg(self, c) {
                        c = inner;
                        neg_acc = true;
                    }
                    op = match (neg_prod, neg_acc) {
                        (false, false) => FmaOp::Fmadd,
                        (false, true) => FmaOp::Fmsub,
                        (true, false) => FmaOp::Fnmadd,
                        (true, true) => FmaOp::Fnmsub,
                    };
                }
                let rd = self.vreg(self.f.first_result(inst));
                let ra = self.reg(a);
                let rb = self.reg(b);
                let rc = self.reg(c);
                self.emit(MInst::Fma { op, kind, rd, ra, rb, rc });
            }
            K::AvxFloatBinary256 => {
                if !self.c.avx {
                    return unsupported("AVX 256-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX 256-bit float binary intrinsic signature");
                }
                let op = match spec.name {
                    "minps_256" => sse::MINPS,
                    "maxps_256" => sse::MAXPS,
                    "minpd_256" => sse::MINPD,
                    "maxpd_256" => sse::MAXPD,
                    "haddps_256" => sse::HADDPS,
                    "haddpd_256" => sse::HADDPD,
                    "hsubps_256" => sse::HSUBPS,
                    "hsubpd_256" => sse::HSUBPD,
                    "addsubps_256" => sse::ADDSUBPS,
                    "addsubpd_256" => sse::ADDSUBPD,
                    "unpcklps_256" => sse::UNPCKLPS,
                    "unpckhps_256" => sse::UNPCKHPS,
                    "unpcklpd_256" => sse::UNPCKLPD,
                    "unpckhpd_256" => sse::UNPCKHPD,
                    "permilvar_ps_256" => sse::PERMILPS_VAR,
                    "permilvar_pd_256" => sse::PERMILPD_VAR,
                    _ => return unsupported(format!("AVX 256-bit float binary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAlu256 { op, rd, rn, rm });
            }
            K::AvxFloatBinary128 => {
                if !self.c.avx {
                    return unsupported("AVX 128-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("AVX 128-bit float binary intrinsic signature");
                }
                let op = match spec.name {
                    "permilvar_ps_128" => sse::PERMILPS_VAR,
                    "permilvar_pd_128" => sse::PERMILPD_VAR,
                    _ => return unsupported(format!("AVX 128-bit float binary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
            }
            K::AvxFloatBinaryImm256 => {
                if !self.c.avx {
                    return unsupported("AVX 256-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX 256-bit float binary immediate intrinsic signature");
                }
                let raw_imm = imm.unwrap();
                // Fuse `vblendps/pd(vadd(x, y), vsub(x, y), 0x55/0x05)` -> `vaddsubps/pd(x, y)`
                // (emitted by stdarch `_mm256_addsub_ps` / `_mm256_addsub_pd`).
                if ((spec.name == "blendps_256" && raw_imm == 0x55)
                    || (spec.name == "blendpd_256" && (raw_imm & 0x0F) == 0x05))
                    && let (Some(d1), Some(d2)) = (self.fusable(args[0], inst), self.fusable(args[1], inst))
                    && d1 != d2
                    && let (
                        InstData::VBinary { op: BinaryOp::Fadd, shape: s1, args: [x1, y1] },
                        InstData::VBinary { op: BinaryOp::Fsub, shape: s2, args: [x2, y2] },
                    ) = (*self.f.inst(d1), *self.f.inst(d2))
                    && s1 == s2
                    && ((spec.name == "blendps_256" && s1 == VecShape::F32x8)
                        || (spec.name == "blendpd_256" && s1 == VecShape::F64x4))
                    && self.f.resolve(x1) == self.f.resolve(x2)
                    && self.f.resolve(y1) == self.f.resolve(y2)
                {
                    self.fuse(d1);
                    self.fuse(d2);
                    let rd = self.vreg(self.f.first_result(inst));
                    let rn = self.reg(x1);
                    let rm = self.reg(y1);
                    self.consume(x2);
                    self.consume(y2);
                    let op = if spec.name == "blendps_256" { sse::ADDSUBPS } else { sse::ADDSUBPD };
                    self.emit(MInst::VexAlu256 { op, rd, rn, rm });
                    return Ok(true);
                }
                let op = match spec.name {
                    "cmpps_256" => sse::CMPPS,
                    "cmppd_256" => sse::CMPPD,
                    "dpps_256" => sse::DPPS,
                    "blendps_256" => sse::BLENDPS,
                    "blendpd_256" => sse::BLENDPD,
                    "shufps_256" => sse::SHUFPS,
                    "shufpd_256" => sse::SHUFPD,
                    "perm2f128_256" => sse::PERM2F128,
                    _ => return unsupported(format!("AVX 256-bit float binary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAluImm256 { op, rd, rn, rm, imm: raw_imm });
            }
            K::AvxFloatBinaryImm128 => {
                if !self.c.avx {
                    return unsupported("AVX 128-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("AVX 128-bit float binary immediate intrinsic signature");
                }
                let op = match spec.name {
                    "vcmpps_128" => sse::CMPPS,
                    "vcmppd_128" => sse::CMPPD,
                    "vcmpss" => sse::CMPSS,
                    "vcmpsd" => sse::CMPSD,
                    _ => return unsupported(format!("AVX 128-bit float binary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VAluImm { op, rd, rn, rm, imm: imm.unwrap() });
            }
            K::AvxFloatUnary256 => {
                if !self.c.avx {
                    return unsupported("AVX 256-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX 256-bit float unary intrinsic signature");
                }
                let op = match spec.name {
                    "rcpps_256" => sse::RCPPS,
                    "rsqrtps_256" => sse::RSQRTPS,
                    "movsldup_256" => sse::MOVSLDUP,
                    "movshdup_256" => sse::MOVSHDUP,
                    "movddup_256" => sse::MOVDDUP,
                    "cvtdq2ps_256" => sse::CVTDQ2PS,
                    "cvtps2dq_256" => sse::CVTPS2DQ,
                    "cvttps2dq_256" => sse::CVTTPS2DQ,
                    _ => return unsupported(format!("AVX 256-bit float unary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUn256 { op, rd, rn });
            }
            K::AvxFloatUnaryImm256 => {
                if !self.c.avx {
                    return unsupported("AVX 256-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX 256-bit float unary immediate intrinsic signature");
                }
                let op = match spec.name {
                    "roundps_256" => sse::ROUNDPS,
                    "roundpd_256" => sse::ROUNDPD,
                    "permilps_256" => sse::PERMILPS_IMM,
                    "permilpd_256" => sse::PERMILPD_IMM,
                    _ => return unsupported(format!("AVX 256-bit float unary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUnImm256 { op, rd, rn, imm: imm.unwrap() });
            }
            K::AvxFloatUnaryImm128 => {
                if !self.c.avx {
                    return unsupported("AVX 128-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("AVX 128-bit float unary immediate intrinsic signature");
                }
                let op = match spec.name {
                    "permilps_128" => sse::PERMILPS_IMM,
                    "permilpd_128" => sse::PERMILPD_IMM,
                    _ => return unsupported(format!("AVX 128-bit float unary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VUnImm { op, rd, rn, imm: imm.unwrap() });
            }
            K::AvxFloatConvert => {
                if !self.c.avx {
                    return unsupported("AVX float conversion instructions require the `avx` target feature on x86-64");
                }
                let (op, in_ty, out_ty) = match spec.name {
                    "cvtdq2pd_256" => (sse::CVTDQ2PD, Type::V128, Type::V256),
                    "cvtps2pd_256" => (sse::CVTPS2PD, Type::V128, Type::V256),
                    "cvtpd2dq_256" => (sse::CVTPD2DQ, Type::V256, Type::V128),
                    "cvttpd2dq_256" => (sse::CVTTPD2DQ, Type::V256, Type::V128),
                    "cvtpd2ps_256" => (sse::CVTPD2PS, Type::V256, Type::V128),
                    _ => return unsupported(format!("AVX float conversion intrinsic {}", spec.name)),
                };
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != in_ty
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != out_ty
                {
                    return unsupported("AVX float conversion intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUn256 { op, rd, rn });
            }
            K::F16cExtend => {
                // Its own CPUID bit: neither AVX nor AVX2 provides it.
                if !self.c.f16c {
                    return unsupported(format!("F16C intrinsic `{}` requires the `f16c` target feature", spec.name));
                }
                let (wide, out_ty) = match spec.name {
                    "vcvtph2ps_128" => (false, Type::V128),
                    "vcvtph2ps_256" => (true, Type::V256),
                    _ => return unsupported(format!("F16C extension intrinsic {}", spec.name)),
                };
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != out_ty
                {
                    return unsupported("F16C extension intrinsic signature");
                }
                let op = sse::VCVTPH2PS;
                let rd = self.vreg(self.f.first_result(inst));
                // It reads as many bytes as a `pmovzx` of as many words; the
                // 128-bit form takes the low half of a 16-byte load too.
                let src = if wide { args[0] } else { self.pmovzx_unwrap_low64(args[0], inst, 8) };
                let mem = if wide { None } else { self.pmovzx_mem_operand(src, inst, 8) };
                let mem = mem.or_else(|| self.pmovzx_mem_operand(src, inst, 16));
                if let Some(mem) = mem {
                    self.emit(if wide { MInst::VexUnMem256 { op, rd, mem } } else { MInst::VUnMem { op, rd, mem } });
                } else if wide {
                    let rn = self.reg(src);
                    self.emit(MInst::VexUn256 { op, rd, rn });
                } else {
                    let rn = self.low_qword_reg(src, inst);
                    self.emit(MInst::VUn { op, rd, rn });
                }
            }
            K::F16cTruncate => {
                if !self.c.f16c {
                    return unsupported(format!("F16C intrinsic `{}` requires the `f16c` target feature", spec.name));
                }
                let (wide, in_ty) = match spec.name {
                    "vcvtps2ph_128" => (false, Type::V128),
                    "vcvtps2ph_256" => (true, Type::V256),
                    _ => return unsupported(format!("F16C truncation intrinsic {}", spec.name)),
                };
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != in_ty
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("F16C truncation intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::Vcvtps2ph { wide, rd, rn, imm: imm.unwrap() });
            }
            K::AvxBlendv => {
                if !self.c.avx {
                    return unsupported("AVX blendv instructions require the `avx` target feature on x86-64");
                }
                let (op, wide, ty) = match spec.name {
                    "blendvps_128" => (sse::BLENDVPS, false, Type::V128),
                    "blendvpd_128" => (sse::BLENDVPD, false, Type::V128),
                    "blendvps_256" => (sse::BLENDVPS, true, Type::V256),
                    "blendvpd_256" => (sse::BLENDVPD, true, Type::V256),
                    _ => return unsupported(format!("AVX blendv intrinsic {}", spec.name)),
                };
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params.iter().any(|p| p.ty != ty)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != ty
                {
                    return unsupported("AVX blendv intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let mask = self.reg(args[2]);
                self.emit(MInst::VexBlendv { op, wide, rd, rn, rm, mask });
            }
            K::AvxVtest => {
                if !self.c.avx {
                    return unsupported("AVX vtest instructions require the `avx` target feature on x86-64");
                }
                let (op, cc, wide, ty) = match spec.name {
                    "vtestz_ps_128" => (sse::VTESTPS, Cc::E, false, Type::V128),
                    "vtestc_ps_128" => (sse::VTESTPS, Cc::B, false, Type::V128),
                    "vtestnzc_ps_128" => (sse::VTESTPS, Cc::A, false, Type::V128),
                    "vtestz_pd_128" => (sse::VTESTPD, Cc::E, false, Type::V128),
                    "vtestc_pd_128" => (sse::VTESTPD, Cc::B, false, Type::V128),
                    "vtestnzc_pd_128" => (sse::VTESTPD, Cc::A, false, Type::V128),
                    "vtestz_ps_256" => (sse::VTESTPS, Cc::E, true, Type::V256),
                    "vtestc_ps_256" => (sse::VTESTPS, Cc::B, true, Type::V256),
                    "vtestnzc_ps_256" => (sse::VTESTPS, Cc::A, true, Type::V256),
                    "vtestz_pd_256" => (sse::VTESTPD, Cc::E, true, Type::V256),
                    "vtestc_pd_256" => (sse::VTESTPD, Cc::B, true, Type::V256),
                    "vtestnzc_pd_256" => (sse::VTESTPD, Cc::A, true, Type::V256),
                    _ => return unsupported(format!("AVX vtest intrinsic {}", spec.name)),
                };
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != ty)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::I32
                {
                    return unsupported("AVX vtest intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VTest { op, wide, rn, rm });
                self.emit(MInst::Setcc { cc, rd });
            }
            K::AvxMovmsk256 => {
                if !self.c.avx {
                    return unsupported("AVX 256-bit movmsk instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::I32
                {
                    return unsupported("AVX 256-bit movmsk intrinsic signature");
                }
                let op = match spec.name {
                    "movmskps_256" => sse::MOVMSKPS,
                    "movmskpd_256" => sse::MOVMSKPD,
                    _ => return unsupported(format!("AVX 256-bit movmsk intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexMovmsk256 { op, rd, rn });
            }
            K::AvxBroadcastMem => {
                if !self.c.avx {
                    return unsupported("AVX broadcast instructions require the `avx` target feature on x86-64");
                }
                let (op, wide, out_ty) = match spec.name {
                    "broadcastss_128" => (sse::BROADCASTSS, false, Type::V128),
                    "broadcastss_256" => (sse::BROADCASTSS, true, Type::V256),
                    "broadcastsd_256" => (sse::BROADCASTSD, true, Type::V256),
                    "broadcastf128_256" => (sse::BROADCASTF128, true, Type::V256),
                    _ => return unsupported(format!("AVX broadcast intrinsic {}", spec.name)),
                };
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::PTR
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != out_ty
                {
                    return unsupported("AVX broadcast intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::VexBroadcastMem { op, wide, rd, mem });
            }
            K::AvxMaskLoad => {
                if !self.c.avx {
                    return unsupported("AVX masked load instructions require the `avx` target feature on x86-64");
                }
                let (pd, int, wide, vty) = match spec.name {
                    "maskload_ps_128" => (false, false, false, Type::V128),
                    "maskload_pd_128" => (true, false, false, Type::V128),
                    "maskload_ps_256" => (false, false, true, Type::V256),
                    "maskload_pd_256" => (true, false, true, Type::V256),
                    "maskload_d_128" => (false, true, false, Type::V128),
                    "maskload_q_128" => (true, true, false, Type::V128),
                    "maskload_d_256" => (false, true, true, Type::V256),
                    "maskload_q_256" => (true, true, true, Type::V256),
                    _ => return unsupported(format!("AVX masked load intrinsic {}", spec.name)),
                };
                if int && !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params[0].ty != Type::PTR
                    || sig.params[1].ty != vty
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != vty
                {
                    return unsupported("AVX masked load intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let mask = self.reg(args[1]);
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::VexMaskLoad { pd, int, wide, rd, mask, mem });
            }
            K::AvxMaskStore => {
                if !self.c.avx {
                    return unsupported("AVX masked store instructions require the `avx` target feature on x86-64");
                }
                let (pd, int, wide, vty) = match spec.name {
                    "maskstore_ps_128" => (false, false, false, Type::V128),
                    "maskstore_pd_128" => (true, false, false, Type::V128),
                    "maskstore_ps_256" => (false, false, true, Type::V256),
                    "maskstore_pd_256" => (true, false, true, Type::V256),
                    "maskstore_d_128" => (false, true, false, Type::V128),
                    "maskstore_q_128" => (true, true, false, Type::V128),
                    "maskstore_d_256" => (false, true, true, Type::V256),
                    "maskstore_q_256" => (true, true, true, Type::V256),
                    _ => return unsupported(format!("AVX masked store intrinsic {}", spec.name)),
                };
                if int && !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params[0].ty != Type::PTR
                    || sig.params[1].ty != vty
                    || sig.params[2].ty != vty
                    || !sig.returns.is_empty()
                {
                    return unsupported("AVX masked store intrinsic signature");
                }
                let rs = self.reg(args[2]);
                let mask = self.reg(args[1]);
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::VexMaskStore { pd, int, wide, rs, mask, mem });
            }
            K::AvxVnni => {
                if !self.c.avx || !self.c.features.avxvnni {
                    return unsupported(format!("AVX-VNNI intrinsic `{}` requires the `avxvnni` target feature", spec.name));
                }
                let Some((base, width)) = spec.name.split_once("_avx_") else {
                    return unsupported(format!("AVX-VNNI intrinsic {}", spec.name));
                };
                let op = match base {
                    "vpdpbusd" => VnniOp::Busd,
                    "vpdpbusds" => VnniOp::Busds,
                    "vpdpwssd" => VnniOp::Wssd,
                    "vpdpwssds" => VnniOp::Wssds,
                    _ => return unsupported(format!("AVX-VNNI intrinsic {}", spec.name)),
                };
                let (wide, vty) = if width == "256" { (true, Type::V256) } else { (false, Type::V128) };
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params.iter().any(|p| p.ty != vty)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != vty
                {
                    return unsupported("AVX-VNNI intrinsic signature");
                }
                // The instruction accumulates into its destination: the
                // first operand.
                let rd = self.vreg(self.f.first_result(inst));
                let (ra, rb, rc) = (self.overwritten_reg(args[0]), self.reg(args[1]), self.reg(args[2]));
                self.emit(MInst::VexDot { op, wide, rd, ra, rb, rc });
            }
            K::Gfni => {
                if !self.c.features.gfni {
                    return unsupported(format!("GFNI intrinsic `{}` requires the `gfni` target feature", spec.name));
                }
                let (op, wide) = match spec.name {
                    "gf2p8mulb_128" => (sse::GF2P8MULB, false),
                    "gf2p8mulb_256" => (sse::GF2P8MULB, true),
                    "gf2p8affineqb_128" => (sse::GF2P8AFFINEQB, false),
                    "gf2p8affineqb_256" => (sse::GF2P8AFFINEQB, true),
                    "gf2p8affineinvqb_128" => (sse::GF2P8AFFINEINVQB, false),
                    "gf2p8affineinvqb_256" => (sse::GF2P8AFFINEINVQB, true),
                    _ => return unsupported(format!("GFNI intrinsic {}", spec.name)),
                };
                if wide && !self.c.avx {
                    return unsupported(format!("GFNI intrinsic `{}` requires the `avx` target feature", spec.name));
                }
                let vty = if wide { Type::V256 } else { Type::V128 };
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != vty)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != vty
                {
                    return unsupported("GFNI intrinsic signature");
                }
                // `(x, b)`: the data in the first operand, the multiplier
                // (or the affine matrix) in the second (ModRM.rm).
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                match (imm, wide) {
                    (None, false) => self.emit(MInst::VAlu { op, comm: false, rd, rn, rm }),
                    (Some(imm), false) => self.emit(MInst::VAluImm { op, rd, rn, rm, imm }),
                    (None, true) => self.emit(MInst::VexAlu256 { op, rd, rn, rm }),
                    (Some(imm), true) => self.emit(MInst::VexAluImm256 { op, rd, rn, rm, imm }),
                }
            }
            K::Avx2Gather => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                let Some((base, width)) = spec.name.rsplit_once('_') else {
                    return unsupported(format!("AVX2 gather intrinsic {}", spec.name));
                };
                let op = match base {
                    "vpgatherdd" => GatherOp::Dd,
                    "vpgatherdq" => GatherOp::Dq,
                    "vpgatherqd" => GatherOp::Qd,
                    "vpgatherqq" => GatherOp::Qq,
                    "vgatherdps" => GatherOp::Dps,
                    "vgatherdpd" => GatherOp::Dpd,
                    "vgatherqps" => GatherOp::Qps,
                    "vgatherqpd" => GatherOp::Qpd,
                    _ => return unsupported(format!("AVX2 gather intrinsic {}", spec.name)),
                };
                let wide = width == "256";
                let vt = |w: bool| if w { Type::V256 } else { Type::V128 };
                let (dty, ity) = (vt(op.dst_wide(wide)), vt(op.idx_wide(wide)));
                let scale = imm.unwrap_or(0);
                if args.len() != 4
                    || sig.params.len() != 4
                    || sig.params[0].ty != dty
                    || sig.params[1].ty != Type::PTR
                    || sig.params[2].ty != ity
                    || sig.params[3].ty != dty
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != dty
                    || scale > 3
                {
                    return unsupported("AVX2 gather intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let src = self.reg(args[0]);
                let base = self.reg(args[1]);
                let idx = self.reg(args[2]);
                let mask = self.reg(args[3]);
                let mt = self.new_vec();
                self.emit(MInst::VexGather { op, wide, rd, src, base, idx, scale, disp: 0, mask, mt });
            }
            K::EvexBinary
            | K::EvexBinaryImm
            | K::EvexUnary
            | K::EvexUnaryImm
            | K::EvexInsert
            | K::EvexTernary
            | K::EvexTernaryImm
            | K::EvexMadd52
            | K::EvexDot
            | K::EvexFma
            | K::EvexShiftCount
            | K::EvexCmpMask
            | K::EvexBlendMask
            | K::EvexCompress
            | K::EvexExpand
            | K::EvexNarrow
            | K::EvexUnaryMask
            | K::EvexPermuteZero
            | K::EvexMaskLoad
            | K::EvexMaskStore => self.lower_evex_intrinsic(inst, sig, spec, imm, args)?,
        }
        Ok(true)
    }

    /// The registers a call's results come back in, flattened.
    pub(super) fn ret_regs(&self, abi: &crate::abi::AbiInfo) -> R<SmallVec<[PReg; 4]>> {
        let mut rets: SmallVec<[PReg; 4]> = SmallVec::new();
        for r in &abi.rets {
            match *r {
                ArgLoc::Reg(p) => rets.push(p),
                ArgLoc::RegPair(a, b) => {
                    rets.push(a);
                    rets.push(b);
                }
                _ => return unsupported("stack call result"),
            }
        }
        Ok(rets)
    }

    /// Moves the results of call `inst` out of their ABI registers.
    pub(super) fn emit_call_results(&mut self, inst: Inst, rets: &[PReg]) {
        let f = self.f;
        for (k, r) in f.inst_results(inst).enumerate() {
            if self.c.uses[r.index()] == 0 {
                continue;
            }
            let p = rets[k];
            let rd = self.vreg(r);
            self.emit(copy_inst(self.ty(r), rd, Reg::preg(p)));
        }
    }

    // ------------------------------------------------------------ memops

    fn lower_memop(&mut self, inst: Inst, kind: MemOpKind, args: [Value; 3]) -> R<()> {
        let [dst, src, len] = args;
        let chunk = u64::from(crate::emit::mem_copy_chunk(self.c.avx, self.c.ymm, self.c.zmm, self.c.min_size));
        let cold = self.f.blocks.get(self.cur_block as usize).is_some_and(|b| b.cold) || self.c.opt_size;
        // Inline `memcpy` (up to 8 * chunk bytes hot, 128B cold/-Os, 32B -Oz) and
        // `memmove` (16..=64 bytes): fold base/index/displacement addressing via `amode`,
        // and emit a non-overlapping scalar tail for power-of-two remainders
        // (`wave27_memory_avx_memops_and_copies.lean` §1 `T1_1`, `T1_4`, `C1_1`).
        if let Some(n) = self.iconst(len)
            && super::memop_uses_amode(kind, n, chunk, self.c.min_size, cold)
        {
            self.consume(len);
            let n = n as i32;
            let widest = if kind == MemOpKind::Move { 16 } else { chunk as i32 };
            let mut chunks: SmallVec<[(i32, i32); 10]> = SmallVec::new();
            if n >= 16 {
                let mut off = 0i32;
                for w in [64, 32, 16] {
                    while w <= widest && n - off >= w {
                        chunks.push((off, w));
                        off += w;
                    }
                }
                let rem = n - off;
                match rem {
                    0 => {}
                    1 | 2 | 4 | 8 => chunks.push((off, rem)),
                    _ => chunks.push((n - 16, 16)),
                }
            } else {
                let w = if n >= 8 { 8 } else if n >= 4 { 4 } else if n >= 2 { 2 } else { 1 };
                chunks.push((0, w));
                if n > w {
                    chunks.push((n - w, w));
                }
            }
            let offset_amode = |mem: AMode, delta: i32| -> Option<AMode> {
                Some(match mem {
                    AMode::Base { base, disp } => AMode::Base { base, disp: disp.checked_add(delta)? },
                    AMode::Index { base, index, shift, disp } => {
                        AMode::Index { base, index, shift, disp: disp.checked_add(delta)? }
                    }
                    AMode::Slot { slot, off } => AMode::Slot { slot, off: off.checked_add(delta)? },
                    AMode::SlotIndex { slot, off, index, shift } => {
                        AMode::SlotIndex { slot, off: off.checked_add(delta)?, index, shift }
                    }
                    AMode::OutArg { off } => AMode::OutArg { off: off.checked_add(delta)? },
                    AMode::InArg { off } => AMode::InArg { off: off.checked_add(delta)? },
                    AMode::Spill(_) => return None,
                })
            };
            let max_off = chunks.iter().map(|&(o, _)| o).max().unwrap_or(0);
            let mut dmem = self.amode(dst, 0, inst);
            let mut smem = self.amode(src, 0, inst);
            if offset_amode(dmem, max_off).is_none() {
                let r = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: r, mem: dmem });
                dmem = AMode::Base { base: r, disp: 0 };
            }
            if offset_amode(smem, max_off).is_none() {
                let r = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: r, mem: smem });
                smem = AMode::Base { base: r, disp: 0 };
            }
            let chunk_ops = |me: &mut Self, w: i32| -> (LoadOp, StoreOp, Reg) {
                match w {
                    64 => (LoadOp::V512, StoreOp::V512, me.new_vec()),
                    32 => (LoadOp::V256, StoreOp::V256, me.new_vec()),
                    16 => (LoadOp::V128, StoreOp::V128, me.new_vec()),
                    8 => (LoadOp::Q64, StoreOp::Q64, me.new_int()),
                    4 => (LoadOp::U32, StoreOp::L32, me.new_int()),
                    2 => (LoadOp::U16, StoreOp::W16, me.new_int()),
                    _ => (LoadOp::U8, StoreOp::B8, me.new_int()),
                }
            };
            if kind == MemOpKind::Move {
                let mut regs: SmallVec<[(StoreOp, Reg); 6]> = SmallVec::new();
                for &(off, w) in &chunks {
                    let (lop, sop, reg) = chunk_ops(self, w);
                    self.emit(MInst::Load { op: lop, rd: reg, mem: offset_amode(smem, off).unwrap() });
                    regs.push((sop, reg));
                }
                for (&(off, _), &(sop, reg)) in chunks.iter().zip(&regs) {
                    self.emit(MInst::Store { op: sop, rs: reg, mem: offset_amode(dmem, off).unwrap() });
                }
            } else {
                for &(off, w) in &chunks {
                    if w == 32 && !self.c.ymm && !self.c.zmm {
                        // Non-YMM function with AVX: copy via `Frame::xscratch` so regalloc keeps 16B spills.
                        self.emit(MInst::MemCopy256 {
                            dst: offset_amode(dmem, off).unwrap(),
                            src: offset_amode(smem, off).unwrap(),
                        });
                    } else {
                        let (lop, sop, reg) = chunk_ops(self, w);
                        self.emit(MInst::Load { op: lop, rd: reg, mem: offset_amode(smem, off).unwrap() });
                        self.emit(MInst::Store { op: sop, rs: reg, mem: offset_amode(dmem, off).unwrap() });
                    }
                }
            }
            return Ok(());
        }
        // Under `-Oz` (`min_size`), emit compact 2-byte `rep movsb` / `rep stosb`
        // for medium constant-size non-overlapping `Copy` / `Set` (33..=512 bytes)
        // instead of 6..16 unrolled `vmovups` instructions (~45-110B -> ~13-15B).
        // `MemOpKind::Move` (`memmove`) is strictly excluded (`wave4_memops_and_opts.lean` §1.2).
        if self.c.min_size
            && let Some(n) = self.iconst(len)
            && (33..=512).contains(&n)
            && matches!(kind, MemOpKind::Copy | MemOpKind::Set)
        {
            self.consume(len);
            let d = self.reg(dst);
            match kind {
                MemOpKind::Copy => {
                    let s = self.reg(src);
                    self.emit(MInst::Mov { rd: rr(RDI), rm: d });
                    self.emit(MInst::Mov { rd: rr(RSI), rm: s });
                    self.emit(MInst::MovImm { sz: Sz::L, rd: rr(RCX), value: n });
                    self.emit(MInst::RepMovsb);
                }
                MemOpKind::Set => {
                    let byte_val = self.iconst(src);
                    let s_reg = if byte_val.is_some() {
                        self.consume(src);
                        None
                    } else {
                        Some(self.reg(src))
                    };
                    self.emit(MInst::Mov { rd: rr(RDI), rm: d });
                    if let Some(byte) = byte_val {
                        self.emit(MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: byte & 0xff });
                    } else {
                        self.emit(MInst::Mov { rd: rr(RAX), rm: s_reg.unwrap() });
                    }
                    self.emit(MInst::MovImm { sz: Sz::L, rd: rr(RCX), value: n });
                    self.emit(MInst::RepStosb);
                }
                MemOpKind::Move => unreachable!(),
            }
            return Ok(());
        }
        // Remaining inline cases: 0-byte copies, <=15-byte memmove, and memset
        // (`wave27_memory_avx_memops_and_copies.lean` §1 `T1_2`, `T1_2b`, `T1_3`).
        let copy_cap = if self.c.min_size { 32 } else if cold { 128 } else { 8 * chunk };
        let set_cap = if self.c.min_size {
            32
        } else if cold {
            128
        } else if self.iconst(src) == Some(0) {
            8 * chunk
        } else if self.c.avx2 {
            256
        } else {
            128
        };
        let inline = match (kind, self.iconst(len)) {
            (MemOpKind::Move, Some(n)) => n <= 16 && n != 3,
            (MemOpKind::Copy, Some(n)) => n <= copy_cap,
            (MemOpKind::Set, Some(n)) => n <= set_cap,
            _ => false,
        };
        if inline {
            let n = self.iconst(len).unwrap();
            self.consume(len);
            if n == 0 {
                self.consume(dst);
                self.consume(src);
                return Ok(());
            }
            let d = self.reg(dst);
            let (mk, s) = match kind {
                MemOpKind::Copy => (MemKind::Copy, self.reg(src)),
                MemOpKind::Move => (MemKind::Move, self.reg(src)),
                MemOpKind::Set => {
                    if self.iconst(src) == Some(0) && n >= 16 {
                        self.consume(src);
                        (MemKind::SetZero, rr(RAX))
                    } else {
                        let s = if let Some(byte) = self.iconst(src) {
                            self.consume(src);
                            self.load_const(Sz::Q, (byte & 0xff).wrapping_mul(0x0101_0101_0101_0101))
                        } else {
                            let b = self.ext32(src, false);
                            let k = self.load_const(Sz::Q, 0x0101_0101_0101_0101);
                            let t = self.new_int();
                            self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::Q, flags: false, rd: t, rn: b, rm: k });
                            t
                        };
                        (MemKind::Set, s)
                    }
                }
            };
            self.emit(MInst::MemInline { kind: mk, dst: d, src: s, len: n as u32 });
            return Ok(());
        }
        let lc = match kind {
            MemOpKind::Copy => LibCall::Memcpy,
            MemOpKind::Move => LibCall::Memmove,
            MemOpKind::Set => LibCall::Memset,
        };
        let d = self.reg(dst);
        let s = if kind == MemOpKind::Set { self.ext32(src, false) } else { self.reg(src) };
        let l = self.reg(len);
        self.mem_libcall(lc, d, s, l);
        Ok(())
    }

    /// compiler-builtins uses the MinGW C ABI. The legalizer supplies each
    /// i128 as two SSA values; the helper takes a pointer and returns xmm0.
    fn win64_wide_libcall(&mut self, inst: Inst, lc: LibCall, sig: &Signature, args: &[Value]) {
        let mut regs = Vec::new();
        let mut args = args.iter().copied();
        let mut uses = PRegSet::EMPTY;
        for (i, param) in sig.params.iter().enumerate() {
            let value = self.reg(args.next().unwrap());
            let (value, ty, preg) = if param.ty == Type::I128 {
                let high = self.reg(args.next().unwrap());
                let slot = self.scratch_slot(16, 16);
                self.emit(MInst::Store { op: StoreOp::Q64, rs: value, mem: AMode::Slot { slot, off: 0 } });
                self.emit(MInst::Store { op: StoreOp::Q64, rs: high, mem: AMode::Slot { slot, off: 8 } });
                let ptr = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: ptr, mem: AMode::Slot { slot, off: 0 } });
                (ptr, Type::PTR, crate::abi::WIN_ARGS[i])
            } else {
                (value, param.ty, xmm(i as u8))
            };
            uses.insert(preg);
            regs.push(copy_inst(ty, rr(preg), value));
        }
        for mi in regs { self.emit(mi); }
        self.c.has_calls = true;
        self.c.outgoing_size = self.c.outgoing_size.max(32);
        let got = self.call_via_got(RelocTarget::LibCall(lc));
        let info = self.add_info(CallInfo { uses, defs: PRegSet::EMPTY.with(xmm(0)), clobbers: call_clobbers(self.c.win64), got, ..Default::default() });
        self.emit(MInst::Call { target: RelocTarget::LibCall(lc), info });
        if sig.returns[0].ty == Type::I128 {
            let slot = self.scratch_slot(16, 16);
            self.emit(MInst::Store { op: StoreOp::V128, rs: rr(xmm(0)), mem: AMode::Slot { slot, off: 0 } });
            for (k, v) in self.f.inst_results(inst).enumerate() {
                if self.c.uses[v.index()] > 0 {
                    let rd = self.vreg(v);
                    self.emit(MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Slot { slot, off: 8 * k as i32 } });
                }
            }
        } else {
            self.emit_call_results(inst, &[xmm(0)]);
        }
    }

    fn mem_libcall(&mut self, lc: LibCall, d: Reg, s: Reg, l: Reg) {
        let got = self.call_via_got(RelocTarget::LibCall(lc));
        let [dst, src, len] = if self.c.win64 {
            self.c.outgoing_size = self.c.outgoing_size.max(32);
            [RCX, RDX, R8]
        } else {
            [RDI, RSI, RDX]
        };
        self.emit(MInst::Mov { rd: rr(dst), rm: d });
        self.emit(MInst::Mov { rd: rr(src), rm: s });
        self.emit(MInst::Mov { rd: rr(len), rm: l });
        self.c.has_calls = true;
        let uses = PRegSet::EMPTY.with(dst).with(src).with(len);
        let info = self.add_info(CallInfo { uses, defs: PRegSet::EMPTY.with(RAX), clobbers: call_clobbers(self.c.win64), got, ..Default::default() });
        self.emit(MInst::Call { target: RelocTarget::LibCall(lc), info });
    }
}

/// The mask of the dwords `vpblendd` with immediate `imm` keeps of its
/// input that is not zero: those it takes from its second input when the
/// first is the zero (`zero_first`), else those it takes from its first.
fn blend_zero_mask(imm: u8, zero_first: bool) -> [u64; 4] {
    let keep = if zero_first { imm } else { !imm };
    let dword = |i: u32| if keep >> i & 1 != 0 { u64::from(u32::MAX) } else { 0 };
    [0, 1, 2, 3].map(|q| dword(2 * q) | dword(2 * q + 1) << 32)
}

/// The `pshufd` immediate equal to `palignr x, x, imm` (`op` with both
/// inputs the same): a rotation of the dwords of each 128-bit lane, when
/// `imm` moves whole dwords. Dword `j` of the result is dword `j + imm / 4`
/// (mod 4) of `x`.
pub(crate) fn palignr_self_dword_rotation(op: SseOp, imm: u8) -> Option<u8> {
    if op != sse::PALIGNR || imm % 4 != 0 || !(4..16).contains(&imm) {
        return None;
    }
    let k = imm / 4;
    Some((0..4u8).fold(0, |sel, j| sel | (((j + k) & 3) << (2 * j))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_single_bit_memory_updates_use_qword_bit_instructions() {
        for (op, bit_op) in [("band", BitMemOp::Reset), ("bor", BitMemOp::Set), ("bxor", BitMemOp::Complement)] {
            for bit in [0, 30, 31, 32, 47, 63] {
                for (load_flags, store_flags, expect) in [("notrap ", "notrap ", true), ("", "notrap ", false), ("notrap ", "", false), ("notrap volatile ", "notrap ", false), ("notrap ", "notrap volatile ", false)] {
                    let mask = 1u64 << bit;
                    let mask = if op == "band" { !mask } else { mask };
                    let src = format!("func @update(ptr) export {{\nblock0(p: ptr):\n  old = load.i64 {load_flags}p+8\n  k = iconst.i64 {}\n  new = {op} old, k\n  store {store_flags}new, p+8\n  return\n}}", mask as i64);
                    let m = forge_ir::parse::parse_module(&src).unwrap_or_else(|e| panic!("{src}: {e}"));
                    let mut ctx = super::super::LowerCtx::default();
                    let func = m.defined_funcs().next().unwrap().1;
                    Lower { f: func, decls: &m.decls, c: &mut ctx, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
                    let got = ctx.insts.iter().find_map(|i| match i {
                        MInst::BitMemImm { op, bit, mem: AMode::Base { disp: 8, .. } } => Some((*op, *bit)),
                        _ => None,
                    });
                    let wide = mask as i64 != mask as i32 as i64;
                    assert_eq!(got, (wide && expect).then_some((bit_op, bit)), "{src}\n{:?}", ctx.insts);
                }
            }
        }
        for (op, mask) in [("band", -51539607553i64), ("bor", 1099511627777), ("bxor", 280379760050176)] {
            let src = format!("func @update(ptr) export {{\nblock0(p: ptr):\n  old = load.i64 notrap p\n  k = iconst.i64 {mask}\n  new = {op} old, k\n  store notrap new, p\n  return\n}}");
            let m = forge_ir::parse::parse_module(&src).unwrap();
            let mut ctx = super::super::LowerCtx::default();
            let func = m.defined_funcs().next().unwrap().1;
            Lower { f: func, decls: &m.decls, c: &mut ctx, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!ctx.insts.iter().any(|i| matches!(i, MInst::BitMemImm { .. })));
        }
    }

    #[test]
    fn branches_on_flags_from_unlocked_memory_increment_and_decrement() {
        for (ty, op, load_flag, store_flag, step, other, pred, take) in [
            ("i64", "iadd", "", "", "1", "", "c = icmp eq updated, z", "c"),
            ("i64", "iadd", "", "", "-1", "", "c = icmp ne updated, z", "c"),
            ("i64", "iadd", "", "", "1", "", "", "updated"),
            ("i64", "iadd", "volatile ", "", "1", "", "c = icmp eq updated, z", "c"),
            ("i64", "iadd", "", "volatile ", "1", "", "c = icmp eq updated, z", "c"),
            ("i64", "iadd", "", "", "1", "store updated, q", "c = icmp eq updated, z", "c"),
            ("i32", "iadd", "", "", "1", "", "c = icmp eq updated, z", "c"),
            ("i32", "isub", "", "", "1", "", "c = icmp ne z, updated", "c"),
            ("i64", "isub", "", "", "1", "", "c = icmp eq updated, z", "c"),
        ] {
            let input = format!(r#"
func @change(ptr, ptr) -> i64 export {{
block0(p: ptr, q: ptr):
  one = iconst.{ty} {step}
  z = iconst.{ty} 0
  two = iconst.i64 2
  three = iconst.i64 3
  old = load.{ty} {load_flag}p
  updated = {op} old, one
  store {store_flag}updated, p
  {other}
  {pred}
  brif {take}, block1, block2
block1:
  return two
block2:
  return three
}}
"#);
            let m = forge_ir::parse::parse_module(&input).unwrap_or_else(|e| panic!("{input}: {e}"));
            let mut ctx = super::super::LowerCtx::default();
            let func = m.defined_funcs().next().unwrap().1;
            Lower { f: func, decls: &m.decls, c: &mut ctx, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            let want = load_flag.is_empty() && store_flag.is_empty() && other.is_empty();
            let expected_op = if op == "iadd" && step == "1" { AluOp::Add } else { AluOp::Sub };
            let expected_size = if ty == "i32" { Sz::L } else { Sz::Q };
            let has = ctx.insts.windows(2).any(|w| matches!(w, [
                MInst::AluMemImm { sz, imm: 1, locked: false, op, .. },
                MInst::CondBr { cc, .. },
            ] if *sz == expected_size && *op == expected_op
                && *cc == if pred.contains(" eq ") { Cc::E } else { Cc::Ne }));
            assert_eq!(has, want, "{input}\n{:?}", ctx.insts);
        }
    }

    /// `vpblendd` on dwords: bit `i` of `imm` takes dword `i` of `b`.
    fn vpblendd(a: [u32; 8], b: [u32; 8], imm: u8) -> [u32; 8] {
        std::array::from_fn(|i| if imm >> i & 1 != 0 { b[i] } else { a[i] })
    }

    /// A blend with zero is the other input under [`blend_zero_mask`], for
    /// every immediate and either input zero.
    #[test]
    fn a_blend_with_zero_is_an_and_with_its_mask() {
        let x: [u32; 8] = std::array::from_fn(|i| 0x9e37_79b9u32.wrapping_mul(i as u32 + 1) | 0x8000_0001);
        let and = |m: [u64; 4]| -> [u32; 8] { std::array::from_fn(|i| x[i] & (m[i / 2] >> (32 * (i % 2))) as u32) };
        for imm in 0..=255u8 {
            assert_eq!(and(blend_zero_mask(imm, true)), vpblendd([0; 8], x, imm), "{imm:#x}");
            assert_eq!(and(blend_zero_mask(imm, false)), vpblendd(x, [0; 8], imm), "{imm:#x}");
        }
    }

    /// `if p { k } else { 0 }` on a loaded byte (sieve's prime sum), and
    /// `x != 0 ? k : 0` / `x == 0 ? 0 : k`: the zero arm is the tested
    /// value's register, no zero constant. A byte whose upper bits are not
    /// known zero keeps the constant.
    #[test]
    fn a_select_of_zero_reads_the_tested_value() {
        let lower = |body: &str| {
            let ir = format!("func @f(i64, i64, i8) -> i64 export {{\nblock0(a: i64, b: i64, q: i8):\n{body}\n  return r\n}}\n");
            let m = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            let mut c = super::super::LowerCtx::default();
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            c.insts
        };
        let zero = |insts: &[MInst]| insts.iter().any(|i| matches!(i, MInst::MovImm { value: 0, .. }));
        let cmovs = |insts: &[MInst]| insts.iter().filter(|i| matches!(i, MInst::Cmov { .. })).count();
        for body in [
            "  p = load.i8 a\n  k = iadd b, b\n  z = iconst.i64 0\n  s = select p, k, z\n  e = uext.i64 p\n  r = iadd s, e",
            "  z = iconst.i64 0\n  c = icmp ne b, z\n  k = iadd a, a\n  r = select c, k, z",
            "  z = iconst.i64 0\n  c = icmp eq b, z\n  k = iadd a, a\n  r = select c, z, k",
            "  p = load.i32 a\n  z = iconst.i32 0\n  c = icmp ne p, z\n  k = trunc.i32 b\n  s = select c, k, z\n  r = uext.i64 s",
        ] {
            let insts = lower(body);
            assert_eq!(cmovs(&insts), 1, "{body}\n{insts:#?}");
            assert!(!zero(&insts), "{body}\n{insts:#?}");
        }
        for body in [
            // `q`'s upper bits are unknown: an i64 zero needs the constant.
            "  z = iconst.i64 0\n  k = iadd a, b\n  r = select q, k, z",
            // The zero arm is taken when `b` is not zero.
            "  z = iconst.i64 0\n  c = icmp ne b, z\n  k = iadd a, a\n  r = select c, z, k",
        ] {
            let insts = lower(body);
            assert!(zero(&insts), "{body}\n{insts:#?}");
        }
    }

    /// `x.saturating_sub(1)` on a byte: the select reads the borrow of the
    /// subtraction from the flags (`sub; cmovae`), with no `setb` and test
    /// of a byte in between.
    #[test]
    fn a_select_on_an_overflow_flag_reads_the_flags() {
        let m = forge_ir::parse::parse_module(
            r#"
func @f(i8) -> i8 export {
block0(v0: i8):
  v1 = iconst.i8 1
  v2, v3 = usub_overflow v0, v1
  v4 = iconst.i8 0
  v5 = select v3, v4, v2
  return v5
}
"#,
        )
        .unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = super::super::LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::Setcc { .. })), "{:?}", c.insts);
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Cmov { .. })).count(), 1, "{:?}", c.insts);
    }

    /// Lowers the only function of `ir` and checks what the register
    /// allocator requires of the result: no register is read before an
    /// instruction of the same block defines it.
    fn lower_defs_first(ir: &str) -> super::super::LowerCtx {
        let m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = super::super::LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        for mb in &c.mblocks {
            let (start, end) = (mb.start as usize, mb.end as usize);
            let mut def_at = std::collections::HashMap::new();
            for i in start..end {
                let mut mi = c.insts[i];
                mi.visit_operands(&c.call_infos, &mut |r, k| {
                    if let (Some(v), forge_codegen::OperandKind::Def | forge_codegen::OperandKind::EarlyDef) = (r.as_vreg(), k) {
                        def_at.entry(v.index()).or_insert(i);
                    }
                });
            }
            for i in start..end {
                let mut mi = c.insts[i];
                mi.visit_operands(&c.call_infos, &mut |r, k| {
                    if let (Some(v), forge_codegen::OperandKind::Use) = (r.as_vreg(), k)
                        && let Some(&d) = def_at.get(&v.index())
                    {
                        assert!(d < i, "%{} read by {i} and defined by {d}: {:?}", v.index(), &c.insts[start..end]);
                    }
                });
            }
        }
        c
    }

    #[test]
    fn lexicographic_select_propagates_the_low_borrow() {
        let lower = |test: &str, high: &str, low: &str, arms: &str| {
            lower_defs_first(&format!(r#"
func @cmp(i32, i32, i16, i16) -> i8 export {{
block0(x: i32, y: i32, u: i16, v: i16):
  t = icmp {test}
  h = icmp {high}
  l = icmp {low}
  r = select t, {arms}
  return r
}}
"#)).insts
        };
        for (test, high, low, arms, expected) in [
            ("eq x, y", "ult x, y", "ult u, v", "l, h", Cc::B),
            ("ne y, x", "ugt y, x", "ule u, v", "h, l", Cc::Ae),
            ("ne x, y", "uge x, y", "ugt v, u", "h, l", Cc::B),
            ("eq y, x", "ule x, y", "uge v, u", "l, h", Cc::Ae),
        ] {
            let code = lower(test, high, low, arms);
            assert!(code.windows(3).any(|w| matches!(w, [
                MInst::Cmp { sz: Sz::W, .. },
                MInst::Alu { op: AluOp::Sbb, sz: Sz::L, flags: true, .. },
                MInst::Setcc { cc, .. }
            ] if *cc == expected)), "{code:?}");
            assert!(!code.iter().any(|i| matches!(i, MInst::Cmov { .. })));
        }
        for (high, low) in [("slt x, y", "ult u, v"), ("ult x, y", "slt u, v"), ("ult x, x", "ult u, v")] {
            let code = lower("eq x, y", high, low, "l, h");
            assert!(!code.iter().any(|i| matches!(i, MInst::Alu { op: AluOp::Sbb, .. })), "{code:?}");
        }
    }

    /// `x.saturating_add(1)` passed to a jump: the select is sunk to the
    /// jump, and the add moves there with it to set the carry it reads
    /// (`add; cmovb`, no `setb`), its sum read by the jump after it.
    #[test]
    fn a_select_sunk_into_a_jump_reads_the_overflow_flags() {
        let c = lower_defs_first(
            r#"
func @f(i32) -> i32 export {
block0(v0: i32):
  v1 = iconst.i32 1
  v2, v3 = uadd_overflow v0, v1
  v4 = iconst.i32 -1
  v5 = select v3, v4, v2
  jump block1(v5, v2)
block1(v6: i32, v7: i32):
  v8 = bxor v6, v7
  return v8
}
"#,
        );
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::Setcc { .. })), "{:?}", c.insts);
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Cmov { .. })).count(), 1, "{:?}", c.insts);
    }

    /// The same select, the sum also read before the jump: by an
    /// instruction of its own, or by a jump argument sunk ahead of the
    /// select. The add cannot move to the jump (it would define the sum
    /// after those reads: "vreg used before its definition").
    #[test]
    fn an_overflow_sum_read_before_a_sunk_select_is_defined_first() {
        for ir in [
            r#"
func @f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 1
  v3, v4 = uadd_overflow v0, v2
  v5 = iconst.i32 -1
  v6 = select v4, v5, v3
  v7 = isub v1, v3
  jump block1(v6)
block1(v8: i32):
  v9 = bxor v8, v7
  return v9
}
"#,
            r#"
func @f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 1
  v3, v4 = uadd_overflow v0, v2
  v5 = iconst.i32 -1
  v6 = select v4, v5, v3
  v7 = isub v1, v3
  jump block1(v7, v6)
block1(v8: i32, v9: i32):
  v10 = bxor v8, v9
  return v10
}
"#,
        ] {
            let c = lower_defs_first(ir);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Cmov { .. })).count(), 1, "{:?}", c.insts);
        }
    }

    /// Two-operand `imul` instructions (the low word computed on its own).
    fn imul_count(c: &super::super::LowerCtx) -> usize {
        c.insts.iter().filter(|i| matches!(i, MInst::Alu { op: AluOp::Imul, .. })).count()
    }

    #[test]
    fn shifted_constant_high_word_keeps_the_low_word_pair() {
        for words in ["l = imul x, c\n  h = umulhi x, c", "h = umulhi c, x\n  l = imul x, c"] {
            let c = lower_defs_first(&format!("func @f(i32) -> i32, i32 export {{
block0(x: i32):
  c = iconst.i32 0xcccccccd
  {words}
  n = iconst.i32 3
  q = ushr h, n
  return l, q
}}"));
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Mul1 { sz: Sz::L, signed: false, .. })).count(), 1);
            assert_eq!(imul_count(&c), 0);
        }
    }

    /// Both words of a product passed to a jump: the low word is sunk to
    /// the jump, and one `mul` there defines the high word too. The
    /// sibling sunk ahead of it does not read the high word.
    #[test]
    fn both_words_of_a_product_sunk_into_a_jump_share_one_mul() {
        for ir in [
            r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = umulhi v0, v1
  v3 = imul v0, v1
  jump block1(v3, v2)
block1(v4: i64, v5: i64):
  v6 = bxor v4, v5
  return v6
}
"#,
            r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = umulhi v0, v1
  v3 = iconst.i64 1
  v4 = iadd v0, v3
  v5 = imul v0, v1
  jump block1(v4, v5, v2)
block1(v6: i64, v7: i64, v8: i64):
  v9 = bxor v6, v7
  v10 = bxor v9, v8
  return v10
}
"#,
        ] {
            let c = lower_defs_first(ir);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Mul1 { .. })).count(), 1, "{:?}", c.insts);
            assert_eq!(imul_count(&c), 0, "{:?}", c.insts);
        }
    }

    /// One word of a product read by a jump argument sunk ahead of the
    /// other word: the `mul` computing both words at the other word would
    /// define the first after that read ("vreg used before its
    /// definition"). Each word is computed on its own, high word first or
    /// low word first.
    #[test]
    fn a_product_word_read_by_an_earlier_sunk_jump_arg_is_defined_first() {
        for (first, second) in [("umulhi", "imul"), ("imul", "umulhi"), ("smulhi", "imul"), ("imul", "smulhi")] {
            let ir = format!(
                r#"
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = {first} v0, v1
  v3 = iconst.i64 1
  v4 = iadd v2, v3
  v5 = {second} v0, v1
  jump block1(v4, v5)
block1(v6: i64, v7: i64):
  v8 = bxor v6, v7
  return v8
}}
"#
            );
            let c = lower_defs_first(&ir);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Mul1 { .. })).count(), 1, "{first}/{second}: {:?}", c.insts);
            assert_eq!(imul_count(&c), 1, "{first}/{second}: {:?}", c.insts);
        }
    }

    #[test]
    fn prefetch_is_a_native_hint_without_call_or_flag_clobbers() {
        for (locality, expected) in [(0, 0), (1, 3), (2, 2), (3, 1)] {
            let sig = Signature::new(&[Type::PTR], &[]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func("__forge_x86_prefetch",
                Signature::new(&[Type::PTR, Type::I32, Type::I32, Type::I32], &[]), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::PTR);
            b.switch_to_block(entry);
            let rw = b.iconst(Type::I32, 0);
            let locality = b.iconst(Type::I32, locality);
            let cache = b.iconst(Type::I32, 1);
            b.call(callee, &[a, rw, locality, cache], &[]);
            b.ret(&[]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            let hints: Vec<_> = c.insts.iter().filter(|i| matches!(i, MInst::Prefetch { hint, .. } if *hint == expected)).collect();
            assert_eq!(hints.len(), 1);
            assert!(hints[0].keeps_flags());
        }
    }

    #[test]
    fn hardware_fence_intrinsics_lower_separately_from_seqcst_fence() {
        for (sym, expected) in [
            ("__forge_x86_mfence", MInst::Mfence),
            ("__forge_x86_lfence", MInst::Lfence),
            ("__forge_x86_sfence", MInst::Sfence),
        ] {
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(sym, Signature::new(&[], &[]), forge_ir::Linkage::Import);
            let mut f = Function::new("test", Signature::new(&[], &[]));
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            b.switch_to_block(entry);
            b.call(callee, &[], &[]);
            b.ret(&[]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            assert_eq!(c.insts.iter().filter(|&&i| i == expected).count(), 1, "{sym}: {:?}", c.insts);
            assert!(!c.insts.contains(&MInst::SeqCstFence), "{sym} must not emit SeqCstFence: {:?}", c.insts);
        }

        let decls = ModuleDecls::default();
        let mut f = Function::new("test_seqcst", Signature::new(&[], &[]));
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        b.fence(forge_ir::AtomicOrdering::SeqCst);
        b.ret(&[]);
        b.seal_all_blocks();
        let mut c = super::super::LowerCtx::default();
        Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert_eq!(c.insts.iter().filter(|&&i| i == MInst::SeqCstFence).count(), 1, "{:?}", c.insts);
        assert!(!c.insts.contains(&MInst::Mfence), "{:?}", c.insts);
    }

    #[test]
    fn sse_comparisons_keep_predicate_and_operand_order() {
        for (name, expected) in [("cmpps", sse::CMPPS), ("cmpss", sse::CMPSS),
            ("cmppd", sse::CMPPD), ("cmpsd", sse::CMPSD)] {
            for predicate in 0..8 {
                let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
                let mut decls = ModuleDecls::default();
                let callee = decls.declare_func(&format!("__forge_x86_{name}_{predicate}"), sig.clone(), forge_ir::Linkage::Import);
                let mut f = Function::new("test", sig);
                let mut ssa = forge_ir::builder::SsaState::default();
                let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
                let entry = b.create_block();
                let a = b.append_block_param(entry, Type::V128);
                let z = b.append_block_param(entry, Type::V128);
                b.switch_to_block(entry);
                let call = b.call(callee, &[a, z], &[Type::V128]);
                let r = b.func.first_result(call);
                b.ret(&[r]);
                b.seal_all_blocks();
                let mut c = super::super::LowerCtx::default();
                Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
                assert!(!c.has_calls);
                assert_eq!(c.insts.iter().filter(|i| matches!(i,
                    MInst::VAluImm { op, imm, .. } if *op == expected && *imm == predicate)).count(), 1);
            }
        }
    }

    #[test]
    fn sse_estimates_preserve_scalar_upper_lanes() {
        for (name, expected, scalar) in [("rcpps", sse::RCPPS, false), ("rcpss", sse::RCPSS, true),
            ("rsqrtps", sse::RSQRTPS, false), ("rsqrtss", sse::RSQRTSS, true)] {
            let sig = Signature::new(&[Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            let native = c.insts.iter().filter(|i| match i {
                MInst::VAlu { op, comm: false, rn, rm, .. } => scalar && *op == expected && rn == rm,
                MInst::VUn { op, .. } => !scalar && *op == expected,
                _ => false,
            }).count();
            assert_eq!(native, 1);
        }
    }

    #[test]
    fn sse_conversions_use_native_rounding_and_no_call_clobbers() {
        for (name, expected) in [("cvtps2dq", sse::CVTPS2DQ), ("cvttps2dq", sse::CVTTPS2DQ),
            ("cvtpd2dq", sse::CVTPD2DQ), ("cvttpd2dq", sse::CVTTPD2DQ)] {
            let sig = Signature::new(&[Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VUn { op, .. } if *op == expected)).count(), 1);
        }
    }

    #[test]
    fn sse_scalar_cvt_to_si_uses_native_instruction_and_no_call_clobbers() {
        for (name, truncate, isz, fsz) in [
            ("cvtss2si", false, Sz::L, FSz::S),
            ("cvttss2si", true, Sz::L, FSz::S),
            ("cvtss2si64", false, Sz::Q, FSz::S),
            ("cvttss2si64", true, Sz::Q, FSz::S),
            ("cvtsd2si", false, Sz::L, FSz::D),
            ("cvttsd2si", true, Sz::L, FSz::D),
            ("cvtsd2si64", false, Sz::Q, FSz::D),
            ("cvttsd2si64", true, Sz::Q, FSz::D),
        ] {
            let ret_ty = if isz == Sz::Q { Type::I64 } else { Type::I32 };
            let sig = Signature::new(&[Type::V128], &[ret_ty]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a], &[ret_ty]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            assert_eq!(c.insts.iter().filter(|i| matches!(i,
                MInst::CvtFToSi { truncate: t, isz: iz, fsz: fz, .. }
                if *t == truncate && *iz == isz && *fz == fsz)).count(), 1);
        }
    }

    #[test]
    fn sse_binary_intrinsics_preserve_operand_order() {
        for (name, expected) in [
            ("minps", sse::MINPS), ("maxps", sse::MAXPS),
            ("minss", sse::MINSS), ("maxss", sse::MAXSS),
            ("minpd", sse::MINPD), ("maxpd", sse::MAXPD),
            ("minsd", sse::MINSD), ("maxsd", sse::MAXSD),
            ("psllw", sse::PSLLW), ("pslld", sse::PSLLD), ("psllq", sse::PSLLQ),
            ("psrlw", sse::PSRLW), ("psrld", sse::PSRLD), ("psrlq", sse::PSRLQ),
            ("psraw", sse::PSRAW), ("psrad", sse::PSRAD),
        ] {
            let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            assert_eq!(c.insts.iter().filter(|i| matches!(i,
                MInst::VAlu { op, comm: false, .. } if *op == expected)).count(), 1);
        }
    }

    #[test]
    fn aesni_shani_and_crc32_lower_without_call_clobbers() {
        for (name, expected) in [
            ("aesenc", sse::AESENC),
            ("aesenclast", sse::AESENCLAST),
            ("aesdec", sse::AESDEC),
            ("aesdeclast", sse::AESDECLAST),
            ("sha1nexte", sse::SHA1NEXTE),
            ("sha1msg1", sse::SHA1MSG1),
            ("sha1msg2", sse::SHA1MSG2),
            ("sha256msg1", sse::SHA256MSG1),
            ("sha256msg2", sse::SHA256MSG2),
        ] {
            let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            assert_eq!(c.insts.iter().filter(|i| matches!(i,
                MInst::VAlu { op, comm: false, .. } if *op == expected)).count(), 1);
        }

        // Unary AES-NI: aesimc and aeskeygenassist_<imm>.
        {
            let sig = Signature::new(&[Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let imc = decls.declare_func("__forge_x86_aesimc", sig.clone(), forge_ir::Linkage::Import);
            let kga = decls.declare_func("__forge_x86_aeskeygenassist_27", sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let c1 = b.call(imc, &[a], &[Type::V128]);
            let r1 = b.func.first_result(c1);
            let c2 = b.call(kga, &[r1], &[Type::V128]);
            let r2 = b.func.first_result(c2);
            b.ret(&[r2]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VUn { op: sse::AESIMC, .. })).count(), 1);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VUnImm { op: sse::AESKEYGENASSIST, imm: 27, .. })).count(), 1);
        }

        // SHA-1 sha1rnds4_<0..3> and SHA-256 sha256rnds2.
        for imm in 0..4u8 {
            let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_sha1rnds4_{imm}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VAluImm { op: sse::SHA1RNDS4, imm: k, .. } if *k == imm)).count(), 1);
        }
        {
            let sig = Signature::new(&[Type::V128, Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func("__forge_x86_sha256rnds2", sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            let k = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z, k], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Sha256Rnds2 { .. })).count(), 1);
        }

        // SSE4.2 CRC32C (8, 16, 32, 64-bit).
        for (name, acc_ty, src_ty, expected) in [
            ("crc32_8", Type::I32, Type::I8, Sz::B),
            ("crc32_16", Type::I32, Type::I16, Sz::W),
            ("crc32_32", Type::I32, Type::I32, Sz::L),
            ("crc32_64", Type::I64, Type::I64, Sz::Q),
        ] {
            let sig = Signature::new(&[acc_ty, src_ty], &[acc_ty]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, acc_ty);
            let z = b.append_block_param(entry, src_ty);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[acc_ty]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            let crcs: Vec<_> = c.insts.iter().filter(|i| matches!(i, MInst::Crc32 { sz, .. } if *sz == expected)).collect();
            assert_eq!(crcs.len(), 1);
            assert!(crcs[0].keeps_flags());
        }
    }

    #[test]
    fn crc32_mem_folds_indexed_exact_width_load_and_respects_guards() {
        // Positive: all 4 widths fold exact-width `[base + idx * elem_size]` loads
        // into `MInst::Crc32Mem` with no separate `MInst::Load`.
        for (name, acc_ty, src_ty, shift, expected) in [
            ("crc32_8", Type::I32, Type::I8, 0u8, Sz::B),
            ("crc32_16", Type::I32, Type::I16, 1u8, Sz::W),
            ("crc32_32", Type::I32, Type::I32, 2u8, Sz::L),
            ("crc32_64", Type::I64, Type::I64, 3u8, Sz::Q),
        ] {
            let sig = Signature::new(&[acc_ty, Type::I64, Type::I64], &[acc_ty]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(
                &format!("__forge_x86_{name}"),
                Signature::new(&[acc_ty, src_ty], &[acc_ty]),
                forge_ir::Linkage::Import,
            );
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let acc = b.append_block_param(entry, acc_ty);
            let base = b.append_block_param(entry, Type::I64);
            let idx = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            let off = if shift == 0 {
                idx
            } else {
                let sh = b.iconst(Type::I64, i64::from(shift));
                b.binary(BinaryOp::Ishl, idx, sh)
            };
            let addr = b.binary(BinaryOp::Iadd, base, off);
            let val = b.load(src_ty, MemFlags::NOTRAP, addr, 0);
            let call = b.call(callee, &[acc, val], &[acc_ty]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            let mems: Vec<_> = c
                .insts
                .iter()
                .filter(|i| {
                    matches!(
                        i,
                        MInst::Crc32Mem { sz, mem: AMode::Index { shift: s, disp: 0, .. }, .. }
                            if *sz == expected && *s == shift
                    )
                })
                .collect();
            assert_eq!(mems.len(), 1, "{name}: expected folded Crc32Mem, got {:?}", c.insts);
            assert!(
                !c.insts.iter().any(|i| matches!(i, MInst::Load { .. })),
                "{name}: load must be folded, got {:?}",
                c.insts
            );
            assert!(mems[0].keeps_flags());
            assert!(mems[0].wants_reuse());
        }

        // Negative 1: intervening store blocks folding (must not move load across store).
        {
            let sig = Signature::new(&[Type::I64, Type::I64, Type::I64, Type::I64], &[Type::I64]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(
                "__forge_x86_crc32_64",
                Signature::new(&[Type::I64, Type::I64], &[Type::I64]),
                forge_ir::Linkage::Import,
            );
            let mut f = Function::new("test_store", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let acc = b.append_block_param(entry, Type::I64);
            let p = b.append_block_param(entry, Type::I64);
            let q = b.append_block_param(entry, Type::I64);
            let w = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            let val = b.load(Type::I64, MemFlags::NOTRAP, p, 0);
            b.store(MemFlags::NOTRAP, w, q, 0);
            let call = b.call(callee, &[acc, val], &[Type::I64]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Crc32Mem { .. })), "{:?}", c.insts);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Crc32 { sz: Sz::Q, .. })).count(), 1);
        }

        // Negative 2: volatile load blocks folding.
        {
            let sig = Signature::new(&[Type::I64, Type::I64], &[Type::I64]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(
                "__forge_x86_crc32_64",
                Signature::new(&[Type::I64, Type::I64], &[Type::I64]),
                forge_ir::Linkage::Import,
            );
            let mut f = Function::new("test_vol", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let acc = b.append_block_param(entry, Type::I64);
            let p = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            let val = b.load(Type::I64, MemFlags::VOLATILE, p, 0);
            let call = b.call(callee, &[acc, val], &[Type::I64]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Crc32Mem { .. })), "{:?}", c.insts);
        }

        // Negative 3: width mismatch (`load.i32` + `uext.i64` -> `crc32_64`) must not fold.
        {
            let sig = Signature::new(&[Type::I64, Type::I64], &[Type::I64]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(
                "__forge_x86_crc32_64",
                Signature::new(&[Type::I64, Type::I64], &[Type::I64]),
                forge_ir::Linkage::Import,
            );
            let mut f = Function::new("test_width", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let acc = b.append_block_param(entry, Type::I64);
            let p = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            let v32 = b.load(Type::I32, MemFlags::NOTRAP, p, 0);
            let v64 = b.unary(UnaryOp::Uext, Type::I64, v32);
            let call = b.call(callee, &[acc, v64], &[Type::I64]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Crc32Mem { .. })), "{:?}", c.insts);
        }

        // Negative 4: multi-use load (and aliased `crc32_64(v, v)`) must not fold.
        {
            let sig = Signature::new(&[Type::I64], &[Type::I64]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(
                "__forge_x86_crc32_64",
                Signature::new(&[Type::I64, Type::I64], &[Type::I64]),
                forge_ir::Linkage::Import,
            );
            let mut f = Function::new("test_alias", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let p = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            let val = b.load(Type::I64, MemFlags::NOTRAP, p, 0);
            let call = b.call(callee, &[val, val], &[Type::I64]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Crc32Mem { .. })), "{:?}", c.insts);
        }

        // Negative 5: trapping load across trapping `udiv` must not fold.
        {
            let sig = Signature::new(&[Type::I64, Type::I64, Type::I64], &[Type::I64]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(
                "__forge_x86_crc32_64",
                Signature::new(&[Type::I64, Type::I64], &[Type::I64]),
                forge_ir::Linkage::Import,
            );
            let mut f = Function::new("test_trap", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let acc = b.append_block_param(entry, Type::I64);
            let p = b.append_block_param(entry, Type::I64);
            let d = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            let val = b.load(Type::I64, MemFlags(0), p, 0);
            let q = b.binary(BinaryOp::Udiv, acc, d);
            let call = b.call(callee, &[q, val], &[Type::I64]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Crc32Mem { .. })), "{:?}", c.insts);
        }

        // Negative 6: load across intervening volatile load must not fold.
        {
            let sig = Signature::new(&[Type::I64, Type::I64, Type::I64], &[Type::I64]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(
                "__forge_x86_crc32_64",
                Signature::new(&[Type::I64, Type::I64], &[Type::I64]),
                forge_ir::Linkage::Import,
            );
            let mut f = Function::new("test_intervening_vol", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let acc = b.append_block_param(entry, Type::I64);
            let p = b.append_block_param(entry, Type::I64);
            let vp = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            let val = b.load(Type::I64, MemFlags::NOTRAP, p, 0);
            let v = b.load(Type::I64, MemFlags::VOLATILE, vp, 0);
            let acc2 = b.binary(BinaryOp::Iadd, acc, v);
            let call = b.call(callee, &[acc2, val], &[Type::I64]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Crc32Mem { .. })), "{:?}", c.insts);
        }

        // Positive (trapping load): a trapping load (`MemFlags(0)`) with no
        // intervening store, volatile/atomic access, or trapping op folds cleanly.
        {
            let sig = Signature::new(&[Type::I64, Type::I64, Type::I64], &[Type::I64]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(
                "__forge_x86_crc32_64",
                Signature::new(&[Type::I64, Type::I64], &[Type::I64]),
                forge_ir::Linkage::Import,
            );
            let mut f = Function::new("test_trapping_fold_ok", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let acc = b.append_block_param(entry, Type::I64);
            let base = b.append_block_param(entry, Type::I64);
            let idx = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            let sh = b.iconst(Type::I64, 3);
            let scaled = b.binary(BinaryOp::Ishl, idx, sh);
            let addr = b.binary(BinaryOp::Iadd, base, scaled);
            let val = b.load(Type::I64, MemFlags(0), addr, 0);
            let one = b.iconst(Type::I64, 1);
            let acc2 = b.binary(BinaryOp::Iadd, acc, one);
            let call = b.call(callee, &[acc2, val], &[Type::I64]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert_eq!(
                c.insts.iter().filter(|i| matches!(i, MInst::Crc32Mem { sz: Sz::Q, .. })).count(),
                1,
                "expected trapping load to fold across pure iadd: {:?}",
                c.insts
            );
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Load { .. })), "{:?}", c.insts);
        }

        // Negative 7: intervening relaxed AtomicLoad must block folding.
        {
            let sig = Signature::new(&[Type::I64, Type::I64, Type::I64], &[Type::I64]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(
                "__forge_x86_crc32_64",
                Signature::new(&[Type::I64, Type::I64], &[Type::I64]),
                forge_ir::Linkage::Import,
            );
            let mut f = Function::new("test_intervening_atomic_load", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let acc = b.append_block_param(entry, Type::I64);
            let p = b.append_block_param(entry, Type::I64);
            let ap = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            let val = b.load(Type::I64, MemFlags::NOTRAP, p, 0);
            let av = b.atomic_load(Type::I64, forge_ir::AtomicOrdering::Relaxed, ap);
            let acc2 = b.binary(BinaryOp::Iadd, acc, av);
            let call = b.call(callee, &[acc2, val], &[Type::I64]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Crc32Mem { .. })), "{:?}", c.insts);
        }

        // Negative 8: trapping load across another trapping load must not fold.
        {
            let sig = Signature::new(&[Type::I64, Type::I64, Type::I64], &[Type::I64]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(
                "__forge_x86_crc32_64",
                Signature::new(&[Type::I64, Type::I64], &[Type::I64]),
                forge_ir::Linkage::Import,
            );
            let mut f = Function::new("test_trapping_across_trapping_load", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let acc = b.append_block_param(entry, Type::I64);
            let p = b.append_block_param(entry, Type::I64);
            let q = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            let val = b.load(Type::I64, MemFlags(0), p, 0);
            let other = b.load(Type::I64, MemFlags(0), q, 0);
            let acc2 = b.binary(BinaryOp::Iadd, acc, other);
            let call = b.call(callee, &[acc2, val], &[Type::I64]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Crc32Mem { .. })), "{:?}", c.insts);
        }
    }

    #[test]
    fn raw_call_records_the_call_abi() {
        for (target_win64, cc, want_win64) in [
            (false, forge_ir::CallConv::Default, false),
            (true, forge_ir::CallConv::Default, true),
            (false, forge_ir::CallConv::Win64, true),
            (true, forge_ir::CallConv::SysV64, false),
        ] {
            let mut sig = Signature::new(&[Type::I32, Type::I32], &[Type::I64, Type::I64]);
            sig.call_conv = cc;
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func("__forge_x86_cpuid", sig, forge_ir::Linkage::Import);
            let mut f = Function::new("test", Signature::new(&[Type::I32, Type::I32], &[]));
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let leaf = b.append_block_param(entry, Type::I32);
            let subleaf = b.append_block_param(entry, Type::I32);
            b.switch_to_block(entry);
            let _ = b.call(callee, &[leaf, subleaf], &[Type::I64, Type::I64]);
            b.ret(&[]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx { win64: target_win64, ..Default::default() };
            Lower { f: &f, decls: &decls, c: &mut c, darwin: !target_win64, cur_block: 0, cur_pos: 0 }.run().unwrap();
            let raw: Vec<_> = c.insts.iter().filter_map(|i| match *i {
                MInst::RawCall { kind, win64_args, .. } => Some((kind, win64_args)),
                _ => None,
            }).collect();
            assert_eq!(raw, vec![(0, want_win64)], "{cc:?} on target_win64={target_win64}");
        }
    }

    #[test]
    fn bmi_and_ssse3_sse41_intrinsics_lower_without_call_clobbers() {
        // BMI1 / BMI2 32-bit and 64-bit helpers.
        for (name, ty, expected_op, expected_sz, keeps_flags) in [
            ("bextr_32", Type::I32, BmiOp::Bextr, Sz::L, false),
            ("bextr_64", Type::I64, BmiOp::Bextr, Sz::Q, false),
            ("bzhi_32", Type::I32, BmiOp::Bzhi, Sz::L, false),
            ("bzhi_64", Type::I64, BmiOp::Bzhi, Sz::Q, false),
            ("pdep_32", Type::I32, BmiOp::Pdep, Sz::L, true),
            ("pdep_64", Type::I64, BmiOp::Pdep, Sz::Q, true),
            ("pext_32", Type::I32, BmiOp::Pext, Sz::L, true),
            ("pext_64", Type::I64, BmiOp::Pext, Sz::Q, true),
        ] {
            let sig = Signature::new(&[ty, ty], &[ty]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, ty);
            let z = b.append_block_param(entry, ty);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[ty]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            let bmis: Vec<_> = c.insts.iter().filter(|i| matches!(i, MInst::Bmi { op, sz, .. } if *op == expected_op && *sz == expected_sz)).collect();
            assert_eq!(bmis.len(), 1, "{name}");
            assert_eq!(bmis[0].keeps_flags(), keeps_flags, "{name} keeps_flags mismatch");
        }

        // SSE2 / SSSE3 / SSE4.1 two-operand packed helpers.
        for (name, expected) in [
            ("psignb", sse::PSIGNB),
            ("psignw", sse::PSIGNW),
            ("psignd", sse::PSIGND),
            ("pmaddubsw", sse::PMADDUBSW),
            ("pmulhrsw", sse::PMULHRSW),
            ("packusdw", sse::PACKUSDW),
            ("pavgb", sse::PAVGB),
            ("pavgw", sse::PAVGW),
            ("pmaddwd", sse::PMADDWD),
            ("psadbw", sse::PSADBW),
            ("packsswb", sse::PACKSSWB),
            ("packssdw", sse::PACKSSDW),
            ("packuswb", sse::PACKUSWB),
        ] {
            let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VAlu { op, comm: false, .. } if *op == expected)).count(), 1, "{name}");
        }

        // SSE4.1 unary (phminposuw) and unary-immediate (roundps, roundpd).
        for (name, expected_op, expected_imm) in [
            ("phminposuw", sse::PHMINPOSUW, None),
            ("roundps_11", sse::ROUNDPS, Some(11u8)),
            ("roundpd_12", sse::ROUNDPD, Some(12u8)),
        ] {
            let sig = Signature::new(&[Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            let count = c.insts.iter().filter(|i| match (i, expected_imm) {
                (MInst::VUn { op, .. }, None) => *op == expected_op,
                (MInst::VUnImm { op, imm, .. }, Some(e)) => *op == expected_op && *imm == e,
                _ => false,
            }).count();
            assert_eq!(count, 1, "{name}");
        }

        // SSE4.1 binary-immediate (roundss, roundsd, insertps, dpps, dppd, mpsadbw).
        for (name, expected_op, expected_imm) in [
            ("roundss_9", sse::ROUNDSS, 9u8),
            ("roundsd_10", sse::ROUNDSD, 10u8),
            ("insertps_213", sse::INSERTPS, 213u8),
            ("dpps_241", sse::DPPS, 241u8),
            ("dppd_51", sse::DPPD, 51u8),
            ("mpsadbw_5", sse::MPSADBW, 5u8),
        ] {
            let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VAluImm { op, imm, .. } if *op == expected_op && *imm == expected_imm)).count(), 1, "{name}");
        }
    }

    fn lower_ir(ir: &str) -> super::super::LowerCtx {
        let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = module.defined_funcs().next().unwrap();
        let mut c = super::super::LowerCtx::default();
        Lower { f, decls: &module.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        c
    }

    #[test]
    fn scalar_bmi_ordinary_ir_and_feature_isolation() {
        for ty in ["i32", "i64"] {
            for (instr, bmi, bit, feature) in [
                ("r = ishl x, y", Some(BmiOp::Shlx), None, "bmi2"),
                ("r = ushr x, y", Some(BmiOp::Shrx), None, "bmi2"),
                ("r = sshr x, y", Some(BmiOp::Sarx), None, "bmi2"),
                ("t = bnot.T x\n  r = band t, y", Some(BmiOp::Andn), None, "bmi1"),
                ("t = ishl one, y\n  m = isub t, one\n  r = band x, m", Some(BmiOp::Bzhi), None, "bmi2"),
                ("r = clz.T x", None, Some(BitOp::Lzcnt), "lzcnt"),
                ("r = ctz.T x", None, Some(BitOp::Tzcnt), "bmi1"),
            ] {
                for flags in ["", "avx2", "bmi1", "bmi2", "lzcnt", "bmi1,bmi2,lzcnt"] {
                    let instr = instr.replace(".T", &format!(".{ty}"));
                    let ir = format!("func @test({ty}, {ty}) -> {ty} export {{\nblock0(x: {ty}, y: {ty}):\n  one = iconst.{ty} 1\n  {instr}\n  return r\n}}");
                    let m = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}: {ir}"));
                    forge_ir::verify::verify_module(&m).unwrap();
                    let (_, f) = m.defined_funcs().next().unwrap();
                    let mut c = super::super::LowerCtx::default();
                    c.set_features(crate::X86Features::from_names(flags.split(',')), false, false);
                    Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
                    let got = c.insts.iter().any(|i| match i {
                        MInst::Bmi { op, .. } => Some(*op) == bmi,
                        MInst::Bit { op, .. } => Some(*op) == bit,
                        _ => false,
                    });
                    assert_eq!(got, flags.split(',').any(|f| f == feature), "{ir}: {:?}", c.insts);
                }
            }
        }
    }

    #[test]
    fn bmi2_rotates_only_observable_truncated_shift_fields() {
        for (src_ty, field_ty, n, live, extra, signed, expected) in [
            ("i64", "i16", 16, true, "", false, true),
            ("i64", "i16", 48, true, "", false, true), // upper endpoint
            ("i64", "i8", 56, true, "", true, true),
            ("i32", "i8", 8, true, "", false, true),
            ("i32", "i16", 16, true, "", true, true),
            ("i64", "i16", 16, false, "", false, false), // source dead
            ("i64", "i16", 56, true, "", false, false), // rotated-in bits observable
            ("i64", "i16", 0, true, "", false, false),
            ("i64", "i16", 80, true, "", false, false), // normalized count still uses SHR
            ("i64", "i16", 15, true, "", false, false), // not byte aligned
            ("i64", "i16", 16, true, "  t = iadd e, s\n", false, false), // full-width shift use
            ("i64", "i8", 56, true, "  u = trunc.i16 s\n  w = uext.i64 u\n  t = iadd e, w\n", false, false), // wider use
            ("i64", "i8", 16, true, "  u = trunc.i16 s\n  w = uext.i64 u\n  t = iadd e, w\n", false, true), // two safe truncs
        ] {
            for bmi2 in [false, true] {
                let extend = if signed { "sext" } else { "uext" };
                let value = if extra.is_empty() { "e" } else { "t" };
                let tail = if live { format!("  r = iadd {value}, x\n  return r") } else { format!("  return {value}") };
                let ir = format!(r#"
func @f({src_ty}) -> {src_ty} export {{
block0(x: {src_ty}):
  k = iconst.{src_ty} {n}
  s = ushr x, k
  a = trunc.{field_ty} s
  e = {extend}.{src_ty} a
{extra}{tail}
}}
"#);
                let m = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}: {ir}"));
                forge_ir::verify::verify_module(&m).unwrap();
                let (_, f) = m.defined_funcs().next().unwrap();
                let mut c = super::super::LowerCtx::default();
                c.set_features(crate::X86Features::from_names(if bmi2 { ["bmi2"] } else { [""] }), false, false);
                Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
                assert_eq!(c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Ror, .. } | MInst::Rorx { .. })), bmi2 && expected, "{ir}: {:?}", c.insts);
                if signed {
                    assert!(c.insts.iter().any(|i| matches!(i, MInst::Ext { signed: true, .. })), "{ir}: {:?}", c.insts);
                }
            }
        }
    }

    #[test]
    fn bmi2_truncated_shift_rejects_full_width_edge_use_and_size_mode() {
        let ir = r#"
func @f(i64, i64) -> i64 export {
block0(x: i64, cond: i64):
  k = iconst.i64 16
  s = ushr x, k
  brif cond, block1, block2
block1:
  a = trunc.i16 s
  e = uext.i64 a
  r = iadd e, x
  return r
block2:
  return s
}
"#;
        for (edge, size, expected) in [(false, OptSize::None, true), (true, OptSize::None, false), (false, OptSize::Size, false)] {
            let ir = if edge { ir.to_string() } else { ir.replace("  return s", "  a2 = trunc.i16 s\n  e2 = uext.i64 a2\n  return e2") };
            let mut m = forge_ir::parse::parse_module(&ir).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            f.opt_size = size;
            forge_ir::verify::verify_module(&m).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let mut c = super::super::LowerCtx::default();
            c.set_features(crate::X86Features::from_names(["bmi2"]), false, false);
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert_eq!(c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Ror, .. } | MInst::Rorx { .. })), expected, "{ir}: {:?}", c.insts);
        }
    }

    #[test]
    fn conditional_stride_selects_a_precomputed_address() {
        for (op, scale) in [("ishl", 2), ("imul", 4)] {
            let c = lower_ir(&format!("func @step(i64, i32, i32) -> i64 export {{
block0(p: i64, a: i32, b: i32):
  less = icmp ult a, b
  index = uext.i64 less
  k = iconst.i64 {scale}
  offset = {op} index, k
  result = iadd p, offset
  return result
}}"));
            assert!(c.insts.iter().any(|i| matches!(i, MInst::Lea { mem: AMode::Base { disp: 4, .. }, .. })), "{:?}", c.insts);
            assert!(c.insts.iter().any(|i| matches!(i, MInst::Cmov { cc: Cc::B, .. })), "{:?}", c.insts);
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::Setcc { .. })), "{:?}", c.insts);
        }
    }

    #[test]
    fn an_arbitrary_byte_index_is_not_a_predicate() {
        let c = lower_ir("func @step(i64, i8) -> i64 export {
block0(p: i64, byte: i8):
  index = uext.i64 byte
  k = iconst.i64 3
  offset = ishl index, k
  result = iadd offset, p
  return result
}");
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::Cmov { .. })), "{:?}", c.insts);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Lea { mem: AMode::Index { shift: 3, .. }, .. })), "{:?}", c.insts);
    }

    /// A frame address plus an index as a *value* is one slot-index
    /// `lea`; an access through the same address is one slot-SIB operand.
    #[test]
    fn a_stack_address_plus_a_value_is_one_lea() {
        let body = |b: &str| format!("func @f(i64) -> i64 export {{\n  ss0 = slot 64 align 8\nblock0(i: i64):\n{b}}}\n");
        let slot_lea = |c: &super::super::LowerCtx, off| {
            let leas: Vec<_> = c.insts.iter().filter(|i| matches!(i, MInst::Lea { .. })).collect();
            assert_eq!(leas.len(), 1, "{:?}", c.insts);
            assert!(matches!(*leas[0], MInst::Lea { sz: Sz::Q, mem: AMode::SlotIndex { off: o, shift: 0, .. }, .. } if o == off), "{:?}", c.insts);
            assert!(
                !c.insts.iter().any(|i| matches!(i, MInst::Alu { op: AluOp::Add, .. } | MInst::AluImm { op: AluOp::Add, .. })),
                "{:?}",
                c.insts
            );
        };
        for (b, off) in [
            ("  p = stack_addr ss0\n  q = iadd p, i\n  return q\n", 0),
            // Either operand order takes the same path.
            ("  p = stack_addr ss0+16\n  q = iadd i, p\n  return q\n", 16),
            // `nonnull` is a marker: the same slot base.
            ("  p = stack_addr ss0+16\n  n = nonnull.i64 p\n  q = iadd n, i\n  return q\n", 16),
            // A disp32 slot keeps the fold too.
            ("  p = stack_addr ss0+4000\n  q = iadd p, i\n  return q\n", 4000),
        ] {
            slot_lea(&lower_defs_first(&body(b)), off);
        }

        // The access form folds the same address into the operand.
        let c = lower_defs_first(&body("  p = stack_addr ss0\n  q = iadd p, i\n  v = load.i64 q\n  return v\n"));
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Load { mem: AMode::SlotIndex { .. }, .. })), "{:?}", c.insts);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::Lea { .. })), "{:?}", c.insts);

        // The same slot also passed to a call: the call materializes it once
        // and the add still folds rather than materializing it again.
        let c = lower_defs_first(
            "decl @use(i64) import\nfunc @f(i64) -> i64 export {\n  ss0 = slot 64 align 8\nblock0(i: i64):\n  p = stack_addr ss0\n  call @use(p)\n  q = iadd p, i\n  return q\n}\n",
        );
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::StackAddr { .. })).count(), 1, "{:?}", c.insts);
        slot_lea(&c, 0);

        // Not a frame address: two register values stay an `add` (a LEA
        // would be a longer spelling of the same sum).
        let c = lower_defs_first("func @f(i64, i64) -> i64 export {\nblock0(p: i64, i: i64):\n  q = iadd p, i\n  return q\n}\n");
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Alu { op: AluOp::Add, .. })).count(), 1, "{:?}", c.insts);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::Lea { .. })), "{:?}", c.insts);

        // An `imm32` offset keeps `StackAddr` + `add imm`: the LEA spelling
        // would need the constant in a register.
        let c = lower_defs_first(&body("  p = stack_addr ss0\n  c = iconst.i64 8\n  q = iadd p, c\n  return q\n"));
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::AluImm { op: AluOp::Add, .. })).count(), 1, "{:?}", c.insts);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::Lea { .. })), "{:?}", c.insts);
    }

    #[test]
    fn large_stack_displacements_use_a_register_base() {
        for disp in [i32::MAX, i32::MAX - 1, i32::MIN, i32::MIN + 1] {
            for addr in [format!("p = stack_addr ss0\n  k = iconst.i64 {disp}\n  q = iadd p, k"), format!("q = stack_addr ss0{disp:+}")] {
                // Outgoing stack arguments put the slot above rsp. Realignment
                // prevents addressing it via rbp on System V.
                let src = format!("decl @g(i64, i64, i64, i64, i64, i64, i64) import
func @f(i64) -> i64 export {{
  ss0 = slot 64 align 32
block0(a: i64):
  call @g(a, a, a, a, a, a, a)
  {addr}
  x = load.i64 q
  return x
}}");
                let m = forge_ir::parse::parse_module(&src).unwrap();
                let (_, f) = m.defined_funcs().next().unwrap();
                for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
                    let isa = crate::isa(forge_codegen::Triple::parse(triple).unwrap());
                    let cf = isa.compile_function(&m.decls, f, &mut Default::default()).unwrap();
                    assert!(cf.code.windows(4).any(|w| w == disp.to_le_bytes()), "{triple} {src}\n{:x?}", cf.code);
                }
                let c = lower_defs_first(&src);
                assert!(c.insts.iter().any(|i| matches!(i, MInst::StackAddr { off: 0, .. })), "{:?}", c.insts);
            }
        }
    }

    #[test]
    fn shifted_high_bit_mask_becomes_direct_sign_test() {
        let ir = "func @f(i64) -> i8 export {
block0(x: i64):
  n = iconst.i64 62
  k = iconst.i64 2
  z = iconst.i64 0
  y = ushr x, n
  m = band y, k
  c = icmp ne m, z
  return c
}";
        let c = lower_ir(ir);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. })), "{:?}", c.insts);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Test { sz: Sz::Q, .. })), "{:?}", c.insts);
        let c = lower_ir(&ir.replace("block0(x: i64):", "block0(p: i64):\n  x = load.i64 notrap p"));
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::Load { .. })), "{:?}", c.insts);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::TestMemImm { sz: Sz::B, mem: AMode::Base { disp: 7, .. }, imm: 128 })), "{:?}", c.insts);
        let trapping = lower_ir(&ir.replace("block0(x: i64):", "block0(p: i64):\n  x = load.i64 p"));
        assert!(trapping.insts.iter().any(|i| matches!(i, MInst::CmpMemImm { sz: Sz::Q, mem: AMode::Base { disp: 0, .. }, imm: 0 })), "{:?}", trapping.insts);
        assert!(!trapping.insts.iter().any(|i| matches!(i, MInst::TestMemImm { .. } | MInst::ShiftImm { .. })), "{:?}", trapping.insts);
    }

    #[test]
    fn shifted_mask_does_not_sink_a_load_across_a_store() {
        let c = lower_ir("func @f(i64, i64) -> i8 export {
block0(p: i64, v: i64):
  x = load.i64 p
  n = iconst.i64 56
  k = iconst.i64 160
  z = iconst.i64 0
  y = ushr x, n
  m = band y, k
  store v, p
  c = icmp ne m, z
  return c
}");
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Load { .. })), "{:?}", c.insts);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::TestMemImm { .. })), "{:?}", c.insts);
    }

    #[test]
    fn wide_constant_bases_can_share_a_folded_scale() {
        for (scale, shift) in [(2, 1u8), (4, 2), (8, 3)] {
            for (op, k) in [("imul", scale), ("ishl", shift as i64)] {
                let c = lower_ir(&format!("func @f(i64, i64) -> i64 export {{
block0(row: i64, j: i64):
  k = iconst.i64 {k}
  off = {op} j, k
  base = iconst.i64 70373039144960
  p1 = iadd base, off
  p2 = iadd off, row
  a = load.i64 p1+4
  b = load.i64 p2+16
  r = iadd a, b
  return r
}}"));
                assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::AluImm { op: AluOp::Imul, .. } | MInst::Lea { .. })), "{:?}", c.insts);
                let mut disps: Vec<i32> = c.insts.iter().filter_map(|i| match *i {
                    MInst::Load { mem: AMode::Index { shift: s, disp, .. }, .. }
                    | MInst::AluMem { mem: AMode::Index { shift: s, disp, .. }, .. } if s == shift => Some(disp),
                    _ => None,
                }).collect();
                disps.sort_unstable();
                assert_eq!(disps, vec![4, 16], "{:?}", c.insts);
            }
        }
    }

    #[test]
    fn wide_constant_scale_reuse_preserves_non_address_use() {
        let c = lower_ir("func @f(i64) -> i64 export {
block0(j: i64):
  sh = iconst.i64 3
  off = ishl j, sh
  base = iconst.i64 70373039144960
  p = iadd base, off
  a = load.i64 p
  r = bxor a, off
  return r
}");
        assert!(c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. })), "{:?}", c.insts);
    }

    #[test]
    fn sib_with_displacement_and_multi_use_scaled_index_folds_cleanly() {
        // Two base pointers share `j << 3`, each accessed at offset 0 and +16,
        // plus negative and disp8/disp32 displacements.
        let c = lower_ir(
            "func @f(i64, i64, i64) -> i64 export {
block0(row: i64, out: i64, j: i64):
  sh = iconst.i64 3
  off = ishl j, sh
  p1 = iadd row, off
  p2 = iadd out, off
  a = load.i64 p1
  b = load.i64 p1+16
  d = load.i64 p1-128
  e = load.i64 p1+127
  g = load.i64 p1+128
  h = load.i64 p1-129
  x = load.i64 p2
  y = load.i64 p2+16
  s1 = iadd a, b
  s2 = iadd d, e
  s3 = iadd g, h
  s4 = iadd x, y
  store s1, p2
  store s4, p2+16
  r1 = iadd s2, s3
  return r1
}",
        );
        assert!(
            !c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::Lea { .. })),
            "expected shift and address adds to fold into SIB: {:?}",
            c.insts
        );
        let mut disps: Vec<i32> = c.insts.iter().filter_map(|i| match *i {
            MInst::Load { mem: AMode::Index { shift: 3, disp, .. }, .. }
            | MInst::AluMem { mem: AMode::Index { shift: 3, disp, .. }, .. } => Some(disp),
            _ => None,
        }).collect();
        disps.sort_unstable();
        assert_eq!(disps, vec![-129, -128, 0, 0, 16, 16, 127, 128]);
        let store_disps: Vec<i32> = c.insts.iter().filter_map(|i| match *i {
            MInst::Store { mem: AMode::Index { shift: 3, disp, .. }, .. } => Some(disp),
            _ => None,
        }).collect();
        assert_eq!(store_disps, vec![0, 16]);

        // Also test multi-use `imul` by 2, 4, 8.
        for (scale, expected_shift) in [(2, 1u8), (4, 2), (8, 3)] {
            let c = lower_ir(&format!(
                "func @f(i64, i64, i64) -> i64 export {{
block0(p: i64, q: i64, j: i64):
  k = iconst.i64 {scale}
  off = imul j, k
  a1 = iadd p, off
  a2 = iadd q, off
  v1 = load.i64 a1+8
  v2 = load.i64 a2-8
  r = iadd v1, v2
  return r
}}"
            ));
            assert!(
                !c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::AluImm { op: AluOp::Imul, .. })),
                "scale {scale} should fold into SIB: {:?}",
                c.insts
            );
            let indexed: Vec<(u8, i32)> = c.insts.iter().filter_map(|i| match *i {
                MInst::Load { mem: AMode::Index { shift, disp, .. }, .. }
                | MInst::AluMem { mem: AMode::Index { shift, disp, .. }, .. } => Some((shift, disp)),
                _ => None,
            }).collect();
            assert_eq!(indexed, vec![(expected_shift, 8), (expected_shift, -8)]);
        }
    }

    #[test]
    fn sib_guards_reject_overflow_extra_uses_and_narrow_scales() {
        // i32 displacement overflow must NOT fold and wrap.
        let c = lower_ir(
            "func @f(i64) -> i64 export {
block0(base: i64):
  big = iconst.i64 2147483640
  p = iadd base, big
  v = load.i64 p+16
  return v
}",
        );
        assert!(
            c.insts.iter().any(|i| matches!(i, MInst::AluImm { op: AluOp::Add, imm: 2147483640, .. })),
            "overflowing displacement must keep the add separate: {:?}",
            c.insts
        );

        // `addr` with a non-address use (stored as value into `[addr]`) must NOT be dropped.
        let c = lower_ir(
            "func @f(i64, i64) -> i64 export {
block0(base: i64, idx: i64):
  p = iadd base, idx
  store p, p+8
  v = load.i64 p+16
  return v
}",
        );
        assert!(
            c.insts.iter().any(|i| matches!(i, MInst::Alu { op: AluOp::Add, .. })),
            "address with non-address use must remain materialized: {:?}",
            c.insts
        );

        // Multi-use scaled index with an extra non-iadd use must NOT fold.
        let c_non_iadd = lower_ir(
            "func @f(i64, i64, i64) -> i64 export {
block0(p: i64, q: i64, j: i64):
  sh = iconst.i64 3
  off = ishl j, sh
  a1 = iadd p, off
  a2 = iadd q, off
  v1 = load.i64 a1
  v2 = load.i64 a2
  s = iadd v1, v2
  r = bxor s, off
  return r
}",
        );
        assert!(
            c_non_iadd.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, amt: 3, .. })),
            "scaled index with non-iadd use must keep its shift: {:?}",
            c_non_iadd.insts
        );

        // 32-bit shift/mul must NEVER be multi-use folded (upper 32 bits / wrap differ).
        let c32 = lower_ir(
            "func @f(i64, i64, i32) -> i64 export {
block0(p: i64, q: i64, j: i32):
  sh = iconst.i32 3
  off32 = ishl j, sh
  off64 = uext.i64 off32
  a1 = iadd p, off64
  a2 = iadd q, off64
  v1 = load.i64 a1
  v2 = load.i64 a2
  r = iadd v1, v2
  return r
}",
        );
        assert!(
            c32.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, amt: 3, .. })),
            "32-bit shift must not fold into 64-bit SIB: {:?}",
            c32.insts
        );

        // Multi-use 32-bit `ishl` feeding two 32-bit `iadd`s must NOT multi-use fold.
        let c32_multi = lower_ir(
            "func @f(i32, i32, i32) -> i32 export {
block0(x: i32, y: i32, j: i32):
  sh = iconst.i32 3
  off = ishl j, sh
  a1 = iadd x, off
  a2 = iadd y, off
  r = bxor a1, a2
  return r
}",
        );
        assert!(
            c32_multi.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, amt: 3, .. })),
            "multi-use 32-bit shift must not fold: {:?}",
            c32_multi.insts
        );
    }

    #[test]
    fn f64x2_splat_and_extract_use_fp_domain_ops() {
        let c = lower_ir(
            "func @f(f64, v128) -> f64 export {
block0(s: f64, v: v128):
  sp = splat.f64x2 s
  sum = vfadd.f64x2 sp, v
  hi = extractlane.f64x2 sum, 1
  return hi
}",
        );
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VUn { op: sse::MOVDDUP, .. })).count(), 1);
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VExtrHiF64 { .. })).count(), 1);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, .. })), "{:?}", c.insts);
    }

    #[test]
    fn vpclmulqdq_256_lowers_to_one_vex256_multiply_per_selector() {
        // Bits 0 and 4 of the immediate select the qwords; the rest is dropped.
        for (suffix, selector) in
            [(0x00u8, 0x00u8), (0x01, 0x01), (0x10, 0x10), (0x11, 0x11), (0xee, 0x00), (0xef, 0x01), (0xfe, 0x10), (0xff, 0x11)]
        {
            let sig = Signature::new(&[Type::V256, Type::V256], &[Type::V256]);
            let mut decls = ModuleDecls::default();
            let callee =
                decls.declare_func(&format!("__forge_x86_vpclmulqdq_256_{suffix}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let x = b.append_block_param(entry, Type::V256);
            let y = b.append_block_param(entry, Type::V256);
            b.switch_to_block(entry);
            let call = b.call(callee, &[x, y], &[Type::V256]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();

            // The feature implies AVX and nothing of AVX2.
            let mut c = super::super::LowerCtx { avx: true, vpclmulqdq: true, ymm: true, ..Default::default() };
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            let multiplies: Vec<(u8, bool)> = c
                .insts
                .iter()
                .filter_map(|i| match i {
                    MInst::VexAluImm256 { op, rn, rm, imm, .. } if *op == sse::PCLMULQDQ => Some((*imm, rn != rm)),
                    _ => None,
                })
                .collect();
            assert_eq!(multiplies, [(selector, true)], "vpclmulqdq_256_{suffix}");

            // AVX2 does not provide the instruction, and it needs the AVX state.
            for (avx, avx2) in [(true, true), (true, false), (false, false)] {
                let mut c = super::super::LowerCtx { avx, avx2, ymm: avx, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap_err();
                assert!(matches!(err, CodegenError::Unsupported(_)), "avx={avx} avx2={avx2}: {err:?}");
            }
        }
    }

    /// `vcvtph2ps` reads 8 or 16 bytes: a load feeds it directly, and the
    /// 64 bits of a splat need no `movddup`. Both stay where the value has
    /// another use or a store may come between.
    #[test]
    fn f16c_conversions_lower_to_one_instruction() {
        let lower = |ir: &str| {
            let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            let (_, f) = module.defined_funcs().next().unwrap();
            let mut c = super::super::LowerCtx { avx: true, f16c: true, ymm: f.uses_v256(), ..Default::default() };
            Lower { f, decls: &module.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{:?}", c.insts);
            c.insts
        };
        let extend = |ty: &str, body: &str| {
            let width = if ty == "v256" { 256 } else { 128 };
            lower(&format!(
                "decl @__forge_x86_vcvtph2ps_{width}(v128) -> {ty} import nounwind
func @f(i64, i64, f64) -> {ty} export {{
block0(p: i64, n: i64, d: f64):
{body}
  r = call @__forge_x86_vcvtph2ps_{width}(h)
  return r
}}"
            ))
        };
        let splats = |insts: &[MInst]| insts.iter().filter(|i| matches!(i, MInst::VUn { op: sse::MOVDDUP, .. })).count();

        let i = extend("v128", "  x = load.f64 p+8\n  h = splat.f64x2 x");
        assert!(i.iter().any(|i| matches!(i, MInst::VUnMem { op: sse::VCVTPH2PS, mem: AMode::Base { disp: 8, .. }, .. })), "{i:?}");
        assert_eq!(splats(&i), 0, "{i:?}");
        for body in ["  h = load.v128 p+8", "  x = load.v128 p+8\n  l = extractlane.i64x2 x, 0\n  h = splat.i64x2 l"] {
            let i = extend("v128", body);
            assert!(i.iter().any(|i| matches!(i, MInst::VUnMem { op: sse::VCVTPH2PS, mem: AMode::Base { disp: 8, .. }, .. })), "{i:?}");
        }
        let i = extend("v256", "  h = load.v128 p+16");
        assert!(i.iter().any(|i| matches!(i, MInst::VexUnMem256 { op: sse::VCVTPH2PS, mem: AMode::Base { disp: 16, .. }, .. })), "{i:?}");

        let i = extend("v128", "  h = load.v128 volatile p");
        assert!(i.iter().any(|i| matches!(i, MInst::VUn { op: sse::VCVTPH2PS, .. })), "{i:?}");

        // A store between the load and the conversion keeps the load.
        let i = extend("v128", "  x = load.f64 p\n  store n, p\n  h = splat.f64x2 x");
        assert!(i.iter().any(|i| matches!(i, MInst::VUn { op: sse::VCVTPH2PS, .. })), "{i:?}");
        assert!(i.iter().any(|i| matches!(i, MInst::Load { .. })), "{i:?}");

        for body in ["  h = splat.f64x2 d", "  h = splat.i64x2 n"] {
            let i = extend("v128", body);
            assert_eq!(i.iter().filter(|i| matches!(i, MInst::VUn { op: sse::VCVTPH2PS, .. })).count(), 1, "{i:?}");
            assert_eq!(splats(&i), 0, "{i:?}");
        }

        for (ty, width) in [("v128", 128), ("v256", 256)] {
            for round in [0u8, 1, 2, 3, 4, 8, 255] {
                let i = lower(&format!(
                    "decl @__forge_x86_vcvtps2ph_{width}_{round}({ty}) -> v128 import nounwind
func @f({ty}) -> v128 export {{
block0(x: {ty}):
  r = call @__forge_x86_vcvtps2ph_{width}_{round}(x)
  return r
}}"
                ));
                let found: Vec<_> = i
                    .iter()
                    .filter_map(|i| match i {
                        MInst::Vcvtps2ph { wide, imm, .. } => Some((*wide, *imm)),
                        _ => None,
                    })
                    .collect();
                assert_eq!(found, [(width == 256, round)], "{i:?}");
            }
        }
    }

    #[test]
    fn every_registered_x86_intrinsic_lowers_and_matches_purity() {
        use crate::{X86ImmKind, X86IntrinsicKind as K, X86_INTRINSICS, X86_INTRINSIC_PREFIX};

        for spec in X86_INTRINSICS {
            let sym = match spec.imm {
                X86ImmKind::None => format!("{X86_INTRINSIC_PREFIX}{}", spec.name),
                X86ImmKind::U8 | X86ImmKind::U8Below(_) => format!("{X86_INTRINSIC_PREFIX}{}_0", spec.name),
            };
            let (params, returns): (Vec<Type>, Vec<Type>) = match spec.kind {
                K::RawCall if spec.name == "cpuid" => (vec![Type::I32, Type::I32], vec![Type::I64, Type::I64]),
                K::RawCall => (vec![Type::I32], vec![Type::I64]),
                K::Prefetch => (vec![Type::PTR, Type::I32, Type::I32, Type::I32], vec![]),
                K::Fence => (vec![], vec![]),
                K::SseBinary | K::SseBinaryImm => (vec![Type::V128, Type::V128], vec![Type::V128]),
                K::SseUnary | K::SseUnaryImm | K::SseEstimate | K::SseConvert => (vec![Type::V128], vec![Type::V128]),
                K::SseScalarCvtToSi => {
                    let r = if spec.name.ends_with("64") { Type::I64 } else { Type::I32 };
                    (vec![Type::V128], vec![r])
                }
                K::Sha256Rnds2 => (vec![Type::V128, Type::V128, Type::V128], vec![Type::V128]),
                K::Bmi => {
                    let t = if spec.name.ends_with("_64") { Type::I64 } else { Type::I32 };
                    (vec![t, t], vec![t])
                }
                K::Crc32 => match spec.name {
                    "crc32_8" => (vec![Type::I32, Type::I8], vec![Type::I32]),
                    "crc32_16" => (vec![Type::I32, Type::I16], vec![Type::I32]),
                    "crc32_32" => (vec![Type::I32, Type::I32], vec![Type::I32]),
                    "crc32_64" => (vec![Type::I64, Type::I64], vec![Type::I64]),
                    other => panic!("unexpected crc32 op {other}"),
                },
                K::Avx2Binary256 | K::Avx2BinaryImm256 | K::Vpclmulqdq256 => (vec![Type::V256, Type::V256], vec![Type::V256]),
                K::Avx2ShiftCount256 | K::Avx2Insert128 => (vec![Type::V256, Type::V128], vec![Type::V256]),
                K::Avx2ShiftImm256 | K::Avx2Unary256 | K::Avx2UnaryImm256 => (vec![Type::V256], vec![Type::V256]),
                K::Avx2Widen128To256 => (vec![Type::V128], vec![Type::V256]),
                K::Avx2Blendv256 => (vec![Type::V256, Type::V256, Type::V256], vec![Type::V256]),
                K::AvxPtest256 => (vec![Type::V256, Type::V256], vec![Type::I32]),
                K::Avx2Binary128 => (vec![Type::V128, Type::V128], vec![Type::V128]),
                K::Fma => {
                    let t = if spec.name.ends_with("_ss") {
                        Type::F32
                    } else if spec.name.ends_with("_sd") {
                        Type::F64
                    } else if spec.name.ends_with("_128") {
                        Type::V128
                    } else {
                        Type::V256
                    };
                    (vec![t, t, t], vec![t])
                }
                K::AvxFloatBinary256 | K::AvxFloatBinaryImm256 => (vec![Type::V256, Type::V256], vec![Type::V256]),
                K::AvxFloatBinary128 | K::AvxFloatBinaryImm128 => (vec![Type::V128, Type::V128], vec![Type::V128]),
                K::AvxFloatUnary256 | K::AvxFloatUnaryImm256 => (vec![Type::V256], vec![Type::V256]),
                K::AvxFloatUnaryImm128 => (vec![Type::V128], vec![Type::V128]),
                K::AvxFloatConvert => match spec.name {
                    "cvtdq2pd_256" | "cvtps2pd_256" => (vec![Type::V128], vec![Type::V256]),
                    _ => (vec![Type::V256], vec![Type::V128]),
                },
                K::F16cExtend => {
                    (vec![Type::V128], vec![if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 }])
                }
                K::F16cTruncate => {
                    (vec![if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 }], vec![Type::V128])
                }
                K::AvxBlendv => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![t, t, t], vec![t])
                }
                K::AvxVtest => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![t, t], vec![Type::I32])
                }
                K::AvxMovmsk256 => (vec![Type::V256], vec![Type::I32]),
                K::AvxBroadcastMem => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![Type::PTR], vec![t])
                }
                K::AvxMaskLoad => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![Type::PTR, t], vec![t])
                }
                K::AvxMaskStore => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![Type::PTR, t, t], vec![])
                }
                K::AvxVnni => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![t, t, t], vec![t])
                }
                K::Gfni => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![t, t], vec![t])
                }
                K::Avx2Gather => {
                    let (base, width) = spec.name.rsplit_once('_').unwrap();
                    let wide = width == "256";
                    let vt = |w: bool| if w { Type::V256 } else { Type::V128 };
                    let qd = matches!(base, "vpgatherqd" | "vgatherqps");
                    let dq = matches!(base, "vpgatherdq" | "vgatherdpd");
                    let (d, i) = (vt(wide && !qd), vt(wide && !dq));
                    (vec![d, Type::PTR, i, d], vec![d])
                }
                // Covered, with their features, by `lower::evex`'s tests.
                _ if spec.req.avx512f() => continue,
                _ => unreachable!("x86 intrinsic kind without a signature: `{}`", spec.name),
            };

            let sig = Signature::new(&params, &returns);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&sym, sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let call_args: Vec<Value> = if spec.kind == K::Prefetch {
                let p = b.append_block_param(entry, Type::PTR);
                let _rw = b.append_block_param(entry, Type::I32);
                let _loc = b.append_block_param(entry, Type::I32);
                let _cache = b.append_block_param(entry, Type::I32);
                b.switch_to_block(entry);
                let rw = b.iconst(Type::I32, 0);
                let loc = b.iconst(Type::I32, 3);
                let cache = b.iconst(Type::I32, 1);
                vec![p, rw, loc, cache]
            } else {
                let ps: Vec<Value> = params.iter().map(|&ty| b.append_block_param(entry, ty)).collect();
                b.switch_to_block(entry);
                ps
            };
            let call = b.call(callee, &call_args, &returns);
            let rets: Vec<Value> = (0..returns.len()).map(|i| b.func.result(call, i)).collect();
            b.ret(&rets);
            b.seal_all_blocks();

            let needs_avx2 = matches!(
                spec.kind,
                K::Avx2Binary256
                    | K::Avx2BinaryImm256
                    | K::Avx2ShiftCount256
                    | K::Avx2ShiftImm256
                    | K::Avx2Unary256
                    | K::Avx2UnaryImm256
                    | K::Avx2Widen128To256
                    | K::Avx2Insert128
                    | K::Avx2Blendv256
                    | K::Avx2Binary128
                    | K::Avx2Gather
            ) || (matches!(spec.kind, K::AvxMaskLoad | K::AvxMaskStore) && (spec.name.contains("_d_") || spec.name.contains("_q_")))
                || spec.kind == K::AvxVnni;
            let needs_vpclmulqdq = spec.kind == K::Vpclmulqdq256;
            let needs_avxvnni = spec.kind == K::AvxVnni;
            let needs_f16c = matches!(spec.kind, K::F16cExtend | K::F16cTruncate);
            let needs_avx = needs_avx2
                || needs_avxvnni
                || needs_f16c
                || matches!(
                    spec.kind,
                    K::AvxPtest256
                        | K::Vpclmulqdq256
                        | K::Fma
                        | K::AvxFloatBinary256
                        | K::AvxFloatBinary128
                        | K::AvxFloatBinaryImm256
                        | K::AvxFloatBinaryImm128
                        | K::AvxFloatUnary256
                        | K::AvxFloatUnaryImm256
                        | K::AvxFloatUnaryImm128
                        | K::AvxFloatConvert
                        | K::AvxBlendv
                        | K::AvxVtest
                        | K::AvxMovmsk256
                        | K::AvxBroadcastMem
                        | K::AvxMaskLoad
                        | K::AvxMaskStore
                )
                || (spec.kind == K::Gfni && spec.name.ends_with("_256"));
            let needs_fma = spec.kind == K::Fma;
            let uses_v256 = f.uses_v256();
            let features = crate::X86Features {
                avx: needs_avx,
                avx2: needs_avx2,
                gfni: spec.kind == K::Gfni,
                avxvnni: spec.kind == K::AvxVnni,
                ..Default::default()
            };
            let mut c = super::super::LowerCtx {
                avx: needs_avx,
                avx2: needs_avx2 || needs_avxvnni,
                fma: needs_fma,
                f16c: needs_f16c,
                vpclmulqdq: needs_vpclmulqdq,
                ymm: needs_avx && uses_v256,
                features,
                ..Default::default()
            };
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }
                .run()
                .unwrap_or_else(|e| panic!("failed to lower `{sym}`: {e}"));

            if needs_avxvnni {
                assert!(c.insts.iter().any(|i| matches!(i, MInst::VexDot { wide, .. } if *wide == uses_v256)));
                let mut avx2_only = super::super::LowerCtx { avx: true, avx2: true, ymm: uses_v256, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut avx2_only, darwin: true, cur_block: 0, cur_pos: 0 }
                    .run()
                    .expect_err("AVX2 alone must not lower a VEX dot product");
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}`: expected Unsupported, got {err:?}");
            }

            // F16C is its own CPUID bit: no other feature provides it.
            if needs_f16c {
                let mut without =
                    super::super::LowerCtx { avx: true, avx2: true, fma: true, ymm: uses_v256, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut without, darwin: true, cur_block: 0, cur_pos: 0 }
                    .run()
                    .expect_err(&format!("`{sym}` must be rejected without f16c"));
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}`: expected Unsupported, got {err:?}");
            }

            // VPCLMULQDQ is not part of AVX2: the 256-bit carry-less multiply
            // must be rejected when only AVX and AVX2 are enabled.
            if needs_vpclmulqdq {
                let mut avx2_only = super::super::LowerCtx { avx: true, avx2: true, ymm: uses_v256, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut avx2_only, darwin: true, cur_block: 0, cur_pos: 0 }
                    .run()
                    .expect_err(&format!("`{sym}` must be rejected without vpclmulqdq"));
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}`: expected Unsupported, got {err:?}");
                assert!(
                    c.insts.iter().any(|i| matches!(i, MInst::VexAluImm256 { op, imm: 0, .. } if *op == sse::PCLMULQDQ)),
                    "`{sym}` must lower to one 256-bit vpclmulqdq: {:?}",
                    c.insts
                );
            }

            // Strict AVX2 gating: every AVX2-only intrinsic must be rejected under AVX1-only.
            if needs_avx2 {
                let mut avx1_only = super::super::LowerCtx { avx: true, avx2: false, ymm: uses_v256, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut avx1_only, darwin: true, cur_block: 0, cur_pos: 0 }
                    .run()
                    .expect_err(&format!("AVX2 intrinsic `{sym}` must be rejected without avx2"));
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}`: expected Unsupported, got {err:?}");
            }

            let has_call_or_mem = c.insts.iter().any(|i| {
                matches!(
                    i,
                    MInst::Call { .. }
                        | MInst::CallInd { .. }
                        | MInst::CallIndMem { .. }
                        | MInst::RawCall { .. }
                        | MInst::Prefetch { .. }
                        | MInst::Mfence
                        | MInst::Lfence
                        | MInst::Sfence
                        | MInst::VexBroadcastMem { .. }
                        | MInst::VexMaskLoad { .. }
                        | MInst::VexMaskStore { .. }
                        | MInst::VexGather { .. }
                )
            });
            // GFNI and AVX-VNNI are their own CPUID bits: rejected without them.
            if matches!(spec.kind, K::Gfni | K::AvxVnni) {
                let mut without = super::super::LowerCtx {
                    avx: needs_avx,
                    avx2: needs_avx2,
                    ymm: needs_avx && uses_v256,
                    features: crate::X86Features { gfni: false, avxvnni: false, ..features },
                    ..Default::default()
                };
                let err = Lower { f: &f, decls: &decls, c: &mut without, darwin: true, cur_block: 0, cur_pos: 0 }
                    .run()
                    .expect_err(&format!("`{sym}` must be rejected without its feature"));
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}`: expected Unsupported, got {err:?}");
            }
            if spec.pure {
                assert!(!c.has_calls, "pure intrinsic `{sym}` must not mark has_calls");
                assert!(!has_call_or_mem, "pure intrinsic `{sym}` lowered to call/mem: {:?}", c.insts);
                if !c.win64 {
                    assert!(
                        !c.insts.iter().any(|i| matches!(i, MInst::Load { .. } | MInst::Store { .. })),
                        "pure intrinsic `{sym}` unexpectedly emitted memory ops: {:?}",
                        c.insts
                    );
                }
            } else {
                assert!(
                    c.has_calls || has_call_or_mem,
                    "impure intrinsic `{sym}` unexpectedly lowered as pure: {:?}",
                    c.insts
                );
            }
            // Verify FMA intrinsics strictly fail without `+fma`, and AVX-only intrinsics fail without `+avx`.
            if needs_fma {
                let mut no_fma = super::super::LowerCtx { avx: true, avx2: true, fma: false, ymm: uses_v256, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut no_fma, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap_err();
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}` must fail without +fma, got {err:?}");
            } else if needs_avx {
                let mut no_avx = super::super::LowerCtx { avx: false, avx2: false, fma: false, ymm: false, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut no_avx, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap_err();
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}` must fail without +avx, got {err:?}");
            }
        }
    }

    /// On Win64 a by-value aggregate is passed as a pointer to a private copy
    /// in the argument position (LLVM's `byval` lowering); the caller makes
    /// the copy instead of placing the object in the outgoing stack slot.
    #[test]
    fn win64_byval_aggregate_is_copied_and_passed_by_pointer() {
        let mut decls = ModuleDecls::default();
        let mut sig = Signature::new(&[Type::PTR, Type::I64], &[Type::I64]);
        sig.params[0] = AbiParam { ty: Type::PTR, ext: ArgExt::None, purpose: ArgPurpose::ByVal { size: 16, align: 16 } };
        let callee = decls.declare_func("fill", sig, forge_ir::Linkage::Import);
        let mut f = Function::new("wrap", Signature::new(&[Type::I64], &[Type::I64]));
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let p = b.append_block_param(entry, Type::I64);
        b.switch_to_block(entry);
        let call = b.call(callee, &[p, p], &[Type::I64]);
        let r = b.func.result(call, 0);
        let one = b.iconst(Type::I64, 1);
        let s = b.iadd(r, one);
        b.ret(&[s]);
        b.seal_all_blocks();
        let mut c = super::super::LowerCtx { win64: true, ..Default::default() };
        Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let (dst, src, len) = c
            .insts
            .iter()
            .find_map(|i| match i {
                MInst::MemInline { kind: MemKind::Copy, dst, src, len } => Some((*dst, *src, *len)),
                _ => None,
            })
            .expect("the aggregate is copied");
        assert_eq!(len, 16);
        let mov = |preg| c.insts.iter().find_map(|i| match i { MInst::Mov { rd, rm } if *rd == rr(preg) => Some(*rm), _ => None });
        let lea_slot = |r: Reg| {
            c.insts.iter().any(|i| matches!(i, MInst::Lea { rd, mem: AMode::Slot { slot: 0, off: 0 }, .. } if *rd == r))
        };
        assert!(lea_slot(dst), "the copy target is a scratch slot: {:?}", c.insts);
        assert!(lea_slot(mov(RCX).expect("rcx is set")), "rcx points at the copy, not at the argument: {:?}", c.insts);
        assert_eq!(mov(RDX), Some(src), "rdx carries the second argument: {:?}", c.insts);
    }

    /// A constant pointer passed to a Win64 `byval` parameter at a stack
    /// position (>= 4) must still be copied into a 16-byte-aligned temporary
    /// rather than stored directly as an immediate into the outgoing slot.
    #[test]
    fn win64_byval_stack_arg_const_ptr_still_copies() {
        let mut decls = ModuleDecls::default();
        let mut sig = Signature::new(&[Type::I64, Type::I64, Type::I64, Type::I64, Type::PTR], &[Type::I64]);
        sig.params[4] = AbiParam { ty: Type::PTR, ext: ArgExt::None, purpose: ArgPurpose::ByVal { size: 24, align: 4 } };
        let callee = decls.declare_func("fill5", sig, forge_ir::Linkage::Import);
        let mut f = Function::new("wrap", Signature::new(&[Type::I64], &[Type::I64]));
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let p = b.append_block_param(entry, Type::I64);
        b.switch_to_block(entry);
        let addr = b.iconst(Type::PTR, 4096);
        let call = b.call(callee, &[p, p, p, p, addr], &[Type::I64]);
        let r = b.func.result(call, 0);
        let one = b.iconst(Type::I64, 1);
        let s = b.iadd(r, one);
        b.ret(&[s]);
        b.seal_all_blocks();
        let mut c = super::super::LowerCtx { win64: true, ..Default::default() };
        Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert_eq!(c.extra_slots, vec![(24, 16)]);
        assert!(
            c.insts.iter().any(|i| matches!(i, MInst::MemInline { kind: MemKind::Copy, len: 24, .. })),
            "constant pointer byval arg must still copy: {:?}",
            c.insts
        );
        assert!(
            !c.insts.iter().any(|i| matches!(i, MInst::StoreImm { imm: 4096, mem: AMode::OutArg { off: 32 }, .. })),
            "constant pointer must not bypass copy into outgoing stack slot: {:?}",
            c.insts
        );
    }

    /// Win64 requires caller-allocated temporaries for aggregate arguments
    /// passed by pointer to be 16-byte aligned even when the aggregate's own
    /// alignment is smaller.
    #[test]
    fn win64_byval_temporary_is_16_byte_aligned() {
        let mut decls = ModuleDecls::default();
        let mut sig = Signature::new(&[Type::PTR, Type::PTR], &[Type::I64]);
        sig.params[0] = AbiParam { ty: Type::PTR, ext: ArgExt::None, purpose: ArgPurpose::ByVal { size: 24, align: 4 } };
        sig.params[1] = AbiParam { ty: Type::PTR, ext: ArgExt::None, purpose: ArgPurpose::ByVal { size: 200, align: 8 } };
        let callee = decls.declare_func("fill2", sig, forge_ir::Linkage::Import);
        let mut f = Function::new("wrap", Signature::new(&[Type::PTR, Type::PTR], &[Type::I64]));
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let p0 = b.append_block_param(entry, Type::PTR);
        let p1 = b.append_block_param(entry, Type::PTR);
        b.switch_to_block(entry);
        let call = b.call(callee, &[p0, p1], &[Type::I64]);
        let r = b.func.result(call, 0);
        let one = b.iconst(Type::I64, 1);
        let s = b.iadd(r, one);
        b.ret(&[s]);
        b.seal_all_blocks();
        let mut c = super::super::LowerCtx { win64: true, ..Default::default() };
        Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert_eq!(c.extra_slots, vec![(24, 16), (200, 16)]);
    }

    /// The copy lives in the caller's frame, so a sibling call cannot pass it.
    #[test]
    fn win64_byval_call_is_not_a_tail_call() {
        let mut decls = ModuleDecls::default();
        let mut sig = Signature::new(&[Type::PTR], &[Type::I64]);
        sig.params[0] = AbiParam { ty: Type::PTR, ext: ArgExt::None, purpose: ArgPurpose::ByVal { size: 8, align: 8 } };
        let callee = decls.declare_func("fill", sig, forge_ir::Linkage::Import);
        let mut f = Function::new("wrap", Signature::new(&[Type::I64], &[Type::I64]));
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let p = b.append_block_param(entry, Type::I64);
        b.switch_to_block(entry);
        let call = b.call(callee, &[p], &[Type::I64]);
        let r = b.func.result(call, 0);
        b.ret(&[r]);
        b.seal_all_blocks();
        let mut c = super::super::LowerCtx { win64: true, ..Default::default() };
        Lower { f: &f, decls: &decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::TailCall { .. } | MInst::TailCallInd { .. })), "{:?}", c.insts);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::Call { .. })), "{:?}", c.insts);
    }

    /// `palignr x, x, imm` and the `pshufd` that replaces it pick the same
    /// bytes of each 128-bit lane, for every immediate the rewrite takes;
    /// it takes exactly the whole-dword rotations.
    #[test]
    fn palignr_of_a_value_with_itself_by_dwords_is_its_pshufd() {
        let x: [u8; 16] = std::array::from_fn(|i| i as u8 + 1);
        let palignr = |imm: u8| -> [u8; 16] {
            // (hi:lo) = (x:x) shifted right by `imm` bytes; zeros past 32.
            std::array::from_fn(|i| {
                let k = i + usize::from(imm);
                if k < 32 { x[k % 16] } else { 0 }
            })
        };
        let pshufd = |sel: u8| -> [u8; 16] { std::array::from_fn(|i| x[usize::from((sel >> (2 * (i / 4))) & 3) * 4 + i % 4]) };
        for imm in 0..=255u8 {
            match palignr_self_dword_rotation(sse::PALIGNR, imm) {
                Some(sel) => assert_eq!(pshufd(sel), palignr(imm), "imm {imm}"),
                None => assert!(imm % 4 != 0 || !(4..16).contains(&imm), "imm {imm} is a dword rotation"),
            }
        }
        assert_eq!([4, 8, 12].map(|k| palignr_self_dword_rotation(sse::PALIGNR, k)), [Some(0x39), Some(0x4E), Some(0x93)]);
        assert_eq!(palignr_self_dword_rotation(sse::PSHUFB, 4), None);
    }

    #[test]
    fn high_tag_and_guarded_payload_share_a_rotate() {
        let ir = "func @tagged(i64) -> i64 export {
block0(x: i64):
  n = iconst.i64 48
  tag = ushr x, n
  k = iconst.i64 65532
  ok = icmp eq tag, k
  brif ok, block1, block2
block1:
  m = iconst.i64 281474976710655
  p = band x, m
  v = load.i64 p+16
  return v
block2:
  return x
}";
        let inverted = ir.replace("eq tag, k", "ne k, tag")
            .replace("block1, block2", "block2, block1")
            .replace("band x, m", "band m, x");
        for (src, expected) in [(ir, Cc::E), (inverted.as_str(), Cc::Ne)] {
            let c = lower_ir(src);
            let block = |i: usize| {
                let b = &c.mblocks[i];
                &c.insts[b.start as usize..b.end as usize]
            };
            let [.., MInst::ShiftImm { op: ShOp::Rol, sz: Sz::Q, rd, amt: 16, .. },
                MInst::CmpImm { sz: Sz::W, rn, imm: 65532 }, MInst::CondBr { cc, .. }] = block(0)
            else {
                panic!("expected a rotate and a word compare: {:?}", c.insts);
            };
            assert_eq!(*cc, expected);
            assert_eq!(rd, rn);
            assert!(matches!(block(1), [
                MInst::ShiftImm { op: ShOp::Shr, sz: Sz::Q, rn, amt: 16, .. },
                MInst::Load { .. }, ..
            ] if rn == rd), "{:?}", c.insts);
        }

        for src in [
            ir.replace("65532", "65536"),
            ir.replace("281474976710655", "281474976710654"),
            ir.replace("band x, m", "band k, m"),
            ir.replace("return v", "r = iadd v, m\n  return r"),
            ir.replace("return v", "r = iadd v, p\n  return r"),
            ir.replace("return x", "return tag"),
            ir.replace("block1, block2", "block2, block1"),
            ir.replace("return x", "jump block1"),
        ] {
            let c = lower_ir(&src);
            assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Rol, .. })), "{src}");
        }
    }

    #[test]
    fn cond_flags_folds_single_use_load_into_cmp_mem_imm() {
        let c = lower_ir(
            "func @f(i64) -> i64 export {
block0(p: i64):
  v = load.i8 p+4
  brif v, block1, block2
block1:
  a = iconst.i64 1
  return a
block2:
  b = iconst.i64 0
  return b
}",
        );
        assert!(
            c.insts.iter().any(|i| matches!(i, MInst::CmpMemImm { sz: Sz::B, imm: 0, .. })),
            "expected cmpb $0, [mem] for brif on single-use i8 load: {:?}",
            c.insts
        );
        assert!(
            !c.insts.iter().any(|i| matches!(i, MInst::Load { .. })),
            "folded load must not remain: {:?}",
            c.insts
        );
    }

    #[test]
    fn finite_compare_uses_ieee_exponent_without_float_constants() {
        let lower = |ir: &str| {
            let module = forge_ir::parse::parse_module(ir).unwrap();
            forge_ir::verify::verify_module(&module).unwrap();
            let (_, f) = module.defined_funcs().next().unwrap();
            let mut c = super::super::LowerCtx::default();
            c.set_features(crate::X86Features::from_names(if ir.contains("avx2") { ["avx2"] } else { [""] }), false, false);
            Lower { f, decls: &module.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            c
        };
        for (ty, inf, limit) in [("f32", "0x7f800000", 0xff00_0000u32), ("f64", "0x7ff0000000000000", 0xffe0_0000u32)] {
            for (cc, args) in [("lt", "abs, inf"), ("gt", "inf, abs")] {
                for branch in [false, true] {
                    let ret = if branch { "brif cmp, block1, block2\nblock1:\n  yes = iconst.i8 1\n  return yes\nblock2:\n  no = iconst.i8 0\n  return no" } else { "return cmp" };
                    let src = format!(r#"func @f({ty}) -> i8 export target_features "avx2" {{
block0(x: {ty}):
  abs = fabs.{ty} x
  inf = fconst.{ty} {inf}
  cmp = fcmp {cc} {args}
  {ret}
}}
"#);
                    let lowered = lower(&src);
                    assert!(lowered.insts.iter().any(|i| matches!(i, MInst::CmpImm { sz: Sz::L, imm, .. } if *imm == limit as i32)), "{src}: {:?}", lowered.insts);
                    assert!(!lowered.insts.iter().any(|i| matches!(i, MInst::FCmp { .. } | MInst::FCmpMem { .. } | MInst::FConst { .. })), "{src}: {:?}", lowered.insts);
                    if ty == "f64" { assert!(lowered.insts.iter().any(|i| matches!(i, MInst::VExtr { size: 2, lane: 1, .. })), "{src}"); }
                    else { assert!(lowered.insts.iter().any(|i| matches!(i, MInst::XmmToGpr { sz: Sz::L, .. })), "{src}"); }
                }
            }
        }
        let src = r#"func @f(f64) -> i8 export target_features "avx2" {
block0(x: f64):
  abs = fabs.f64 x
  inf = fconst.f64 0x7ff0000000000000
  cmp = fcmp lt abs, inf
  return cmp
}
"#;
        for neg in [src.replace(" target_features \"avx2\"", ""), src.replace("fcmp lt", "fcmp le"), src.replace("0x7ff0000000000000", "0x7fefffffffffffff"), src.replace("-> i8 export", "-> i8, f64 export").replace("return cmp", "return cmp, abs"), src.replace("  abs = fabs.f64 x", "  sum = fadd x, x\n  abs = fabs.f64 sum")] {
            let lowered = lower(&neg);
            assert!(lowered.insts.iter().any(|i| matches!(i, MInst::FCmp { .. } | MInst::FCmpMem { .. })), "{neg}: {:?}", lowered.insts);
        }
    }

    #[test]
    fn scalar_float_integer_bitcast_stores_use_source_register_class() {
        for (src, dst, expected) in [
            ("f32", "i32", StoreOp::F32),
            ("f64", "i64", StoreOp::F64),
            ("i32", "f32", StoreOp::L32),
            ("i64", "f64", StoreOp::Q64),
        ] {
            for (flags, single) in [("", true), ("volatile ", true), ("", false)] {
                let ret = if single { String::new() } else { format!(" -> {dst}") };
                let val = if single { "" } else { " v" };
                let ir = format!("func @f(i64, {src}){ret} export {{\nblock0(p: i64, arg: {src}):\n  v = bitcast.{dst} arg\n  store {flags}v, p\n  return{val}\n}}");
                let c = lower_ir(&ir);
                let folded = flags.is_empty() && single;
                assert_eq!(c.insts.iter().any(|i| matches!(i, MInst::XmmToGpr { .. } | MInst::GprToXmm { .. })), !folded, "{ir}: {:?}", c.insts);
                if folded {
                    assert!(c.insts.iter().any(|i| matches!(i, MInst::Store { op, .. } if *op == expected)), "{ir}: {:?}", c.insts);
                }
            }
        }
    }

    #[test]
    fn multi_use_narrow_load_uext_aliases_without_copy() {
        let c = lower_ir(
            "func @f(i64, i64) -> i64 export {
block0(p: i64, acc: i64):
  b = load.i8 p
  ext = uext.i64 b
  s = iadd acc, ext
  z = iconst.i64 0
  r = select b, s, z
  return r
}",
        );
        assert!(
            !c.insts.iter().any(|i| matches!(i, MInst::Ext { .. })),
            "multi-use i8 load uext must not emit Ext: {:?}",
            c.insts
        );
    }

    #[test]
    fn integer_lane_extracts_keep_zero_extension_through_joins() {
        for (shape, ty, size) in [("i8x16", "i8", 0), ("i16x8", "i16", 1), ("i32x4", "i32", 2)] {
            for features in ["sse2", "sse4.1", "avx2"] {
                if features == "sse2" && size != 1 {
                    continue;
                }
                let direct = format!(r#"
func @f(v128) -> i64 export target_features "{features}" {{
block0(v: v128):
  a = extractlane.{shape} v, 1
  b = uext.i64 a
  return b
}}
"#);
                let c = lower_ir(&direct);
                assert!(c.insts.iter().any(|i| matches!(i, MInst::VExtr { size: s, .. } if *s == size)), "{direct}");
                assert!(!c.insts.iter().any(|i| matches!(i, MInst::Ext { .. })), "{direct}: {:?}", c.insts);
                // Explicit unsigned widening shares the original vreg,
                // rather than creating a new register and moving into it.
                assert!(c.alias.iter().any(|&a| a != super::super::NONE), "{direct}");
                let multi = format!(r#"
func @f(v128, i64) -> i64 export target_features "{features}" {{
block0(v: v128, acc: i64):
  a = extractlane.{shape} v, 1
  b = uext.i64 a
  s = iadd acc, b
  z = iconst.i64 0
  r = select a, s, z
  return r
}}
"#);
                let c = lower_ir(&multi);
                assert!(!c.insts.iter().any(|i| matches!(i, MInst::Ext { .. })), "{multi}: {:?}", c.insts);
                assert!(c.alias.iter().any(|&a| a != super::super::NONE), "{multi}");
                let join = format!(r#"
func @f(v128, i32, {ty}) -> i64 export target_features "{features}" {{
block0(v: v128, cond: i32, raw: {ty}):
  a = extractlane.{shape} v, 1
  brif cond, block1, block2
block1:
  b = extractlane.{shape} v, 2
  jump block3(b)
block2:
  jump block3(a)
block3(x: {ty}):
  r = uext.i64 x
  return r
}}
"#);
                let c = lower_ir(&join);
                assert!(!c.insts.iter().any(|i| matches!(i, MInst::Ext { .. })), "{join}: {:?}", c.insts);
                // One incoming operand has unconstrained high bits. The
                // join must not inherit a zero-extension fact from the other.
                let mixed = join.replace("jump block3(b)", "jump block3(raw)");
                let c = lower_ir(&mixed);
                assert!(c.insts.iter().any(|i| matches!(i, MInst::Ext { signed: false, .. })), "{mixed}: {:?}", c.insts);
                let signed = join.replace("uext.i64", "sext.i64");
                let c = lower_ir(&signed);
                assert!(c.insts.iter().any(|i| matches!(i, MInst::Ext { signed: true, .. })), "{signed}: {:?}", c.insts);
            }
        }
    }

    #[test]
    fn multi_use_odd_shift_mul_defers_shift_into_sib() {
        let c = lower_ir(
            "func @f(i64, i64) -> i32 export {
block0(base: i64, idx: i64):
  k12 = iconst.i64 12
  off = imul idx, k12
  p = iadd base, off
  a = load.i32 p
  b = load.i32 p+4
  r = iadd a, b
  return r
}",
        );
        assert!(
            !c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, .. })),
            "imul by 12 feeding same-block loads must fold <<2 into SIB without shl: {:?}",
            c.insts
        );
        assert!(
            c.insts.iter().any(|i| matches!(i, MInst::Lea { mem: AMode::Index { shift: 1, .. }, .. })),
            "expected lea (idx, idx, 2) for *3 part: {:?}",
            c.insts
        );
    }

    #[test]
    fn cross_block_scaled_index_folds_into_sib_in_both_blocks() {
        let c = lower_ir(
            "func @f(i64, i64, i64) -> i64 export {
block0(base: i64, idx: i64, flag: i64):
  k2 = iconst.i64 2
  off = ishl idx, k2
  p1 = iadd base, off
  v1 = load.i32 p1
  brif flag, block1, block2
block1:
  p2 = iadd base, off
  store v1, p2+4
  return idx
block2:
  return idx
}",
        );
        let scaled_loads_or_stores = c
            .insts
            .iter()
            .filter(|i| matches!(i, MInst::Load { mem: AMode::Index { shift: 2, .. }, .. } | MInst::Store { mem: AMode::Index { shift: 2, .. }, .. }))
            .count();
        assert_eq!(scaled_loads_or_stores, 2, "both blocks should fold idx<<2 into SIB *4: {:?}", c.insts);
    }

    #[test]
    fn full_domain_i8_switch_uses_exhaustive_out_of_line_jump_table() {
        let mut cases = Vec::new();
        for k in 0u8..=255 {
            let blk = if k < 25 || k == 255 { format!("block{}", (k % 5) + 1) } else { "block6".to_string() };
            cases.push(format!("{k}: {blk}"));
        }
        let src = format!(
            "func @sw(i8, i64) -> i64 export {{
             block0(x: i8, p: i64):
               switch x, block6 [{}]
             block1:
  r1 = iconst.i64 1
  store r1, p
  return r1
             block2:
  r2 = iconst.i64 2
  store r2, p+8
  return r2
             block3:
  r3 = iconst.i64 3
  store r3, p+16
  return r3
             block4:
  r4 = iconst.i64 4
  store r4, p+24
  return r4
             block5:
  r5 = iconst.i64 5
  store r5, p+32
  return r5
             block6:
  r6 = iconst.i64 6
  store r6, p+40
  return r6
             }}",
            cases.join(", ")
        );
        let c = lower_ir(&src);
        assert!(
            c.insts.iter().any(|i| matches!(i, MInst::JumpTable { len: 256, .. })),
            "full-domain i8 switch must lower to 256-entry JumpTable: {:?}",
            c.insts
        );
        assert!(
            !c.insts.iter().any(|i| matches!(i, MInst::CondBr { cc: Cc::A, .. })),
            "full-domain i8 switch must omit bounds-check ja: {:?}",
            c.insts
        );
    }

    #[test]
    fn elf_local_rust_and_cold_calls_use_5byte_rel32() {
        use forge_codegen::{RelocKind, Triple};

        let compile_elf = |ir: &str| {
            let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            let isa = crate::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
            let mut ctx = forge_codegen::CodegenContext::default();
            let id = m.decls.func_by_name("caller").unwrap();
            let body = m.bodies[id.index()].as_ref().unwrap();
            let cf = isa.compile_function(&m.decls, body, &mut ctx).unwrap();
            (m.decls, cf)
        };

        let assert_rel32 = |decls: &forge_ir::ModuleDecls, cf: &forge_codegen::CompiledFunction, label: &str| {
            assert!(!cf.relocs.is_empty(), "{label}: expected relocations");
            for r in &cf.relocs {
                let at = r.offset as usize;
                assert_eq!(r.kind, RelocKind::X86CallPc32, "{label}: target {:?} ({:?}) should use 5-byte call rel32", r.target, match r.target {
                    RelocTarget::Func(id) => decls.func(id).name.as_str(),
                    RelocTarget::LibCall(lc) => lc.symbol_name(),
                    _ => "",
                });
                assert!(matches!(cf.code[at - 1], 0xe8 | 0xe9), "{label}: expected e8/e9 before rel32 at {at}, got {:02x?}", cf.code);
            }
        };

        let assert_got = |decls: &forge_ir::ModuleDecls, cf: &forge_codegen::CompiledFunction, label: &str| {
            assert!(!cf.relocs.is_empty(), "{label}: expected relocations");
            for r in &cf.relocs {
                let at = r.offset as usize;
                assert_eq!(r.kind, RelocKind::X86GotPcRel32, "{label}: target {:?} ({:?}) should use GOT call", r.target, match r.target {
                    RelocTarget::Func(id) => decls.func(id).name.as_str(),
                    RelocTarget::LibCall(lc) => lc.symbol_name(),
                    _ => "",
                });
                assert!(matches!(cf.code[at - 2..at], [0xff, 0x15 | 0x25]), "{label}: expected ff 15/25 before rel32 at {at}, got {:02x?}", cf.code);
            }
        };

        // 1. Same-module definitions (local, hidden, export, weak), mangled
        // Rust imports (v0 and legacy), Rust allocator/runtime shims, and
        // cold/noreturn C imports must all emit 5-byte `call rel32` / `jmp rel32`.
        let (decls, cf) = compile_elf(
            r#"
decl @_RNvNtCscore9panicking5panic(i64) -> i64 import
decl @_ZN4core9panicking5panic17h0123456789abcdefE(i64) -> i64 import
decl @__rust_alloc(i64) -> i64 import
decl @__rdl_dealloc(i64) -> i64 import
decl @__rg_realloc(i64) -> i64 import
decl @rust_begin_unwind(i64) -> i64 import
decl @_Unwind_Resume(i64) -> i64 import
decl @cold_ext(i64) -> i64 import cold
decl @noreturn_ext(i64) import noreturn

func @local_fn(i64) -> i64 local {
block0(x: i64):
  return x
}

func @export_fn(i64) -> i64 export {
block0(x: i64):
  return x
}

func @caller(i64) -> i64 export {
block0(x: i64):
  a = call @local_fn(x)
  b = call @export_fn(a)
  c = call @_RNvNtCscore9panicking5panic(b)
  d = call @_ZN4core9panicking5panic17h0123456789abcdefE(c)
  e = call @__rust_alloc(d)
  f = call @__rdl_dealloc(e)
  g = call @__rg_realloc(f)
  h = call @rust_begin_unwind(g)
  i = call @_Unwind_Resume(h)
  j = call @cold_ext(i)
  z = iconst.i64 0
  cond = icmp eq j, z
  brif cond, block1, block2
block1:
  call @noreturn_ext(j)
  trap
block2:
  r = call @_RNvNtCscore9panicking5panic(j)
  return r
}
"#,
        );
        assert_eq!(cf.relocs.len(), 12);
        assert_rel32(&decls, &cf, "rust/local/cold/noreturn calls");

        // 2. Hot C import called from a cold block stays 5-byte `call rel32`.
        let (decls, cf) = compile_elf(
            r#"
decl @malloc(i64) -> i64 import
func @caller(i64, i64) -> i64 export {
block0(flag: i64, n: i64):
  z = iconst.i64 0
  c = icmp ne flag, z
  brif c, block1, block2
block1: cold
  p = call @malloc(n)
  return p
block2:
  return n
}
"#,
        );
        assert_rel32(&decls, &cf, "hot C import in cold block");

        // 3. Hot C import inside a cold function stays 5-byte `call rel32`.
        let (decls, cf) = compile_elf(
            r#"
decl @malloc(i64) -> i64 import
func @caller(i64) -> i64 export cold {
block0(n: i64):
  p = call @malloc(n)
  return p
}
"#,
        );
        assert_rel32(&decls, &cf, "hot C import in cold function");

        // 4. Hot C import inside an `opt_size` function stays 5-byte `call rel32`.
        let (decls, cf) = compile_elf(
            r#"
decl @malloc(i64) -> i64 import
func @caller(i64) -> i64 export {
  opt_size s
block0(n: i64):
  p = call @malloc(n)
  return p
}
"#,
        );
        assert_rel32(&decls, &cf, "hot C import in opt_size function");

        // 5. Compiler-builtins LibCall (`udiv.i128` -> `__udivti3`) stays 5-byte `call rel32`.
        let (decls, cf) = compile_elf(
            r#"
func @caller(i128, i128) -> i128 export {
block0(a: i128, b: i128):
  q = udiv a, b
  return q
}
"#,
        );
        assert!(cf.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::Udivti3)));
        assert_rel32(&decls, &cf, "compiler-builtins udivti3");

        // 6. Hot C/FFI imports (`malloc`, `free`) and hot libc memory LibCall
        // (`memcpy`) continue to use 6-byte GOT calls (`FF 15`/`FF 25`) on ELF.
        let (decls, cf) = compile_elf(
            r#"
decl @malloc(i64) -> i64 import
decl @free(i64) import
func @caller(i64, i64, i64) export {
block0(src: i64, n: i64, _unused: i64):
  dst = call @malloc(n)
  memcpy dst, src, n
  call @free(dst)
  return
}
"#,
        );
        assert_eq!(cf.relocs.len(), 3);
        assert!(cf.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::Memcpy)));
        assert_got(&decls, &cf, "hot C imports and libc memcpy");

        // 7. `memcpy` inside a cold block stays 5-byte `call rel32`.
        let (decls, cf) = compile_elf(
            r#"
func @caller(i64, i64, i64, i64) export {
block0(flag: i64, dst: i64, src: i64, n: i64):
  z = iconst.i64 0
  c = icmp ne flag, z
  brif c, block1, block2
block1: cold
  memcpy dst, src, n
  return
block2:
  return
}
"#,
        );
        assert!(cf.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::Memcpy)));
        assert_rel32(&decls, &cf, "cold libc memcpy");

        // 8. `drop_glue` imported function stays 5-byte `call rel32`.
        let mut m = forge_ir::parse::parse_module(
            r#"
decl @custom_drop(i64) import
func @caller(i64) export {
block0(p: i64):
  call @custom_drop(p)
  return
}
"#,
        )
        .unwrap();
        let drop_id = m.decls.func_by_name("custom_drop").unwrap();
        m.decls.funcs[drop_id.index()].drop_glue = true;
        let isa = crate::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let caller_id = m.decls.func_by_name("caller").unwrap();
        let cf = isa.compile_function(&m.decls, m.bodies[caller_id.index()].as_ref().unwrap(), &mut Default::default()).unwrap();
        assert_rel32(&m.decls, &cf, "drop_glue import");
    }

    /// Baseline x86-64 SSE2 lowers fixed-size `memcpy` of 16, 24, 32, 40, 48,
    /// 56, 112 bytes and `memmove` of 24, 32, 40, 48, 56, 64 bytes with
    /// non-overlapping 16-byte `movups` chunks plus an 8-byte scalar `mov` tail
    /// when `len % 16 == 8`, without calling libc or emitting AVX/VEX encodings.
    #[test]
    fn sse2_movups_inline_copies_for_fixed_sizes() {
        let isa = crate::isa(forge_codegen::Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let count_movups = |code: &[u8]| -> (usize, usize) {
            let (mut loads, mut stores) = (0usize, 0usize);
            for w in code.windows(2) {
                if w == [0x0f, 0x10] {
                    loads += 1;
                } else if w == [0x0f, 0x11] {
                    stores += 1;
                }
            }
            (loads, stores)
        };
        for (len, expected_v128, expected_q64) in [
            (16u32, 1usize, 0usize),
            (24, 1, 1),
            (32, 2, 0),
            (40, 2, 1),
            (48, 3, 0),
            (56, 3, 1),
            (112, 7, 0),
        ] {
            let src = format!(r#"
func @copy_{len}(i64, i64) export {{
block0(dst: i64, src: i64):
  n = iconst.i64 {len}
  memcpy dst, src, n
  return
}}
"#);
            let m = forge_ir::parse::parse_module(&src).unwrap();
            let id = m.decls.func_by_name(&format!("copy_{len}")).unwrap();
            let f = m.bodies[id.index()].as_ref().unwrap();
            let mut c = super::super::LowerCtx::default();
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            let v128_loads: Vec<i32> = c
                .insts
                .iter()
                .filter_map(|mi| match *mi {
                    MInst::Load { op: LoadOp::V128, mem: AMode::Base { disp, .. }, .. } => Some(disp),
                    _ => None,
                })
                .collect();
            let q64_loads: Vec<i32> = c
                .insts
                .iter()
                .filter_map(|mi| match *mi {
                    MInst::Load { op: LoadOp::Q64, mem: AMode::Base { disp, .. }, .. } => Some(disp),
                    _ => None,
                })
                .collect();
            let q64_stores: Vec<i32> = c
                .insts
                .iter()
                .filter_map(|mi| match *mi {
                    MInst::Store { op: StoreOp::Q64, mem: AMode::Base { disp, .. }, .. } => Some(disp),
                    _ => None,
                })
                .collect();
            let want_v128: Vec<i32> = (0..expected_v128 as i32).map(|i| i * 16).collect();
            let want_q64: Vec<i32> = if expected_q64 == 1 { vec![(expected_v128 as i32) * 16] } else { vec![] };
            assert_eq!(v128_loads, want_v128, "memcpy len={len} must emit non-overlapping V128 loads: {:?}", c.insts);
            assert_eq!(q64_loads, want_q64, "memcpy len={len} must emit non-overlapping 8B scalar tail load: {:?}", c.insts);
            assert_eq!(q64_stores, want_q64, "memcpy len={len} must emit non-overlapping 8B scalar tail store: {:?}", c.insts);
            let cf = isa.compile_function(&m.decls, f, &mut Default::default()).unwrap();
            assert!(cf.relocs.is_empty(), "len={len} should inline without memcpy call");
            let (loads, stores) = count_movups(&cf.code);
            assert_eq!((loads, stores), (expected_v128, expected_v128), "len={len} code={:02x?}", cf.code);
            assert!(!cf.code.contains(&0xc5) && !cf.code.contains(&0xc4), "baseline SSE2 must not emit VEX: {:02x?}", cf.code);
        }

        // Overlapping `memmove` of 24, 32, 40, 48, 56, 64 bytes lowers to
        // all-loads-before-all-stores with non-overlapping 8B scalar tail when `len % 16 == 8`.
        for (len, expected_v128, expected_q64) in [
            (24u32, 1usize, 1usize),
            (32, 2, 0),
            (40, 2, 1),
            (48, 3, 0),
            (56, 3, 1),
            (64, 4, 0),
        ] {
            let src = format!(r#"
func @move_{len}(i64, i64) export {{
block0(dst: i64, src: i64):
  n = iconst.i64 {len}
  memmove dst, src, n
  return
}}
"#);
            let m = forge_ir::parse::parse_module(&src).unwrap();
            let id = m.decls.func_by_name(&format!("move_{len}")).unwrap();
            let f = m.bodies[id.index()].as_ref().unwrap();
            let mut c = super::super::LowerCtx::default();
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            let (mut v128_loads, mut v128_stores, mut q64_loads, mut q64_stores) = (0usize, 0usize, 0usize, 0usize);
            for mi in &c.insts {
                match mi {
                    MInst::Load { op: LoadOp::V128, .. } => {
                        assert_eq!(v128_stores + q64_stores, 0, "memmove len={len} must load all chunks before any store");
                        v128_loads += 1;
                    }
                    MInst::Load { op: LoadOp::Q64, .. } => {
                        assert_eq!(v128_stores + q64_stores, 0, "memmove len={len} must load all chunks before any store");
                        q64_loads += 1;
                    }
                    MInst::Store { op: StoreOp::V128, .. } => v128_stores += 1,
                    MInst::Store { op: StoreOp::Q64, .. } => q64_stores += 1,
                    _ => {}
                }
            }
            assert_eq!(
                (v128_loads, v128_stores, q64_loads, q64_stores),
                (expected_v128, expected_v128, expected_q64, expected_q64),
                "memmove len={len}: {:?}",
                c.insts
            );
            let cf = isa.compile_function(&m.decls, f, &mut Default::default()).unwrap();
            assert!(cf.relocs.is_empty(), "memmove len={len} must not call libc");
        }
    }

    /// Inline `lower_memop` copies of 16..48 bytes fold indexed (`base + idx`)
    /// and constant-displacement (`base + disp`) addresses directly into memory
    /// operands without emitting extra `add` instructions.
    #[test]
    fn lower_memop_folds_indexed_and_displaced_addressing() {
        for len in [16u32, 24, 32, 48] {
            let idx_src = format!(r#"
func @blk_copy_idx_{len}(i64, i64, i64, i64) export {{
block0(dst: i64, src: i64, di: i64, si: i64):
  dp = iadd dst, di
  sp = iadd src, si
  n = iconst.i64 {len}
  memcpy dp, sp, n
  return
}}
"#);
            let m = forge_ir::parse::parse_module(&idx_src).unwrap();
            let f = m.bodies[0].as_ref().unwrap();
            let mut c = super::super::LowerCtx::default();
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(
                !c.insts.iter().any(|mi| matches!(mi, MInst::Alu { op: AluOp::Add, .. } | MInst::AluImm { op: AluOp::Add, .. })),
                "indexed memcpy len={len} must fold base+idx without extra add: {:?}",
                c.insts
            );
            let indexed_loads = c
                .insts
                .iter()
                .filter(|mi| matches!(mi, MInst::Load { mem: AMode::Index { .. }, .. }))
                .count();
            let indexed_stores = c
                .insts
                .iter()
                .filter(|mi| matches!(mi, MInst::Store { mem: AMode::Index { .. }, .. }))
                .count();
            let expected_chunks = (len / 16 + u32::from(len % 16 == 8)) as usize;
            assert_eq!(
                (indexed_loads, indexed_stores),
                (expected_chunks, expected_chunks),
                "indexed memcpy len={len} should fold every chunk into AMode::Index: {:?}",
                c.insts
            );

            let disp_src = format!(r#"
func @blk_copy_disp_{len}(i64, i64) export {{
block0(dst: i64, src: i64):
  c8 = iconst.i64 8
  c16 = iconst.i64 16
  dp = iadd dst, c8
  sp = iadd src, c16
  n = iconst.i64 {len}
  memcpy dp, sp, n
  return
}}
"#);
            let md = forge_ir::parse::parse_module(&disp_src).unwrap();
            let fd = md.bodies[0].as_ref().unwrap();
            let mut cd = super::super::LowerCtx::default();
            Lower { f: fd, decls: &md.decls, c: &mut cd, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(
                !cd.insts.iter().any(|mi| matches!(mi, MInst::Alu { op: AluOp::Add, .. } | MInst::AluImm { op: AluOp::Add, .. })),
                "displaced memcpy len={len} must fold base+disp without extra add: {:?}",
                cd.insts
            );
            assert!(
                cd.insts.iter().any(|mi| matches!(mi, MInst::Load { op: LoadOp::V128, mem: AMode::Base { disp: 16, .. }, .. }))
                    && cd.insts.iter().any(|mi| matches!(mi, MInst::Store { op: StoreOp::V128, mem: AMode::Base { disp: 8, .. }, .. })),
                "displaced memcpy len={len} should fold displacements into AMode::Base: {:?}",
                cd.insts
            );
        }
    }

    /// `pair_copy` must refuse to widen two 8-byte loads into a 16-byte `movups`
    /// when a preceding narrower (<= 8B) store to the same base overlaps the
    /// 16-byte load range (both in the same block and in predecessor blocks to
    /// the same stack slot, preventing Zen 4 store-to-load forwarding stalls),
    /// while still pairing copies that follow a narrow store through an
    /// unrelated pointer base.
    #[test]
    fn pair_copy_avoids_stlf_after_narrow_stores() {
        // 1. Same-block narrow stores to the same pointer before paired loads.
        let same_block_src = r#"
func @stlf_same_block(i64, i64, i64, i64) export {
block0(dst: i64, src: i64, a: i64, b: i64):
  store a, src
  store b, src+8
  v0 = load.i64 src
  v1 = load.i64 src+8
  store v0, dst
  store v1, dst+8
  return
}
"#;
        let ms = forge_ir::parse::parse_module(same_block_src).unwrap();
        let fs = ms.bodies[0].as_ref().unwrap();
        let mut cs = super::super::LowerCtx::default();
        Lower { f: fs, decls: &ms.decls, c: &mut cs, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(
            !cs.insts.iter().any(|mi| matches!(mi, MInst::Load { op: LoadOp::V128, .. })),
            "must not widen loads into V128 after overlapping narrow stores in same block: {:?}",
            cs.insts
        );

        // 2. Same-block narrow store through an unrelated pointer base must
        //    still allow 16-byte movups pairing on the subsequent struct copy.
        let unrelated_ptr_src = r#"
func @stlf_unrelated_ptr(i64, i64, i64, i32) export {
block0(dst: i64, src: i64, other: i64, a: i32):
  store a, other
  v0 = load.i64 src
  v1 = load.i64 src+8
  store v0, dst
  store v1, dst+8
  return
}
"#;
        let mu = forge_ir::parse::parse_module(unrelated_ptr_src).unwrap();
        let fu = mu.bodies[0].as_ref().unwrap();
        let mut cu = super::super::LowerCtx::default();
        Lower { f: fu, decls: &mu.decls, c: &mut cu, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(
            cu.insts.iter().any(|mi| matches!(mi, MInst::Load { op: LoadOp::V128, .. }))
                && cu.insts.iter().any(|mi| matches!(mi, MInst::Store { op: StoreOp::V128, .. })),
            "must widen paired copy into V128 after narrow store to unrelated pointer base: {:?}",
            cu.insts
        );

        // 3. Predecessor-block narrow 8-byte stores into a stack slot followed
        //    by a tag store and payload copy in the merge block (Core::search_half).
        let pred_slot_src = r#"
func @stlf_pred_slot(i64, i32, i64, i64, i8) export {
  ss0 = slot 24 align 8
block0(dst: i64, cond: i32, a: i64, b: i64, tag: i8):
  p = stack_addr ss0
  brif cond, block1, block2
block1:
  store a, p+8
  store b, p+16
  jump block3
block2:
  z = iconst.i64 0
  store z, p+8
  store z, p+16
  jump block3
block3:
  v0 = load.i64 notrap p+8
  v1 = load.i64 notrap p+16
  store tag, dst
  store v0, dst+8
  store v1, dst+16
  return
}
"#;
        let mp = forge_ir::parse::parse_module(pred_slot_src).unwrap();
        let fp = mp.bodies[0].as_ref().unwrap();
        let mut cp = super::super::LowerCtx::default();
        Lower { f: fp, decls: &mp.decls, c: &mut cp, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(
            !cp.insts.iter().any(|mi| matches!(mi, MInst::Load { op: LoadOp::V128, .. })),
            "must not widen stack-slot loads into V128 after narrow stores in predecessor blocks: {:?}",
            cp.insts
        );
    }

    /// `pair_copy` must never merge volatile accesses, and merges 8-byte copy
    /// runs into interleaved SSE2 `movups` pairs even past a disjoint tag store
    /// and lifetime markers.
    #[test]
    fn pair_copy_skips_volatile_and_merges_past_disjoint_tag_store() {
        // 1. Volatile accesses must stay scalar.
        let vol_src = r#"
func @vol_copy(i64, i64) export {
block0(dst: i64, src: i64):
  a = load.i64 volatile src
  b = load.i64 volatile src+8
  store volatile a, dst
  store volatile b, dst+8
  return
}
"#;
        let mv = forge_ir::parse::parse_module(vol_src).unwrap();
        let fv = mv.bodies[0].as_ref().unwrap();
        let mut cv = super::super::LowerCtx::default();
        Lower { f: fv, decls: &mv.decls, c: &mut cv, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(
            !cv.insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. } | MInst::Store { op: StoreOp::V128, .. })),
            "volatile copy must not merge into V128: {:?}",
            cv.insts
        );

        // 2. Leading disjoint tag store + lifetime markers + 14 qword copies -> 7 interleaved V128 pairs.
        let tagged_src = r#"
func @tagged_copy(i64) export {
  ss0 = slot 120 align 8
block0(dst: i64):
  p = stack_addr ss0
  tag = load.i8 notrap p
  v0 = load.i64 notrap p+8
  v1 = load.i64 notrap p+16
  v2 = load.i64 notrap p+24
  v3 = load.i64 notrap p+32
  v4 = load.i64 notrap p+40
  v5 = load.i64 notrap p+48
  v6 = load.i64 notrap p+56
  v7 = load.i64 notrap p+64
  v8 = load.i64 notrap p+72
  v9 = load.i64 notrap p+80
  v10 = load.i64 notrap p+88
  v11 = load.i64 notrap p+96
  v12 = load.i64 notrap p+104
  v13 = load.i64 notrap p+112
  store tag, dst
  store v0, dst+8
  store v1, dst+16
  store v2, dst+24
  store v3, dst+32
  store v4, dst+40
  store v5, dst+48
  store v6, dst+56
  store v7, dst+64
  store v8, dst+72
  store v9, dst+80
  store v10, dst+88
  store v11, dst+96
  store v12, dst+104
  store v13, dst+112
  return
}
"#;
        let mt = forge_ir::parse::parse_module(tagged_src).unwrap();
        let ft = mt.bodies[0].as_ref().unwrap();
        let mut ct = super::super::LowerCtx::default();
        Lower { f: ft, decls: &mt.decls, c: &mut ct, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let v128_loads = ct.insts.iter().filter(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. })).count();
        let v128_stores = ct.insts.iter().filter(|i| matches!(i, MInst::Store { op: StoreOp::V128, .. })).count();
        assert_eq!((v128_loads, v128_stores), (7, 7), "expected 7 V128 pairs past disjoint tag store: {:?}", ct.insts);
        // Slot -> entry-param copy must remain interleaved (load, store, load, store, ...).
        let mut saw_v128_store_before_second_load = false;
        let mut seen_loads = 0usize;
        for mi in &ct.insts {
            match mi {
                MInst::Load { op: LoadOp::V128, .. } => seen_loads += 1,
                MInst::Store { op: StoreOp::V128, .. } if seen_loads == 1 => {
                    saw_v128_store_before_second_load = true;
                }
                _ => {}
            }
        }
        assert!(saw_v128_store_before_second_load, "slot->param copy should stay interleaved: {:?}", ct.insts);
    }

    /// Distinct IR stack slots may be colored to the same frame memory when
    /// their live ranges do not overlap: `pair_copy` must never sink loads
    /// past a store to another stack slot or interleave a slot-to-slot copy.
    #[test]
    fn pair_copy_respects_colored_stack_slots() {
        // 1. Load-sinking case: `ss0` dies before `store t, ss1`, so coloring
        //    can place `ss1` at `ss0`'s frame offset. Loads from `ss0` must
        //    not sink past the store to `ss1`.
        let sink_src = r#"
func @sink_slot_reuse(i64, i64) export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(dst: i64, init: i64):
  a = stack_addr ss0
  x = stack_addr ss1
  i0 = load.i64 init
  i1 = load.i64 init+8
  store i0, a
  store i1, a+8
  v0 = load.i64 notrap a
  v1 = load.i64 notrap a+8
  t = iconst.i64 153
  store t, x
  store v0, dst
  store v1, dst+8
  r = load.i64 notrap x
  store r, dst+16
  return
}
"#;
        let ms = forge_ir::parse::parse_module(sink_src).unwrap();
        let fs = ms.bodies[0].as_ref().unwrap();
        let mut cs = super::super::LowerCtx::default();
        Lower { f: fs, decls: &ms.decls, c: &mut cs, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let store_ss1 = cs.insts.iter().position(|mi| {
            matches!(
                mi,
                MInst::Store { mem: AMode::Slot { slot: 1, .. }, .. }
                    | MInst::StoreImm { mem: AMode::Slot { slot: 1, .. }, .. }
            )
        }).expect("expected store to ss1");
        let load_ss0_after_ss1 = cs.insts[store_ss1..].iter().any(|mi| {
            matches!(mi, MInst::Load { mem: AMode::Slot { slot: 0, .. }, .. })
        });
        assert!(
            !load_ss0_after_ss1,
            "loads from ss0 must not sink past store to ss1: {:?}",
            cs.insts
        );

        // 2. Shifted slot-to-slot copy: `ss0` -> `ss1+8`. Coloring can place
        //    `ss0` and `ss1` at the same frame offset, so all loads from `ss0`
        //    must finish before any store to `ss1`.
        let shift_src = r#"
func @shift_slot_to_slot(i64, i64) export {
  ss0 = slot 32 align 16
  ss1 = slot 48 align 16
block0(dst: i64, init: i64):
  a = stack_addr ss0
  b = stack_addr ss1
  i0 = load.i64 init
  i1 = load.i64 init+8
  i2 = load.i64 init+16
  i3 = load.i64 init+24
  store i0, a
  store i1, a+8
  store i2, a+16
  store i3, a+24
  v0 = load.i64 notrap a
  v1 = load.i64 notrap a+8
  v2 = load.i64 notrap a+16
  v3 = load.i64 notrap a+24
  store v0, b+8
  store v1, b+16
  store v2, b+24
  store v3, b+32
  w0 = load.i64 notrap b+8
  store w0, dst
  w1 = load.i64 notrap b+16
  store w1, dst+8
  w2 = load.i64 notrap b+24
  store w2, dst+16
  w3 = load.i64 notrap b+32
  store w3, dst+24
  return
}
"#;
        let mh = forge_ir::parse::parse_module(shift_src).unwrap();
        let fh = mh.bodies[0].as_ref().unwrap();
        let mut ch = super::super::LowerCtx::default();
        Lower { f: fh, decls: &mh.decls, c: &mut ch, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let last_ss0_load = ch.insts.iter().rposition(|mi| {
            matches!(mi, MInst::Load { mem: AMode::Slot { slot: 0, .. }, .. })
        }).expect("expected loads from ss0");
        let first_ss1_store = ch.insts.iter().position(|mi| {
            matches!(mi, MInst::Store { mem: AMode::Slot { slot: 1, .. }, .. })
        }).expect("expected stores to ss1");
        assert!(
            last_ss0_load < first_ss1_store,
            "slot-to-slot copy must load all ss0 chunks before storing to ss1: {:?}",
            ch.insts
        );
    }

    #[test]
    fn emit_icmp_boundary_normalizations_and_add_with_carry_cf_guard() {
        let lower = |ir: &str| -> Vec<MInst> {
            let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            let f = m.bodies[0].as_ref().unwrap();
            let mut c = super::super::LowerCtx::default();
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            c.insts
        };

        // 1. Regression for latent -Os/-Oz CF bug in `add_with_carry`:
        // `x + (p <u 128)` and `x + (p <u 1)` MUST keep exact `cmp p, 128` / `cmp p, 1`
        // for `adc` (never rewrite `128 -> 127` or `1 -> test`).
        for (opt, k, cc_name) in [
            ("opt_size z", 128, "ult"),
            ("opt_size s", 128, "uge"),
            ("opt_size z", 1, "ult"),
            ("", 128, "ult"),
            ("", 1, "uge"),
        ] {
            let ir = format!(
                "func @adc_cf(i64, i64) -> i64 export {{\n  {opt}\nblock0(x: i64, p: i64):\n  k = iconst.i64 {k}\n  c = icmp {cc_name} p, k\n  e = uext.i64 c\n  r = iadd x, e\n  return r\n}}\n"
            );
            let insts = lower(&ir);
            assert!(
                insts.iter().any(|mi| matches!(mi, MInst::CmpImm { sz: Sz::Q, imm, .. } if *imm == k)),
                "expected exact CmpImm {k} for add_with_carry ({opt} {cc_name}): {insts:?}"
            );
            assert!(
                insts.iter().any(|mi| matches!(mi, MInst::AluImm { op: AluOp::Adc | AluOp::Sbb, .. })),
                "expected Adc/Sbb for add_with_carry ({opt} {cc_name}): {insts:?}"
            );
        }

        // 2. Register-path `emit_icmp` normalizations to `Test` across 8/16/32/64-bit.
        for (ty, sz, neg1) in [
            ("i8", Sz::B, "255"),
            ("i16", Sz::W, "65535"),
            ("i32", Sz::L, "-1"),
            ("i64", Sz::Q, "-1"),
        ] {
            for (cmp, k, want_cc) in [
                ("ult", "1", Cc::E),
                ("uge", "1", Cc::Ne),
                ("ule", "0", Cc::E),
                ("ugt", "0", Cc::Ne),
                ("sle", neg1, Cc::S),
                ("sgt", neg1, Cc::Ns),
                ("slt", "1", Cc::Le),
                ("sge", "1", Cc::G),
            ] {
                let ir = format!(
                    "func @norm({ty}) -> i8 export {{\nblock0(x: {ty}):\n  k = iconst.{ty} {k}\n  c = icmp {cmp} x, k\n  return c\n}}\n"
                );
                let insts = lower(&ir);
                assert!(
                    insts.iter().any(|mi| matches!(mi, MInst::Test { sz: s, rn, rm } if *s == sz && rn == rm)),
                    "expected Test for {ty} {cmp} {k}: {insts:?}"
                );
                assert!(
                    insts.iter().any(|mi| matches!(mi, MInst::Setcc { cc, .. } if *cc == want_cc)),
                    "expected Setcc {want_cc:?} for {ty} {cmp} {k}: {insts:?}"
                );
            }
        }

        // 3. Unconditional `128 -> 127` (non-Cmov) and `-129 -> -128` (including `i16` `-129` = 65407).
        for (ty, sz, imm_in, cmp, want_imm, want_cc) in [
            ("i16", Sz::W, "128", "ult", 127, Cc::Be),
            ("i32", Sz::L, "128", "sge", 127, Cc::G),
            ("i64", Sz::Q, "128", "ult", 127, Cc::Be),
            ("i16", Sz::W, "65407", "ule", -128, Cc::B),
            ("i16", Sz::W, "65407", "sle", -128, Cc::L),
            ("i32", Sz::L, "-129", "ugt", -128, Cc::Ae),
            ("i64", Sz::Q, "-129", "sgt", -128, Cc::Ge),
        ] {
            let ir = format!(
                "func @narrow({ty}) -> i8 export {{\nblock0(x: {ty}):\n  k = iconst.{ty} {imm_in}\n  c = icmp {cmp} x, k\n  return c\n}}\n"
            );
            let insts = lower(&ir);
            assert!(
                insts.iter().any(|mi| matches!(mi, MInst::CmpImm { sz: s, imm, .. } if *s == sz && *imm == want_imm)),
                "expected CmpImm {want_imm} for {ty} {cmp} {imm_in}: {insts:?}"
            );
            assert!(
                insts.iter().any(|mi| matches!(mi, MInst::Setcc { cc, .. } if *cc == want_cc)),
                "expected Setcc {want_cc:?} for {ty} {cmp} {imm_in}: {insts:?}"
            );
        }

        // 4. `switch_test`: `Below(128)` -> `CmpImm 127; Cc::Be` via non-point pivot `[128..=129]`.
        let sw128_ir = r#"
func @sw128(i32) -> i32 export {
block0(x: i32):
  switch x, block5 [0: block1, 10: block3, 128: block2, 129: block2, 300: block4]
block1:
  r1 = iconst.i32 1
  return r1
block2:
  r2 = iconst.i32 2
  return r2
block3:
  r3 = iconst.i32 3
  return r3
block4:
  r4 = iconst.i32 4
  return r4
block5:
  r5 = iconst.i32 5
  return r5
}
"#;
        let sw128_insts = lower(sw128_ir);
        assert!(
            sw128_insts.windows(2).any(|w| matches!(
                w,
                [MInst::CmpImm { sz: Sz::L, imm: 127, .. }, MInst::CondBr { cc: Cc::Be, .. }]
            )),
            "switch_test should narrow Below(128) -> CmpImm 127; Cc::Be: {sw128_insts:?}"
        );
        assert!(
            !sw128_insts.iter().any(|mi| matches!(mi, MInst::CmpImm { imm: 128, .. })),
            "switch_test must not emit CmpImm 128 for Below(128): {sw128_insts:?}"
        );
    }

    #[test]
    fn wave27_avx_inline_memops_size_and_memcopy256() {
        let lower_with = |ir: &str, features: crate::X86Features| -> Vec<MInst> {
            let m = forge_ir::parse::parse_module(ir).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.bodies[0].as_ref().unwrap();
            let mut c = super::super::LowerCtx::default();
            c.set_features(features, false, false);
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            c.insts
        };
        let avx2 = crate::X86Features { avx: true, avx2: true, ..Default::default() };
        let sse2 = crate::X86Features::default();

        // 256B memcpy under AVX (non-YMM function) -> 8x MemCopy256, no LibCall (T1_1, T1_4).
        let copy256 = r#"
func @c256(ptr, ptr) export {
block0(dst: ptr, src: ptr):
  n = iconst.i64 256
  memcpy dst, src, n
  return
}
"#;
        let insts_avx = lower_with(copy256, avx2);
        let mc256 = insts_avx.iter().filter(|i| matches!(i, MInst::MemCopy256 { .. })).count();
        assert_eq!(mc256, 8, "256B memcpy under AVX should emit 8x MemCopy256: {insts_avx:?}");
        assert!(!insts_avx.iter().any(|i| matches!(i, MInst::Call { .. })), "should not call libc memcpy: {insts_avx:?}");

        // Under SSE2, 256B memcpy stays a libc Call (T1_4).
        let insts_sse = lower_with(copy256, sse2);
        assert!(insts_sse.iter().any(|i| matches!(i, MInst::Call { .. })), "SSE2 256B memcpy should call libc: {insts_sse:?}");
        assert!(!insts_sse.iter().any(|i| matches!(i, MInst::MemCopy256 { .. })));

        // Overlapping memmove (48B) must NEVER emit MemCopy256 (C1_1).
        let move48 = r#"
func @m48(ptr, ptr) export {
block0(dst: ptr, src: ptr):
  n = iconst.i64 48
  memmove dst, src, n
  return
}
"#;
        let mv_avx = lower_with(move48, avx2);
        assert!(!mv_avx.iter().any(|i| matches!(i, MInst::MemCopy256 { .. })), "memmove must not emit forward MemCopy256: {mv_avx:?}");

        // 256B memset(0) and memset(0x5a) under AVX2 -> MemInline (T1_2, T1_2b, T1_3).
        let set256 = r#"
func @s256(ptr) export {
block0(dst: ptr):
  z = iconst.i8 0
  v = iconst.i8 90
  n = iconst.i64 256
  memset dst, z, n
  memset dst, v, n
  return
}
"#;
        let set_avx = lower_with(set256, avx2);
        assert!(set_avx.iter().any(|i| matches!(i, MInst::MemInline { kind: MemKind::SetZero, len: 256, .. })), "{set_avx:?}");
        assert!(set_avx.iter().any(|i| matches!(i, MInst::MemInline { kind: MemKind::Set, len: 256, .. })), "{set_avx:?}");
        assert!(!set_avx.iter().any(|i| matches!(i, MInst::Call { .. })), "{set_avx:?}");

        // Under `-Oz` (`min_size = true`) on a non-YMM function, 32B memcpy stays 16B (no MemCopy256).
        let copy32 = r#"
func @c32(ptr, ptr) export {
block0(dst: ptr, src: ptr):
  n = iconst.i64 32
  memcpy dst, src, n
  return
}
"#;
        let mut m32 = forge_ir::parse::parse_module(copy32).unwrap();
        forge_ir::verify::verify_module(&m32).unwrap();
        m32.bodies[0].as_mut().unwrap().opt_size = forge_ir::OptSize::MinSize;
        let mut c_oz = super::super::LowerCtx::default();
        c_oz.set_features(avx2, false, false);
        Lower { f: m32.bodies[0].as_ref().unwrap(), decls: &m32.decls, c: &mut c_oz, darwin: false, cur_block: 0, cur_pos: 0 }
            .run()
            .unwrap();
        assert!(
            !c_oz.insts.iter().any(|i| matches!(i, MInst::MemCopy256 { .. })),
            "-Oz non-YMM 32B memcpy must not emit MemCopy256: {:?}",
            c_oz.insts
        );
    }

    #[test]
    fn wave27_pair_copy_32b_widening_and_guards() {
        let lower_avx = |ir: &str| -> Vec<MInst> {
            let m = forge_ir::parse::parse_module(ir).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.bodies[0].as_ref().unwrap();
            let mut c = super::super::LowerCtx::default();
            c.set_features(crate::X86Features { avx: true, avx2: true, ..Default::default() }, false, false);
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            c.insts
        };

        // 1. Non-alternating 4x8B run from entry Param to stack slot widens to 1x MemCopy256 (T3_2, T3_3).
        let run4x8 = r#"
func @run4x8(ptr, ptr) export {
  ss0 = slot 32 align 8
block0(in_p: ptr, out_p: ptr):
  s = stack_addr ss0
  a0 = load.i64 in_p
  a1 = load.i64 in_p+8
  a2 = load.i64 in_p+16
  a3 = load.i64 in_p+24
  store a0, s
  store a1, s+8
  store a2, s+16
  store a3, s+24
  n32 = iconst.i64 32
  memcpy out_p, s, n32
  return
}
"#;
        let insts = lower_avx(run4x8);
        assert!(
            insts.iter().any(|i| matches!(
                i,
                MInst::MemCopy256 {
                    dst: AMode::Slot { slot: 0, off: 0 },
                    ..
                }
            )),
            "disjoint 4x8B run should widen to MemCopy256: {insts:?}"
        );

        // 2. Alternating 2x16B copy from entry Param to stack slot widens to 1x MemCopy256 (T3_1).
        let alt2x16 = r#"
func @alt2x16(ptr, ptr) export {
  ss0 = slot 32 align 16
block0(in_p: ptr, out_p: ptr):
  s = stack_addr ss0
  v0 = load.v128 in_p
  store v0, s
  v1 = load.v128 in_p+16
  store v1, s+16
  n32 = iconst.i64 32
  memcpy out_p, s, n32
  return
}
"#;
        let insts_v128 = lower_avx(alt2x16);
        assert!(
            insts_v128.iter().any(|i| matches!(
                i,
                MInst::MemCopy256 {
                    dst: AMode::Slot { slot: 0, off: 0 },
                    ..
                }
            )),
            "disjoint alternating 2x16B copy should widen to MemCopy256: {insts_v128:?}"
        );

        // 3. Distinct stack slots (Slot, Slot) in alternating copy do NOT pair (slot coloring safety, C3_2).
        let alt_slots = r#"
func @alt_slots(ptr, ptr) export {
  ss0 = slot 32 align 8
  ss1 = slot 32 align 8
block0(in_p: ptr, out_p: ptr):
  n32 = iconst.i64 32
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  memcpy p0, in_p, n32
  a0 = load.i64 p0
  store a0, p1
  a1 = load.i64 p0+8
  store a1, p1+8
  memcpy out_p, p1, n32
  return
}
"#;
        let insts_ss = lower_avx(alt_slots);
        assert!(
            !insts_ss.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::V128, mem: AMode::Slot { slot: 1, .. }, .. })),
            "distinct stack slots must not pair in alternating path: {insts_ss:?}"
        );

        // 4. Non-entry-param pointer + stack slot (Slot, Reg) must NOT assume disjointness (slot coloring safety).
        let loaded_ptr = r#"
func @loaded_ptr(ptr, ptr) export {
  ss0 = slot 16 align 8
block0(pp: ptr, out_p: ptr):
  p = load.i64 pp
  s = stack_addr ss0
  a0 = load.i64 p
  store a0, s
  a1 = load.i64 p+8
  store a1, s+8
  n16 = iconst.i64 16
  memcpy out_p, s, n16
  return
}
"#;
        let insts_lp = lower_avx(loaded_ptr);
        assert!(
            !insts_lp.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::V128, mem: AMode::Slot { slot: 0, .. }, .. })),
            "non-param pointer + slot must not pair: {insts_lp:?}"
        );

        // 5. Overlapping alternating 2x16B copy (dst = src + 16) must NOT widen (C3_1).
        let ov_2x16 = r#"
func @ov_2x16(ptr) export {
block0(p: ptr):
  v0 = load.v128 p
  store v0, p+16
  v1 = load.v128 p+16
  store v1, p+32
  return
}
"#;
        let insts_ov = lower_avx(ov_2x16);
        assert!(
            !insts_ov.iter().any(|i| matches!(i, MInst::MemCopy256 { .. })),
            "overlapping 2x16B copy must not widen to MemCopy256: {insts_ov:?}"
        );
    }

    #[test]
    fn wave31_x64_bxor_cmp_inversion_brif_and_select() {
        let lower_x64 = |src: &str| -> Vec<MInst> {
            let m = forge_ir::parse::parse_module(src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.bodies[0].as_ref().unwrap();
            let mut c = super::super::LowerCtx::default();
            Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            c.insts
        };

        // 1. `brif (bxor(icmp eq x, y, 1))` -> `cmp; jne` (no Setcc, no CmpImm 1).
        let insts_icmp = lower_x64(r#"
func @inv_icmp(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  c = icmp eq x, y
  one = iconst.i8 1
  nc = bxor c, one
  brif nc, block1, block2
block1:
  r1 = iconst.i64 10
  return r1
block2:
  r2 = iconst.i64 20
  return r2
}
"#);
        assert!(
            !insts_icmp.iter().any(|i| matches!(i, MInst::Setcc { .. } | MInst::CmpImm { imm: 1, .. })),
            "single-use bxor(icmp, 1) must not emit Setcc or CmpImm 1: {insts_icmp:?}"
        );
        assert!(
            insts_icmp.iter().any(|i| matches!(i, MInst::CondBr { cc: Cc::Ne, .. })),
            "expected inverted Cc::Ne branch: {insts_icmp:?}"
        );

        // 2. `brif (bxor(fcmp eq x, y, 1))` -> two-flag `FNe` (NaN-safe invert of `FEq`), no Setcc.
        let insts_fcmp = lower_x64(r#"
func @inv_fcmp_eq(f64, f64) -> i64 export {
block0(x: f64, y: f64):
  c = fcmp eq x, y
  one = iconst.i8 1
  nc = bxor c, one
  brif nc, block1, block2
block1:
  r1 = iconst.i64 1
  return r1
block2:
  r2 = iconst.i64 2
  return r2
}
"#);
        assert!(
            !insts_fcmp.iter().any(|i| matches!(i, MInst::Setcc { .. } | MInst::CmpImm { imm: 1, .. })),
            "single-use bxor(fcmp eq, 1) must not emit Setcc or CmpImm 1: {insts_fcmp:?}"
        );
        assert!(
            insts_fcmp.iter().any(|i| matches!(i, MInst::CondBr { cc: Cc::FNe, .. })),
            "expected NaN-safe inverted Cc::FNe branch for !(fcmp eq): {insts_fcmp:?}"
        );

        // 3. `select(bxor(icmp ult x, y, 1), a, b)` -> `cmov` with inverted Cc::Ae, no Setcc (G3.6).
        let insts_sel = lower_x64(r#"
func @inv_select(i64, i64, i64, i64) -> i64 export {
block0(x: i64, y: i64, a: i64, b: i64):
  c = icmp ult x, y
  one = iconst.i8 1
  nc = bxor c, one
  r = select nc, a, b
  return r
}
"#);
        assert!(
            !insts_sel.iter().any(|i| matches!(i, MInst::Setcc { .. } | MInst::CmpImm { imm: 1, .. })),
            "select(bxor(icmp, 1), a, b) must not emit Setcc or CmpImm 1: {insts_sel:?}"
        );
        assert!(
            insts_sel.iter().any(|i| matches!(i, MInst::Cmov { cc: Cc::Ae, .. })),
            "expected Cmov Cc::Ae for select(!(x <u y)): {insts_sel:?}"
        );

        // 4. Multi-use in-block `icmp` (`c` returned AND used in `brif (bxor(c, 1))`) with a
        //    loaded operand: exercises `x86_64/lower.rs` multi-use recompare path (`user = None`,
        //    so `load` stays intact for `c`, zero `CmpImm 1`, and inverted `Cc::Ne` branch).
        let insts_multi = lower_x64(r#"
func @inv_multi_icmp(ptr, i64) -> i8 export {
block0(p: ptr, y: i64):
  x = load.i64 p
  c = icmp eq x, y
  one = iconst.i8 1
  nc = bxor c, one
  brif nc, block1, block2
block1:
  return c
block2:
  z = iconst.i8 1
  return z
}
"#);
        assert!(
            !insts_multi.iter().any(|i| matches!(i, MInst::CmpImm { imm: 1, .. })),
            "multi-use bxor(icmp, 1) must not emit CmpImm 1: {insts_multi:?}"
        );
        assert!(
            insts_multi.iter().any(|i| matches!(i, MInst::CondBr { cc: Cc::Ne, .. })),
            "expected inverted Cc::Ne branch for multi-use !(icmp eq): {insts_multi:?}"
        );
        assert!(
            insts_multi.iter().any(|i| matches!(i, MInst::Load { .. })),
            "multi-use recompare must keep Load unfused (user = None): {insts_multi:?}"
        );
    }

    #[test]
    fn logical_shift_zero_check_tests_high_input_bits() {
        let ir = "func @f(i64) -> i8 export {
block0(x: i64):
  n = iconst.i64 48
  z = iconst.i64 0
  y = ushr x, n
  c = icmp ne y, z
  return c
}";
        let c = lower_ir(&ir.replace("block0(x: i64):", "block0(p: i64):\n  x = load.i64 notrap p"));
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::Load { .. })), "{:?}", c.insts);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::TestMemImm { sz: Sz::W, mem: AMode::Base { disp: 6, .. }, imm: 65535 })), "{:?}", c.insts);
        let trapping = lower_ir(&ir.replace("block0(x: i64):", "block0(p: i64):\n  x = load.i64 p"));
        assert!(trapping.insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::Q64, .. })), "{:?}", trapping.insts);
        assert!(!trapping.insts.iter().any(|i| matches!(i, MInst::TestMemImm { sz: Sz::W, .. })), "{:?}", trapping.insts);

        let c = lower_ir(&ir.replace("i64 48", "i64 28").replace("block0(x: i64):", "block0(a: i64):\n  q = trunc.i32 a\n  x = uext.i64 q"));
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. })), "{:?}", c.insts);
        assert!(c.insts.iter().any(|i| matches!(i, MInst::TestImm { sz: Sz::L, imm, .. } if *imm as u32 == 0xf000_0000)), "{:?}", c.insts);

        let sign = lower_ir(&ir.replace("i64 48", "i64 63"));
        assert!(!sign.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. })), "{:?}", sign.insts);
        assert!(sign.insts.iter().any(|i| matches!(i, MInst::Test { sz: Sz::Q, .. })), "{:?}", sign.insts);
        // Counts are masked by the IR width, so a shift by 64 is no shift.
        let wrap = lower_ir(&ir.replace("i64 48", "i64 64"));
        assert!(!wrap.insts.iter().any(|i| matches!(i, MInst::TestImm { .. })), "{:?}", wrap.insts);
    }


}
