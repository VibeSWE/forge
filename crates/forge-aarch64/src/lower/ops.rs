//! Lowering of non-terminator instructions.
//!
//! Operand discipline (keeps use counts exact): every IR operand reference
//! is turned into exactly one of `reg(v)`, `ext32/ext64(v)` or an absorbed
//! immediate (`consume(v)`), never two of them.

use super::*;

/// A `pmull64` call and its two operands.
pub(super) type Pmull = (Inst, [Value; 2]);

impl<'a> Lower<'a> {
    pub(super) fn lower_inst(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        match *f.inst(inst) {
            InstData::Iconst { ty, imm } => {
                let r = f.first_result(inst);
                let rd = self.vreg(r);
                self.emit(MInst::LoadConst { sz: size_of(ty), rd, value: imm as u64 & ty.mask() });
            }
            InstData::Fconst { ty, bits } => {
                let r = f.first_result(inst);
                {
                    let rd = self.vreg(r);
                    let sz = if ty == Type::F16 { FSize::H } else if ty == Type::F32 { FSize::S } else { FSize::D };
                    self.emit(MInst::FpuLoadConst { sz, rd, bits });
                }
            }
            InstData::Unary { op, ty, arg } => self.lower_unary(inst, op, ty, arg)?,
            InstData::Binary { op, args } => self.lower_binary(inst, op, args[0], args[1])?,
            InstData::Overflow { op, args } => self.lower_overflow(inst, op, args[0], args[1]),
            InstData::Icmp { cc, args } => {
                let rd = self.vreg(f.first_result(inst));
                if self.bit_value(cc, args, rd, inst) {
                    return Ok(());
                }
                let c = self.emit_icmp(cc, args[0], args[1], Some(inst));
                self.cset(rd, c);
            }
            InstData::Fcmp { cc, args } => {
                let rd = self.vreg(f.first_result(inst));
                let c = self.emit_fcmp(cc, args[0], args[1]);
                self.cset(rd, c);
            }
            InstData::Select { cond, args } => self.lower_select(inst, cond, args[0], args[1])?,
            InstData::Load { ty, flags, addr, offset } => {
                let rd = self.vreg(f.first_result(inst));
                if ty == Type::I64 && !flags.contains(MemFlags::VOLATILE) && !self.c.loop_of.is_empty()
                    && self.select_static_slot(inst, rd, addr, offset).is_some()
                {
                    return Ok(());
                }
                let mem = self.amode(addr, offset as i64, ty.bytes(), inst);
                let op = self.c.sext_load[inst.index()].unwrap_or_else(|| load_op(ty));
                self.emit_access(MInst::Load { op, rd, mem }, flags.contains(MemFlags::VOLATILE));
            }
            InstData::Store { flags, value, addr, offset } => {
                let ty = self.ty(value);
                if ty == Type::I32
                    && !flags.contains(MemFlags::VOLATILE)
                    && let Some(d) = self.fusable(value, inst)
                    && let InstData::Binary { op: BinaryOp::Bor, args: [a, b] } = *f.inst(d)
                    && let Some(rt) = self.joined_byte_masks(d, a, b)
                {
                    self.fuse(d);
                    let mem = self.amode(addr, offset as i64, ty.bytes(), inst);
                    // Store the low word in the SIMD register without a
                    // round trip through a general-purpose register.
                    self.emit_access(MInst::Store { op: StoreOp::F32, rt, mem }, false);
                    return Ok(());
                }
                let rt = if ty.is_int() && self.iconst(value) == Some(0) {
                    self.consume(value);
                    zr()
                } else {
                    self.reg(value)
                };
                let mem = self.amode(addr, offset as i64, ty.bytes(), inst);
                self.emit_access(MInst::Store { op: store_op(ty), rt, mem }, flags.contains(MemFlags::VOLATILE));
            }
            InstData::VariadicStart => {
                if self.platform == Platform::Linux {
                    return unsupported("initializing a native variadic argument list on this target");
                }
                // Ask the call classifier for the start of an ordinary
                // eight-byte optional slot. Named stack arguments on Darwin
                // may end at a smaller alignment.
                let abi = classify(&f.sig, &[Type::I64], self.platform)?;
                let offset = match abi.args.last() {
                    Some(ArgLoc::Reg(p)) if self.c.varargs_home && p.0 < 8 => 8 * u64::from(p.0),
                    Some(ArgLoc::Stack(off)) => u64::from(*off) + if self.c.varargs_home { 64 } else { 0 },
                    _ => return unsupported("invalid variadic function signature"),
                } + 16; // saved fp and lr separate the cursor from fp
                self.c.uses_incoming_stack = true;
                let rd = self.vreg(f.first_result(inst));
                if let Some((imm, lsl12)) = imm12(offset) {
                    self.emit(MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd, rn: xr(29), imm, lsl12 });
                } else {
                    let rm = self.load_const(Size::X, offset);
                    self.emit(MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd, rn: xr(29), rm });
                }
            }
            InstData::StackAddr { slot, offset } => {
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::StackAddr { rd, slot: slot.0, off: offset as i64 });
            }
            InstData::SymbolAddr { sym, offset } => {
                let rd = self.vreg(f.first_result(inst));
                let (target, got) = self.symbol_target(sym)?;
                let offset = offset as i64;
                // COFF relocations keep the addend in the `adrp` immediate: 21 bits.
                if self.platform == Platform::Windows && !(-(1 << 20)..(1 << 20)).contains(&offset) {
                    let base = self.new_int();
                    self.emit(MInst::SymbolAddr { rd: base, target, offset: 0, got });
                    let k = self.load_const(Size::X, offset as u64);
                    self.emit(MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd, rn: base, rm: k });
                } else {
                    self.emit(MInst::SymbolAddr { rd, target, offset, got });
                }
            }
            InstData::TlsAddr { data } => {
                let rd = self.vreg(f.first_result(inst));
                self.c.has_calls = true;
                let info = self.add_info(CallInfo {
                    uses: PRegSet::EMPTY,
                    defs: PRegSet::EMPTY.with(x(0)),
                    clobbers: caller_saved(self.x18),
                });
                let model = match self.platform {
                    Platform::Darwin => TlsModel::Tlv,
                    Platform::Linux => TlsModel::Desc,
                    Platform::Windows => TlsModel::WinTeb,
                };
                self.emit(MInst::TlsAddr { target: RelocTarget::Data(data), info, model });
                self.emit(MInst::Mov { rd, rm: xr(0) });
            }
            InstData::Call { callee, args } => {
                let args: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
                let decls = self.decls;
                if callee == forge_codegen::legalize::libcall_func_id(forge_codegen::stack_protect::GUARD_CALL) {
                    self.lower_stack_guard(inst);
                } else if forge_codegen::legalize::func_id_libcall(callee).is_none()
                    && let Some(name) = decls.func(callee).name.strip_prefix(crate::A64_INTRINSIC_PREFIX)
                {
                    self.lower_a64_intrinsic(inst, name, &args)?;
                } else if forge_codegen::legalize::func_id_libcall(callee).is_none()
                    && self.decls.func(callee).name.starts_with("__forge_is_constant")
                {
                    // `is_val_statically_known` not decided by the optimizer: false.
                    for a in &args {
                        self.consume(*a);
                    }
                    let rd = self.vreg(f.first_result(inst));
                    self.emit(MInst::LoadConst { sz: Size::W, rd, value: 0 });
                } else if let Some(lc) = forge_codegen::legalize::func_id_libcall(callee) {
                    let sig = forge_codegen::legalize::libcall_signature(lc);
                    self.lower_call(inst, &sig, Ok(RelocTarget::LibCall(lc)), &args)?;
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
            InstData::LandingPad => {
                // The unwinder enters the block with the exception pointer in x0.
                let r = f.first_result(inst);
                if self.c.uses[r.index()] > 0 {
                    let rd = self.vreg(r);
                    self.emit(MInst::Mov { rd, rm: xr(0) });
                }
            }

            InstData::MemOp { kind, args } => self.lower_memop(inst, kind, args)?,
            InstData::AtomicLoad { ty, order, addr } => {
                let rd = self.vreg(f.first_result(inst));
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic load of {ty}"));
                }
                if order == AtomicOrdering::Relaxed {
                    let mem = self.amode(addr, 0, ty.bytes(), inst);
                    self.emit_access(MInst::Load { op: load_op(ty), rd, mem }, true);
                } else {
                    let rn = self.reg(addr);
                    self.emit(MInst::LoadAcquire { size: ty.bytes().trailing_zeros() as u8, rt: rd, rn });
                }
            }
            InstData::AtomicStore { order, value, addr } => {
                let ty = self.ty(value);
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic store of {ty}"));
                }
                let rt = if self.iconst(value) == Some(0) {
                    self.consume(value);
                    zr()
                } else {
                    self.reg(value)
                };
                if order == AtomicOrdering::Relaxed {
                    let mem = self.amode(addr, 0, ty.bytes(), inst);
                    self.emit_access(MInst::Store { op: store_op(ty), rt, mem }, true);
                } else {
                    let rn = self.reg(addr);
                    self.emit(MInst::StoreRelease { size: ty.bytes().trailing_zeros() as u8, rt, rn });
                }
            }
            InstData::AtomicRmw { op, ty, order, addr, value } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic rmw of {ty}"));
                }
                let rd = self.vreg(f.first_result(inst));
                let size = ty.bytes().trailing_zeros() as u8;
                let ord = ordering(order);
                let rn = self.reg(addr);
                let sz = size_of(ty);
                let (aop, rs) = match op {
                    AtomicRmwOp::Nand => {
                        let rv = self.reg(value);
                        self.emit(MInst::AtomicNand { size, ord, rd, rn, rv, lse: self.lse });
                        return Ok(());
                    }
                    AtomicRmwOp::Xchg => (AtomicOp::Swp, self.reg(value)),
                    AtomicRmwOp::Add => (AtomicOp::Add, self.reg(value)),
                    // (Subtracting or masking with a constant, `fetch_sub(1)`
                    // of a reference count: the constant is negated or
                    // inverted here.)
                    AtomicRmwOp::Sub => {
                        let t = if let Some(c) = self.iconst(value) {
                            self.consume(value);
                            self.load_const(sz, if sz == Size::W { c.wrapping_neg() & 0xffff_ffff } else { c.wrapping_neg() })
                        } else {
                            let v = self.reg(value);
                            let t = self.new_int();
                            self.emit(MInst::AluRRR { op: AluOp::Sub, sz, rd: t, rn: zr(), rm: v });
                            t
                        };
                        (AtomicOp::Add, t)
                    }
                    AtomicRmwOp::And => {
                        let t = if let Some(c) = self.iconst(value) {
                            self.consume(value);
                            self.load_const(sz, if sz == Size::W { !c & 0xffff_ffff } else { !c })
                        } else {
                            let v = self.reg(value);
                            let t = self.new_int();
                            self.emit(MInst::AluRRR { op: AluOp::Orn, sz, rd: t, rn: zr(), rm: v });
                            t
                        };
                        (AtomicOp::Clr, t)
                    }
                    AtomicRmwOp::Or => (AtomicOp::Set, self.reg(value)),
                    AtomicRmwOp::Xor => (AtomicOp::Eor, self.reg(value)),
                    AtomicRmwOp::Smax => (AtomicOp::Smax, self.reg(value)),
                    AtomicRmwOp::Smin => (AtomicOp::Smin, self.reg(value)),
                    AtomicRmwOp::Umax => (AtomicOp::Umax, self.reg(value)),
                    AtomicRmwOp::Umin => (AtomicOp::Umin, self.reg(value)),
                };
                self.emit(MInst::AtomicRmw { op: aop, size, ord, rs, rt: rd, rn, lse: self.lse });
            }
            InstData::AtomicCas { ty, order, addr, expected, replacement } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic cas of {ty}"));
                }
                let rd = self.vreg(f.first_result(inst));
                let rn = self.reg(addr);
                let rexp = self.reg(expected);
                let rnew = self.reg(replacement);
                self.emit(MInst::AtomicCas { size: ty.bytes().trailing_zeros() as u8, ord: ordering(order), rd, rexp, rnew, rn, lse: self.lse });
            }
            InstData::Fence { order } => match order {
                AtomicOrdering::Relaxed => {}
                AtomicOrdering::Acquire => self.emit(MInst::Fence { ld: true }),
                _ => self.emit(MInst::Fence { ld: false }),
            },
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
            | InstData::VBitmask { .. } => self.lower_vector(inst)?,
            InstData::VConcat { .. } | InstData::VHalf { .. } => {
                return Err(CodegenError::Unsupported("256-bit vector instructions are not supported on aarch64".into()));
            }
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

    fn cset(&mut self, rd: Reg, c: Cond) {
        self.emit(MInst::CSel { op: CselOp::Csinc, sz: Size::W, cond: c.invert(), rd, rn: zr(), rm: zr() });
    }

    /// Whether the address of a symbol with this linkage is loaded from the
    /// GOT. Symbols defined elsewhere always are. On ELF so is every symbol
    /// with default visibility: in a shared object it can be preempted, and
    /// the linker rejects direct page relocations against it (it relaxes
    /// the GOT load back to `adrp` + `add` when the symbol turns out local).
    /// COFF has no GOT: every symbol the linker resolves is addressed
    /// directly (an imported function through its import thunk).
    fn through_got(&self, l: Linkage) -> bool {
        match self.platform {
            Platform::Darwin => matches!(l, Linkage::Import | Linkage::Weak),
            Platform::Linux => matches!(l, Linkage::Import | Linkage::WeakImport | Linkage::Weak | Linkage::Export),
            Platform::Windows => false,
        }
    }

    /// The stack-protector guard value (`forge_codegen::stack_protect`):
    /// `___stack_chk_guard` (Darwin) or `__stack_chk_guard` (Linux) through
    /// the GOT, `__security_cookie` on Windows.
    fn lower_stack_guard(&mut self, inst: Inst) {
        let rd = self.vreg(self.f.first_result(inst));
        let (target, got) = match self.platform {
            Platform::Windows => (LibCall::SecurityCookie, false),
            Platform::Darwin | Platform::Linux => (LibCall::StackChkGuard, true),
        };
        let addr = self.new_int();
        self.emit(MInst::SymbolAddr { rd: addr, target: RelocTarget::LibCall(target), offset: 0, got });
        self.emit_access(MInst::Load { op: LoadOp::X64, rd, mem: AMode::RegOff { rn: addr, off: 0 } }, true);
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

    /// A left shift can discard every bit introduced by an extension.
    /// Read the original register when those high bits cannot survive.
    fn left_shift_input(&mut self, value: Value, user: Inst, bits: u32, shift: u32) -> Reg {
        if matches!(bits, 32 | 64)
            && let Some(d) = self.fusable(value, user)
            && let InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. } = *self.f.inst(d)
            && shift >= bits - self.ty(arg).bits()
        {
            self.fuse(d);
            return self.reg(arg);
        }
        self.reg(value)
    }

    /// A single-use extension that still needs an instruction if it is not
    /// folded into its consumer. An aliased zero-extension already costs zero.
    fn extended_operand(&self, value: Value, user: Inst) -> Option<(Inst, Value, ExtOp)> {
        let d = self.fusable(value, user)?;
        let InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } = *self.f.inst(d) else { return None };
        if self.c.alias[self.f.resolve(value).index()] != NONE { return None; }
        let ext = match (op, self.ty(arg).bits()) {
            (UnaryOp::Uext, 8) => ExtOp::Uxtb,
            (UnaryOp::Uext, 16) => ExtOp::Uxth,
            (UnaryOp::Uext, 32) => ExtOp::Uxtw,
            (UnaryOp::Sext, 8) => ExtOp::Sxtb,
            (UnaryOp::Sext, 16) => ExtOp::Sxth,
            (UnaryOp::Sext, 32) => ExtOp::Sxtw,
            _ => return None,
        };
        Some((d, arg, ext))
    }

    /// A shift by a constant that can be folded into the second operand of
    /// an ALU instruction operating on `ty`.
    pub(super) fn shifted_operand(&mut self, v: Value, user: Inst, ty: Type) -> Option<(Reg, ShiftOp, u8)> {
        let d = self.fusable(v, user)?;
        let InstData::Binary { op, args } = *self.f.inst(d) else { return None };
        let bits = ty.bits();
        let sh = match op {
            BinaryOp::Ishl => ShiftOp::Lsl,
            BinaryOp::Ushr if bits >= 32 => ShiftOp::Lsr,
            BinaryOp::Sshr if bits >= 32 => ShiftOp::Asr,
            _ => return None,
        };
        let k = self.iconst(args[1])? & (bits as u64 - 1);
        if k == 0 {
            return None;
        }
        self.fuse(d);
        self.consume(args[1]);
        let r = if sh == ShiftOp::Lsl { self.left_shift_input(args[0], d, bits, k as u32) } else { self.reg(args[0]) };
        Some((r, sh, k as u8))
    }

    /// A single-use `trunc.i32 (ushr.i64 w, k)` (see [`Lower::word_bits`])
    /// fused into `user`: the register of `w` and `k`, the `lsr #k`
    /// operand of an `x`-form instruction whose low 32 bits are the result.
    pub(super) fn word_bits_operand(&mut self, v: Value, user: Inst) -> Option<(Reg, u8)> {
        let (w, k) = self.word_bits(v, user)?;
        let t = self.fusable(v, user)?;
        let InstData::Unary { arg, .. } = *self.f.inst(t) else { unreachable!() };
        let d = self.fusable(arg, t)?;
        let InstData::Binary { args: [_, amount], .. } = *self.f.inst(d) else { unreachable!() };
        self.fuse(t);
        self.fuse(d);
        self.consume(amount);
        Some((self.reg(w), k))
    }

    /// The factors of the multiplication `mul`, with the negation of one
    /// of them taken off when it has no other use (`(-x) * y`): the
    /// factors, and whether the product is the opposite of theirs.
    pub(super) fn negated_factor(&mut self, mul: Inst, args: [Value; 2]) -> (Value, Value, bool) {
        for k in 0..2 {
            if let Some(n) = self.fusable(args[k], mul)
                && let InstData::Unary { op: UnaryOp::Ineg, arg, .. } = *self.f.inst(n)
            {
                self.fuse(n);
                return if k == 0 { (arg, args[1], true) } else { (args[0], arg, true) };
            }
        }
        (args[0], args[1], false)
    }

    /// A rotation by a constant that can be folded into the second operand
    /// of a logical instruction on `ty` (`eor x12, x10, x12, ror #47`: the
    /// `v1 = v1.rotate_left(13) ^ v0` of a SipHash round; not of an
    /// addition, which has no such form): the register and the amount of
    /// the rotation to the right.
    pub(super) fn rotated_operand(&mut self, v: Value, user: Inst, ty: Type) -> Option<(Reg, u8)> {
        let bits = ty.bits();
        if bits != 32 && bits != 64 {
            return None;
        }
        let d = self.fusable(v, user)?;
        let InstData::Binary { op: op @ (BinaryOp::Rotl | BinaryOp::Rotr), args } = *self.f.inst(d) else { return None };
        let k = (self.iconst(args[1])? & (bits as u64 - 1)) as u32;
        let k = if op == BinaryOp::Rotl { (bits - k) % bits } else { k };
        if k == 0 {
            return None;
        }
        self.fuse(d);
        self.consume(args[1]);
        let r = self.reg(args[0]);
        Some((r, k as u8))
    }

    // Keep volatile and atomic accesses at their original width. In particular,
    // adjacent relaxed atomic word stores must not turn into a vector zero-fill.
    fn emit_access(&mut self, inst: MInst, separate: bool) {
        if separate { self.emit(MInst::CompilerBarrier); }
        self.emit(inst);
        if separate { self.emit(MInst::CompilerBarrier); }
    }

    /// Keep a wide numeric base visible to `reuse_consts`. A `RegOff`
    /// here would leave the shift separate and rebuild the constant in
    /// the emitter's scratch register at every access.
    fn wide_indexed(&mut self, add: Inst, index: Value, off: i64, size: u32) -> Option<AMode> {
        let index = self.f.resolve(index);
        let d = self.f.value_inst(index)?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [i, shift] } = *self.f.inst(d) else { return None };
        let scale = size.trailing_zeros();
        if size <= 1
            || !size.is_power_of_two()
            || self.ty(index) != Type::I64
            || self.iconst(shift)? & 63 != u64::from(scale)
            || self.iconst(i).is_some()
            || self.c.inst_block[d.index()] != self.c.inst_block[add.index()]
            || self.c.fused[d.index()]
            || self.c.hoist_to[d.index()] != NONE
        {
            return None;
        }

        // A64 cannot encode both a register index and a displacement.
        // Only spend an ADD on a field if dropping the low halfword
        // saves at least one move even without another use of the base.
        let low = off as u16;
        let high = off as u64 & !0xffff;
        let scaled = u32::from(low).is_multiple_of(size) && (u32::from(low) >> scale) < 4096;
        let split = low != 0 && (low < 256 || scaled) && const_cost(high, Size::X) < const_cost(off as u64, Size::X);
        if self.c.uses[index.index()] == 1 {
            self.fuse(d);
            self.consume(shift);
        } else {
            // Other readers still need the shift. This access now
            // reads its input directly instead of the shifted result.
            self.consume(index);
            self.c.uses[self.f.resolve(i).index()] += 1;
        }
        let rn = self.new_int();
        self.mark_fresh(rn);
        self.emit(MInst::LoadConst { sz: Size::X, rd: rn, value: if split { high } else { off as u64 } });
        let rm = self.reg(i);
        if !split {
            return Some(AMode::RegReg { rn, rm, scaled: true });
        }
        let rd = self.new_int();
        self.emit(MInst::AluRRRShift { op: AluOp::Add, sz: Size::X, rd, rn, rm, shift: ShiftOp::Lsl, amt: scale as u8 });
        Some(AMode::RegOff { rn: rd, off: i64::from(low) })
    }

    /// Address mode for an access of `size` bytes at `addr + offset`.
    pub(super) fn amode(&mut self, addr: Value, offset: i64, size: u32, user: Inst) -> AMode {
        let addr = self.f.resolve(addr);
        // `base + (i << log2(size))` (or `base + ext(i)` for byte accesses)
        // shared by several accesses of this block (a swap's load and store):
        // each access uses `[base, i, lsl/uxtw/sxtw]`.
        if offset == 0
            && size.is_power_of_two()
            && self.c.uses[addr.index()] > 1
            && let Some(d) = self.f.value_inst(addr)
            && self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && !self.c.fused[d.index()]
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
        {
            let log2 = size.trailing_zeros() as u64;
            let same_blk = |v: Value| {
                self.f
                    .value_inst(v)
                    .is_some_and(|i| self.c.inst_block[i.index()] == self.c.inst_block[user.index()] && !self.c.fused[i.index()])
            };
            let ext32_of = |v: Value| -> Option<(Value, bool)> {
                let v = self.f.resolve(v);
                if self.c.alias[v.index()] != NONE || !same_blk(v) {
                    return None;
                }
                let di = self.f.value_inst(v)?;
                match *self.f.inst(di) {
                    InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } if self.ty(arg) == Type::I32 => {
                        Some((self.f.resolve(arg), op == UnaryOp::Sext))
                    }
                    _ => None,
                }
            };
            for (base, idx) in [(args[0], args[1]), (args[1], args[0])] {
                if self.iconst(base).is_some() {
                    continue;
                }
                if size == 1 {
                    if let Some((arg, signed)) = ext32_of(idx) {
                        let base = self.f.resolve(base);
                        self.c.uses[base.index()] += 1;
                        self.c.uses[arg.index()] += 1;
                        self.consume(addr);
                        let rn = self.reg(base);
                        let rm = self.reg(arg);
                        return AMode::RegExt { rn, rm, signed, scaled: false };
                    }
                } else if let Some(di) = self.f.value_inst(self.f.resolve(idx))
                    && let InstData::Binary { op: BinaryOp::Ishl, args: sa } = *self.f.inst(di)
                    && self.iconst(sa[1]).map(|k| k & 63) == Some(log2)
                {
                    let base = self.f.resolve(base);
                    if let Some((arg, signed)) = ext32_of(sa[0]) {
                        self.c.uses[base.index()] += 1;
                        self.c.uses[arg.index()] += 1;
                        self.consume(addr);
                        let rn = self.reg(base);
                        let rm = self.reg(arg);
                        return AMode::RegExt { rn, rm, signed, scaled: true };
                    }
                    let x = self.f.resolve(sa[0]);
                    self.c.uses[base.index()] += 1;
                    self.c.uses[x.index()] += 1;
                    self.consume(addr);
                    let rn = self.reg(base);
                    let rm = self.reg(x);
                    return AMode::RegReg { rn, rm, scaled: true };
                }
            }
        }
        let orig_addr = self.strip_nonnull(addr);
        if let Some(d) = self.f.value_inst(orig_addr)
            && self.c.sink_cold[d.index()]
        {
            match *self.f.inst(d) {
                InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args } => {
                    if let Some((base, pos, mag)) = self.sink_addsub_parts(op, args) {
                        let delta = if pos { mag as i64 } else { -(mag as i64) };
                        if let Some(InstData::StackAddr { slot, offset: o }) = self.f.value_inst_data(base).copied() {
                            self.consume(addr);
                            self.consume(base);
                            return AMode::Slot { slot: slot.0, off: o as i64 + delta + offset };
                        }
                        self.consume(addr);
                        let rn = self.reg(base);
                        return AMode::RegOff { rn, off: delta.wrapping_add(offset) };
                    }
                }
                InstData::SymbolAddr { sym: Symbol::Data(data), offset: o } if self.platform == Platform::Darwin => {
                    let decl = self.decls.data(data);
                    let off = i64::from(o) + offset;
                    if !self.through_got(decl.linkage)
                        && decl.kind != DataKind::ThreadLocal
                        && decl.align >= size
                        && off % i64::from(size) == 0
                        && (-(1 << 23)..1 << 23).contains(&off)
                    {
                        self.consume(addr);
                        return AMode::Symbol { data, off };
                    }
                }
                _ => {}
            }
        }
        if let Some(d) = self.f.value_inst(addr) {
            match *self.f.inst(d) {
                InstData::SymbolAddr { sym: Symbol::Data(data), offset: o }
                    if self.platform == Platform::Darwin && self.fusable(addr, user) == Some(d) =>
                {
                    let decl = self.decls.data(data);
                    let off = i64::from(o) + offset;
                    // PAGEOFF12 on a load/store is scaled by its access size.
                    if !self.through_got(decl.linkage)
                        && decl.kind != DataKind::ThreadLocal
                        && decl.align >= size
                        && off % i64::from(size) == 0
                        && (-(1 << 23)..1 << 23).contains(&off)
                    {
                        self.fuse(d);
                        return AMode::Symbol { data, off };
                    }
                }
                InstData::StackAddr { slot, offset: o } => {
                    self.consume(addr);
                    return AMode::Slot { slot: slot.0, off: o as i64 + offset };
                }
                InstData::Binary { op: BinaryOp::Iadd, args } if self.fusable(addr, user) == Some(d) => {
                    for (x, y) in [(args[0], args[1]), (args[1], args[0])] {
                        if let Some(c) = self.iconst(y) {
                            let c = c as i64;
                            // stack_addr + const
                            if let Some(InstData::StackAddr { slot, offset: o }) = self.f.value_inst_data(x).copied()
                                && i32::try_from(c).is_ok()
                            {
                                self.fuse(d);
                                self.consume(y);
                                self.consume(x);
                                return AMode::Slot { slot: slot.0, off: o as i64 + c + offset };
                            }
                            self.fuse(d);
                            self.consume(y);
                            let off = c.wrapping_add(offset);
                            // Leave ordinary fields and shifted-page offsets to `access`.
                            if off.unsigned_abs() > u64::from(u32::MAX)
                                && !self.c.fast
                                && let Some(mem) = self.wide_indexed(d, x, off, size)
                            {
                                return mem;
                            }
                            let rn = self.reg(x);
                            return AMode::RegOff { rn, off };
                        }
                    }
                    if offset == 0 {
                        let log2 = size.trailing_zeros() as u64;
                        for (base, idx) in [(args[0], args[1]), (args[1], args[0])] {
                            // A scaled shift is folded into the address even
                            // when shared (it is free there).
                            if let Some(di) = self.f.value_inst(self.f.resolve(idx))
                                && let InstData::Binary { op: BinaryOp::Ishl, args: sa } = *self.f.inst(di)
                                && self.iconst(sa[1]).map(|k| k & 63) == Some(log2)
                                && log2 > 0
                                && self.c.uses[self.f.resolve(idx).index()] > 1
                                && !self.c.fused[di.index()]
                            {
                                self.fuse(d);
                                self.consume(idx);
                                let x = self.f.resolve(sa[0]);
                                self.c.uses[x.index()] += 1;
                                let rn = self.reg(base);
                                let rm = self.reg(x);
                                return AMode::RegReg { rn, rm, scaled: true };
                            }
                            if let Some(di) = self.fusable(idx, d) {
                                match *self.f.inst(di) {
                                    InstData::Binary { op: BinaryOp::Ishl, args: sa }
                                        if self.iconst(sa[1]).map(|k| k & 63) == Some(log2) && log2 > 0 =>
                                    {
                                        self.fuse(d);
                                        self.fuse(di);
                                        self.consume(sa[1]);
                                        let rn = self.reg(base);
                                        if let Some((ext, arg, op @ (ExtOp::Uxtw | ExtOp::Sxtw))) = self.extended_operand(sa[0], di) {
                                            self.fuse(ext);
                                            let rm = self.reg(arg);
                                            return AMode::RegExt { rn, rm, signed: op == ExtOp::Sxtw, scaled: true };
                                        }
                                        let rm = self.reg(sa[0]);
                                        return AMode::RegReg { rn, rm, scaled: true };
                                    }
                                    InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. }
                                        if self.ty(arg) == Type::I32 =>
                                    {
                                        self.fuse(d);
                                        self.fuse(di);
                                        let rn = self.reg(base);
                                        let rm = self.reg(arg);
                                        return AMode::RegExt { rn, rm, signed: op == UnaryOp::Sext, scaled: false };
                                    }
                                    _ => {}
                                }
                            }
                        }
                        self.fuse(d);
                        let rn = self.reg(args[0]);
                        let rm = self.reg(args[1]);
                        return AMode::RegReg { rn, rm, scaled: false };
                    }
                }
                _ => {}
            }
        }
        let rn = self.reg(addr);
        AMode::RegOff { rn, off: offset }
    }

    // ------------------------------------------------------------- unary

    fn lower_unary(&mut self, inst: Inst, op: UnaryOp, ty: Type, arg: Value) -> R<()> {
        let f = self.f;
        let res = f.first_result(inst);
        let aty = self.ty(arg);
        if op == UnaryOp::Trunc || op == UnaryOp::NonNull || self.c.alias[res.index()] != NONE {
            return Ok(()); // register alias, see `alias`
        }
        if forge_codegen::legalize::is_v128_split(f, inst) {
            // v128 -> (lo, hi) i64 halves (legalized `bitcast.i128`).
            let rn = self.reg(arg);
            let (lo, hi) = (f.result(inst, 0), f.result(inst, 1));
            if self.c.uses[lo.index()] > 0 {
                let rd = self.vreg(lo);
                self.emit(MInst::MovFromFpu { sz: FSize::D, rd, rn });
            }
            if self.c.uses[hi.index()] > 0 {
                let rd = self.vreg(hi);
                self.emit(MInst::VecGetHi { rd, rn });
            }
            return Ok(());
        }
        if aty == Type::V128 || ty == Type::V128 {
            return unsupported(format!("{} from {aty} to {ty}", op.name()));
        }
        let rd = self.vreg(res);
        let bits = ty.bits();
        let sz = size_of(ty);
        match op {
            UnaryOp::Ineg => {
                // `-(x & 1)`: bit 0 of `x`, sign-extended (`sbfx`), and
                // `-((y >> k) & 1)`: bit `k` of `y` (the mask of a
                // bit-at-a-time CRC, `(crc & 1).wrapping_neg()`: the
                // shift is then left with the `eor` that takes it as a
                // shifted operand).
                let one_bit = if bits >= 32 {
                    self.fusable(arg, inst).and_then(|d| match *f.inst(d) {
                        InstData::Binary { op: BinaryOp::Band, args: [a, b] } if self.iconst(b) == Some(1) => Some((d, a, b)),
                        InstData::Binary { op: BinaryOp::Band, args: [a, b] } if self.iconst(a) == Some(1) => Some((d, b, a)),
                        _ => None,
                    })
                } else {
                    None
                };
                if let Some((d, x, one)) = one_bit {
                    self.fuse(d);
                    self.consume(one);
                    let x = f.resolve(x);
                    let (mut src, mut lsb) = (x, 0u8);
                    if let Some(sd) = f.value_inst(x)
                        && self.c.inst_block[sd.index()] == self.c.inst_block[inst.index()]
                        && !self.c.fused[sd.index()]
                        && self.c.alias[x.index()] == NONE
                        && let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [y, k] } = *f.inst(sd)
                        && let Some(k) = self.iconst(k)
                        && k > 0
                        && k < bits as u64
                    {
                        // This use moves from the shift's result to its
                        // operand.
                        self.consume(x);
                        let y = f.resolve(y);
                        self.c.uses[y.index()] += 1;
                        (src, lsb) = (y, k as u8);
                    }
                    let rn = self.reg(src);
                    self.emit(MInst::Bfm { signed: true, sz, rd, rn, immr: lsb, imms: lsb });
                } else if self.csetm_from_cond(inst, sz, rd, arg) {
                } else if let Some((rm, shift, amt)) = self.shifted_operand(arg, inst, ty) {
                    self.emit(MInst::AluRRRShift { op: AluOp::Sub, sz, rd, rn: zr(), rm, shift, amt });
                } else if let Some(d) = self.fusable(arg, inst)
                    && let InstData::Binary { op: BinaryOp::Imul, args: [a, b] } = *f.inst(d)
                    && self.iconst(a).is_none() && self.iconst(b).is_none()
                    && self.mul_plus_one_operands(d, a, b).is_none()
                {
                    // Negate a variable product directly (MNEG is MSUB with
                    // the zero accumulator). Leave products with constants
                    // or an existing one-instruction MADD to multiply lowering.
                    self.fuse(d);
                    if sz == Size::X && self.lower_mul_wide32(d, rd, a, b, true) {
                        return Ok(());
                    }
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    self.emit(MInst::AluRRRR { op: Alu3Op::Msub, sz, rd, rn, rm, ra: zr() });
                } else {
                    let rn = self.reg(arg);
                    self.emit(MInst::AluRRR { op: AluOp::Sub, sz, rd, rn: zr(), rm: rn });
                }
            }
            UnaryOp::Bnot => {
                if let Some((rm, shift, amt)) = self.shifted_operand(arg, inst, ty) {
                    self.emit(MInst::AluRRRShift { op: AluOp::Orn, sz, rd, rn: zr(), rm, shift, amt });
                } else if let Some((rm, amt)) = self.rotated_operand(arg, inst, ty) {
                    self.emit(MInst::AluRRRShift { op: AluOp::Orn, sz, rd, rn: zr(), rm, shift: ShiftOp::Ror, amt });
                } else {
                    let rn = self.reg(arg);
                    self.emit(MInst::AluRRR { op: AluOp::Orn, sz, rd, rn: zr(), rm: rn });
                }
            }
            UnaryOp::Clz => {
                if bits >= 32 {
                    let rn = self.reg(arg);
                    self.emit(MInst::BitRR { op: BitOp::Clz, sz, rd, rn });
                } else {
                    let t = self.ext32(arg, false);
                    let c = self.new_int();
                    self.emit(MInst::BitRR { op: BitOp::Clz, sz: Size::W, rd: c, rn: t });
                    self.emit(MInst::AluRRImm12 { op: AluOp::Sub, sz: Size::W, rd, rn: c, imm: (32 - bits) as u16, lsl12: false });
                }
            }
            UnaryOp::Ctz => {
                let rn = self.reg(arg);
                let src = if bits >= 32 {
                    rn
                } else {
                    let t = self.new_int();
                    let b = logical_imm(1u64 << bits, 32).unwrap();
                    self.emit(MInst::AluRRImmLogic { op: AluOp::Orr, sz: Size::W, rd: t, rn, bits: b });
                    t
                };
                let rsz = if bits == 64 { Size::X } else { Size::W };
                let t = self.new_int();
                self.emit(MInst::BitRR { op: BitOp::Rbit, sz: rsz, rd: t, rn: src });
                self.emit(MInst::BitRR { op: BitOp::Clz, sz: rsz, rd, rn: t });
            }
            UnaryOp::Popcnt => {
                let src = if bits >= 32 { self.reg(arg) } else { self.ext32(arg, false) };
                let fsz = if bits == 64 { FSize::D } else { FSize::S };
                let t1 = self.new_vreg(RegClass::Float);
                let t2 = self.new_vreg(RegClass::Float);
                let t3 = self.new_vreg(RegClass::Float);
                self.emit(MInst::MovToFpu { sz: fsz, rd: t1, rn: src });
                self.emit(MInst::VecCnt { rd: t2, rn: t1 });
                self.emit(MInst::VecAddv { rd: t3, rn: t2 });
                self.emit(MInst::MovFromFpu { sz: FSize::S, rd, rn: t3 });
            }
            UnaryOp::Bswap => {
                let rn = self.reg(arg);
                match bits {
                    64 => self.emit(MInst::BitRR { op: BitOp::Rev, sz: Size::X, rd, rn }),
                    32 => self.emit(MInst::BitRR { op: BitOp::Rev, sz: Size::W, rd, rn }),
                    16 => self.emit(MInst::BitRR { op: BitOp::Rev16, sz: Size::W, rd, rn }),
                    _ => self.emit(MInst::Mov { rd, rm: rn }),
                }
            }
            UnaryOp::Bitrev => {
                let rn = self.reg(arg);
                if bits >= 32 {
                    self.emit(MInst::BitRR { op: BitOp::Rbit, sz, rd, rn });
                } else {
                    let t = self.new_int();
                    self.emit(MInst::BitRR { op: BitOp::Rbit, sz: Size::W, rd: t, rn });
                    self.emit(MInst::Bfm { signed: false, sz: Size::W, rd, rn: t, immr: (32 - bits) as u8, imms: 31 });
                }
            }
            UnaryOp::Sext | UnaryOp::Uext => {
                let signed = op == UnaryOp::Sext;
                let fb = aty.bits();
                // An arithmetic right shift of a narrow value already uses
                // its original sign bit; extend that same bit through the
                // final result width in the shift's SBFM.
                if signed
                    && let Some(d) = self.fusable(arg, inst)
                    && let InstData::Binary { op: BinaryOp::Sshr, args: [x, amount] } = *f.inst(d)
                    && let Some(k) = self.iconst(amount).map(|n| (n & u64::from(fb - 1)) as u8)
                    && k != 0
                {
                    self.fuse(d);
                    self.consume(amount);
                    let rn = self.reg(x);
                    self.emit(MInst::Bfm { signed: true, sz, rd, rn, immr: k, imms: (fb - 1) as u8 });
                    return Ok(());
                }
                // Extending loads.
                if let Some(d) = self.fusable(arg, inst)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *f.inst(d)
                {
                    let lop = match (lty, signed, bits) {
                        (Type::I8, false, _) => Some(LoadOp::U8),
                        (Type::I16, false, _) => Some(LoadOp::U16),
                        (Type::I32, false, _) => Some(LoadOp::U32),
                        (Type::I8, true, 64) => Some(LoadOp::S8X),
                        (Type::I8, true, _) => Some(LoadOp::S8W),
                        (Type::I16, true, 64) => Some(LoadOp::S16X),
                        (Type::I16, true, _) => Some(LoadOp::S16W),
                        (Type::I32, true, _) => Some(LoadOp::S32),
                        _ => None,
                    };
                    if let Some(lop) = lop {
                        self.fuse(d);
                        let mem = self.amode(addr, offset as i64, lty.bytes(), d);
                        self.emit(MInst::Load { op: lop, rd, mem });
                        return Ok(());
                    }
                }
                if !signed && self.known_zext(arg) {
                    let rn = self.reg(arg);
                    self.emit(MInst::Mov { rd, rm: rn });
                } else if !signed && fb == 32 {
                    let rn = self.reg(arg);
                    self.emit(MInst::AluRRR { op: AluOp::Orr, sz: Size::W, rd, rn: zr(), rm: rn });
                } else if signed || self.narrow_field(arg, Some(rd)).is_none() {
                    let rn = self.reg(arg);
                    let esz = if signed && bits == 64 { Size::X } else { Size::W };
                    self.emit(MInst::Bfm { signed, sz: esz, rd, rn, immr: 0, imms: (fb - 1) as u8 });
                }
            }
            UnaryOp::Trunc | UnaryOp::NonNull => unreachable!(),
            UnaryOp::Fneg
            | UnaryOp::Fabs
            | UnaryOp::Sqrt
            | UnaryOp::Floor
            | UnaryOp::Ceil
            | UnaryOp::FTrunc
            | UnaryOp::Nearest
            | UnaryOp::Round => {
                let fop = match op {
                    UnaryOp::Fneg => FpuOp1::Neg,
                    UnaryOp::Fabs => FpuOp1::Abs,
                    UnaryOp::Sqrt => FpuOp1::Sqrt,
                    UnaryOp::Floor => FpuOp1::RintM,
                    UnaryOp::Ceil => FpuOp1::RintP,
                    UnaryOp::FTrunc => FpuOp1::RintZ,
                    UnaryOp::Nearest => FpuOp1::RintN,
                    _ => FpuOp1::RintA,
                };
                let rn = self.reg(arg);
                self.emit(MInst::FpuRR { op: fop, sz: fsize(ty), rd, rn });
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let signed = op == UnaryOp::SToF;
                let fb = aty.bits();
                let rn = if fb < 32 { self.ext32(arg, signed) } else { self.reg(arg) };
                let isz = if fb == 64 { Size::X } else { Size::W };
                self.emit(MInst::IntToFpu { signed, isz, fsz: fsize(ty), rd, rn });
            }
            UnaryOp::FToSSat | UnaryOp::FToUSat => {
                let signed = op == UnaryOp::FToSSat;
                let rn = self.reg(arg);
                let fsz = fsize(aty);
                if bits >= 32 {
                    self.emit(MInst::FpuToInt { signed, isz: sz, fsz, rd, rn });
                } else {
                    let t = self.new_int();
                    self.emit(MInst::FpuToInt { signed, isz: Size::W, fsz, rd: t, rn });
                    if signed {
                        let hi = (1u64 << (bits - 1)) - 1;
                        let lo = (-(1i64 << (bits - 1))) as u64 & 0xffff_ffff;
                        let chi = self.load_const(Size::W, hi);
                        let t1 = self.new_int();
                        self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: t, rm: chi });
                        self.emit(MInst::CSel { op: CselOp::Csel, sz: Size::W, cond: Cond::Lt, rd: t1, rn: t, rm: chi });
                        let clo = self.load_const(Size::W, lo);
                        self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: t1, rm: clo });
                        self.emit(MInst::CSel { op: CselOp::Csel, sz: Size::W, cond: Cond::Gt, rd, rn: t1, rm: clo });
                    } else {
                        let m = self.load_const(Size::W, (1u64 << bits) - 1);
                        self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: t, rm: m });
                        self.emit(MInst::CSel { op: CselOp::Csel, sz: Size::W, cond: Cond::Lo, rd, rn: t, rm: m });
                    }
                }
            }
            UnaryOp::FPromote => {
                let rn = self.reg(arg);
                self.emit(MInst::FpuRR { op: FpuOp1::CvtTo(fsize(ty)), sz: fsize(aty), rd, rn });
            }
            UnaryOp::FDemote => {
                let rn = self.reg(arg);
                self.emit(MInst::FpuRR { op: FpuOp1::CvtTo(fsize(ty)), sz: fsize(aty), rd, rn });
            }
            UnaryOp::Bitcast => {
                // The bits of a value read from memory (`f64::to_bits` of a
                // field, in every `total_cmp`): read them into the other
                // kind of register, instead of a load and a move between
                // the two.
                if ty.is_int() != aty.is_int()
                    && matches!(ty, Type::I32 | Type::I64 | Type::F16 | Type::F32 | Type::F64)
                    && let Some(d) = self.fusable(arg, inst)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *f.inst(d)
                    && lty == aty
                    && lty.bytes() == ty.bytes()
                {
                    self.fuse(d);
                    let mem = self.amode(addr, offset as i64, lty.bytes(), d);
                    self.emit(MInst::Load { op: load_op(ty), rd, mem });
                    return Ok(());
                }
                let rn = self.reg(arg);
                if ty.is_float() {
                    self.emit(MInst::MovToFpu { sz: fsize(ty), rd, rn });
                } else {
                    self.emit(MInst::MovFromFpu { sz: fsize(aty), rd, rn });
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ binary

    fn lower_binary(&mut self, inst: Inst, op: BinaryOp, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.ty(a);
        let rd = self.vreg(f.first_result(inst));
        if forge_codegen::legalize::is_v128_concat(f, inst) {
            // (lo, hi) i64 halves -> v128 (legalized `bitcast.v128`).
            let half = |me: &mut Self, v: Value| {
                if me.iconst(v) == Some(0) {
                    me.consume(v);
                    zr()
                } else {
                    me.reg(v)
                }
            };
            let lo = half(self, a);
            let hi = half(self, b);
            self.emit(MInst::VecFromHalves { rd, lo, hi });
            return Ok(());
        }
        if ty == Type::V128 {
            return unsupported(format!("{} on v128", op.name()));
        }
        let bits = ty.bits();
        let sz = size_of(ty);
        // CLS is CLZ(x ^ (x >> sign_bit)) - 1. CLZ fits in i32
        // even for a 64-bit source, so a truncation may sit before the subtract.
        let decrement = match op {
            BinaryOp::Isub if self.iconst(b) == Some(1) => Some((a, b)),
            BinaryOp::Iadd if self.iconst(b) == Some(ty.mask()) => Some((a, b)),
            BinaryOp::Iadd if self.iconst(a) == Some(ty.mask()) => Some((b, a)),
            _ => None,
        };
        if bits >= 32 && let Some((a, b)) = decrement
            && let Some(outer) = self.fusable(a, inst)
        {
            let (cv, user, trunc) = match *f.inst(outer) {
                InstData::Unary { op: UnaryOp::Trunc, arg, .. } => (arg, outer, Some(outer)),
                _ => (a, inst, None),
            };
            if let Some(clz) = self.fusable(cv, user)
                && let InstData::Unary { op: UnaryOp::Clz, arg: v, .. } = *f.inst(clz)
                && let Some(xor) = self.fusable(v, clz)
                && let InstData::Binary { op: BinaryOp::Bxor, args: [x, y] } = *f.inst(xor)
            {
                let width = self.ty(v).bits();
                for (raw, sign) in [(x, y), (y, x)] {
                    if matches!(width, 32 | 64)
                        && let Some(shift) = self.fusable(sign, xor)
                        && let InstData::Binary { op: BinaryOp::Sshr, args: [src, count] } = *f.inst(shift)
                        && f.resolve(src) == f.resolve(raw)
                        && self.iconst(count).is_some_and(|n| n & (u64::from(width) - 1) == u64::from(width - 1))
                    {
                        if let Some(t) = trunc { self.fuse(t); }
                        for d in [clz, xor, shift] { self.fuse(d); }
                        for unused in [b, count, src] { self.consume(unused); }
                        let rn = self.reg(raw);
                        self.emit(MInst::BitRR { op: BitOp::Cls, sz: size_of(self.ty(raw)), rd, rn });
                        return Ok(());
                    }
                }
            }
        }
        match op {
            BinaryOp::Iadd | BinaryOp::Isub => self.lower_addsub(inst, op == BinaryOp::Iadd, rd, a, b, ty),
            BinaryOp::Imul => {
                if self.lower_mul_const(rd, a, b, sz, bits) {
                    return Ok(());
                }
                if sz == Size::X && self.lower_mul_wide32(inst, rd, a, b, false) {
                    return Ok(());
                }
                if self.lower_mul_plus_one(inst, rd, a, b, sz) {
                    return Ok(());
                }
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz, rd, rn, rm, ra: zr() });
            }
            BinaryOp::Smulhi | BinaryOp::Umulhi => {
                let signed = op == BinaryOp::Smulhi;
                match bits {
                    64 => {
                        let rn = self.reg(a);
                        let rm = self.reg(b);
                        let o = if signed { AluOp::Smulh } else { AluOp::Umulh };
                        self.emit(MInst::AluRRR { op: o, sz: Size::X, rd, rn, rm });
                    }
                    32 => {
                        let rn = self.reg(a);
                        let rm = self.reg(b);
                        let t = self.new_int();
                        let o = if signed { Alu3Op::Smaddl } else { Alu3Op::Umaddl };
                        self.emit(MInst::AluRRRR { op: o, sz: Size::X, rd: t, rn, rm, ra: zr() });
                        self.emit(MInst::Bfm { signed, sz: Size::X, rd, rn: t, immr: 32, imms: 63 });
                    }
                    _ => {
                        let rn = self.ext32(a, signed);
                        let rm = self.ext32(b, signed);
                        let t = self.new_int();
                        self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::W, rd: t, rn, rm, ra: zr() });
                        self.emit(MInst::Bfm { signed, sz: Size::W, rd, rn: t, immr: bits as u8, imms: 31 });
                    }
                }
            }
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem => {
                let signed = matches!(op, BinaryOp::Sdiv | BinaryOp::Srem);
                let (rn, rm) = if bits < 32 {
                    (self.ext32(a, signed), self.ext32(b, signed))
                } else {
                    (self.reg(a), self.reg(b))
                };
                let dop = if signed { AluOp::Sdiv } else { AluOp::Udiv };
                if matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv) {
                    self.emit(MInst::AluRRR { op: dop, sz, rd, rn, rm });
                } else {
                    let q = self.new_int();
                    self.emit(MInst::AluRRR { op: dop, sz, rd: q, rn, rm });
                    self.emit(MInst::AluRRRR { op: Alu3Op::Msub, sz, rd, rn: q, rm, ra: rn });
                }
            }
            BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => self.lower_logic(inst, op, rd, a, b, ty),
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                self.lower_shift(inst, op, rd, a, b, ty)
            }
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
                let signed = matches!(op, BinaryOp::Smin | BinaryOp::Smax);
                let cond = match op {
                    BinaryOp::Smin => Cond::Lt,
                    BinaryOp::Smax => Cond::Gt,
                    BinaryOp::Umin => Cond::Lo,
                    _ => Cond::Hi,
                };
                // Against 0, 1 or all ones (`len.max(1)`, `x.max(0)`): the
                // constant comes from the zero register, with no move for
                // it: `cmp x, #k; csel/csinc/csinv rd, x, zr, cc` picks `x`
                // or 0, 0 + 1, !0. (Both operations are symmetric: the
                // constant may be either operand. `cmn x, #1` sets the flags
                // of `cmp x, #-1`, see `overflow_imm`.)
                if matches!(bits, 32 | 64)
                    && let (x, k) = if self.iconst(b).is_some() { (a, b) } else { (b, a) }
                    && self.iconst(x).is_none()
                    && let Some(c) = self.iconst(k)
                    && let Some(sel) = match c {
                        0 => Some(CselOp::Csel),
                        1 => Some(CselOp::Csinc),
                        _ if c == ty.mask() => Some(CselOp::Csinv),
                        _ => None,
                    }
                {
                    self.consume(k);
                    let rn = self.reg(x);
                    let (o, imm) = if sel == CselOp::Csinv { (AluOp::Adds, 1) } else { (AluOp::Subs, c as u16) };
                    self.emit(MInst::AluRRImm12 { op: o, sz, rd: zr(), rn, imm, lsl12: false });
                    self.emit(MInst::CSel { op: sel, sz, cond, rd, rn, rm: zr() });
                    return Ok(());
                }
                let (rn, rm) = if bits < 32 {
                    (self.ext32(a, signed), self.ext32(b, signed))
                } else {
                    (self.reg(a), self.reg(b))
                };
                self.emit(MInst::AluRRR { op: AluOp::Subs, sz, rd: zr(), rn, rm });
                self.emit(MInst::CSel { op: CselOp::Csel, sz, cond, rd, rn, rm });
            }
            BinaryOp::Fadd
            | BinaryOp::Fsub
            | BinaryOp::Fmul
            | BinaryOp::Fdiv
            | BinaryOp::Fmin
            | BinaryOp::Fmax => {
                // x * lane 1 of a vector: fmul by element, reading the lane
                // in place (no `mov d, v[1]`, even when the lane has other
                // users: the extract dies when all of them fold).
                if op == BinaryOp::Fmul && ty == Type::F64 {
                    for (x, s) in [(a, b), (b, a)] {
                        let s = f.resolve(s);
                        if let Some(d) = f.value_inst(s)
                            && let InstData::ExtractLane { shape: VecShape::F64x2, lane: 1, arg: w } = *f.inst(d)
                            && self.c.inst_block[d.index()] == self.c.inst_block[inst.index()]
                            && !self.c.fused[d.index()]
                            && f.resolve(x) != s
                        {
                            self.consume(s);
                            let w = f.resolve(w);
                            self.c.uses[w.index()] += 1;
                            let rm = self.reg(w);
                            let rn = self.reg(x);
                            self.emit(MInst::VecFmulElem { size: 3, rd, rn, rm, lane: 1, scalar: true });
                            return Ok(());
                        }
                    }
                }
                let fop = match op {
                    BinaryOp::Fadd => FpuOp2::Add,
                    BinaryOp::Fsub => FpuOp2::Sub,
                    BinaryOp::Fmul => FpuOp2::Mul,
                    BinaryOp::Fdiv => FpuOp2::Div,
                    BinaryOp::Fmin => FpuOp2::MinNm,
                    _ => FpuOp2::MaxNm,
                };
                let (rn, rm) = if matches!(op, BinaryOp::Fmin | BinaryOp::Fmax) && f.resolve(a) != f.resolve(b) {
                    // Rust's min/max ignore signaling NaNs too; fminnm
                    // returns NaN for them: quiet such operands first.
                    let q = |me: &mut Self, v: Value| {
                        let r = me.reg(v);
                        if me.never_snan(v, None) {
                            return r;
                        }
                        let t = me.new_vreg(RegClass::Float);
                        me.emit(MInst::FpuRRR { op: FpuOp2::MinNm, sz: fsize(ty), rd: t, rn: r, rm: r });
                        t
                    };
                    (q(self, a), q(self, b))
                } else {
                    (self.reg(a), self.reg(b))
                };
                self.emit(MInst::FpuRRR { op: fop, sz: fsize(ty), rd, rn, rm });
            }
            BinaryOp::Fcopysign => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::FCopysign { sz: fsize(ty), rd, rn, rm });
            }
            BinaryOp::Sqdmulh | BinaryOp::Sqrdmulh | BinaryOp::Swizzle => {
                return unsupported(format!("scalar {}", op.name()));
            }
        }
        Ok(())
    }

    /// Strength-reduces integer multiply by a small constant into 1–2 single-cycle
    /// shifted `add`/`sub`/`lsl` instructions (avoiding 3-cycle `mul` and a
    /// constant materialization register).
    fn lower_mul_const(&mut self, rd: Reg, a: Value, b: Value, sz: Size, bits: u32) -> bool {
        let size = sz.bits();
        let emit_lsl = |s: &mut Self, dst: Reg, src: Reg, k: u32| {
            s.emit(MInst::Bfm {
                signed: false,
                sz,
                rd: dst,
                rn: src,
                immr: ((size - k) % size) as u8,
                imms: (size - 1 - k) as u8,
            });
        };
        let full_mask = if sz == Size::X { u64::MAX } else { u32::MAX as u64 };
        for (x, y) in [(a, b), (b, a)] {
            let Some(c) = self.iconst(y) else { continue };
            if c == 0 {
                self.consume(y);
                self.consume(x);
                self.emit(MInst::Mov { rd, rm: zr() });
                return true;
            }
            if c == 1 && sz == Size::X {
                self.consume(y);
                let rn = self.reg(x);
                self.emit(MInst::Mov { rd, rm: rn });
                return true;
            }
            if c.is_power_of_two() {
                let k = c.trailing_zeros();
                self.consume(y);
                let rn = self.reg(x);
                emit_lsl(self, rd, rn, k);
                return true;
            }
            // `c == 2^k + 1` (3, 5, 9, 17, 33, ...): 1-insn `add rd, rn, rn, lsl #k`.
            if c > 2 && (c - 1).is_power_of_two() {
                let k = (c - 1).trailing_zeros();
                if k < size {
                    self.consume(y);
                    let rn = self.reg(x);
                    self.emit(MInst::AluRRRShift { op: AluOp::Add, sz, rd, rn, rm: rn, shift: ShiftOp::Lsl, amt: k as u8 });
                    return true;
                }
            }
            // `c == 1 - 2^k` (-3, -7, -15, -31, ...) in full register width:
            // 1-insn `sub rd, rn, rn, lsl #k`.
            if bits == size {
                let neg_plus1 = 1u64.wrapping_sub(c) & full_mask;
                if neg_plus1 >= 4 && neg_plus1.is_power_of_two() {
                    let k = neg_plus1.trailing_zeros();
                    if k < size {
                        self.consume(y);
                        let rn = self.reg(x);
                        self.emit(MInst::AluRRRShift { op: AluOp::Sub, sz, rd, rn, rm: rn, shift: ShiftOp::Lsl, amt: k as u8 });
                        return true;
                    }
                }
            }
            // `c == 2^k - 1` (7, 15, 31, 63, ...): 2-insn `lsl t, rn, #k; sub rd, t, rn`.
            if c >= 7 && c.wrapping_add(1).is_power_of_two() {
                let k = c.wrapping_add(1).trailing_zeros();
                if k < size {
                    self.consume(y);
                    let rn = self.reg(x);
                    let t = self.new_int();
                    emit_lsl(self, t, rn, k);
                    self.emit(MInst::AluRRR { op: AluOp::Sub, sz, rd, rn: t, rm: rn });
                    return true;
                }
            }
            // `c == (2^k + 1) * 2^m` (6, 10, 12, 18, 20, 24, 36, 40, 48, 72, 80, ...):
            // 2-insn `add t, rn, rn, lsl #k; lsl rd, t, #m`.
            let m = c.trailing_zeros();
            if m > 0 && m < size {
                let odd = c >> m;
                if odd > 2 && (odd - 1).is_power_of_two() {
                    let k = (odd - 1).trailing_zeros();
                    if k < size {
                        self.consume(y);
                        let rn = self.reg(x);
                        let t = self.new_int();
                        self.emit(MInst::AluRRRShift { op: AluOp::Add, sz, rd: t, rn, rm: rn, shift: ShiftOp::Lsl, amt: k as u8 });
                        emit_lsl(self, rd, t, m);
                        return true;
                    }
                }
            }
            // `c == (2^k1 + 1) * (2^k2 + 1)` (25, 27, 45, 51, 81, 85, ...):
            // 2-insn `add t, rn, rn, lsl #k1; add rd, t, t, lsl #k2`.
            if c & 1 == 1 {
                for k1 in 1..6u32 {
                    let f1 = (1u64 << k1) + 1;
                    if c % f1 == 0 {
                        let q = c / f1;
                        if q > 2 && (q - 1).is_power_of_two() {
                            let k2 = (q - 1).trailing_zeros();
                            if k1 < size && k2 < size {
                                self.consume(y);
                                let rn = self.reg(x);
                                let t = self.new_int();
                                self.emit(MInst::AluRRRShift { op: AluOp::Add, sz, rd: t, rn, rm: rn, shift: ShiftOp::Lsl, amt: k1 as u8 });
                                self.emit(MInst::AluRRRShift { op: AluOp::Add, sz, rd, rn: t, rm: t, shift: ShiftOp::Lsl, amt: k2 as u8 });
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// Lowers widening `u32 * u32 -> u64` (`umull`) and `i32 * i32 -> i64` (`smull`),
    /// fusing `uext`/`sext` from `i32`, `band(_, 0xffff_ffff)`, or a 32-bit constant
    /// paired with a fused extension. `negate` selects the subtract-long form.
    fn lower_mul_wide32(&mut self, inst: Inst, rd: Reg, a: Value, b: Value, negate: bool) -> bool {
        let opcode = |signed| match (signed, negate) {
            (false, false) => Alu3Op::Umaddl,
            (true, false) => Alu3Op::Smaddl,
            (false, true) => Alu3Op::Umsubl,
            (true, true) => Alu3Op::Smsubl,
        };
        #[derive(Copy, Clone)]
        enum WideArg {
            FusedExt(Inst, Value),
            FusedMask(Inst, Value, Value),
            Keep(Value),
            Const32(Value, u64),
        }
        impl WideArg {
            fn fused(self) -> bool {
                matches!(self, WideArg::FusedExt(..) | WideArg::FusedMask(..))
            }
        }
        // Self-square: `uext(x) * uext(x)` or `sext(x) * sext(x)` where the
        // single extension is used only as both inputs of this `imul`.
        let (ar, br) = (self.f.resolve(a), self.f.resolve(b));
        if ar == br
            && self.c.uses[ar.index()] == 2
            && let Some(da) = self.f.value_inst(ar)
            && self.c.inst_block[da.index()] == self.c.inst_block[inst.index()]
            && !self.c.fused[da.index()]
            && let InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } = *self.f.inst(da)
            && self.ty(arg) == Type::I32
        {
            self.fuse(da);
            self.c.uses[ar.index()] = 0;
            let r = self.reg(arg);
            let mop = opcode(op == UnaryOp::Sext);
            self.emit(MInst::AluRRRR { op: mop, sz: Size::X, rd, rn: r, rm: r, ra: zr() });
            return true;
        }
        let classify = |s: &Self, v: Value, signed: bool| -> Option<WideArg> {
            let v = s.f.resolve(v);
            if let Some(c) = s.iconst(v) {
                let fits = if signed { (c as i64) == (c as i32 as i64) } else { c <= u32::MAX as u64 };
                if fits {
                    return Some(WideArg::Const32(v, c & 0xffff_ffff));
                }
            }
            if let Some(di) = s.fusable(v, inst) {
                match *s.f.inst(di) {
                    InstData::Unary { op: UnaryOp::Uext, arg, .. } if !signed && s.ty(arg) == Type::I32 => {
                        return Some(WideArg::FusedExt(di, arg));
                    }
                    InstData::Unary { op: UnaryOp::Sext, arg, .. } if signed && s.ty(arg) == Type::I32 => {
                        return Some(WideArg::FusedExt(di, arg));
                    }
                    InstData::Binary { op: BinaryOp::Band, args: [x, y] } if !signed => {
                        if s.iconst(y) == Some(0xffff_ffff) {
                            return Some(WideArg::FusedMask(di, x, y));
                        }
                        if s.iconst(x) == Some(0xffff_ffff) {
                            return Some(WideArg::FusedMask(di, y, x));
                        }
                    }
                    _ => {}
                }
            }
            match s.f.value_inst_data(v) {
                Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) if !signed && s.ty(arg) == Type::I32 => {
                    Some(WideArg::Keep(v))
                }
                Some(&InstData::Unary { op: UnaryOp::Sext, arg, .. }) if signed && s.ty(arg) == Type::I32 => {
                    Some(WideArg::Keep(v))
                }
                Some(&InstData::Binary { op: BinaryOp::Band, args: [x, y] })
                    if !signed && (s.iconst(x) == Some(0xffff_ffff) || s.iconst(y) == Some(0xffff_ffff)) =>
                {
                    Some(WideArg::Keep(v))
                }
                _ => None,
            }
        };
        for signed in [false, true] {
            if let (Some(wa), Some(wb)) = (classify(self, a, signed), classify(self, b, signed))
                && (wa.fused() || wb.fused())
            {
                let mut materialize = |w: WideArg| -> Reg {
                    match w {
                        WideArg::FusedExt(di, arg) => {
                            self.fuse(di);
                            self.reg(arg)
                        }
                        WideArg::FusedMask(di, arg, mv) => {
                            self.fuse(di);
                            self.consume(mv);
                            self.reg(arg)
                        }
                        WideArg::Keep(v) => self.reg(v),
                        WideArg::Const32(v, c) => {
                            self.consume(v);
                            self.load_const(Size::W, c)
                        }
                    }
                };
                let rn = materialize(wa);
                let rm = materialize(wb);
                let mop = opcode(signed);
                self.emit(MInst::AluRRRR { op: mop, sz: Size::X, rd, rn, rm, ra: zr() });
                return true;
            }
        }
        false
    }

    /// `-(uext/sext(cmp))` or `-(cmp)` -> `csetm rd, cond` (`csinv rd, zr, zr, cond.invert()`).
    fn csetm_from_cond(&mut self, inst: Inst, sz: Size, rd: Reg, v: Value) -> bool {
        if let Some(d) = self.fusable(v, inst)
            && let InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. } = *self.f.inst(d)
        {
            if let Some(o) = self.overflow_flag_at(arg, inst) {
                self.fuse(d);
                let c = self.overflow_flags(o);
                self.emit(MInst::CSel { op: CselOp::Csinv, sz, cond: c.invert(), rd, rn: zr(), rm: zr() });
                return true;
            }
            if let Some(dc) = self.fusable(arg, d)
                && let Some(c) = self.boolean_compare_flags(dc)
            {
                self.fuse(d);
                self.fuse(dc);
                self.emit(MInst::CSel { op: CselOp::Csinv, sz, cond: c.invert(), rd, rn: zr(), rm: zr() });
                return true;
            }
            let folds = self.fusable(arg, d).is_some_and(|c| matches!(*self.f.inst(c), InstData::Icmp { .. } | InstData::Fcmp { .. }));
            if folds || self.recomparable(arg, d) {
                self.fuse(d);
                let c = self.cond_flags(arg, d);
                self.emit(MInst::CSel { op: CselOp::Csinv, sz, cond: c.invert(), rd, rn: zr(), rm: zr() });
                return true;
            }
        }
        if let Some(o) = self.overflow_flag_at(v, inst) {
            let c = self.overflow_flags(o);
            self.emit(MInst::CSel { op: CselOp::Csinv, sz, cond: c.invert(), rd, rn: zr(), rm: zr() });
            return true;
        }
        if let Some(dc) = self.fusable(v, inst)
            && let Some(c) = self.boolean_compare_flags(dc)
        {
            self.fuse(dc);
            self.emit(MInst::CSel { op: CselOp::Csinv, sz, cond: c.invert(), rd, rn: zr(), rm: zr() });
            return true;
        }
        let folds = self.fusable(v, inst).is_some_and(|c| matches!(*self.f.inst(c), InstData::Icmp { .. } | InstData::Fcmp { .. }));
        if folds || self.recomparable(v, inst) {
            let c = self.cond_flags(v, inst);
            self.emit(MInst::CSel { op: CselOp::Csinv, sz, cond: c.invert(), rd, rn: zr(), rm: zr() });
            return true;
        }
        false
    }

    /// Lower `(p + q) + uext(icmp)` -> `cmp; adc p, q` and
    /// `(p - q) - uext(icmp)` / `x - uext(icmp)` -> `cmp; sbc p, q` / `sbc x, zr`
    /// when the compare maps directly to the AArch64 carry flag `C` (or `!C`).
    fn lower_icmp_carry(&mut self, inst: Inst, is_add: bool, sz: Size, rd: Reg, a: Value, b: Value) -> bool {
        enum CarryCmp {
            Sub(Value, Value),
            ZeroSub(Value, Value),
            SubOne(Value, Value),
        }
        let f = self.f;
        let bit = |v: Value| {
            f.value_inst(f.resolve(v)).is_some_and(|e| match *f.inst(e) {
                InstData::Unary { op: UnaryOp::Uext, arg, .. } => match f.value_def(f.resolve(arg)) {
                    ValueDef::Result(c, 1) => matches!(f.inst(c), InstData::Overflow { .. }),
                    ValueDef::Result(c, 0) => matches!(f.inst(c), InstData::Icmp { .. } | InstData::Fcmp { .. }),
                    _ => false,
                },
                _ => false,
            })
        };
        let plain = |v: Value| self.iconst(v).is_none() && !bit(v);
        let fold_op = if is_add { BinaryOp::Iadd } else { BinaryOp::Isub };
        let ways: &[(Value, Value)] = if is_add { &[(a, b), (b, a)] } else { &[(a, b)] };
        for &(x, y) in ways {
            // For addition, only fold when `x` is itself a fusable `p + q`
            // (a single `x + uext(cmp)` already lowers to 2-insn `cmp; cinc`).
            let pair = self.fusable(x, inst).and_then(|t| match *self.f.inst(t) {
                InstData::Binary { op, args: [p, q] } if op == fold_op && plain(p) && plain(q) => Some((t, p, q)),
                _ => None,
            });
            if is_add && pair.is_none() {
                continue;
            }
            let (uext_inst, cmp_inst) = if let Some(d) = self.fusable(y, inst) {
                match *self.f.inst(d) {
                    InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. } => {
                        let Some(c) = self.fusable(arg, d) else { continue };
                        (Some(d), c)
                    }
                    InstData::Icmp { .. } => (None, d),
                    _ => continue,
                }
            } else {
                continue;
            };
            let InstData::Icmp { cc, args: [ca, cb] } = *self.f.inst(cmp_inst) else { continue };
            let cbits = self.ty(ca).bits();
            if !matches!(cbits, 32 | 64) {
                continue;
            }
            let carry = if is_add {
                match (cc, self.iconst(ca), self.iconst(cb)) {
                    (IntCC::Uge, _, _) => Some(CarryCmp::Sub(ca, cb)),
                    (IntCC::Ule, _, _) => Some(CarryCmp::Sub(cb, ca)),
                    (IntCC::Ne, _, Some(0)) => Some(CarryCmp::SubOne(ca, cb)),
                    (IntCC::Ne, Some(0), _) => Some(CarryCmp::SubOne(cb, ca)),
                    (IntCC::Eq, _, Some(0)) => Some(CarryCmp::ZeroSub(ca, cb)),
                    (IntCC::Eq, Some(0), _) => Some(CarryCmp::ZeroSub(cb, ca)),
                    _ => None,
                }
            } else {
                match (cc, self.iconst(ca), self.iconst(cb)) {
                    (IntCC::Ult, _, _) => Some(CarryCmp::Sub(ca, cb)),
                    (IntCC::Ugt, _, _) => Some(CarryCmp::Sub(cb, ca)),
                    (IntCC::Ne, _, Some(0)) => Some(CarryCmp::ZeroSub(ca, cb)),
                    (IntCC::Ne, Some(0), _) => Some(CarryCmp::ZeroSub(cb, ca)),
                    (IntCC::Eq, _, Some(0)) => Some(CarryCmp::SubOne(ca, cb)),
                    (IntCC::Eq, Some(0), _) => Some(CarryCmp::SubOne(cb, ca)),
                    _ => None,
                }
            };
            let Some(carry) = carry else { continue };
            if let Some(du) = uext_inst {
                self.fuse(du);
            }
            self.fuse(cmp_inst);
            // Materialize all operands before setting NZCV.
            let (rn, rm) = match pair {
                Some((t, p, q)) => {
                    self.fuse(t);
                    (self.reg(p), self.reg(q))
                }
                None => (self.reg(x), zr()),
            };
            let csz = Size::from_bits(cbits);
            let cmp_mi = match carry {
                CarryCmp::ZeroSub(val, zero) => {
                    self.consume(zero);
                    let crm = self.reg(val);
                    MInst::AluRRR { op: AluOp::Subs, sz: csz, rd: zr(), rn: zr(), rm: crm }
                }
                CarryCmp::SubOne(val, zero) => {
                    self.consume(zero);
                    let crn = self.reg(val);
                    MInst::AluRRImm12 { op: AluOp::Subs, sz: csz, rd: zr(), rn: crn, imm: 1, lsl12: false }
                }
                CarryCmp::Sub(lhs, rhs) => {
                    if let Some(c) = self.iconst(rhs) {
                        let cv = if cbits == 32 { (c as u32 as i32) as i64 } else { c as i64 };
                        if let Some((imm, lsl12)) = imm12(c) {
                            self.consume(rhs);
                            let crn = self.reg(lhs);
                            MInst::AluRRImm12 { op: AluOp::Subs, sz: csz, rd: zr(), rn: crn, imm, lsl12 }
                        } else if cv < 0
                            && cv != i64::MIN
                            && let Some((imm, lsl12)) = imm12(cv.wrapping_neg() as u64)
                        {
                            self.consume(rhs);
                            let crn = self.reg(lhs);
                            MInst::AluRRImm12 { op: AluOp::Adds, sz: csz, rd: zr(), rn: crn, imm, lsl12 }
                        } else {
                            let crn = self.reg(lhs);
                            let crm = self.reg(rhs);
                            MInst::AluRRR { op: AluOp::Subs, sz: csz, rd: zr(), rn: crn, rm: crm }
                        }
                    } else if self.iconst(lhs) == Some(0) {
                        self.consume(lhs);
                        let crm = self.reg(rhs);
                        MInst::AluRRR { op: AluOp::Subs, sz: csz, rd: zr(), rn: zr(), rm: crm }
                    } else {
                        let crn = self.reg(lhs);
                        let crm = self.reg(rhs);
                        MInst::AluRRR { op: AluOp::Subs, sz: csz, rd: zr(), rn: crn, rm: crm }
                    }
                }
            };
            self.emit(cmp_mi);
            let op = if is_add { AluOp::Adc } else { AluOp::Sbc };
            self.emit(MInst::AluRRR { op, sz, rd, rn, rm });
            return true;
        }
        false
    }

    /// `x + uext(c)` (either way round) or `x - uext(c)` at `inst`, where
    /// `c` is the carry of a 32- or 64-bit unsigned add (the borrow of an
    /// unsigned subtract, for `x - uext(c)`) that can move to `inst`
    /// (`overflow_flag_at`): its C flag is then the carry (`adc`) or the
    /// inverted borrow (`sbc`). Returns the extension, `x` and the
    /// overflow operation.
    fn carry_operand(&self, inst: Inst, is_add: bool, a: Value, b: Value) -> Option<(Inst, Value, Inst)> {
        let want = if is_add { OverflowOp::Uadd } else { OverflowOp::Usub };
        let ways: &[(Value, Value)] = if is_add { &[(a, b), (b, a)] } else { &[(a, b)] };
        ways.iter().find_map(|&(x, y)| {
            let d = self.fusable(y, inst)?;
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *self.f.inst(d) else { return None };
            let o = self.overflow_flag_at(arg, inst)?;
            let InstData::Overflow { op, args } = *self.f.inst(o) else { return None };
            (op == want && matches!(self.ty(args[0]).bits(), 32 | 64)).then_some((d, x, o))
        })
    }

    /// `acc + (a * b + (x shift #k))` where the inner add, multiply, and
    /// shift are all single-use: `(acc + a*b) + shift` in two instructions,
    /// `madd` then a shifted `add`. Only additions are matched; subtraction,
    /// shared intermediate values, non-constant shifts and other widths keep
    /// the generic lowering.
    fn lower_addsub_madd_shift(&mut self, inst: Inst, rd: Reg, a: Value, b: Value, ty: Type) -> bool {
        let bits = ty.bits();
        let sz = size_of(ty);
        for (acc, sum) in [(a, b), (b, a)] {
            let Some(sum_inst) = self.fusable(sum, inst) else { continue };
            let InstData::Binary { op: BinaryOp::Iadd, args: [p, q] } = *self.f.inst(sum_inst) else { continue };
            if self.ty(p) != ty || self.ty(q) != ty {
                continue;
            }
            for (mul_val, shift_val) in [(p, q), (q, p)] {
                let Some(mul_inst) = self.fusable(mul_val, sum_inst) else { continue };
                let InstData::Binary { op: BinaryOp::Imul, args: [ma, mb] } = *self.f.inst(mul_inst) else { continue };
                if self.ty(ma) != ty || self.ty(mb) != ty {
                    continue;
                }
                // The generic `lower_addsub` path strength-reduces a
                // single-use, non-hoisted structured constant factor into
                // shifted adds. Taking this path first would replace that
                // with a materialized constant and `madd` instead. Hoisted
                // loop constants (as `muldiv` creates for a constant rate)
                // already take the generic `madd` path, so they can stay.
                if [ma, mb].iter().any(|&v| {
                    self.iconst(v).is_some() && !self.is_hoisted(v) && self.c.uses[self.f.resolve(v).index()] == 1
                }) {
                    continue;
                }
                // A 32x32 -> 64 multiply of two same-signedness extensions
                // is one widening `umaddl`/`smaddl` in the generic path;
                // materializing the extensions separately here would lose
                // that fold.
                if sz == Size::X {
                    let wide32 = |v: Value| -> Option<bool> {
                        let d = self.fusable(v, mul_inst)?;
                        match *self.f.inst(d) {
                            InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } if self.ty(arg) == Type::I32 => {
                                Some(op == UnaryOp::Sext)
                            }
                            _ => None,
                        }
                    };
                    if let (Some(sx), Some(sy)) = (wide32(ma), wide32(mb))
                        && sx == sy
                    {
                        continue;
                    }
                }
                let Some(shift_inst) = self.fusable(shift_val, sum_inst) else { continue };
                let InstData::Binary { op: sop @ (BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr), args: [sx, sk] } = *self.f.inst(shift_inst) else {
                    continue;
                };
                if self.ty(sx) != ty || self.ty(shift_val) != ty || (matches!(sop, BinaryOp::Ushr | BinaryOp::Sshr) && bits < 32) {
                    continue;
                }
                let Some(k) = self.iconst(sk) else { continue };
                if (k & (bits as u64 - 1)) == 0 {
                    continue;
                }
                let Some((rm, shift, amt)) = self.shifted_operand(shift_val, inst, ty) else { continue };
                self.fuse(mul_inst);
                self.fuse(sum_inst);
                let (x, y, neg) = self.negated_factor(mul_inst, [ma, mb]);
                let rn = self.reg(x);
                let rmul = self.reg(y);
                let ra = self.reg(acc);
                let op = if neg { Alu3Op::Msub } else { Alu3Op::Madd };
                let tmp = self.new_int();
                self.emit(MInst::AluRRRR { op, sz, rd: tmp, rn, rm: rmul, ra });
                self.emit(MInst::AluRRRShift { op: AluOp::Add, sz, rd, rn: tmp, rm, shift, amt });
                return true;
            }
        }
        false
    }

    fn lower_addsub(&mut self, inst: Inst, is_add: bool, rd: Reg, a: Value, b: Value, ty: Type) {
        let bits = ty.bits();
        let sz = size_of(ty);
        let (mut a, mut b) = (a, b);
        if is_add && self.iconst(a).is_some() && self.iconst(b).is_none() {
            std::mem::swap(&mut a, &mut b);
        }
        if is_add && self.lower_cond_bit_or_one(inst, rd, a, b, ty) {
            return;
        }
        // Immediate forms.
        if let Some(c) = self.iconst(b) {
            if c == 0 && (bits != 32 || self.known_zext(a)) {
                self.consume(b);
                let rm = self.reg(a);
                self.emit(MInst::Mov { rd, rm });
                return;
            }
            let cv = sext_bits(c, bits.min(64));
            let cv = if bits == 32 { cv as i32 as i64 } else { cv };
            let (pos, mag) = if self.c.range_sub[inst.index()] {
                (false, (1u64 << bits) - cv.unsigned_abs())
            } else if cv >= 0 {
                (is_add, cv as u64)
            } else {
                (!is_add, cv.unsigned_abs())
            };
            if let Some((imm, lsl12)) = imm12(mag) {
                self.consume(b);
                let rn = self.reg(a);
                let op = if pos { AluOp::Add } else { AluOp::Sub };
                self.emit(MInst::AluRRImm12 { op, sz, rd, rn, imm, lsl12 });
                return;
            }
            // A single-use large addend takes two immediate operations,
            // rather than two constant moves and a register operation.
            if mag < (1 << 24) && const_cost(c, sz) > 1 && !self.is_hoisted(b) && self.fusable(b, inst).is_some() {
                self.consume(b);
                let rn = self.reg(a);
                let tmp = self.new_int();
                let op = if pos { AluOp::Add } else { AluOp::Sub };
                self.emit(MInst::AluRRImm12 { op, sz, rd: tmp, rn, imm: (mag >> 12) as u16, lsl12: true });
                self.emit(MInst::AluRRImm12 { op, sz, rd, rn: tmp, imm: (mag & 4095) as u16, lsl12: false });
                return;
            }
            // Adding or subtracting the sign bit flips it: the carry out of
            // the top bit is dropped, and `-2^(bits-1)` is `2^(bits-1)`
            // modulo `2^bits`. The niche decode of an enum whose tag is a
            // capacity (`tag - 0x8000_0000_0000_0000`) is one `eor`, not
            // `mov #0x8000..; add`.
            if matches!(bits, 32 | 64)
                && c == 1u64 << (bits - 1)
                && let Some(m) = logical_imm(c, bits)
            {
                self.consume(b);
                let rn = self.reg(a);
                self.emit(MInst::AluRRImmLogic { op: AluOp::Eor, sz, rd, rn, bits: m });
                return;
            }
        }
        // `acc + (a*b + (x >> k))`: one `madd` into `acc` and one shifted
        // `add` of `x`, folding the inner addition away. Keeping the inner
        // addition separate makes the lowerer emit `lsr; madd; add` (three
        // instructions) instead of `madd; add ..., lsr #k` (two).
        if is_add && matches!(bits, 32 | 64) && self.lower_addsub_madd_shift(inst, rd, a, b, ty) {
            return;
        }
        // Add / subtract with carry: `(p + q) + carry` is `adc p, q` and
        // `(p - q) - borrow` is `sbc p, q`, with the `adds` / `subs` that
        // makes the carry moved right before it (the high half of an `i128`
        // sum or difference: `adds; adc`, not `add; adds; cinc`). Without a
        // difference to fold, `x - borrow` is `sbc x, xzr`. A sum that adds
        // a 0/1 value itself (`c1 += c0 >> 51` on an `i128` that just took
        // a carry) stays whole: it is a `cinc` / `adc` of its own, where the
        // 0/1 value would take a `cset` and a register.
        if let Some((d, x, o)) = self.carry_operand(inst, is_add, a, b) {
            let fold = if is_add { BinaryOp::Iadd } else { BinaryOp::Isub };
            let f = self.f;
            // A 0/1 value: the extension of a carry, a borrow or a compare.
            let bit = |v: Value| {
                f.value_inst(f.resolve(v)).is_some_and(|e| match *f.inst(e) {
                    InstData::Unary { op: UnaryOp::Uext, arg, .. } => match f.value_def(f.resolve(arg)) {
                        ValueDef::Result(c, 1) => matches!(f.inst(c), InstData::Overflow { .. }),
                        ValueDef::Result(c, 0) => matches!(f.inst(c), InstData::Icmp { .. } | InstData::Fcmp { .. }),
                        _ => false,
                    },
                    _ => false,
                })
            };
            let plain = |v: Value| self.iconst(v).is_none() && !bit(v);
            let pair = self.fusable(x, inst).and_then(|t| match *self.f.inst(t) {
                InstData::Binary { op, args: [p, q] } if op == fold && plain(p) && plain(q) => Some((t, p, q)),
                _ => None,
            });
            if pair.is_some() || !is_add {
                self.fuse(d);
                let (rn, rm) = match pair {
                    Some((t, p, q)) => {
                        self.fuse(t);
                        (self.reg(p), self.reg(q))
                    }
                    None if self.iconst(x) == Some(0) => {
                        self.consume(x);
                        (zr(), zr())
                    }
                    None => (self.reg(x), zr()),
                };
                let cond = self.overflow_flags(o);
                debug_assert_eq!(cond, if is_add { Cond::Hs } else { Cond::Lo });
                let op = if is_add { AluOp::Adc } else { AluOp::Sbc };
                self.emit(MInst::AluRRR { op, sz, rd, rn, rm });
                return;
            }
        }
        // Three-way comparison, `(x > y) - (x < y)`: one compare, `cset gt`,
        // and -1 where less (`csinv`). Checked before `lower_icmp_carry` so
        // two-way unsigned compares keep sharing a single `cmp`.
        if !is_add && let Some((x, y, cc)) = self.three_way(a, b, inst) {
            // `exact`: the `<` below is read off the same flags.
            let gt = self.emit_icmp_flags(cc, x, y, None, true);
            // The condition of `x < y` on the same flags.
            let lt = match gt {
                Cond::Gt => Cond::Lt,
                Cond::Lt => Cond::Gt,
                Cond::Hi => Cond::Lo,
                Cond::Lo => Cond::Hi,
                c => unreachable!("three-way compare on {c:?}"),
            };
            let t = self.new_int();
            self.cset(t, gt);
            self.emit(MInst::CSel { op: CselOp::Csinv, sz, cond: lt.invert(), rd, rn: t, rm: zr() });
            return;
        }
        // Negation: 0 - x (including `0 - uext(cmp)` -> `csetm`).
        if !is_add && self.iconst(a) == Some(0) {
            self.consume(a);
            if self.csetm_from_cond(inst, sz, rd, b) {
                return;
            }
            if let Some((rm, shift, amt)) = self.shifted_operand(b, inst, ty) {
                self.emit(MInst::AluRRRShift { op: AluOp::Sub, sz, rd, rn: zr(), rm, shift, amt });
            } else {
                let rm = self.reg(b);
                self.emit(MInst::AluRRR { op: AluOp::Sub, sz, rd, rn: zr(), rm });
            }
            return;
        }
        // `(p + q) + uext(icmp)` -> `cmp; adc p, q`, and
        // `(p - q) - uext(icmp)` / `x - uext(icmp)` -> `cmp; sbc p, q` / `sbc x, zr`.
        if self.lower_icmp_carry(inst, is_add, sz, rd, a, b) {
            return;
        }
        // Conditional increment: x + uext(c) is cinc. A compare folds in, or
        // is made again here when all its uses set the flags themselves
        // (`n += c as usize` next to `if c { a } else { b }`: one compare
        // for `csel; cinc`, no `cset`); an overflow operation moves here
        // (the carry into the high half of an `i128` sum: `adds; cinc`).
        if is_add {
            for &(x, y) in &[(a, b), (b, a)] {
                let Some(d) = self.fusable(y, inst) else { continue };
                let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *self.f.inst(d) else { continue };
                if let Some(o) = self.overflow_flag_at(arg, inst) {
                    self.fuse(d);
                    let rn = self.reg(x);
                    let cond = self.overflow_flags(o);
                    self.emit(MInst::CSel { op: CselOp::Csinc, sz, cond: cond.invert(), rd, rn, rm: rn });
                    return;
                }
                let folds = self.fusable(arg, d).is_some_and(|c| matches!(self.f.inst(c), InstData::Icmp { .. } | InstData::Fcmp { .. }));
                if folds || self.recomparable(arg, d) {
                    self.fuse(d);
                    let rn = self.reg(x);
                    let cond = self.cond_flags(arg, d);
                    self.emit(MInst::CSel { op: CselOp::Csinc, sz, cond: cond.invert(), rd, rn, rm: rn });
                    return;
                }
            }
        }
        // Multiply-add / multiply-subtract (including widening 32x32 -> 64).
        let cands: &[(Value, Value)] = if is_add { &[(b, a), (a, b)] } else { &[(b, a)] };
        for &(m, other) in cands {
            if let Some(d) = self.fusable(m, inst)
                && let InstData::Binary { op: BinaryOp::Imul, args } = *self.f.inst(d)
            {
                self.fuse(d);
                if sz == Size::X {
                    let wide32 = |v: Value| -> Option<(Inst, Value, bool)> {
                        let di = self.fusable(v, d)?;
                        match *self.f.inst(di) {
                            InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } if self.ty(arg) == Type::I32 => {
                                Some((di, arg, op == UnaryOp::Sext))
                            }
                            _ => None,
                        }
                    };
                    if let (Some((dx, ax, sx)), Some((dy, ay, sy))) = (wide32(args[0]), wide32(args[1]))
                        && sx == sy
                    {
                        self.fuse(dx);
                        self.fuse(dy);
                        let rn = self.reg(ax);
                        let rm = self.reg(ay);
                        let ra = self.reg(other);
                        let op = match (is_add, sx) {
                            (true, true) => Alu3Op::Smaddl,
                            (true, false) => Alu3Op::Umaddl,
                            (false, true) => Alu3Op::Smsubl,
                            (false, false) => Alu3Op::Umsubl,
                        };
                        self.emit(MInst::AluRRRR { op, sz: Size::X, rd, rn, rm, ra });
                        return;
                    }
                }
                // Strength-reduce `base ± (x * c)` for small structured constants
                // (`2^m`, `(2^k + 1) * 2^m`, `(2^k - 1) * 2^m`) into 1-2 single-cycle
                // shifted `add`/`sub` instructions instead of `mov #c; madd/msub`.
                if bits == sz.bits() {
                    let full_mask = if sz == Size::X { u64::MAX } else { u32::MAX as u64 };
                    let size = sz.bits();
                    for (vx, vy) in [(args[0], args[1]), (args[1], args[0])] {
                        let Some(raw_c) = self.iconst(vy) else { continue };
                        if self.fusable(vx, d).is_some_and(|nd| matches!(*self.f.inst(nd), InstData::Unary { op: UnaryOp::Ineg, .. })) {
                            continue;
                        }
                        let c = raw_c & full_mask;
                        if c <= 2 {
                            continue;
                        }
                        let single_const = !self.is_hoisted(vy) && self.c.uses[self.f.resolve(vy).index()] == 1;
                        type AddSubMulPlan = (Option<(AluOp, u8)>, AluOp, u8);
                        let try_mag = |mag: u64, flip_sign: bool| -> Option<AddSubMulPlan> {
                            if mag <= 2 {
                                return None;
                            }
                            let sh = mag.trailing_zeros();
                            if sh >= size {
                                return None;
                            }
                            let odd = mag >> sh;
                            let eff_add = is_add != flip_sign;
                            if odd == 1 {
                                let op2 = if eff_add { AluOp::Add } else { AluOp::Sub };
                                return Some((None, op2, sh as u8));
                            }
                            if !single_const {
                                return None;
                            }
                            if (odd - 1).is_power_of_two() {
                                let k = (odd - 1).trailing_zeros();
                                if k > 0 && k < size {
                                    let op2 = if eff_add { AluOp::Add } else { AluOp::Sub };
                                    return Some((Some((AluOp::Add, k as u8)), op2, sh as u8));
                                }
                            }
                            if odd >= 3 && odd.wrapping_add(1).is_power_of_two() {
                                let k = odd.wrapping_add(1).trailing_zeros();
                                if k > 0 && k < size {
                                    // `t = x - (x << k) = -x * (2^k - 1)`, then `base ∓ (t << sh)`.
                                    let op2 = if eff_add { AluOp::Sub } else { AluOp::Add };
                                    return Some((Some((AluOp::Sub, k as u8)), op2, sh as u8));
                                }
                            }
                            None
                        };
                        let plan = try_mag(c, false).or_else(|| try_mag(c.wrapping_neg() & full_mask, true));
                        if let Some((step1, op2, sh)) = plan {
                            self.consume(vy);
                            let rx = self.reg(vx);
                            let rb = self.reg(other);
                            let rhs = match step1 {
                                None => rx,
                                Some((op1, k)) => {
                                    let t = self.new_int();
                                    self.emit(MInst::AluRRRShift { op: op1, sz, rd: t, rn: rx, rm: rx, shift: ShiftOp::Lsl, amt: k });
                                    t
                                }
                            };
                            if sh == 0 {
                                self.emit(MInst::AluRRR { op: op2, sz, rd, rn: rb, rm: rhs });
                            } else {
                                self.emit(MInst::AluRRRShift { op: op2, sz, rd, rn: rb, rm: rhs, shift: ShiftOp::Lsl, amt: sh });
                            }
                            return;
                        }
                    }
                }
                // `base + (-i) * size` (what `ptr.sub(i)` is for an
                // element that is not a power of two: a hash table's
                // bucket) subtracts the product: no negation to make.
                let (x, y, negated) = self.negated_factor(d, args);
                let rn = self.reg(x);
                let rm = self.reg(y);
                let ra = self.reg(other);
                let op = if is_add != negated { Alu3Op::Madd } else { Alu3Op::Msub };
                self.emit(MInst::AluRRRR { op, sz, rd, rn, rm, ra });
                return;
            }
        }
        let op = if is_add { AluOp::Add } else { AluOp::Sub };
        // Shifted second operand.
        let cands: &[(Value, Value)] = if is_add { &[(a, b), (b, a)] } else { &[(a, b)] };
        for &(x, y) in cands {
            if let Some(shift) = self.fusable(y, inst)
                && let InstData::Binary { op: BinaryOp::Ishl, args: [index, amount] } = *self.f.inst(shift)
                && let Some(k) = self.iconst(amount)
            {
                let amt = (k & u64::from(bits - 1)) as u8;
                // Negation commutes with a left shift in modular arithmetic.
                if let Some(neg) = self.fusable(index, shift)
                    && let InstData::Unary { op: UnaryOp::Ineg, arg, .. } = *self.f.inst(neg)
                {
                    self.fuse(shift);
                    self.fuse(neg);
                    self.consume(amount);
                    let rn = self.reg(x);
                    let rm = self.reg(arg);
                    let op = if is_add { AluOp::Sub } else { AluOp::Add };
                    self.emit(MInst::AluRRRShift { op, sz, rd, rn, rm, shift: ShiftOp::Lsl, amt });
                    return;
                }
                if bits >= 32 && amt <= 4 && let Some((extension, arg, ext)) = self.extended_operand(index, shift) {
                    self.fuse(shift);
                    self.fuse(extension);
                    self.consume(amount);
                    let rn = self.reg(x);
                    let rm = self.reg(arg);
                    self.emit(MInst::AluRRRExt { op, sz, rd, rn, rm, ext, amt });
                    return;
                }
            }
            if let Some((rm, shift, amt)) = self.shifted_operand(y, inst, ty) {
                let rn = self.reg(x);
                self.emit(MInst::AluRRRShift { op, sz, rd, rn, rm, shift, amt });
                return;
            }
            // Bits of a 64-bit word (`(w >> 32) as u32`): the `x` form,
            // whose low 32 bits are the 32-bit result (the bits above an
            // `i32` are undefined; see `known_zext_base`).
            if bits == 32
                && let Some((rm, amt)) = self.word_bits_operand(y, inst)
            {
                let rn = self.reg(x);
                self.emit(MInst::AluRRRShift { op, sz: Size::X, rd, rn, rm, shift: ShiftOp::Lsr, amt });
                return;
            }
        }
        // Extended second operand.
        if bits >= 32 {
            for &(x, y) in cands {
                if let Some((d, arg, ext)) = self.extended_operand(y, inst) {
                    self.fuse(d);
                    let rn = self.reg(x);
                    let rm = self.reg(arg);
                    self.emit(MInst::AluRRRExt { op, sz, rd, rn, rm, ext, amt: 0 });
                    return;
                }
            }
        }
        let rn = self.reg(a);
        let rm = self.reg(b);
        self.emit(MInst::AluRRR { op, sz, rd, rn, rm });
    }

    /// `a - b` at `user` is `(x > y) - (x < y)`, with both compares (each
    /// possibly zero-extended) only used here: fuses them and returns `x`,
    /// `y` and the greater-than condition.
    fn three_way(&mut self, a: Value, b: Value, user: Inst) -> Option<(Value, Value, IntCC)> {
        let f = self.f;
        // (the compare, the extension between it and `user`)
        let peel = |me: &Self, v: Value| -> Option<(Inst, Option<Inst>)> {
            let d = me.fusable(v, user)?;
            match *f.inst(d) {
                InstData::Icmp { .. } => Some((d, None)),
                InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
                    let i = me.fusable(arg, d)?;
                    matches!(f.inst(i), InstData::Icmp { .. }).then_some((i, Some(d)))
                }
                _ => None,
            }
        };
        let (ia, ua) = peel(self, a)?;
        let (ib, ub) = peel(self, b)?;
        let (InstData::Icmp { cc: ca, args: [x1, y1] }, InstData::Icmp { cc: cb, args: [x2, y2] }) = (*f.inst(ia), *f.inst(ib)) else {
            return None;
        };
        // `y < x` is `x > y`.
        let (x1, y1, ca) = if matches!(ca, IntCC::Slt | IntCC::Ult) { (y1, x1, ca.swap()) } else { (x1, y1, ca) };
        let (rx1, ry1, rx2, ry2) = (f.resolve(x1), f.resolve(y1), f.resolve(x2), f.resolve(y2));
        let cb = if (rx1, ry1) == (rx2, ry2) {
            cb
        } else if (rx1, ry1) == (ry2, rx2) {
            cb.swap()
        } else {
            return None;
        };
        if !matches!((ca, cb), (IntCC::Sgt, IntCC::Slt) | (IntCC::Ugt, IntCC::Ult)) {
            return None;
        }
        for d in [Some(ia), Some(ib), ua, ub].into_iter().flatten() {
            self.fuse(d);
        }
        // The second compare's operands are not read again.
        self.consume(x2);
        self.consume(y2);
        Some((x1, y1, ca))
    }

    /// Bits that may be set in the whole register, including any implicit
    /// zero-extension by a narrow load or compare.
    fn possible_int_bits(&self, v: Value, depth: u8) -> Option<u64> {
        let v = self.f.resolve(v);
        let ValueDef::Result(i, result) = self.f.value_def(v) else { return None };
        match *self.f.inst(i) {
            InstData::Icmp { .. } | InstData::Fcmp { .. } => Some(1),
            InstData::Overflow { .. } if result == 1 => Some(1),
            InstData::Load { ty, .. } if ty.is_int() && self.c.sext_load[i.index()].is_none() => Some(ty.mask()),
            InstData::Iconst { .. } => self.iconst(v),
            InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
                let mask = self.ty(arg).mask();
                Some(if depth == 0 { mask } else { self.possible_int_bits(arg, depth - 1).unwrap_or(mask) & mask })
            }
            InstData::Binary { op: BinaryOp::Band, args: [a, b] } => self.iconst(a).or_else(|| self.iconst(b)),
            InstData::Binary { op: BinaryOp::Ushr, args: [a, b] } => {
                let k = self.iconst(b)? & (self.ty(v).bits() as u64 - 1);
                // A zero shift can be a whole-register copy in lower_shift.
                // Only a real extraction discards bits above the IR width.
                let mask = if k == 0 { u64::MAX } else { self.ty(v).mask() };
                let hi = if depth == 0 { mask } else { self.possible_int_bits(a, depth - 1).unwrap_or(mask) & mask };
                Some(hi >> k)
            }
            _ => None,
        }
    }

    fn mul_plus_one_operands(&self, inst: Inst, a: Value, b: Value) -> Option<(Inst, Value, Value, Value)> {
        for (x, t) in [(a, b), (b, a)] {
            let Some(d) = self.fusable(t, inst) else { continue };
            let InstData::Binary { op: BinaryOp::Iadd, args: [p, q] } = *self.f.inst(d) else { continue };
            let (y, one) = if self.iconst(q) == Some(1) {
                (p, q)
            } else if self.iconst(p) == Some(1) {
                (q, p)
            } else {
                continue;
            };
            return Some((d, x, y, one));
        }
        None
    }

    /// `x * (y + 1)` is `x * y + x`: one `madd`, not `add; mul` (the
    /// triangular numbers `s * (s + 1) / 2`).
    fn lower_mul_plus_one(&mut self, inst: Inst, rd: Reg, a: Value, b: Value, sz: Size) -> bool {
        let Some((d, x, y, one)) = self.mul_plus_one_operands(inst, a, b) else { return false };
        self.fuse(d);
        self.consume(one);
        let rn = self.reg(x);
        let rm = self.reg(y);
        self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz, rd, rn, rm, ra: rn });
        true
    }

    /// `((uext(icmp/fcmp) << k) | 1)` or `((uext(icmp/fcmp) << k) + 1)`:
    /// `mov t, #((1 << k) | 1); csinc rd, t, zr, cond` (2 insns, 1 cycle from
    /// flags instead of `cset; lsl; orr/add`).
    fn lower_cond_bit_or_one(&mut self, inst: Inst, rd: Reg, a: Value, b: Value, ty: Type) -> bool {
        let bits = ty.bits();
        if bits < 32 {
            return false;
        }
        let sz = size_of(ty);
        for (one_v, shift_v) in [(a, b), (b, a)] {
            if self.iconst(one_v) != Some(1) {
                continue;
            }
            let Some(ds) = self.fusable(shift_v, inst) else { continue };
            let InstData::Binary { op: BinaryOp::Ishl, args: [x, k_v] } = *self.f.inst(ds) else { continue };
            let Some(k) = self.iconst(k_v) else { continue };
            let k = (k & (bits as u64 - 1)) as u32;
            if k == 0 {
                continue;
            }
            let val_true = (1u64 << k) | 1;
            if const_cost(val_true, sz) > 1 {
                continue;
            }
            let (du_opt, cmp_inst) = if let Some(d1) = self.fusable(x, ds) {
                match *self.f.inst(d1) {
                    InstData::Icmp { .. } | InstData::Fcmp { .. } => (None, d1),
                    InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
                        let Some(d2) = self.fusable(arg, d1) else { continue };
                        if matches!(*self.f.inst(d2), InstData::Icmp { .. } | InstData::Fcmp { .. }) {
                            (Some(d1), d2)
                        } else {
                            continue;
                        }
                    }
                    _ => continue,
                }
            } else {
                continue;
            };
            let cmp_data = *self.f.inst(cmp_inst);
            self.consume(one_v);
            self.fuse(ds);
            self.consume(k_v);
            if let Some(du) = du_opt {
                self.fuse(du);
            }
            self.fuse(cmp_inst);
            let t = self.load_const(sz, val_true);
            let cond = match cmp_data {
                InstData::Icmp { cc, args } => self.emit_icmp(cc, args[0], args[1], Some(cmp_inst)),
                InstData::Fcmp { cc, args } => self.emit_fcmp(cc, args[0], args[1]),
                _ => unreachable!(),
            };
            self.emit(MInst::CSel { op: CselOp::Csinc, sz, cond, rd, rn: t, rm: zr() });
            return true;
        }
        false
    }

    fn lower_logic(&mut self, inst: Inst, op: BinaryOp, rd: Reg, a: Value, b: Value, ty: Type) {
        if op == BinaryOp::Bor && ty == Type::I32 && let Some(rn) = self.joined_byte_masks(inst, a, b) {
            self.emit(MInst::MovFromFpu { sz: FSize::S, rd, rn });
            return;
        }
        if let Some(c) = self.boolean_compare_flags(inst) {
            self.cset(rd, c);
            return;
        }
        let sz = size_of(ty);
        if self.crc && op == BinaryOp::Bxor && ty == Type::I32 && self.lower_crc_byte(rd, a, b) {
            return;
        }
        // Two-source `extr` and destructive bitfield insert (`bfi` / `bfxil`).
        if op == BinaryOp::Bor && ty.bits() >= 32 {
            let bits = ty.bits();
            let full_mask = ty.mask();
            for (x, y) in [(a, b), (b, a)] {
                // `(hi << (W - k)) | (lo >> k)` -> `extr rd, hi, lo, #k`
                if let Some(dx) = self.fusable(x, inst)
                    && let Some(dy) = self.fusable(y, inst)
                    && let InstData::Binary { op: BinaryOp::Ishl, args: [hi, c1] } = *self.f.inst(dx)
                    && let InstData::Binary { op: BinaryOp::Ushr, args: [lo, c2] } = *self.f.inst(dy)
                    && let (Some(k1), Some(k2)) = (self.iconst(c1), self.iconst(c2))
                {
                    let k1 = (k1 & (bits as u64 - 1)) as u32;
                    let k2 = (k2 & (bits as u64 - 1)) as u32;
                    if k1 > 0 && k2 > 0 && k1 + k2 == bits {
                        self.fuse(dx);
                        self.fuse(dy);
                        self.consume(c1);
                        self.consume(c2);
                        let rn = self.reg(hi);
                        let rm = self.reg(lo);
                        self.emit(MInst::Extr { sz, rd, rn, rm, lsb: k2 as u8 });
                        return;
                    }
                }
                // `(base & ~mask) | ((src & low_mask) << lsb)` -> `bfi` / `bfxil`
                // Also peel a single-use `uext` wrapping a narrow `and` (e.g.
                // UTF-8 `(ch << 6) | (byte & 0x3f) as u32` -> `bfi`).
                let band_x = if let Some(dx) = self.fusable(x, inst) {
                    match *self.f.inst(dx) {
                        InstData::Binary { op: BinaryOp::Band, args: [p, q] } => Some((dx, None, p, q, full_mask)),
                        InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
                            if let Some(db) = self.fusable(arg, dx)
                                && let InstData::Binary { op: BinaryOp::Band, args: [p, q] } = *self.f.inst(db)
                            {
                                Some((db, Some(dx), p, q, self.ty(arg).mask()))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((dx, uext_x, p, q, arg_mask)) = band_x {
                    for (base, mask_v) in [(p, q), (q, p)] {
                        let Some(raw_clear) = self.iconst(mask_v) else { continue };
                        let clear_mask = raw_clear & arg_mask;
                        if self.iconst(base).is_some() {
                            continue;
                        }
                        let ins_mask = (!clear_mask) & full_mask;
                        if ins_mask == 0 || ins_mask == full_mask {
                            continue;
                        }
                        let lsb = ins_mask.trailing_zeros();
                        let field_mask = ins_mask >> lsb;
                        if field_mask & field_mask.wrapping_add(1) != 0 {
                            continue;
                        }
                        let width = field_mask.trailing_ones();
                        if lsb > 0 {
                            if let Some(dy) = self.fusable(y, inst)
                                && let InstData::Binary { op: BinaryOp::Ishl, args: [val, k_v] } = *self.f.inst(dy)
                                && self.iconst(k_v).map(|k| (k & (bits as u64 - 1)) as u32) == Some(lsb)
                            {
                                let mut src_val = None;
                                let mut extra_fuse: Option<(Inst, Option<Value>)> = None;
                                if lsb + width == bits {
                                    src_val = Some(val);
                                } else if let Some(du) = self.fusable(val, dy) {
                                    match *self.f.inst(du) {
                                        InstData::Unary { op: UnaryOp::Uext, arg, .. } if self.ty(arg).bits() == width => {
                                            src_val = Some(arg);
                                            extra_fuse = Some((du, None));
                                        }
                                        InstData::Binary { op: BinaryOp::Band, args: [u, v] } => {
                                            if self.iconst(v) == Some(field_mask) {
                                                src_val = Some(u);
                                                extra_fuse = Some((du, Some(v)));
                                            } else if self.iconst(u) == Some(field_mask) {
                                                src_val = Some(v);
                                                extra_fuse = Some((du, Some(u)));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                if src_val.is_none()
                                    && self.possible_int_bits(val, 3).is_some_and(|b| b & !field_mask == 0)
                                {
                                    src_val = Some(val);
                                }
                                if let Some(sv) = src_val {
                                    if let Some(du) = uext_x {
                                        self.fuse(du);
                                    }
                                    self.fuse(dx);
                                    self.consume(mask_v);
                                    self.fuse(dy);
                                    self.consume(k_v);
                                    if let Some((du, ec)) = extra_fuse {
                                        self.fuse(du);
                                        if let Some(ec) = ec {
                                            self.consume(ec);
                                        }
                                    }
                                    let base_r = self.reg(base);
                                    let src_r = self.reg(sv);
                                    self.emit(MInst::BfmInsert {
                                        sz,
                                        rd,
                                        base: base_r,
                                        src: src_r,
                                        immr: ((bits - lsb) % bits) as u8,
                                        imms: (width - 1) as u8,
                                    });
                                    return;
                                }
                            }
                        } else if uext_x.is_none() {
                            // `lsb == 0`: `bfxil rd, src, #src_lsb, #width`
                            type BfxilMatch = (Value, u8, u8, Option<(Inst, Option<Value>)>);
                            let mut matched: Option<BfxilMatch> = None;
                            if let Some(dy) = self.fusable(y, inst) {
                                match *self.f.inst(dy) {
                                    InstData::Binary { op: BinaryOp::Ushr, args: [raw, k_v] } => {
                                        if let Some(k) = self.iconst(k_v) {
                                            let k = (k & (bits as u64 - 1)) as u32;
                                            if k > 0
                                                && k + width <= bits
                                                && (k + width == bits
                                                    || self.possible_int_bits(y, 3).is_some_and(|b| b & !field_mask == 0))
                                            {
                                                matched = Some((raw, k as u8, (k + width - 1) as u8, Some((dy, Some(k_v)))));
                                            }
                                        }
                                    }
                                    InstData::Unary { op: UnaryOp::Uext, arg, .. } if self.ty(arg).bits() == width => {
                                        matched = Some((arg, 0, (width - 1) as u8, Some((dy, None))));
                                    }
                                    InstData::Binary { op: BinaryOp::Band, args: [u, v] } => {
                                        if self.iconst(v) == Some(field_mask) {
                                            matched = Some((u, 0, (width - 1) as u8, Some((dy, Some(v)))));
                                        } else if self.iconst(u) == Some(field_mask) {
                                            matched = Some((v, 0, (width - 1) as u8, Some((dy, Some(u)))));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if matched.is_none()
                                && self.possible_int_bits(y, 3).is_some_and(|b| b & !field_mask == 0)
                            {
                                matched = Some((y, 0, (width - 1) as u8, None));
                            }
                            if let Some((sv, immr, imms, fuse_y)) = matched {
                                self.fuse(dx);
                                self.consume(mask_v);
                                let (sv, immr, imms) = if let Some((dy, Some(_))) = fuse_y
                                    && immr == 0
                                    && matches!(self.f.inst(dy), InstData::Binary { op: BinaryOp::Band, .. })
                                    && let Some(ds) = self.fusable(sv, dy)
                                    && let InstData::Binary { op: BinaryOp::Ushr, args: [raw, count] } = *self.f.inst(ds)
                                    && let Some(k) = self.iconst(count)
                                    && let k = (k & (u64::from(bits) - 1)) as u32
                                    && k + width <= bits
                                {
                                    self.fuse(ds);
                                    self.consume(count);
                                    (raw, k as u8, (k + width - 1) as u8)
                                } else { (sv, immr, imms) };
                                if let Some((dy, ec)) = fuse_y {
                                    self.fuse(dy);
                                    if let Some(ec) = ec {
                                        self.consume(ec);
                                    }
                                }
                                let base_r = self.reg(base);
                                let src_r = self.reg(sv);
                                self.emit(MInst::BfmInsert { sz, rd, base: base_r, src: src_r, immr, imms });
                                return;
                            }
                        }
                    }
                }
            }
            // `base | ((src & low_mask) << lsb)` where `base` already has
            // zeros in `[lsb, lsb + width)` (e.g. `cset` + `uxtb` + `orr lsl #8`):
            // runs after `extr` and `Band`-based `bfi` so two-source `extr` keeps
            // priority. Skip constant `base` (handled by `orr #imm` after shift)
            // and `Uext` that is already a no-op via `known_zext`.
            for (x, y) in [(a, b), (b, a)] {
                if self.iconst(x).is_some() {
                    continue;
                }
                if let Some(dy) = self.fusable(y, inst)
                    && let InstData::Binary { op: BinaryOp::Ishl, args: [val, k_v] } = *self.f.inst(dy)
                    && let Some(k) = self.iconst(k_v)
                {
                    let lsb = (k & (bits as u64 - 1)) as u32;
                    if lsb > 0 && let Some(du) = self.fusable(val, dy) {
                        let narrow_src = match *self.f.inst(du) {
                            InstData::Unary { op: UnaryOp::Uext, arg, .. } if !self.known_zext(arg) => {
                                let w = self.ty(arg).bits();
                                (w < bits && lsb + w <= bits).then_some((arg, w, None))
                            }
                            InstData::Binary { op: BinaryOp::Band, args: [u, v] } => {
                                let find = |s: Value, mv: Value| {
                                    let m = self.iconst(mv)? & full_mask;
                                    if m != 0 && m != full_mask && (m & m.wrapping_add(1)) == 0 {
                                        let w = m.trailing_ones();
                                        (lsb + w <= bits).then_some((s, w, Some(mv)))
                                    } else {
                                        None
                                    }
                                };
                                find(u, v).or_else(|| find(v, u))
                            }
                            _ => None,
                        };
                        if let Some((sv, width, mask_v)) = narrow_src {
                            let field_mask = ((1u64 << width) - 1) << lsb;
                            if lsb + width == bits {
                                self.fuse(dy);
                                self.consume(k_v);
                                self.fuse(du);
                                if let Some(mv) = mask_v {
                                    self.consume(mv);
                                }
                                let rn = self.reg(x);
                                let rm = self.reg(sv);
                                self.emit(MInst::AluRRRShift {
                                    op: AluOp::Orr,
                                    sz,
                                    rd,
                                    rn,
                                    rm,
                                    shift: ShiftOp::Lsl,
                                    amt: lsb as u8,
                                });
                                return;
                            } else if self.c.uses[x.index()] == 1
                                && self.possible_int_bits(x, 3).is_some_and(|b| b & field_mask == 0)
                            {
                                self.fuse(dy);
                                self.consume(k_v);
                                self.fuse(du);
                                if let Some(mv) = mask_v {
                                    self.consume(mv);
                                }
                                let base_r = self.reg(x);
                                let src_r = self.reg(sv);
                                self.emit(MInst::BfmInsert {
                                    sz,
                                    rd,
                                    base: base_r,
                                    src: src_r,
                                    immr: ((bits - lsb) % bits) as u8,
                                    imms: (width - 1) as u8,
                                });
                                return;
                            }
                        }
                    }
                }
            }
        }
        if op == BinaryOp::Bor && self.lower_cond_bit_or_one(inst, rd, a, b, ty) {
            return;
        }
        if op == BinaryOp::Bxor {
            for (x, y) in [(a, b), (b, a)] {
                if self.iconst(y) == Some(1)
                    && let Some(dx) = self.fusable(x, inst)
                {
                    match *self.f.inst(dx) {
                        InstData::Icmp { cc, args } => {
                            self.consume(y);
                            self.fuse(dx);
                            let c = self.emit_icmp(cc, args[0], args[1], Some(dx));
                            self.cset(rd, c.invert());
                            return;
                        }
                        InstData::Fcmp { cc, args } => {
                            self.consume(y);
                            self.fuse(dx);
                            let c = self.emit_fcmp(cc, args[0], args[1]);
                            self.cset(rd, c.invert());
                            return;
                        }
                        _ => {}
                    }
                }
            }
        }
        let (aop, nop) = match op {
            BinaryOp::Band => (AluOp::And, AluOp::Bic),
            BinaryOp::Bor => (AluOp::Orr, AluOp::Orn),
            _ => (AluOp::Eor, AluOp::Eon),
        };
        for (x, y) in [(a, b), (b, a)] {
            let Some(c) = self.iconst(y) else { continue };
            if op == BinaryOp::Band && self.possible_int_bits(x, 3).is_some_and(|bits| bits & !c == 0) {
                self.consume(y);
                let rm = self.reg(x);
                self.emit(MInst::Mov { rd, rm });
                return;
            }
            // An all-ones word isn't a logical immediate. A W move clears
            // the upper half without materializing the mask in a register.
            if op == BinaryOp::Band && ty == Type::I32 && c == ty.mask() {
                self.consume(y);
                let rm = self.reg(x);
                self.emit(MInst::AluRRR { op: AluOp::Orr, sz: Size::W, rd, rn: zr(), rm });
                return;
            }
            if let Some(bits) = logical_imm(c, sz.bits()) {
                self.consume(y);
                // A mask within the low word of a zero-extended word is
                // the `w` instruction on the word: no extension to make.
                if op == BinaryOp::Band
                    && ty == Type::I64
                    && c <= u32::MAX as u64
                    && let Some(d) = self.fusable(x, inst)
                    && let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *self.f.inst(d)
                    && self.ty(arg) == Type::I32
                    && self.c.alias[self.f.resolve(x).index()] == NONE
                    && let Some(bits) = logical_imm(c, 32)
                {
                    self.fuse(d);
                    let rn = self.reg(arg);
                    self.emit(MInst::AluRRImmLogic { op: aop, sz: Size::W, rd, rn, bits });
                    return;
                }
                let rn = if op == BinaryOp::Band { self.reg_for_bits(x, c) } else { self.reg(x) };
                self.emit(MInst::AluRRImmLogic { op: aop, sz, rd, rn, bits });
                return;
            }
        }
        for (x, y) in [(a, b), (b, a)] {
            if let Some(d) = self.fusable(y, inst)
                && let InstData::Unary { op: UnaryOp::Bnot, arg, .. } = *self.f.inst(d)
            {
                self.fuse(d);
                let rn = self.logic_operand(op, x, ty);
                // BIC/ORN/EON can both shift and invert their second operand.
                let shifted = self.shifted_operand(arg, d, ty).or_else(|| {
                    self.rotated_operand(arg, d, ty).map(|(rm, amt)| (rm, ShiftOp::Ror, amt))
                });
                if let Some((rm, shift, amt)) = shifted {
                    self.emit(MInst::AluRRRShift { op: nop, sz, rd, rn, rm, shift, amt });
                } else {
                    let rm = self.reg(arg);
                    self.emit(MInst::AluRRR { op: nop, sz, rd, rn, rm });
                }
                return;
            }
        }
        for (x, y) in [(a, b), (b, a)] {
            if let Some((rm, shift, amt)) = self.shifted_operand(y, inst, ty) {
                let rn = self.logic_operand(op, x, ty);
                self.emit(MInst::AluRRRShift { op: aop, sz, rd, rn, rm, shift, amt });
                return;
            }
        }
        for (x, y) in [(a, b), (b, a)] {
            if let Some((rm, amt)) = self.rotated_operand(y, inst, ty) {
                let rn = self.logic_operand(op, x, ty);
                self.emit(MInst::AluRRRShift { op: aop, sz, rd, rn, rm, shift: ShiftOp::Ror, amt });
                return;
            }
        }
        let rn = self.logic_operand(op, a, ty);
        let rm = self.logic_operand(op, b, ty);
        self.emit(MInst::AluRRR { op: aop, sz, rd, rn, rm });
    }

    /// The register of an operand of a logic op. A narrow `and` clears the
    /// bits above the type (`known_zext_base`), so a constant operand must
    /// be clean: a truncated wider constant or a sign-extended narrower
    /// constant can leave upper bits set in its register, which would
    /// survive the `and`. Materialize the masked value for every form of
    /// the `and` (plain, `bic`, shifted).
    pub(super) fn logic_operand(&mut self, op: BinaryOp, v: Value, ty: Type) -> Reg {
        if op == BinaryOp::Band
            && ty.bits() < 32
            && let Some(c) = self.iconst(v)
            && !matches!(self.f.value_inst_data(self.f.resolve(v)), Some(InstData::Iconst { .. }))
        {
            self.consume(v);
            return self.load_const(size_of(ty), c);
        }
        self.reg(v)
    }

    fn lower_shift(&mut self, inst: Inst, op: BinaryOp, rd: Reg, a: Value, b: Value, ty: Type) {
        let bits = ty.bits();
        let sz = size_of(ty);
        let size = sz.bits();
        if let Some(k) = self.iconst(b) {
            self.consume(b);
            let k = (k & (bits as u64 - 1)) as u32;
            let k = match op {
                BinaryOp::Rotl => (bits - k) % bits,
                _ => k,
            };
            // (x & mask) >> k extracts a bitfield when the surviving
            // mask bits form a run starting at k. Lower bits fall out.
            if op == BinaryOp::Ushr
                && let Some(d) = self.fusable(a, inst)
                && let InstData::Binary { op: BinaryOp::Band, args: [x, y] } = *self.f.inst(d)
            {
                for (src, mask) in [(x, y), (y, x)] {
                    if let Some(field) = self.iconst(mask).map(|m| m >> k)
                        && field != 0 && field & field.wrapping_add(1) == 0
                    {
                        self.fuse(d);
                        self.consume(mask);
                        let rn = self.reg(src);
                        self.emit(MInst::Bfm { signed: false, sz, rd, rn, immr: k as u8, imms: (k + field.trailing_ones() - 1) as u8 });
                        return;
                    }
                }
            }
            // A left shift followed by an arithmetic right shift selects
            // and sign-extends a field when the right shift is at least as big.
            if op == BinaryOp::Sshr && bits >= 32
                && let Some(d) = self.fusable(a, inst)
                && let InstData::Binary { op: BinaryOp::Ishl, args: [raw, amount] } = *self.f.inst(d)
                && let Some(l) = self.iconst(amount)
            {
                let l = (l & (u64::from(bits) - 1)) as u32;
                if l > 0 && k >= l {
                    self.fuse(d);
                    self.consume(amount);
                    let rn = self.reg(raw);
                    self.emit(MInst::Bfm { signed: true, sz, rd, rn, immr: (k-l) as u8, imms: (bits-l-1) as u8 });
                    return;
                }
            }
            let rn = if op == BinaryOp::Ishl { self.left_shift_input(a, inst, bits, k) } else { self.reg(a) };
            if k == 0 {
                self.emit(MInst::Mov { rd, rm: rn });
                return;
            }
            match op {
                BinaryOp::Ishl => self.emit(MInst::Bfm {
                    signed: false,
                    sz,
                    rd,
                    rn,
                    immr: ((size - k) % size) as u8,
                    imms: (size - 1 - k) as u8,
                }),
                BinaryOp::Ushr => self.emit(MInst::Bfm { signed: false, sz, rd, rn, immr: k as u8, imms: (bits - 1) as u8 }),
                BinaryOp::Sshr => self.emit(MInst::Bfm { signed: true, sz, rd, rn, immr: k as u8, imms: (bits - 1) as u8 }),
                _ => {
                    // rotate right by k
                    if bits >= 32 {
                        self.emit(MInst::Extr { sz, rd, rn, rm: rn, lsb: k as u8 });
                    } else {
                        let t = self.new_int();
                        self.emit(MInst::Bfm { signed: false, sz: Size::W, rd: t, rn, immr: k as u8, imms: (bits - 1) as u8 });
                        self.emit(MInst::AluRRRShift {
                            op: AluOp::Orr,
                            sz: Size::W,
                            rd,
                            rn: t,
                            rm: rn,
                            shift: ShiftOp::Lsl,
                            amt: (bits - k) as u8,
                        });
                    }
                }
            }
            return;
        }
        if bits >= 32 {
            let mask = u64::from(bits - 1);
            let count = self.value_for_bits(b, mask);
            // 1 << (k - n) is a right rotation of the bit at k mod width.
            // Rotating any value left by -n is rotating it right by n.
            let single_bit = op == BinaryOp::Ishl && self.iconst(a) == Some(1);
            if (single_bit || op == BinaryOp::Rotl)
                && self.ty(count).mask() & mask == mask
                && let Some(d) = self.f.value_inst(count)
                && self.c.inst_block[d.index()] == self.cur_block && !self.c.fused[d.index()]
            {
                let position = match *self.f.inst(d) {
                    InstData::Unary { op: UnaryOp::Ineg, arg, .. } => Some((0, arg)),
                    InstData::Binary { op: BinaryOp::Isub, args: [k, n] } => self.iconst(k).map(|v| (v & mask, n)),
                    _ => None,
                };
                if let Some((k, n)) = position
                    && (k == 0 || single_bit && self.fusable(count, inst).is_some() && !self.is_hoisted(a))
                {
                    let rn = if k == 0 { self.reg(a) } else {
                        self.consume(a);
                        self.load_const(sz, 1 << k)
                    };
                    self.consume(count);
                    let n = self.f.resolve(n);
                    self.c.uses[n.index()] += 1;
                    let rm = self.reg_for_bits(n, mask);
                    self.emit(MInst::AluRRR { op: AluOp::Rorv, sz, rd, rn, rm });
                    return;
                }
            }
            let rn = self.reg(a);
            let rm = self.reg(count);
            match op {
                BinaryOp::Ishl => self.emit(MInst::AluRRR { op: AluOp::Lslv, sz, rd, rn, rm }),
                BinaryOp::Ushr => self.emit(MInst::AluRRR { op: AluOp::Lsrv, sz, rd, rn, rm }),
                BinaryOp::Sshr => self.emit(MInst::AluRRR { op: AluOp::Asrv, sz, rd, rn, rm }),
                BinaryOp::Rotr => self.emit(MInst::AluRRR { op: AluOp::Rorv, sz, rd, rn, rm }),
                _ => {
                    let t = self.new_int();
                    self.emit(MInst::AluRRR { op: AluOp::Sub, sz: Size::W, rd: t, rn: zr(), rm });
                    self.emit(MInst::AluRRR { op: AluOp::Rorv, sz, rd, rn, rm: t });
                }
            }
            return;
        }
        // Narrow variable shifts: mask the amount, extend the value.
        let mask = logical_imm(bits as u64 - 1, 32).unwrap();
        let (val, sop) = match op {
            BinaryOp::Ishl => (self.reg(a), AluOp::Lslv),
            BinaryOp::Ushr => (self.ext32(a, false), AluOp::Lsrv),
            BinaryOp::Sshr => (self.ext32(a, true), AluOp::Asrv),
            _ => (self.ext32(a, false), AluOp::Lslv),
        };
        let amt = self.reg(b);
        let m = self.new_int();
        self.emit(MInst::AluRRImmLogic { op: AluOp::And, sz: Size::W, rd: m, rn: amt, bits: mask });
        if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr) {
            self.emit(MInst::AluRRR { op: sop, sz: Size::W, rd, rn: val, rm: m });
            return;
        }
        // rotates: (x << n) | (x >> (bits - n)) with n masked; rotr = rotl by -n.
        let neg = self.new_int();
        self.emit(MInst::AluRRR { op: AluOp::Sub, sz: Size::W, rd: neg, rn: zr(), rm: m });
        let negm = self.new_int();
        self.emit(MInst::AluRRImmLogic { op: AluOp::And, sz: Size::W, rd: negm, rn: neg, bits: mask });
        let (l, r) = if op == BinaryOp::Rotl { (m, negm) } else { (negm, m) };
        let t1 = self.new_int();
        let t2 = self.new_int();
        self.emit(MInst::AluRRR { op: AluOp::Lslv, sz: Size::W, rd: t1, rn: val, rm: l });
        self.emit(MInst::AluRRR { op: AluOp::Lsrv, sz: Size::W, rd: t2, rn: val, rm: r });
        self.emit(MInst::AluRRR { op: AluOp::Orr, sz: Size::W, rd, rn: t1, rm: t2 });
    }

    // ------------------------------------------------------- overflow ops

    fn lower_overflow(&mut self, inst: Inst, op: OverflowOp, a: Value, b: Value) {
        let flag = self.f.result(inst, 1);
        let flag_used = self.c.uses[flag.index()] > 0;
        let cond = self.emit_overflow(inst, op, a, b);
        if flag_used {
            let fd = self.vreg(flag);
            self.cset(fd, cond);
        }
    }

    /// Emits an overflow op; defines its value result (if used) and returns
    /// the condition that is true on overflow.
    /// The 64-bit unsigned multiplication with overflow `inst`, for a
    /// branch on its flag: the product, when something uses it, and the
    /// high half of the full product, which is zero unless it overflows.
    pub(super) fn emit_umul64_high(&mut self, inst: Inst, a: Value, b: Value) -> Reg {
        let val = self.f.result(inst, 0);
        let vd = (self.c.uses[val.index()] > 0).then(|| self.vreg(val));
        let rn = self.reg(a);
        let rm = self.reg(b);
        let hi = self.new_int();
        self.emit(MInst::AluRRR { op: AluOp::Umulh, sz: Size::X, rd: hi, rn, rm });
        if let Some(vd) = vd {
            self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::X, rd: vd, rn, rm, ra: zr() });
        }
        hi
    }

    pub(super) fn emit_overflow(&mut self, inst: Inst, op: OverflowOp, a: Value, b: Value) -> Cond {
        let f = self.f;
        let val = f.result(inst, 0);
        let ty = self.ty(a);
        let bits = ty.bits();
        let sz = size_of(ty);
        let val_used = self.c.uses[val.index()] > 0;
        let vd = if val_used { self.vreg(val) } else { self.new_int() };
        match (op, bits) {
            (OverflowOp::Uadd | OverflowOp::Sadd | OverflowOp::Usub | OverflowOp::Ssub, 32 | 64) => {
                let add = matches!(op, OverflowOp::Uadd | OverflowOp::Sadd);
                let o = if add { AluOp::Adds } else { AluOp::Subs };
                let rd = if val_used { vd } else { zr() };
                // A sum's constant goes second, where it can be an
                // immediate (`cse` orders the operands by value number).
                let (a, b) = if add && self.iconst(a).is_some() && self.iconst(b).is_none() { (b, a) } else { (a, b) };
                // A small constant is an immediate (`len + 1` that must not
                // wrap): no register for it.
                if let Some((o, (imm, lsl12))) = self.iconst(b).and_then(|k| overflow_imm(add, k, bits)) {
                    self.consume(b);
                    let rn = self.reg(a);
                    self.emit(MInst::AluRRImm12 { op: o, sz, rd, rn, imm, lsl12 });
                } else {
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    self.emit(MInst::AluRRR { op: o, sz, rd, rn, rm });
                }
                // (Unchanged when `overflow_imm` flips the operation: the
                // flags are the same.)
                match op {
                    OverflowOp::Uadd => Cond::Hs,
                    OverflowOp::Usub => Cond::Lo,
                    _ => Cond::Vs,
                }
            }
            (OverflowOp::Umul | OverflowOp::Smul, 64) => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                let hi = self.new_int();
                let signed = op == OverflowOp::Smul;
                self.emit(MInst::AluRRR { op: if signed { AluOp::Smulh } else { AluOp::Umulh }, sz: Size::X, rd: hi, rn, rm });
                self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::X, rd: vd, rn, rm, ra: zr() });
                if signed {
                    self.emit(MInst::AluRRRShift {
                        op: AluOp::Subs,
                        sz: Size::X,
                        rd: zr(),
                        rn: hi,
                        rm: vd,
                        shift: ShiftOp::Asr,
                        amt: 63,
                    });
                } else {
                    self.emit(MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: hi, imm: 0, lsl12: false });
                }
                Cond::Ne
            }
            (OverflowOp::Umul | OverflowOp::Smul, 32) => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                let signed = op == OverflowOp::Smul;
                self.emit(MInst::AluRRRR {
                    op: if signed { Alu3Op::Smaddl } else { Alu3Op::Umaddl },
                    sz: Size::X,
                    rd: vd,
                    rn,
                    rm,
                    ra: zr(),
                });
                let ext = if signed { ExtOp::Sxtw } else { ExtOp::Uxtw };
                self.emit(MInst::AluRRRExt { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: vd, rm: vd, ext, amt: 0 });
                Cond::Ne
            }
            _ => {
                // 8/16-bit: compute exactly in 32 bits.
                let signed = matches!(op, OverflowOp::Sadd | OverflowOp::Ssub | OverflowOp::Smul);
                let rn = self.ext32(a, signed);
                let rm = self.ext32(b, signed);
                let ext = match (bits, signed) {
                    (8, false) => ExtOp::Uxtb,
                    (8, true) => ExtOp::Sxtb,
                    (16, false) => ExtOp::Uxth,
                    _ => ExtOp::Sxth,
                };
                match op {
                    OverflowOp::Uadd => {
                        self.emit(MInst::AluRRR { op: AluOp::Add, sz: Size::W, rd: vd, rn, rm });
                        let bit = logical_imm(1 << bits, 32).unwrap();
                        self.emit(MInst::AluRRImmLogic { op: AluOp::Ands, sz: Size::W, rd: zr(), rn: vd, bits: bit });
                        Cond::Ne
                    }
                    OverflowOp::Usub => {
                        self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::W, rd: vd, rn, rm });
                        Cond::Lo
                    }
                    _ => {
                        let o = match op {
                            OverflowOp::Sadd => MInst::AluRRR { op: AluOp::Add, sz: Size::W, rd: vd, rn, rm },
                            OverflowOp::Ssub => MInst::AluRRR { op: AluOp::Sub, sz: Size::W, rd: vd, rn, rm },
                            _ => MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::W, rd: vd, rn, rm, ra: zr() },
                        };
                        self.emit(o);
                        self.emit(MInst::AluRRRExt { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: vd, rm: vd, ext, amt: 0 });
                        Cond::Ne
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------ select

    /// `select c, x, y` of two constants as `c ? r : op(r)` with one of
    /// them in a register: the operation, and whether that one is `y` (the
    /// condition is then inverted).
    fn csel_pair(x: u64, y: u64, mask: u64, bits: u32) -> Option<(CselOp, bool)> {
        let sz = Size::from_bits(bits);
        if x != mask && y == x + 1 {
            Some((CselOp::Csinc, false))
        } else if y != mask && x == y + 1 {
            Some((CselOp::Csinc, true))
        } else if bits >= 32 && y == !x & mask {
            Some((CselOp::Csinv, const_cost(y, sz) < const_cost(x, sz)))
        } else if bits >= 32 && y == x.wrapping_neg() & mask {
            Some((CselOp::Csneg, const_cost(y, sz) < const_cost(x, sz)))
        } else {
            None
        }
    }

    /// Select the contents of two constant pointer slots instead of selecting
    /// the tables and then loading. Both addresses cost the same ADRP/ADD as
    /// the table bases and can be materialized once before the loop.
    fn select_static_slot(&mut self, inst: Inst, rd: Reg, addr: Value, offset: i32) -> Option<()> {
        let f = self.f;
        let select = self.fusable(addr, inst)?;
        let InstData::Select { cond, args: [a, b] } = *f.inst(select) else { return None };
        if f.ptr_32 || f.blocks[self.cur_block as usize].cold || self.c.inst_color[select.index()] != self.c.inst_color[inst.index()] {
            return None;
        }
        let li = self.c.li.as_ref()?;
        let lp = li.block_loop[self.cur_block as usize]?;
        let pre = self.c.dt.idom(li.loops[lp as usize].header)?;
        let slot = |v| {
            let def = self.fusable(v, select)?;
            let InstData::SymbolAddr { sym: Symbol::Data(id), offset: base } = *f.inst(def) else { return None };
            let data = self.decls.data(id);
            let start = i64::from(base) + i64::from(offset);
            let end = start + i64::from(self.decls.ptr_bytes());
            if !matches!(data.linkage, Linkage::Local | Linkage::Hidden) || data.kind != DataKind::ReadOnly
                || start < 0 || end > data.bytes.len() as i64
            {
                return None;
            }
            // Require one whole pointer relocation, with no overlapping patch.
            let mut overlapping = data.relocs.iter().filter(|r| {
                i64::from(r.offset) < end && i64::from(r.offset) + i64::from(self.decls.ptr_bytes()) > start
            });
            let r = overlapping.next()?;
            if i64::from(r.offset) != start || r.addend != 0 || overlapping.next().is_some() {
                return None;
            }
            let Symbol::Func(id) = r.target else { return None };
            matches!(self.decls.func(id).linkage, Linkage::Local | Linkage::Hidden).then_some(RelocTarget::Func(id))
        };
        let (left, right) = (slot(a)?, slot(b)?);
        self.fuse(select);
        self.consume(a);
        self.consume(b);
        let [rn, rm] = [left, right].map(|target| {
            let rd = self.new_int();
            self.c.late_consts.push((pre.0, MInst::SymbolAddr { rd, target, offset: 0, got: false }));
            rd
        });
        let cond = self.cond_flags(cond, select);
        self.emit(MInst::CSel { op: CselOp::Csel, sz: Size::X, cond, rd, rn, rm });
        Some(())
    }

    fn lower_select(&mut self, inst: Inst, cond: Value, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.ty(a);
        if ty == Type::V128 {
            return unsupported("select on v128");
        }
        let rd = self.vreg(f.first_result(inst));
        if let Some(c) = self.boolean_compare_flags(inst) {
            self.cset(rd, c);
            return Ok(());
        }
        if ty.is_float() {
            let rn = self.reg(a);
            let rm = self.reg(b);
            let c = self.cond_flags(cond, inst);
            self.emit(MInst::FpuCsel { sz: fsize(ty), cond: c, rd, rn, rm });
            return Ok(());
        }
        let (ca, cb) = (self.iconst(a), self.iconst(b));
        let mask = ty.mask();
        match (ca, cb) {
            (Some(1), Some(0)) | (Some(0), Some(1)) => {
                self.consume(a);
                self.consume(b);
                let c = self.cond_flags(cond, inst);
                let c = if ca == Some(1) { c } else { c.invert() };
                self.cset(rd, c);
            }
            (Some(m1), Some(0)) if m1 == mask => {
                self.consume(a);
                self.consume(b);
                let c = self.cond_flags(cond, inst);
                self.emit(MInst::CSel { op: CselOp::Csinv, sz: size_of(ty), cond: c.invert(), rd, rn: zr(), rm: zr() });
            }
            (Some(0), Some(m1)) if m1 == mask => {
                self.consume(a);
                self.consume(b);
                let c = self.cond_flags(cond, inst);
                self.emit(MInst::CSel { op: CselOp::Csinv, sz: size_of(ty), cond: c, rd, rn: zr(), rm: zr() });
            }
            // Two constants one apart, or each other's complement or
            // negation: one of them, conditionally incremented, inverted
            // or negated (`c.len_utf16()`: 1 or 2).
            (Some(x), Some(y)) if x != 0 && y != 0 && Self::csel_pair(x, y, mask, ty.bits()).is_some() => {
                let (op, swap) = Self::csel_pair(x, y, mask, ty.bits()).unwrap();
                let (keep, drop) = if swap { (b, a) } else { (a, b) };
                self.consume(drop);
                let rn = self.reg(keep);
                let c = self.cond_flags(cond, inst);
                let c = if swap { c.invert() } else { c };
                self.emit(MInst::CSel { op, sz: size_of(ty), cond: c, rd, rn, rm: rn });
            }
            // One side is 1 or all ones: the zero register incremented or
            // inverted (covers both `(var, 1|-1)` and `(const, 1|-1)`).
            (_, Some(k)) if k == 1 || (k == mask && ty.bits() >= 32) => {
                self.consume(b);
                let rn = if ca == Some(0) {
                    self.consume(a);
                    zr()
                } else {
                    self.reg(a)
                };
                let c = self.cond_flags(cond, inst);
                let op = if k == 1 { CselOp::Csinc } else { CselOp::Csinv };
                self.emit(MInst::CSel { op, sz: size_of(ty), cond: c, rd, rn, rm: zr() });
            }
            (Some(k), _) if k == 1 || (k == mask && ty.bits() >= 32) => {
                self.consume(a);
                let rn = if cb == Some(0) {
                    self.consume(b);
                    zr()
                } else {
                    self.reg(b)
                };
                let c = self.cond_flags(cond, inst).invert();
                let op = if k == 1 { CselOp::Csinc } else { CselOp::Csinv };
                self.emit(MInst::CSel { op, sz: size_of(ty), cond: c, rd, rn, rm: zr() });
            }
            _ => {
                // Fold single-use `x + 1`, `~x`, or `-x` on either arm into
                // `csinc`, `csinv`, or `csneg`.
                if ty.bits() >= 32 {
                    for (keep, keep_c, mod_v, inv) in [(a, ca, b, false), (b, cb, a, true)] {
                        let Some(d) = self.fusable(mod_v, inst) else { continue };
                        let folded = match *self.f.inst(d) {
                            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                                if self.iconst(y) == Some(1) {
                                    Some((CselOp::Csinc, x, Some(y)))
                                } else if self.iconst(x) == Some(1) {
                                    Some((CselOp::Csinc, y, Some(x)))
                                } else {
                                    None
                                }
                            }
                            InstData::Unary { op: UnaryOp::Bnot, arg, .. } => Some((CselOp::Csinv, arg, None)),
                            InstData::Unary { op: UnaryOp::Ineg, arg, .. } => Some((CselOp::Csneg, arg, None)),
                            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if self.iconst(x) == Some(0) => {
                                Some((CselOp::Csneg, y, Some(x)))
                            }
                            _ => None,
                        };
                        if let Some((op, src, extra_c)) = folded {
                            self.fuse(d);
                            if let Some(ec) = extra_c {
                                self.consume(ec);
                            }
                            let rn = if keep_c == Some(0) {
                                self.consume(keep);
                                zr()
                            } else {
                                self.reg(keep)
                            };
                            let rm = self.reg(src);
                            let c = self.cond_flags(cond, inst);
                            let c = if inv { c.invert() } else { c };
                            self.emit(MInst::CSel { op, sz: size_of(ty), cond: c, rd, rn, rm });
                            return Ok(());
                        }
                    }
                }
                let rn = if ca == Some(0) {
                    self.consume(a);
                    zr()
                } else {
                    self.reg(a)
                };
                let rm = if cb == Some(0) {
                    self.consume(b);
                    zr()
                } else {
                    self.reg(b)
                };
                let c = self.cond_flags(cond, inst);
                self.emit(MInst::CSel { op: CselOp::Csel, sz: size_of(ty), cond: c, rd, rn, rm });
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------- calls

    /// `__forge_a64_<raw|asm>_<encoding>_<fields>[_<types>]`: the instruction
    /// with that encoding (8 hex digits, register fields zero). `<fields>`
    /// names the register field of each result (upper case) and each argument
    /// (lower case), in order: `d` bits 0-4, `n` 5-9, `a` 10-14, `m` 16-20.
    /// A last argument `t` is the value the first result's register holds
    /// before the instruction (which reads and writes that register).
    /// The Rust frontend emits compiler-generated instructions as `raw_` and
    /// inline assembly as `asm_`.
    fn lower_a64_raw(&mut self, inst: Inst, spec: &str, args: &[Value]) -> R<()> {
        let mut parts = spec.split('_');
        let (Some(hex), Some(fields)) = (parts.next(), parts.next()) else {
            return unsupported(format!("raw instruction `{spec}`"));
        };
        let Ok(enc) = u32::from_str_radix(hex, 16) else { return unsupported(format!("raw instruction `{spec}`")) };
        let results: SmallVec<[Value; 2]> = self.f.inst_results(inst).collect();
        let ndef = fields.chars().filter(char::is_ascii_uppercase).count();
        let nuse = fields.chars().filter(char::is_ascii_lowercase).count();
        if ndef != results.len() || nuse != args.len() || ndef + nuse > 4 || ndef + nuse != fields.len() {
            return unsupported(format!("raw instruction `{spec}` with {} results and {} arguments", results.len(), args.len()));
        }
        let mut regs = [xr(0); 4];
        let mut shifts = [0u8; 4];
        let mut n = 0;
        let mut tied = 0;
        let low64 = crate::inst::raw_reads_low64(enc);
        // Results first, then arguments, each in the order of its letters.
        for (upper, vals) in [(true, &results[..]), (false, args)] {
            for (c, &v) in fields.chars().filter(|c| c.is_ascii_uppercase() == upper).zip(vals) {
                if c == 't' && ndef > 0 && n + 1 == ndef + nuse {
                    tied = if self.ty(v).is_int() { 1 } else { 2 };
                    regs[n] = if low64 { self.low64_src(v, inst) } else { self.reg(v) };
                    continue;
                }
                shifts[n] = match c.to_ascii_lowercase() {
                    'd' => 0,
                    'n' => 5,
                    'a' => 10,
                    'm' => 16,
                    _ => return unsupported(format!("raw instruction `{spec}`")),
                };
                regs[n] = if upper {
                    self.vreg(v)
                } else if low64 {
                    self.low64_src(v, inst)
                } else {
                    self.reg(v)
                };
                n += 1;
            }
        }
        self.emit(MInst::Raw { enc, regs, shifts, n: n as u8, ndef: ndef as u8, tied });
        Ok(())
    }

    /// The register of a vector source that is only read in its low 64
    /// bits: for an 8-byte vector's `splat.f64x2` of an `f64` (how the
    /// frontend widens it), the `f64`'s own register, whose low half it is.
    fn low64_src(&mut self, v: Value, inst: Inst) -> Reg {
        if self.ty(v) == Type::V128
            && let Some(d) = self.fusable(v, inst)
            && let InstData::Splat { shape: VecShape::F64x2, arg } = *self.f.inst(d)
            && self.ty(arg) == Type::F64
            && !matches!(self.f.value_inst_data(self.f.resolve(arg)), Some(InstData::Fconst { .. } | InstData::Iconst { .. }))
        {
            self.fuse(d);
            return self.reg(arg);
        }
        self.reg(v)
    }

    /// `__forge_a64_ldst_<encoding>`: the load or store of 2..4 vectors in
    /// consecutive registers with that encoding (8 hex digits, register
    /// fields zero, see [`crate::inst::ldst_valid`]). A load takes the
    /// address and returns the vectors; a store takes the vectors, then the
    /// address. The vectors pass through the fixed registers
    /// `v28`..`v31`, which the allocator then tends to give the values
    /// themselves (the moves are copy hints).
    fn lower_a64_ldst(&mut self, inst: Inst, hex: &str, args: &[Value]) -> R<()> {
        const FIRST: u8 = 28;
        let Some(word) = u32::from_str_radix(hex, 16).ok().filter(|&w| hex.len() == 8 && crate::inst::ldst_valid(w)) else {
            return unsupported(format!("vector load/store `{hex}`"));
        };
        let n = usize::from(crate::inst::ldst_regs(word));
        let f = self.f;
        let results: SmallVec<[Value; 4]> = f.inst_results(inst).collect();
        let vectors = |vals: &[Value], me: &Self| vals.len() == n && vals.iter().all(|&v| me.ty(v) == Type::V128);
        if crate::inst::ldst_is_load(word) {
            if args.len() != 1 || !self.ty(args[0]).is_int() || !vectors(&results, self) {
                return unsupported(format!("vector load `{hex}` signature"));
            }
            let rn = self.reg(args[0]);
            self.emit(MInst::VecLdSt { word, rn, first: FIRST });
            for (k, &r) in results.iter().enumerate() {
                if self.c.uses[r.index()] == 0 {
                    continue;
                }
                let rd = self.vreg(r);
                self.emit(MInst::VMov { rd, rn: vr(FIRST + k as u8) });
            }
        } else {
            if args.len() != n + 1 || !results.is_empty() || !self.ty(args[n]).is_int() || !vectors(&args[..n], self) {
                return unsupported(format!("vector store `{hex}` signature"));
            }
            for (k, &a) in args[..n].iter().enumerate() {
                let rn = self.reg(a);
                self.emit(MInst::VMov { rd: vr(FIRST + k as u8), rn });
            }
            let rn = self.reg(args[n]);
            self.emit(MInst::VecLdSt { word, rn, first: FIRST });
        }
        Ok(())
    }

    /// Calls to `__forge_a64_<mnemonic>`: one AArch64 extension instruction
    /// each, emitted by the Rust frontend for the
    /// `llvm.aarch64.*` intrinsics behind `core::arch`.
    fn lower_a64_intrinsic(&mut self, inst: Inst, name: &str, args: &[Value]) -> R<()> {
        if name == "fjcvtzs" {
            // FJCVTZS Wd, Dn implements JavaScript ToInt32, including wraparound.
            return self.lower_a64_raw(inst, "1e7e0000_Dn", args);
        }
        if name == "fma16" {
            let rd = self.vreg(self.f.first_result(inst));
            let mut regs = [rd, self.reg(args[0]), self.reg(args[1]), self.reg(args[2])];
            if !self.fp16 {
                regs[0] = self.new_vreg(RegClass::Float);
                for r in &mut regs[1..] { *r = self.promote_half(*r); }
            }
            self.emit(MInst::Raw { enc: if self.fp16 { 0x1fc00000 } else { 0x1f000000 }, regs, shifts: [0,5,16,10], n: 4, ndef: 1, tied: 0 });
            if !self.fp16 { self.emit(MInst::FpuRR { op: FpuOp1::CvtTo(FSize::H), sz: FSize::S, rd, rn: regs[0] }); }
            return Ok(());
        }
        if let Some(spec) = name.strip_prefix("raw_").or_else(|| name.strip_prefix("asm_")) {
            if name.starts_with("raw_") && self.try_neon_raw_fold(inst, spec, args) {
                return Ok(());
            }
            return self.lower_a64_raw(inst, spec, args);
        }
        if let Some(hex) = name.strip_prefix("ldst_") {
            return self.lower_a64_ldst(inst, hex, args);
        }
        let res = self.f.first_result(inst);
        let crc = match name {
            "crc32b" => Some(AluOp::Crc32b),
            "crc32h" => Some(AluOp::Crc32h),
            "crc32w" => Some(AluOp::Crc32w),
            "crc32x" => Some(AluOp::Crc32x),
            "crc32cb" => Some(AluOp::Crc32cb),
            "crc32ch" => Some(AluOp::Crc32ch),
            "crc32cw" => Some(AluOp::Crc32cw),
            "crc32cx" => Some(AluOp::Crc32cx),
            _ => None,
        };
        let tys: SmallVec<[Type; 4]> = args.iter().map(|&a| self.ty(a)).collect();
        if let Some(op) = DotMmlaOp::from_name(name) {
            if tys[..] != [Type::V128, Type::V128, Type::V128] || self.ty(res) != Type::V128 {
                return unsupported(format!("aarch64 intrinsic {name} with operands {tys:?}"));
            }
            let rd = self.vreg(res);
            let (acc, rn, rm) = if op.is_64bit() {
                (self.low64_src(args[0], inst), self.low64_src(args[1], inst), self.low64_src(args[2], inst))
            } else {
                (self.reg(args[0]), self.reg(args[1]), self.reg(args[2]))
            };
            self.emit(MInst::VecDotMmla { op, rd, acc, rn, rm });
            return Ok(());
        }
        if let Some(op) = crc {
            let wide = matches!(op, AluOp::Crc32x | AluOp::Crc32cx);
            if tys[..] != [Type::I32, if wide { Type::I64 } else { Type::I32 }] {
                return unsupported(format!("aarch64 intrinsic {name} with operands {tys:?}"));
            }
            let rd = self.vreg(res);
            let rn = self.reg(args[0]);
            let rm = self.reg(args[1]);
            self.emit(MInst::AluRRR { op, sz: if wide { Size::X } else { Size::W }, rd, rn, rm });
            return Ok(());
        }
        let Some(op) = CryptoOp::from_name(name) else { return unsupported(format!("aarch64 intrinsic {name}")) };
        if op == CryptoOp::Pmull64 {
            if tys[..] != [Type::I64, Type::I64] {
                return unsupported(format!("aarch64 intrinsic {name} with operands {tys:?}"));
            }
            self.lower_pmull64(inst, args[0], args[1]);
            return Ok(());
        }
        const V: Type = Type::V128;
        use CryptoOp::*;
        let shape: &[Type] = match op {
            Sha256h | Sha256h2 | Sha256su1 | Sha1su0 | Sha512h | Sha512h2 | Sha512su1 | Eor3 | Bcax => &[V, V, V],
            Sha256su0 | Sha1su1 | Aese | Aesd | Sha512su0 | Rax1 | Xar(_) => &[V, V],
            Aesmc | Aesimc => &[V],
            Sha1c | Sha1p | Sha1m => &[V, Type::I32, V],
            Sha1h => &[Type::I32],
            // `pmull64` is lowered above, and makes every `pmull2`.
            Pmull64 | Pmull2 => unreachable!(),
        };
        if tys[..] != *shape {
            return unsupported(format!("aarch64 intrinsic {name} with operands {tys:?}"));
        }
        let rd = self.vreg(res);
        let rs: SmallVec<[Reg; 4]> = args.iter().map(|&a| self.reg(a)).collect();
        // Integer operands travel through the low lane of a vector register.
        let to_fpu = |this: &mut Self, sz: FSize, rn: Reg| {
            let t = this.new_vreg(RegClass::Float);
            this.emit(MInst::MovToFpu { sz, rd: t, rn });
            t
        };
        match op {
            Sha256h | Sha256h2 | Sha256su1 | Sha1su0 | Sha512h | Sha512h2 | Sha512su1 => {
                self.emit(MInst::VecCrypto { op, rd, acc: rs[0], rn: rs[1], rm: rs[2] })
            }
            Sha256su0 | Sha1su1 | Aese | Aesd | Sha512su0 => self.emit(MInst::VecCrypto { op, rd, acc: rs[0], rn: rs[1], rm: rs[1] }),
            Rax1 | Xar(_) => self.emit(MInst::VecCrypto { op, rd, acc: rs[0], rn: rs[0], rm: rs[1] }),
            Eor3 | Bcax => self.emit(MInst::VecCrypto { op, rd, acc: rs[2], rn: rs[0], rm: rs[1] }),
            Aesmc | Aesimc => self.emit(MInst::VecCrypto { op, rd, acc: rs[0], rn: rs[0], rm: rs[0] }),
            Sha1c | Sha1p | Sha1m => {
                let e = to_fpu(self, FSize::S, rs[1]);
                self.emit(MInst::VecCrypto { op, rd, acc: rs[0], rn: e, rm: rs[2] });
            }
            Sha1h => {
                let e = to_fpu(self, FSize::S, rs[0]);
                let t = self.new_vreg(RegClass::Float);
                self.emit(MInst::VecCrypto { op, rd: t, acc: e, rn: e, rm: e });
                self.emit(MInst::MovFromFpu { sz: FSize::S, rd, rn: t });
            }
            Pmull64 | Pmull2 => unreachable!(),
        }
        Ok(())
    }

    /// `v` as a 64-bit lane of a vector that can be read in place: the
    /// vector and the lane, when `v` is an `extractlane.i64x2` whose vector
    /// is in a register here. The extract may have other users: it is not
    /// lowered when all of them read the lane in place.
    fn lane64_in_place(&self, v: Value, user: Inst) -> Option<(Value, u8)> {
        let f = self.f;
        let d = f.value_inst(f.resolve(v))?;
        let InstData::ExtractLane { shape: VecShape::I64x2, lane, arg: w } = *f.inst(d) else { return None };
        if self.c.fused[d.index()] {
            return None;
        }
        let w = f.resolve(w);
        // In another block the extract may be lowered already, with a load
        // of the vector folded into it: that vector is in no register.
        if self.c.inst_block[d.index()] != self.c.inst_block[user.index()] && f.value_inst(w).is_some_and(|dw| self.c.fused[dw.index()]) {
            return None;
        }
        Some((w, lane))
    }

    /// `pmull64(a, b)`: the 128-bit carry-less product of two 64-bit
    /// values. An operand that is a lane of a vector is multiplied where it
    /// is (`pmull` reads the low lanes of its operands, `pmull2` the high
    /// ones) instead of going through a general register and back:
    /// `vmull_p64(vgetq_lane_u64(a, 0), vgetq_lane_u64(k, 0))` is one
    /// `pmull`, `vmull_high_p64(a, k)` one `pmull2`.
    /// The `pmull64` call that computes `v` for `user` alone, in its block:
    /// the call and its two operands.
    pub(super) fn pmull_for(&self, v: Value, user: Inst) -> Option<Pmull> {
        let f = self.f;
        let v = f.resolve(v);
        let d = f.value_inst(v)?;
        if self.c.inst_block[d.index()] != self.c.inst_block[user.index()] || self.c.uses[v.index()] != 1 || self.c.fused[d.index()] {
            return None;
        }
        let InstData::Call { callee, args } = *f.inst(d) else { return None };
        if forge_codegen::legalize::func_id_libcall(callee).is_some() || self.decls.func(callee).name.strip_prefix(crate::A64_INTRINSIC_PREFIX) != Some("pmull64") {
            return None;
        }
        let &[a, b] = f.list(args) else { return None };
        (f.value_type(a) == Type::I64 && f.value_type(b) == Type::I64).then_some((d, [a, b]))
    }

    pub(super) fn lower_pmull64(&mut self, inst: Inst, a: Value, b: Value) {
        let rd = self.vreg(self.f.first_result(inst));
        let lanes = [self.lane64_in_place(a, inst), self.lane64_in_place(b, inst)];
        // The operand in a vector register: the vector of a lane read in
        // place, else the scalar moved to the low lane (`fmov d, x`).
        let low = |this: &mut Self, v: Value, lane: Option<(Value, u8)>| match lane {
            Some((w, lane)) => {
                this.consume(v);
                this.c.uses[w.index()] += 1;
                let rn = this.reg(w);
                if lane == 0 {
                    rn
                } else {
                    // The high lane next to a low one: `mov d, v.d[1]`.
                    let t = this.new_vreg(RegClass::Float);
                    this.emit(MInst::VecDupElem { size: 3, rd: t, rn, lane, scalar: true });
                    t
                }
            }
            None => {
                let rn = this.reg(v);
                let t = this.new_vreg(RegClass::Float);
                this.emit(MInst::MovToFpu { sz: FSize::D, rd: t, rn });
                t
            }
        };
        // A high lane in place: the vector's register.
        let high = |this: &mut Self, v: Value, w: Value| {
            this.consume(v);
            this.c.uses[w.index()] += 1;
            this.reg(w)
        };
        // A scalar in both lanes (`dup v.2d, x`), for `pmull2`.
        let both = |this: &mut Self, v: Value| {
            let rn = this.reg(v);
            let t = this.new_vreg(RegClass::Float);
            this.emit(MInst::VecDupGpr { size: 3, rd: t, rn });
            t
        };
        let (op, rn, rm) = match lanes {
            [Some((wa, 1)), Some((wb, 1))] => {
                let rn = high(self, a, wa);
                (CryptoOp::Pmull2, rn, high(self, b, wb))
            }
            // A high lane and a scalar: one move either way, so the
            // scalar goes where `pmull2` reads it.
            [Some((wa, 1)), None] => {
                let rn = high(self, a, wa);
                (CryptoOp::Pmull2, rn, both(self, b))
            }
            [None, Some((wb, 1))] => {
                let rn = both(self, a);
                (CryptoOp::Pmull2, rn, high(self, b, wb))
            }
            [la, lb] => {
                let rn = low(self, a, la);
                let rm = low(self, b, lb);
                (CryptoOp::Pmull64, rn, rm)
            }
        };
        self.emit(MInst::VecCrypto { op, rd, acc: rn, rn, rm });
    }

    /// Lowers a call. `args` are flattened: an `i128` parameter of `sig`
    /// takes two consecutive (lo, hi) values; same for `i128` results.
    fn lower_call(&mut self, inst: Inst, sig: &Signature, target: Result<RelocTarget, Value>, args: &[Value]) -> R<()> {
        // A variadic call may omit the parameters a signature lists after
        // `...`: only the fixed ones are required (the verifier allows any
        // prefix of the optional ones). Classify just the parameters the
        // flattened arguments cover, and the leftover arguments as
        // anonymous ones of the types the call passes, so a short call
        // neither panics nor reserves slots for arguments it does not pass.
        let fixed = sig.variadic_from.map_or(sig.params.len(), usize::from);
        let (mut nparams, mut nargs) = (0, 0);
        for p in &sig.params {
            let n = if p.ty == Type::I128 { 2 } else { 1 };
            if nargs + n > args.len() {
                break;
            }
            nargs += n;
            nparams += 1;
        }
        if nparams < fixed {
            return Err(CodegenError::Invalid("call arguments do not match the signature".into()));
        }
        let mut passed = sig.clone();
        passed.params.truncate(nparams);
        let extra: SmallVec<[Type; 4]> = args[nargs..].iter().map(|&a| self.ty(a)).collect();
        let abi = classify(&passed, &extra, self.platform)?;
        let tail = self.c.tail_call == Some(inst);
        // A tail call leaves through the epilogue with LR intact.
        self.c.has_calls |= !tail;
        self.c.outgoing_size = self.c.outgoing_size.max(abi.stack_size);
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
        // Stack arguments.
        for &(loc, a, _) in &locs {
            if let ArgLoc::Stack(off) = loc {
                let ty = self.ty(a);
                let rt = if ty.is_int() && self.iconst(a) == Some(0) {
                    self.consume(a);
                    zr()
                } else {
                    self.reg(a)
                };
                self.emit(MInst::Store { op: store_op(ty), rt, mem: AMode::OutArg { off: off as i64 } });
            }
        }
        // Register arguments: compute values first, then move into place.
        let mut moves: SmallVec<[(Reg, Reg, Type); 8]> = SmallVec::new();
        let mut uses = PRegSet::EMPTY;
        for &(loc, a, k) in &locs {
            let ArgLoc::Reg(p) = loc else { continue };
            let ty = self.ty(a);
            let ext = if k < sig.params.len() { sig.params[k].ext } else { ArgExt::None };
            let r = if ty.is_int() && ty.bits() < 32 && ext != ArgExt::None {
                self.ext32(a, ext == ArgExt::Sext)
            } else {
                self.reg(a)
            };
            // A float passed in an integer register (Windows variadic calls).
            let (r, ty) = if !is_fpr(p) && matches!(ty, Type::F16 | Type::F32 | Type::F64) {
                let t = self.new_int();
                self.emit(MInst::MovFromFpu { sz: fsize(ty), rd: t, rn: r });
                (t, Type::I64)
            } else {
                (r, ty)
            };
            moves.push((Reg::preg(p), r, ty));
            uses.insert(p);
        }
        let callee = match target {
            Err(v) => Some(self.reg(v)),
            Ok(_) => None,
        };
        for (p, r, ty) in moves {
            self.emit(copy_inst(ty, p, r));
        }
        let mut defs = PRegSet::EMPTY;
        let rets = self.ret_regs(&abi)?;
        for &p in &rets {
            defs.insert(p);
        }
        if tail {
            let info = self.add_info(CallInfo { uses, ..Default::default() });
            match (target, callee) {
                (Ok(t), _) => self.emit(MInst::TailCall { target: t, info }),
                (Err(_), Some(rn)) => self.emit(MInst::TailCallInd { rn, info }),
                _ => unreachable!(),
            }
            return Ok(());
        }
        let info = self.add_info(CallInfo { uses, defs, clobbers: caller_saved(self.x18) });
        match (target, callee) {
            (Ok(t), _) => self.emit(MInst::Call { target: t, info }),
            (Err(_), Some(rn)) => self.emit(MInst::CallInd { rn, info }),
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

    /// The stack slot `addr` points into, when an access of `size` bytes
    /// there keeps its alignment.
    fn slot_place(&self, addr: Value, size: u32) -> Option<(u32, i32)> {
        let Some(&InstData::StackAddr { slot, offset }) = self.f.value_inst_data(addr) else { return None };
        (offset >= 0 && offset % size as i32 == 0).then_some((slot.0, offset))
    }

    /// The base of `n` bytes accessed by pairs of Q registers: an address
    /// the pairs reach directly, or a register.
    fn pair_base(&mut self, addr: Value, n: i64, user: Inst) -> AMode {
        // Q pairs in a slot place it at a multiple of 16 (`layout_frame`).
        // A slot stays a slot even in a large frame: the emitter addresses
        // it from sp or x29, or from x16/x17 when out of their reach (one
        // `add`, as a register base would take, but no allocatable
        // register and none at all within reach).
        if let Some((slot, off)) = self.slot_place(addr, 16) {
            self.consume(addr);
            return AMode::Slot { slot, off: off.into() };
        }
        if let Some(d) = self.fusable(addr, user)
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
        {
            for (x, y) in [(args[0], args[1]), (args[1], args[0])] {
                if let Some(c) = self.iconst(y)
                    && let c = c as i64
                    && c % 16 == 0
                    && c >= -1024
                    && c <= 1024 - n
                    && !matches!(self.f.value_inst_data(x), Some(InstData::StackAddr { .. }))
                {
                    self.fuse(d);
                    self.consume(y);
                    return AMode::RegOff { rn: self.reg(x), off: c };
                }
            }
        }
        AMode::RegOff { rn: self.reg(addr), off: 0 }
    }

    fn lower_memop(&mut self, inst: Inst, kind: MemOpKind, args: [Value; 3]) -> R<()> {
        let [dst, src, len] = args;
        let limit = match kind {
            MemOpKind::Move => 16,
            MemOpKind::Copy => 384,
            // Copying a medium record inline avoids call clobbers and the
            // resulting spills. Keep the smaller limit for other operations.
            _ => 192,
        };
        if let Some(n) = self.iconst(len)
            && n <= limit
        {
            self.consume(len);
            if n == 0 {
                // Still evaluate nothing: memcpy of 0 bytes is a no-op.
                self.consume(dst);
                self.consume(src);
                return Ok(());
            }
            let at = |m, o| match m {
                AMode::Slot { slot, off } => AMode::Slot { slot, off: off + o },
                AMode::RegOff { rn, off } => AMode::RegOff { rn, off: off + o },
                _ => unreachable!(),
            };
            if kind == MemOpKind::Set && self.iconst(src).is_some_and(|b| b & 0xff == 0) && self.vector_zero_fill(inst, n) {
                // Zeroes: 32 bytes per `stp q` of one zeroed vector register
                // (16 per `stp xzr, xzr`); the tail is one or two
                // overlapping 16-byte stores. The fills of a block share
                // the register (`reuse_consts`).
                self.consume(src);
                let d = self.pair_base(dst, n as i64, inst);
                let z = self.new_vreg(RegClass::Vector);
                self.mark_fresh(z);
                self.emit(MInst::VecLoadConst { rd: z, bits: [0, 0] });
                let n = n as i64;
                let mut off = 0i64;
                while n - off >= 32 {
                    self.emit(MInst::StorePair { op: StoreOp::Q128, rt1: z, rt2: z, mem: at(d, off) });
                    off += 32;
                }
                let mut rem = n - off;
                if rem > 16 {
                    self.emit(MInst::Store { op: StoreOp::Q128, rt: z, mem: at(d, off) });
                    rem -= 16;
                }
                // Up to 8 bytes left: one `str xzr`, whose offset (a
                // multiple of 8 when `n` is) is scaled where a `str q`'s
                // is not.
                if rem > 8 {
                    self.emit(MInst::Store { op: StoreOp::Q128, rt: z, mem: at(d, n - 16) });
                } else if rem > 0 {
                    self.emit(MInst::Store { op: StoreOp::X64, rt: zr(), mem: at(d, n - 8) });
                }
                return Ok(());
            }
            if kind == MemOpKind::Copy && n >= 32 {
                // 32 bytes per load/store pair of vector registers (16 with
                // x16/x17); the tail is one or two overlapping 16-byte copies.
                let d = self.pair_base(dst, n as i64, inst);
                let s = self.pair_base(src, n as i64, inst);
                let n = n as i64;
                let mut off = 0i64;
                while n - off >= 32 {
                    let (a, b) = (self.new_vreg(RegClass::Vector), self.new_vreg(RegClass::Vector));
                    self.emit(MInst::LoadPair { op: LoadOp::Q128, rd1: a, rd2: b, mem: at(s, off) });
                    self.emit(MInst::StorePair { op: StoreOp::Q128, rt1: a, rt2: b, mem: at(d, off) });
                    off += 32;
                }
                let mut rem = n - off;
                // (offset, 16 or 8 bytes): up to 8 bytes left are one
                // `ldr x`/`str x`, whose offsets (multiples of 8 when `n`
                // is) are scaled where those of a `ldr q` are not.
                let mut tail: SmallVec<[(i64, bool); 2]> = SmallVec::new();
                if rem > 16 {
                    tail.push((off, true));
                    rem -= 16;
                }
                if rem > 8 {
                    tail.push((n - 16, true));
                } else if rem > 0 {
                    tail.push((n - 8, false));
                }
                for (o, q) in tail {
                    if q {
                        let a = self.new_vreg(RegClass::Vector);
                        self.emit(MInst::Load { op: LoadOp::Q128, rd: a, mem: at(s, o) });
                        self.emit(MInst::Store { op: StoreOp::Q128, rt: a, mem: at(d, o) });
                    } else {
                        let a = self.new_vreg(RegClass::Int);
                        self.emit(MInst::Load { op: LoadOp::X64, rd: a, mem: at(s, o) });
                        self.emit(MInst::Store { op: StoreOp::X64, rt: a, mem: at(d, o) });
                    }
                }
                return Ok(());
            }
            // A copy uses both scratch registers for its data, and has none
            // left for a far address. The frame is laid out after
            // allocation: estimate it from the slots.
            let frame: u64 = self.f.slots.iter().map(|s| u64::from(s.size)).sum();
            let slots = kind != MemOpKind::Move && frame <= 384;
            let size = if n >= 8 { 8 } else { 1 << n.ilog2() };
            let place = |this: &mut Self, addr| match this.slot_place(addr, size) {
                Some((slot, off)) if slots && this.f.slots[slot as usize].align >= size => {
                    this.consume(addr);
                    Place::Slot { slot, off }
                }
                _ => Place::Reg(this.reg(addr)),
            };
            let d = place(self, dst);
            let (mk, s) = match kind {
                MemOpKind::Copy => (MemKind::Copy, place(self, src)),
                MemOpKind::Move => (MemKind::Move, place(self, src)),
                MemOpKind::Set => {
                    let s = if let Some(byte) = self.iconst(src) {
                        self.consume(src);
                        let pat = (byte & 0xff).wrapping_mul(0x0101_0101_0101_0101);
                        if pat == 0 { zr() } else { self.load_const(Size::X, pat) }
                    } else {
                        let b = self.ext32(src, false);
                        let k = self.load_const(Size::X, 0x0101_0101_0101_0101);
                        let t = self.new_int();
                        self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::X, rd: t, rn: b, rm: k, ra: zr() });
                        t
                    };
                    (MemKind::Set, Place::Reg(s))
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
        self.emit(MInst::Mov { rd: xr(0), rm: d });
        self.emit(MInst::Mov { rd: xr(1), rm: s });
        self.emit(MInst::Mov { rd: xr(2), rm: l });
        self.c.has_calls = true;
        let uses = PRegSet::EMPTY.with(x(0)).with(x(1)).with(x(2));
        let info = self.add_info(CallInfo { uses, defs: PRegSet::EMPTY.with(x(0)), clobbers: caller_saved(self.x18) });
        self.emit(MInst::Call { target: RelocTarget::LibCall(lc), info });
        Ok(())
    }

    /// Whether an inline fill of `n` zero bytes stores a zeroed vector
    /// register (`movi`, then `stp q` / `str q`) instead of `xzr` pairs.
    /// With its `movi`, that takes fewer instructions from 64 bytes and at
    /// 41-47 and 57-63 (where the `xzr` tail takes two stores), and as many
    /// at the other sizes from 32 (32: `movi` + `stp q` against two `stp
    /// xzr`): there only when another zero fill of the block, with no call
    /// between, can share the register (`reuse_consts`).
    fn vector_zero_fill(&mut self, inst: Inst, n: u64) -> bool {
        if n >= 64 || (n > 32 && n % 16 > 8) {
            return true;
        }
        if n < 32 {
            return false;
        }
        if self.c.zf_block != self.cur_block {
            self.c.zf_block = self.cur_block;
            let mut shared = std::mem::take(&mut self.c.zf_shared);
            shared.clear();
            self.zero_fill_sharing(&mut shared);
            shared.sort_unstable();
            self.c.zf_shared = shared;
        }
        self.c.zf_shared.binary_search(&inst).is_ok()
    }

    /// The zero fills of the current block that another zero fill can
    /// share a zeroed vector register with: a neighbor fill with no call
    /// (or other instruction that clears `reuse_consts`'s cache) between.
    /// One pass over the block.
    fn zero_fill_sharing(&self, out: &mut Vec<Inst>) {
        let insts = self.f.block_insts(Block::new(self.cur_block as usize));
        // A fill that shares the register (Some(Some(i))), a barrier
        // (Some(None)), or neither (None).
        let probe = |i: Inst| -> Option<Option<Inst>> {
            match *self.f.inst(i) {
                InstData::MemOp { kind, args: [_, src, len] } => {
                    let limit = match kind {
                        MemOpKind::Move => 16,
                        MemOpKind::Copy => 384,
                        _ => 192,
                    };
                    match self.iconst(len).filter(|&l| l <= limit) {
                        None => Some(None),
                        Some(l) => (kind == MemOpKind::Set
                            && l >= 32
                            && self.iconst(src).is_some_and(|b| b & 0xff == 0))
                        .then_some(Some(i)),
                    }
                }
                InstData::TlsAddr { .. } => Some(None),
                ref d if d.is_call() => Some(None),
                _ => None,
            }
        };
        // Consecutive fills with no barrier between share with each other.
        let mut prev: Option<Inst> = None;
        let mut prev_added = false;
        for &i in insts {
            match probe(i) {
                None => {}
                Some(None) => prev = None,
                Some(Some(f)) => {
                    if let Some(p) = prev {
                        if !prev_added {
                            out.push(p);
                        }
                        out.push(f);
                        prev_added = true;
                    } else {
                        prev_added = false;
                    }
                    prev = Some(f);
                }
            }
        }
    }

    /// `r` is a constant that `reuse_consts` may share within its block.
    pub(super) fn mark_fresh(&mut self, r: Reg) {
        let k = r.as_vreg().unwrap().0 as usize;
        if self.c.fresh_const.len() <= k {
            self.c.fresh_const.resize(k + 1, false);
        }
        self.c.fresh_const[k] = true;
    }
}

pub(super) fn fsize(ty: Type) -> FSize {
    if ty == Type::F16 { FSize::H } else if ty == Type::F32 { FSize::S } else { FSize::D }
}

/// The flag-setting immediate operation for `a + k` (`add`) or `a - k` on
/// `bits`-bit values (32 or 64) and its immediate: `adds`/`subs` of `k`, or
/// the opposite operation of `-k` when only that one fits (`x + (-1)`, a
/// `checked_sub(1)` written as an add: `subs x, #1`, not `mov #-1; adds`).
///
/// For `k` neither 0 nor `2^(bits-1)`, `adds rn, #k` and `subs rn, #m` with
/// `m = 2^bits - k` leave the same result and the same NZCV. `subs` is
/// `AddWithCarry(rn, NOT(m), 1)` and `NOT(m) = k - 1`, so both compute the
/// unsigned sum `UInt(rn) + k` (same result, N, Z and C) and the signed sum
/// `SInt(rn) + SInt(k)` (`SInt(k - 1) + 1 = SInt(k)` unless `k = 2^(bits-1)`:
/// same V). The same holds with the roles swapped (`subs rn, #k` against
/// `adds rn, #m`), so the overflow condition of the operation (C for the
/// unsigned ones, V for the signed ones) does not change.
pub(super) fn overflow_imm(add: bool, k: u64, bits: u32) -> Option<(AluOp, (u16, bool))> {
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let k = k & mask;
    if let Some(i) = imm12(k) {
        return Some((if add { AluOp::Adds } else { AluOp::Subs }, i));
    }
    if !matches!(bits, 32 | 64) || k == 0 || k == 1u64 << (bits - 1) {
        return None;
    }
    imm12(k.wrapping_neg() & mask).map(|i| (if add { AluOp::Subs } else { AluOp::Adds }, i))
}

use forge_codegen::LibCall;
