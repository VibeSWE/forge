//! Inline `asm!` blocks: operands in fixed registers around the code, like a call without the call.

use super::*;
use crate::asm::{AsmArg, parse};

impl Lower<'_> {
    pub(super) fn lower_asm(&mut self, inst: Inst, desc: &str, args: &[Value]) -> R<()> {
        let f = self.f;
        let Some(mut d) = parse(desc) else {
            return Err(CodegenError::Invalid(format!("malformed inline assembly descriptor {desc}")));
        };
        if d.args.len() != args.len() || d.rets.len() != f.inst_results(inst).count() {
            return Err(CodegenError::Invalid(format!("inline assembly {desc}: operand count")));
        }
        if self.c.avx {
            crate::asm::vex_packed_f64(&mut d);
        }
        let mut uses = PRegSet::EMPTY;
        let mut moves: SmallVec<[(Reg, Reg, Type); 8]> = SmallVec::new();
        let mut syms: SmallVec<[Option<(RelocTarget, i32)>; 8]> = SmallVec::new();
        let mut r11_slot = None;
        let mut r11_in = None;
        let mut xmm15_slot = None;
        let mut xmm15_in = None;
        let mut scratch_regs = PRegSet::EMPTY;
        for (&a, spec) in args.iter().zip(&d.args) {
            match *spec {
                AsmArg::Sym => {
                    let Some(&InstData::SymbolAddr { sym, offset }) = f.value_inst_data(f.resolve(a)) else {
                        return unsupported("inline assembly symbol operand that is not a symbol address");
                    };
                    let (target, _) = self.symbol_target(sym)?;
                    self.consume(a);
                    syms.push(Some((target, offset)));
                }
                AsmArg::TlsSym => {
                    let Some(&InstData::TlsAddr { data }) = f.value_inst_data(f.resolve(a)) else {
                        return unsupported("inline assembly TLS operand that is not a TLS address");
                    };
                    if self.c.tls.is_none() || self.decls.data(data).kind != DataKind::ThreadLocal {
                        return unsupported("local-exec inline assembly TLS relocation outside ELF");
                    }
                    self.consume(a);
                    syms.push(Some((RelocTarget::Data(data), 0)));
                }
                AsmArg::Reg(ty, p) => {
                    if self.ty(a) != ty {
                        return Err(CodegenError::Invalid(format!("inline assembly {desc}: operand type {}", self.ty(a))));
                    }
                    let r = self.reg(a);
                    if p == R11 {
                        let slot = *r11_slot.get_or_insert_with(|| self.scratch_slot(8, 8));
                        self.emit(MInst::Store { op: store_op(ty), rs: r, mem: AMode::Slot { slot, off: 0 } });
                        r11_in = Some((slot, ty));
                        scratch_regs.insert(R11);
                    } else if p == XMM15 {
                        let slot = *xmm15_slot.get_or_insert_with(|| self.scratch_slot(16, 16));
                        self.emit(MInst::Store { op: store_op(ty), rs: r, mem: AMode::Slot { slot, off: 0 } });
                        xmm15_in = Some((slot, ty));
                        scratch_regs.insert(XMM15);
                    } else {
                        moves.push((Reg::preg(p), r, ty));
                        uses.insert(p);
                    }
                    syms.push(None);
                }
            }
        }
        let relocs = d
            .relocs
            .iter()
            .map(|r| {
                let (target, offset) = syms[r.arg].expect("parse checks relocation operands");
                forge_codegen::Reloc { offset: r.offset, kind: r.kind, target, addend: r.addend + i64::from(offset) }
            })
            .collect();
        for (p, r, ty) in moves {
            self.emit(copy_inst(ty, p, r));
        }
        let mut defs = PRegSet::EMPTY;
        let mut r11_out = None;
        let mut xmm15_out = None;
        let mut out_loads: SmallVec<[(Value, u32, Type); 2]> = SmallVec::new();
        for (r, &(ty, p)) in f.inst_results(inst).zip(&d.rets) {
            if p == R11 {
                scratch_regs.insert(R11);
                if self.c.uses[r.index()] > 0 {
                    let slot = *r11_slot.get_or_insert_with(|| self.scratch_slot(8, 8));
                    r11_out = Some((slot, ty));
                    out_loads.push((r, slot, ty));
                }
            } else if p == XMM15 {
                scratch_regs.insert(XMM15);
                if self.c.uses[r.index()] > 0 {
                    let slot = *xmm15_slot.get_or_insert_with(|| self.scratch_slot(16, 16));
                    xmm15_out = Some((slot, ty));
                    out_loads.push((r, slot, ty));
                }
            } else {
                defs.insert(p);
            }
        }
        // The frontend omits xmm16..31 clobbers (`Clobber::UpperVec`), so
        // treat every inline asm block as clobbering the upper vector bank.
        let clobbers = d.clobbers.union(defs).union(crate::upper::regs());
        self.c.asm_regs = self.c.asm_regs.union(clobbers).union(uses).union(scratch_regs);
        self.c.has_calls |= d.stack;
        self.c.asm_stack |= d.stack;
        let info = self.add_info(CallInfo { uses, defs, clobbers, vararg_xmm: None, nounwind: true, keeps_ymm: false, returns_ymm: false, got: false });
        let idx = self.c.asm.len() as u32;
        self.c.asm.push(AsmBlob { code: d.code, align: d.align, relocs, r11_in, r11_out, xmm15_in, xmm15_out });
        self.emit(MInst::Asm { idx, info });
        for (r, &(ty, p)) in f.inst_results(inst).zip(&d.rets) {
            if p == R11 || p == XMM15 || self.c.uses[r.index()] == 0 {
                continue;
            }
            let rd = self.vreg(r);
            self.emit(copy_inst(ty, rd, Reg::preg(p)));
        }
        for (r, slot, ty) in out_loads {
            let rd = self.vreg(r);
            self.emit(MInst::Load { op: load_op(ty), rd, mem: AMode::Slot { slot, off: 0 } });
        }
        Ok(())
    }
}
