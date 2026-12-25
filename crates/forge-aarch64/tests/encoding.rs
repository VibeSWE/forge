//! Compares our encoder against the system assembler (`cc -c -x assembler`,
//! i.e. LLVM's integrated assembler) instruction by instruction.

use std::io::Write;
use std::process::{Command, Stdio};

use forge_aarch64::encode::*;
use forge_aarch64::inst::*;
use object::{Object, ObjectSection};

fn assemble(asm: &str) -> Option<Vec<u32>> {
    assemble_for("arm64-apple-darwin", asm)
}

fn assemble_for(triple: &str, asm: &str) -> Option<Vec<u32>> {
    let compiler = if cfg!(target_os = "macos") { "cc" } else { "clang" };
    let mut child = match Command::new(compiler)
        .args(["-target", triple, "-c", "-x", "assembler", "-march=armv8.2-a+lse+dotprod", "-", "-o", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => panic!("cannot run {compiler}: {e}"),
    };
    // Drain diagnostics even if the assembler rejects a large input.
    let mut stdin = child.stdin.take().unwrap();
    let out = std::thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(asm.as_bytes()));
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{triple} assembler failed:\n{}", String::from_utf8_lossy(&out.stderr));
        writer.join().unwrap().unwrap();
        out
    });
    let file = object::File::parse(out.stdout.as_slice()).unwrap();
    let text = file.section_by_name(if triple.contains("darwin") { "__text" } else { ".text" }).unwrap();
    let bytes = text.data().unwrap();
    Some(bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn cases() -> Vec<(String, Vec<u32>)> {
    use AluOp::*;
    let mut v: Vec<(String, Vec<u32>)> = Vec::new();
    let mut c = |asm: &str, w: u32| v.push((asm.to_string(), vec![w]));
    c("ldr x7, .+8", enc_ldr_int_literal(Size::X, 7, 8));
    c("ldr w3, .-4", enc_ldr_int_literal(Size::W, 3, -4));
    // add/sub/logical register
    c("add x1, x2, x3", enc_alu_rrr(Add, Size::X, 1, 2, 3));
    c("add w1, w2, w3", enc_alu_rrr(Add, Size::W, 1, 2, 3));
    c("sub x9, x10, x28", enc_alu_rrr(Sub, Size::X, 9, 10, 28));
    c("subs xzr, x0, x1", enc_alu_rrr(Subs, Size::X, 31, 0, 1));
    c("adds w5, w6, w7", enc_alu_rrr(Adds, Size::W, 5, 6, 7));
    c("and x1, x2, x3", enc_alu_rrr(And, Size::X, 1, 2, 3));
    c("orr w1, wzr, w3", enc_alu_rrr(Orr, Size::W, 1, 31, 3));
    c("eor x1, x2, x3", enc_alu_rrr(Eor, Size::X, 1, 2, 3));
    c("ands x1, x2, x3", enc_alu_rrr(Ands, Size::X, 1, 2, 3));
    c("bic x1, x2, x3", enc_alu_rrr(Bic, Size::X, 1, 2, 3));
    c("orn w1, wzr, w3", enc_alu_rrr(Orn, Size::W, 1, 31, 3));
    c("eon x1, x2, x3", enc_alu_rrr(Eon, Size::X, 1, 2, 3));
    c("bics x1, x2, x3", enc_alu_rrr(Bics, Size::X, 1, 2, 3));
    c("bics w1, w2, w3", enc_alu_rrr(Bics, Size::W, 1, 2, 3));
    c("udiv x1, x2, x3", enc_alu_rrr(Udiv, Size::X, 1, 2, 3));
    c("sdiv w1, w2, w3", enc_alu_rrr(Sdiv, Size::W, 1, 2, 3));
    c("lsl x1, x2, x3", enc_alu_rrr(Lslv, Size::X, 1, 2, 3));
    c("lsr w1, w2, w3", enc_alu_rrr(Lsrv, Size::W, 1, 2, 3));
    c("asr x1, x2, x3", enc_alu_rrr(Asrv, Size::X, 1, 2, 3));
    c("ror w1, w2, w3", enc_alu_rrr(Rorv, Size::W, 1, 2, 3));
    c("smulh x1, x2, x3", enc_alu_rrr(Smulh, Size::X, 1, 2, 3));
    c("umulh x1, x2, x3", enc_alu_rrr(Umulh, Size::X, 1, 2, 3));
    c("adc x1, x2, x3", enc_alu_rrr(Adc, Size::X, 1, 2, 3));
    c("adc w1, w2, w3", enc_alu_rrr(Adc, Size::W, 1, 2, 3));
    c("sbc x9, x10, xzr", enc_alu_rrr(Sbc, Size::X, 9, 10, 31));
    c("sbc w1, wzr, w30", enc_alu_rrr(Sbc, Size::W, 1, 31, 30));
    // shifted
    c("add x1, x2, x3, lsl #5", enc_alu_rrr_shift(Add, Size::X, 1, 2, 3, ShiftOp::Lsl, 5));
    c("sub w1, w2, w3, lsr #31", enc_alu_rrr_shift(Sub, Size::W, 1, 2, 3, ShiftOp::Lsr, 31));
    c("subs xzr, x2, x3, asr #63", enc_alu_rrr_shift(Subs, Size::X, 31, 2, 3, ShiftOp::Asr, 63));
    c("orr x1, x2, x3, ror #7", enc_alu_rrr_shift(Orr, Size::X, 1, 2, 3, ShiftOp::Ror, 7));
    c("bic w1, w2, w3, lsl #2", enc_alu_rrr_shift(Bic, Size::W, 1, 2, 3, ShiftOp::Lsl, 2));
    c("bics xzr, x2, x3, lsl #4", enc_alu_rrr_shift(Bics, Size::X, 31, 2, 3, ShiftOp::Lsl, 4));
    c("bics wzr, w2, w3, lsr #7", enc_alu_rrr_shift(Bics, Size::W, 31, 2, 3, ShiftOp::Lsr, 7));
    c("bics x1, x2, x3, asr #63", enc_alu_rrr_shift(Bics, Size::X, 1, 2, 3, ShiftOp::Asr, 63));
    c("bics w1, w2, w3, ror #13", enc_alu_rrr_shift(Bics, Size::W, 1, 2, 3, ShiftOp::Ror, 13));
    // extended
    c("add x1, x2, w3, sxtw", enc_alu_rrr_ext(Add, Size::X, 1, 2, 3, ExtOp::Sxtw, 0));
    c("add x1, x2, w3, uxtw #2", enc_alu_rrr_ext(Add, Size::X, 1, 2, 3, ExtOp::Uxtw, 2));
    c("subs wzr, w2, w3, uxtb", enc_alu_rrr_ext(Subs, Size::W, 31, 2, 3, ExtOp::Uxtb, 0));
    c("subs xzr, x2, w3, sxtw", enc_alu_rrr_ext(Subs, Size::X, 31, 2, 3, ExtOp::Sxtw, 0));
    c("subs wzr, w2, w3, sxth", enc_alu_rrr_ext(Subs, Size::W, 31, 2, 3, ExtOp::Sxth, 0));
    c("add sp, sp, x16, uxtx", enc_alu_rrr_ext(Add, Size::X, 31, 31, 16, ExtOp::Uxtx, 0));
    // immediates
    c("add x1, x2, #4095", enc_alu_imm12(Add, Size::X, 1, 2, 4095, false));
    c("sub sp, sp, #1, lsl #12", enc_alu_imm12(Sub, Size::X, 31, 31, 1, true));
    c("add x29, sp, #32", enc_alu_imm12(Add, Size::X, 29, 31, 32, false));
    c("subs wzr, w3, #12", enc_alu_imm12(Subs, Size::W, 31, 3, 12, false));
    c("adds xzr, x3, #1", enc_alu_imm12(Adds, Size::X, 31, 3, 1, false));
    for (imm, w) in [(0xffu64, 32u32), (0xff00, 32), (0x5555555555555555, 64), (0xfffffffffffffff0, 64), (0x8000000000000000, 64), (1 << 8, 32), (0x0f0f0f0f, 32), (0x7fffffff, 32), (0xffff_0000_0000_ffff, 64)] {
        let bits = logical_imm(imm, w).unwrap_or_else(|| panic!("{imm:#x} not encodable"));
        let r = if w == 64 { "x" } else { "w" };
        c(&format!("and {r}1, {r}2, #{imm:#x}"), enc_logic_imm(And, Size::from_bits(w), 1, 2, bits));
        c(&format!("orr {r}1, {r}zr, #{imm:#x}"), enc_logic_imm(Orr, Size::from_bits(w), 1, 31, bits));
        c(&format!("eor {r}1, {r}2, #{imm:#x}"), enc_logic_imm(Eor, Size::from_bits(w), 1, 2, bits));
        c(&format!("tst {r}2, #{imm:#x}"), enc_logic_imm(Ands, Size::from_bits(w), 31, 2, bits));
    }
    c("and sp, x16, #0xffffffffffffffc0", enc_logic_imm(And, Size::X, 31, 16, logical_imm(!63, 64).unwrap()));
    assert!(logical_imm(0, 64).is_none() && logical_imm(u64::MAX, 64).is_none() && logical_imm(0x1234, 64).is_none());
    // 3-source
    c("madd x1, x2, x3, x4", enc_alu3(Alu3Op::Madd, Size::X, 1, 2, 3, 4));
    c("mul w1, w2, w3", enc_alu3(Alu3Op::Madd, Size::W, 1, 2, 3, 31));
    c("msub x1, x2, x3, x4", enc_alu3(Alu3Op::Msub, Size::X, 1, 2, 3, 4));
    c("smull x1, w2, w3", enc_alu3(Alu3Op::Smaddl, Size::X, 1, 2, 3, 31));
    c("umull x1, w2, w3", enc_alu3(Alu3Op::Umaddl, Size::X, 1, 2, 3, 31));
    // bit ops
    c("rbit x1, x2", enc_bit(BitOp::Rbit, Size::X, 1, 2));
    c("rbit w1, w2", enc_bit(BitOp::Rbit, Size::W, 1, 2));
    c("rev16 w1, w2", enc_bit(BitOp::Rev16, Size::W, 1, 2));
    c("rev w1, w2", enc_bit(BitOp::Rev, Size::W, 1, 2));
    c("rev x1, x2", enc_bit(BitOp::Rev, Size::X, 1, 2));
    c("clz x1, x2", enc_bit(BitOp::Clz, Size::X, 1, 2));
    c("clz w1, w2", enc_bit(BitOp::Clz, Size::W, 1, 2));
    c("cls x1, x2", enc_bit(BitOp::Cls, Size::X, 1, 2));
    // bitfield
    c("sxtb w1, w2", enc_bfm(true, Size::W, 1, 2, 0, 7));
    c("sxth x1, w2", enc_bfm(true, Size::X, 1, 2, 0, 15));
    c("sxtw x1, w2", enc_bfm(true, Size::X, 1, 2, 0, 31));
    c("uxtb w1, w2", enc_bfm(false, Size::W, 1, 2, 0, 7));
    c("uxth w1, w2", enc_bfm(false, Size::W, 1, 2, 0, 15));
    c("lsl x1, x2, #3", enc_bfm(false, Size::X, 1, 2, 61, 60));
    c("lsl w1, w2, #31", enc_bfm(false, Size::W, 1, 2, 1, 0));
    c("lsr x1, x2, #32", enc_bfm(false, Size::X, 1, 2, 32, 63));
    c("asr w1, w2, #5", enc_bfm(true, Size::W, 1, 2, 5, 31));
    c("ubfx w1, w2, #3, #5", enc_bfm(false, Size::W, 1, 2, 3, 7));
    c("sbfx w1, w2, #3, #5", enc_bfm(true, Size::W, 1, 2, 3, 7));
    c("ror x1, x2, #13", enc_extr(Size::X, 1, 2, 2, 13));
    c("ror w1, w2, #13", enc_extr(Size::W, 1, 2, 2, 13));
    // move wide
    c("movz x1, #0x1234, lsl #16", enc_movwide(2, Size::X, 1, 0x1234, 1));
    c("movn w1, #0x0", enc_movwide(0, Size::W, 1, 0, 0));
    c("movk x1, #0xbeef, lsl #48", enc_movwide(3, Size::X, 1, 0xbeef, 3));
    // csel
    c("csel x1, x2, x3, lt", enc_csel(CselOp::Csel, Size::X, Cond::Lt, 1, 2, 3));
    c("cset w1, eq", enc_csel(CselOp::Csinc, Size::W, Cond::Ne, 1, 31, 31));
    c("csetm x1, hi", enc_csel(CselOp::Csinv, Size::X, Cond::Ls, 1, 31, 31));
    c("csneg w1, w2, w3, ge", enc_csel(CselOp::Csneg, Size::W, Cond::Ge, 1, 2, 3));
    c("ccmp x1, x2, #4, ne", enc_ccmp(Size::X, 1, 2, 4, Cond::Ne));
    c("ccmp x1, #5, #4, eq", enc_ccmp_imm(Size::X, 1, 5, 4, Cond::Eq));
    c("ccmp w1, #31, #8, lt", enc_ccmp_imm(Size::W, 1, 31, 8, Cond::Lt));
    c("ccmn x1, #1, #4, ne", enc_ccmn_imm(Size::X, 1, 1, 4, Cond::Ne));
    c("ccmn w2, #31, #2, hs", enc_ccmn_imm(Size::W, 2, 31, 2, Cond::Hs));
    c("ccmn x3, #17, #8, gt", enc_ccmn_imm(Size::X, 3, 17, 8, Cond::Gt));
    c("fccmp s1, s2, #4, eq", enc_fccmp(FSize::S, 1, 2, 4, Cond::Eq));
    c("fccmp d3, d4, #8, mi", enc_fccmp(FSize::D, 3, 4, 8, Cond::Mi));
    c("fccmp d0, d1, #0, ne", enc_fccmp(FSize::D, 0, 1, 0, Cond::Ne));
    c("fccmp s5, s6, #1, vc", enc_fccmp(FSize::S, 5, 6, 1, Cond::Vc));
    // loads / stores
    c("ldr x1, [x2, #8]", enc_ldst_uimm(ldst_base_load(LoadOp::X64), 1, 2, 1));
    c("ldr w1, [sp, #4092]", enc_ldst_uimm(ldst_base_load(LoadOp::U32), 1, 31, 1023));
    c("ldrb w1, [x2, #4095]", enc_ldst_uimm(ldst_base_load(LoadOp::U8), 1, 2, 4095));
    c("ldrsb x1, [x2]", enc_ldst_uimm(ldst_base_load(LoadOp::S8X), 1, 2, 0));
    c("ldrsb w1, [x2]", enc_ldst_uimm(ldst_base_load(LoadOp::S8W), 1, 2, 0));
    c("ldrh w1, [x2, #2]", enc_ldst_uimm(ldst_base_load(LoadOp::U16), 1, 2, 1));
    c("ldrsh x1, [x2, #2]", enc_ldst_uimm(ldst_base_load(LoadOp::S16X), 1, 2, 1));
    c("ldrsh w1, [x2, #2]", enc_ldst_uimm(ldst_base_load(LoadOp::S16W), 1, 2, 1));
    c("ldrsw x1, [x2, #4]", enc_ldst_uimm(ldst_base_load(LoadOp::S32), 1, 2, 1));
    c("ldr s1, [x2, #4]", enc_ldst_uimm(ldst_base_load(LoadOp::F32), 1, 2, 1));
    c("ldr d1, [x2, #8]", enc_ldst_uimm(ldst_base_load(LoadOp::F64), 1, 2, 1));
    c("str x1, [sp, #16]", enc_ldst_uimm(ldst_base_store(StoreOp::X64), 1, 31, 2));
    c("strb wzr, [x2]", enc_ldst_uimm(ldst_base_store(StoreOp::B8), 31, 2, 0));
    c("strh w1, [x2, #6]", enc_ldst_uimm(ldst_base_store(StoreOp::H16), 1, 2, 3));
    c("str w1, [x2, #8]", enc_ldst_uimm(ldst_base_store(StoreOp::W32), 1, 2, 2));
    c("str s1, [x2, #8]", enc_ldst_uimm(ldst_base_store(StoreOp::F32), 1, 2, 2));
    c("str d1, [x2, #8]", enc_ldst_uimm(ldst_base_store(StoreOp::F64), 1, 2, 1));
    c("ldur x1, [x2, #-8]", enc_ldst_simm9(ldst_base_load(LoadOp::X64), 1, 2, -8));
    c("ldur w1, [x2, #3]", enc_ldst_simm9(ldst_base_load(LoadOp::U32), 1, 2, 3));
    c("stur d1, [x2, #-256]", enc_ldst_simm9(ldst_base_store(StoreOp::F64), 1, 2, -256));
    c("ldursh w1, [x2, #255]", enc_ldst_simm9(ldst_base_load(LoadOp::S16W), 1, 2, 255));
    c("ldr x1, [x2, x3]", enc_ldst_reg(ldst_base_load(LoadOp::X64), 1, 2, 3, 3, false));
    c("ldr x1, [x2, x3, lsl #3]", enc_ldst_reg(ldst_base_load(LoadOp::X64), 1, 2, 3, 3, true));
    c("ldrsw x17, [x16, x9, lsl #2]", enc_ldst_reg(ldst_base_load(LoadOp::S32), 17, 16, 9, 3, true));
    c("ldrb w1, [x2, w3, sxtw]", enc_ldst_reg(ldst_base_load(LoadOp::U8), 1, 2, 3, 6, false));
    c("str w1, [x2, w3, uxtw #2]", enc_ldst_reg(ldst_base_store(StoreOp::W32), 1, 2, 3, 2, true));
    c("str d1, [sp, x17]", enc_ldst_reg(ldst_base_store(StoreOp::F64), 1, 31, 17, 3, false));
    c("stp x29, x30, [sp, #-16]!", enc_ldp_stp(false, false, 3, 29, 30, 31, -16));
    c("stp x20, x19, [sp, #-48]!", enc_ldp_stp(false, false, 3, 20, 19, 31, -48));
    c("stp x29, x30, [sp, #32]", enc_ldp_stp(false, false, 2, 29, 30, 31, 32));
    c("ldp x29, x30, [sp], #16", enc_ldp_stp(true, false, 1, 29, 30, 31, 16));
    c("ldp d9, d8, [sp, #16]", enc_ldp_stp(true, true, 2, 9, 8, 31, 16));
    c("stp d9, d8, [sp, #-32]!", enc_ldp_stp(false, true, 3, 9, 8, 31, -32));
    c("ldp x16, x17, [x1, #112]", enc_ldp_stp(true, false, 2, 16, 17, 1, 112));
    c("stp q0, q1, [x1, #32]", enc_ldp_stp_q(false, 0, 1, 1, 32));
    // FP
    c("fadd d1, d2, d3", enc_fpu_rrr(FpuOp2::Add, FSize::D, 1, 2, 3));
    c("fsub s1, s2, s3", enc_fpu_rrr(FpuOp2::Sub, FSize::S, 1, 2, 3));
    c("fmul d1, d2, d3", enc_fpu_rrr(FpuOp2::Mul, FSize::D, 1, 2, 3));
    c("fdiv s1, s2, s3", enc_fpu_rrr(FpuOp2::Div, FSize::S, 1, 2, 3));
    c("fminnm d1, d2, d3", enc_fpu_rrr(FpuOp2::MinNm, FSize::D, 1, 2, 3));
    c("fmaxnm s1, s2, s3", enc_fpu_rrr(FpuOp2::MaxNm, FSize::S, 1, 2, 3));
    c("fabs d1, d2", enc_fpu_rr(FpuOp1::Abs, FSize::D, 1, 2));
    c("fneg s1, s2", enc_fpu_rr(FpuOp1::Neg, FSize::S, 1, 2));
    c("fsqrt d1, d2", enc_fpu_rr(FpuOp1::Sqrt, FSize::D, 1, 2));
    c("frintn d1, d2", enc_fpu_rr(FpuOp1::RintN, FSize::D, 1, 2));
    c("frintp s1, s2", enc_fpu_rr(FpuOp1::RintP, FSize::S, 1, 2));
    c("frintm d1, d2", enc_fpu_rr(FpuOp1::RintM, FSize::D, 1, 2));
    c("frintz s1, s2", enc_fpu_rr(FpuOp1::RintZ, FSize::S, 1, 2));
    c("frinta d1, d2", enc_fpu_rr(FpuOp1::RintA, FSize::D, 1, 2));
    c("fcvt d1, s2", enc_fpu_rr(FpuOp1::Cvt, FSize::S, 1, 2));
    c("fcvt s1, d2", enc_fpu_rr(FpuOp1::Cvt, FSize::D, 1, 2));
    c("fmov d1, d2", enc_fmov_rr(1, 2));
    c("fcmp d1, d2", enc_fcmp(FSize::D, 1, 2));
    c("fcmp s1, s2", enc_fcmp(FSize::S, 1, 2));
    c("fcsel d1, d2, d3, mi", enc_fcsel(FSize::D, Cond::Mi, 1, 2, 3));
    c("fmov d1, #1.0", enc_fmov_imm(FSize::D, 1, fp_imm8(1.0f64.to_bits(), FSize::D).unwrap()));
    c("fmov s1, #-2.5", enc_fmov_imm(FSize::S, 1, fp_imm8((-2.5f32).to_bits() as u64, FSize::S).unwrap()));
    c("fmov d1, #0.125", enc_fmov_imm(FSize::D, 1, fp_imm8(0.125f64.to_bits(), FSize::D).unwrap()));
    c("fmov s1, #31.0", enc_fmov_imm(FSize::S, 1, fp_imm8(31.0f32.to_bits() as u64, FSize::S).unwrap()));
    assert!(fp_imm8(0.1f64.to_bits(), FSize::D).is_none() && fp_imm8(0, FSize::D).is_none());
    c("movi v1.2d, #0", enc_movi_zero(1));
    c("fmov s1, w2", enc_mov_to_fpu(FSize::S, 1, 2));
    c("fmov d1, x2", enc_mov_to_fpu(FSize::D, 1, 2));
    c("fmov w1, s2", enc_mov_from_fpu(FSize::S, 1, 2));
    c("fmov x1, d2", enc_mov_from_fpu(FSize::D, 1, 2));
    // 128-bit vectors (v128)
    c("mov v1.16b, v2.16b", enc_vmov16b(1, 2));
    c("mov v31.16b, v0.16b", enc_vmov16b(31, 0));
    c("mov x1, v2.d[1]", enc_umov_d1(1, 2));
    c("mov v1.d[1], x2", enc_ins_d1(1, 2));
    c("mov v3.d[1], xzr", enc_ins_d1(3, 31));
    c("fmov d3, xzr", enc_mov_to_fpu(FSize::D, 3, 31));
    c("ldr q1, [x2, #32]", enc_ldst_uimm(ldst_base_load(LoadOp::Q128), 1, 2, 2));
    c("ldr q1, [sp, #65520]", enc_ldst_uimm(ldst_base_load(LoadOp::Q128), 1, 31, 4095));
    c("str q30, [x2, #16]", enc_ldst_uimm(ldst_base_store(StoreOp::Q128), 30, 2, 1));
    c("ldur q1, [x2, #-3]", enc_ldst_simm9(ldst_base_load(LoadOp::Q128), 1, 2, -3));
    c("stur q1, [x2, #255]", enc_ldst_simm9(ldst_base_store(StoreOp::Q128), 1, 2, 255));
    c("ldr q1, [x2, x3, lsl #4]", enc_ldst_reg(ldst_base_load(LoadOp::Q128), 1, 2, 3, 3, true));
    c("str q1, [x2, x3]", enc_ldst_reg(ldst_base_store(StoreOp::Q128), 1, 2, 3, 3, false));
    c("ldr q1, [x2, w3, sxtw #4]", enc_ldst_reg(ldst_base_load(LoadOp::Q128), 1, 2, 3, 6, true));
    c("scvtf d1, x2", enc_int_to_fpu(true, Size::X, FSize::D, 1, 2));
    c("scvtf s1, w2", enc_int_to_fpu(true, Size::W, FSize::S, 1, 2));
    c("ucvtf d1, w2", enc_int_to_fpu(false, Size::W, FSize::D, 1, 2));
    c("ucvtf s1, x2", enc_int_to_fpu(false, Size::X, FSize::S, 1, 2));
    c("fcvtzs x1, d2", enc_fpu_to_int(true, Size::X, FSize::D, 1, 2));
    c("fcvtzs w1, s2", enc_fpu_to_int(true, Size::W, FSize::S, 1, 2));
    c("fcvtzu w1, d2", enc_fpu_to_int(false, Size::W, FSize::D, 1, 2));
    c("fcvtzu x1, s2", enc_fpu_to_int(false, Size::X, FSize::S, 1, 2));
    c("cnt v1.8b, v2.8b", enc_cnt8b(1, 2));
    c("addv b1, v2.8b", enc_addv8b(1, 2));
    c("bsl v1.8b, v2.8b, v3.8b", enc_bsl8b(1, 2, 3));
    // NEON
    {
        use VecOp3 as O3;
        let arr = ["16b", "8h", "4s", "2d"];
        let farr = |sz: u8| if sz == 3 { "2d" } else { "4s" };
        for sz in 0..4u8 {
            let t = arr[sz as usize];
            c(&format!("add v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Add, sz, 1, 2, 3));
            c(&format!("sub v1.{t}, v2.{t}, v30.{t}"), enc_vec_rrr(O3::Sub, sz, 1, 2, 30));
            c(&format!("addp v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Addp, sz, 1, 2, 3));
            c(&format!("cmeq v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Cmeq, sz, 1, 2, 3));
            c(&format!("cmgt v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Cmgt, sz, 1, 2, 3));
            c(&format!("cmge v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Cmge, sz, 1, 2, 3));
            c(&format!("cmhi v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Cmhi, sz, 1, 2, 3));
            c(&format!("cmhs v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Cmhs, sz, 1, 2, 3));
            c(&format!("cmtst v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Cmtst, sz, 1, 2, 3));
            c(&format!("sshl v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Sshl, sz, 1, 2, 3));
            c(&format!("ushl v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Ushl, sz, 1, 2, 3));
            for (o, n) in [(O3::Zip1, "zip1"), (O3::Zip2, "zip2"), (O3::Uzp1, "uzp1"), (O3::Uzp2, "uzp2"), (O3::Trn1, "trn1"), (O3::Trn2, "trn2")] {
                c(&format!("{n} v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(o, sz, 1, 2, 3));
            }
            c(&format!("neg v1.{t}, v2.{t}"), enc_vec_rr(VecOp2::Neg, sz, 1, 2));
            c(&format!("cmeq v1.{t}, v2.{t}, #0"), enc_vec_rr(VecOp2::Cmeq0, sz, 1, 2));
            c(&format!("cmgt v1.{t}, v2.{t}, #0"), enc_vec_rr(VecOp2::Cmgt0, sz, 1, 2));
            c(&format!("cmge v1.{t}, v2.{t}, #0"), enc_vec_rr(VecOp2::Cmge0, sz, 1, 2));
            c(&format!("cmlt v1.{t}, v2.{t}, #0"), enc_vec_rr(VecOp2::Cmlt0, sz, 1, 2));
            c(&format!("cmle v1.{t}, v2.{t}, #0"), enc_vec_rr(VecOp2::Cmle0, sz, 1, 2));
            c(&format!("abs v31.{t}, v30.{t}"), enc_vec_rr(VecOp2::Abs, sz, 31, 30));
            let lb = 8u8 << sz;
            c(&format!("shl v1.{t}, v2.{t}, #{}", lb - 1), enc_vec_shift_imm(VecShiftOp::Shl, sz, 1, 2, lb - 1));
            c(&format!("shl v1.{t}, v2.{t}, #1"), enc_vec_shift_imm(VecShiftOp::Shl, sz, 1, 2, 1));
            c(&format!("ushr v1.{t}, v2.{t}, #{lb}"), enc_vec_shift_imm(VecShiftOp::Ushr, sz, 1, 2, lb));
            c(&format!("usra v1.{t}, v2.{t}, #1"), enc_vec_shift_acc(false, sz, 1, 2, 1));
            c(&format!("usra v1.{t}, v2.{t}, #{lb}"), enc_vec_shift_acc(false, sz, 1, 2, lb));
            c(&format!("ssra v1.{t}, v2.{t}, #1"), enc_vec_shift_acc(true, sz, 1, 2, 1));
            c(&format!("ssra v1.{t}, v2.{t}, #{lb}"), enc_vec_shift_acc(true, sz, 1, 2, lb));
            c(&format!("sshr v1.{t}, v2.{t}, #1"), enc_vec_shift_imm(VecShiftOp::Sshr, sz, 1, 2, 1));
            c(&format!("sshr v1.{t}, v2.{t}, #{}", lb - 1), enc_vec_shift_imm(VecShiftOp::Sshr, sz, 1, 2, lb - 1));
            let tl = ["b", "h", "s", "d"][sz as usize];
            let lanes = 16 >> sz;
            c(&format!("dup v1.{t}, v2.{tl}[{}]", lanes - 1), enc_dup_elem(sz, 1, 2, (lanes - 1) as u8, false));
            let sc = ["b", "h", "s", "d"][sz as usize];
            c(&format!("mov {sc}1, v2.{tl}[{}]", lanes - 1), enc_dup_elem(sz, 1, 2, (lanes - 1) as u8, true));
            let gr = if sz == 3 { "x" } else { "w" };
            c(&format!("dup v1.{t}, {gr}2"), enc_dup_gpr(sz, 1, 2));
            c(&format!("umov {gr}1, v2.{tl}[{}]", lanes - 1), enc_umov(sz, 1, 2, (lanes - 1) as u8));
            c(&format!("mov v1.{tl}[{}], {gr}2", lanes - 1), enc_ins_gpr(sz, 1, 2, (lanes - 1) as u8));
            c(&format!("mov v1.{tl}[1], v2.{tl}[0]"), enc_ins_elem(sz, 1, 2, 1, 0));
            c(&format!("mov v1.{tl}[0], v2.{tl}[{}]", lanes - 1), enc_ins_elem(sz, 1, 2, 0, (lanes - 1) as u8));
            c(&format!("ld1r {{v1.{t}}}, [x2]"), enc_ld1r(sz, 1, 2));
            if sz < 3 {
                c(&format!("mul v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Mul, sz, 1, 2, 3));
                c(&format!("smin v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Smin, sz, 1, 2, 3));
                c(&format!("smax v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Smax, sz, 1, 2, 3));
                c(&format!("umin v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Umin, sz, 1, 2, 3));
                c(&format!("umax v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Umax, sz, 1, 2, 3));
                c(&format!("smaxp v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Smaxp, sz, 1, 2, 3));
                c(&format!("sminp v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Sminp, sz, 1, 2, 3));
                c(&format!("umaxp v1.{t}, v2.{t}, v30.{t}"), enc_vec_rrr(O3::Umaxp, sz, 1, 2, 30));
                c(&format!("uminp v31.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(O3::Uminp, sz, 31, 2, 3));
                c(&format!("addv {sc}1, v2.{t}"), enc_vec_reduce(VecRedOp::Addv, sz, 1, 2));
                c(&format!("sminv {sc}1, v2.{t}"), enc_vec_reduce(VecRedOp::Sminv, sz, 1, 2));
                c(&format!("smaxv {sc}1, v2.{t}"), enc_vec_reduce(VecRedOp::Smaxv, sz, 1, 2));
                c(&format!("uminv {sc}1, v2.{t}"), enc_vec_reduce(VecRedOp::Uminv, sz, 1, 2));
                c(&format!("umaxv {sc}1, v2.{t}"), enc_vec_reduce(VecRedOp::Umaxv, sz, 1, 2));
                c(&format!("rev64 v1.{t}, v2.{t}"), enc_vec_rr(VecOp2::Rev64, sz, 1, 2));
            }
            if sz < 2 {
                c(&format!("rev32 v1.{t}, v2.{t}"), enc_vec_rr(VecOp2::Rev32, sz, 1, 2));
            }
        }
        c("rev16 v1.16b, v2.16b", enc_vec_rr(VecOp2::Rev16, 0, 1, 2));
        c("rbit v1.16b, v2.16b", enc_vec_rr(VecOp2::Rbit, 0, 1, 2));
        c("rbit v31.16b, v30.16b", enc_vec_rr(VecOp2::Rbit, 0, 31, 30));
        c("orr v31.4s, #0x5a, lsl #16", enc_vec_modimm(31, 0, 5, 0x5a));
        c("bic v31.8h, #0x5a, lsl #8", enc_vec_modimm(31, 1, 11, 0x5a));
        // Long ops: lanes of `sz` in, twice as wide out.
        let half = ["8b", "4h", "2s"];
        for sz in 0..3u8 {
            let (h, t, w) = (half[sz as usize], arr[sz as usize], arr[sz as usize + 1]);
            for (signed, s) in [(false, "u"), (true, "s")] {
                c(&format!("{s}mull v1.{w}, v2.{h}, v3.{h}"), enc_vec_mull(signed, sz, false, 1, 2, 3));
                c(&format!("{s}mull2 v31.{w}, v2.{t}, v30.{t}"), enc_vec_mull(signed, sz, true, 31, 2, 30));
                c(&format!("{s}mlal v1.{w}, v2.{h}, v3.{h}"), enc_vec_mlal(signed, sz, false, 1, 2, 3));
                c(&format!("{s}mlal2 v31.{w}, v2.{t}, v30.{t}"), enc_vec_mlal(signed, sz, true, 31, 2, 30));
                c(&format!("{s}adalp v1.{w}, v30.{t}"), enc_vec_adalp(signed, sz, 1, 30));
            }
            c(&format!("urhadd v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(VecOp3::Urhadd, sz, 1, 2, 3));
            c(&format!("uaddlp v1.{w}, v2.{t}"), enc_vec_rr(VecOp2::Uaddlp, sz, 1, 2));
            c(&format!("saddlp v31.{w}, v2.{t}"), enc_vec_rr(VecOp2::Saddlp, sz, 31, 2));
            c(&format!("xtn v1.{h}, v30.{w}"), enc_vec_rr(VecOp2::Xtn, sz, 1, 30));
        }
        c("udot v1.4s, v2.16b, v3.16b", enc_vec_dot(false, 1, 2, 3));
        c("sdot v31.4s, v2.16b, v30.16b", enc_vec_dot(true, 31, 2, 30));
        c("mla v1.16b, v2.16b, v3.16b", enc_mla(false, 0, 1, 2, 3));
        c("ldp q1, q2, [x3, #-1024]", enc_ldp_stp_q(true, 1, 2, 3, -1024));
        c("stp q1, q2, [sp, #1008]", enc_ldp_stp_q(false, 1, 2, 31, 1008));
        c("ldp x1, x2, [x1, #504]", enc_ldp_stp(true, false, 2, 1, 2, 1, 504));
        c("ldp s8, s7, [x11, #16]", enc_ldp_stp_32(true, true, 8, 7, 11, 16));
        c("stp s3, s31, [sp, #-256]", enc_ldp_stp_32(false, true, 3, 31, 31, -256));
        c("ldp w8, w7, [x11, #16]", enc_ldp_stp_w(true, 8, 7, 11, 16));
        c("ldp w1, w2, [x1, #252]", enc_ldp_stp_w(true, 1, 2, 1, 252));
        c("stp w3, wzr, [sp, #-256]", enc_ldp_stp_w(false, 3, 31, 31, -256));
        c("stp d1, d2, [x3, #-512]", enc_ldp_stp(false, true, 2, 1, 2, 3, -512));
        c("ldp d30, d31, [x29, #16]", enc_ldp_stp(true, true, 2, 30, 31, 29, 16));
        c("mla v1.4s, v2.4s, v3.4s", enc_mla(false, 2, 1, 2, 3));
        c("mls v1.8h, v2.8h, v31.8h", enc_mla(true, 1, 1, 2, 31));
        c("and v1.16b, v2.16b, v3.16b", enc_vec_rrr(O3::And, 0, 1, 2, 3));
        c("orr v1.16b, v2.16b, v3.16b", enc_vec_rrr(O3::Orr, 0, 1, 2, 3));
        c("eor v1.16b, v2.16b, v3.16b", enc_vec_rrr(O3::Eor, 0, 1, 2, 3));
        c("bic v1.16b, v2.16b, v3.16b", enc_vec_rrr(O3::Bic, 0, 1, 2, 3));
        c("orn v1.16b, v2.16b, v3.16b", enc_vec_rrr(O3::Orn, 0, 1, 2, 3));
        c("tbl v1.16b, {v2.16b}, v3.16b", enc_vec_rrr(O3::Tbl, 0, 1, 2, 3));
        c("tbx v1.16b, {v2.16b}, v3.16b", enc_tbx(1, 2, 3));
        c("bsl v1.16b, v2.16b, v3.16b", enc_bsl_family(1, 1, 2, 3));
        c("bit v1.16b, v2.16b, v3.16b", enc_bsl_family(2, 1, 2, 3));
        c("bif v1.16b, v2.16b, v3.16b", enc_bsl_family(3, 1, 2, 3));
        c("mvn v1.16b, v2.16b", enc_vec_rr(VecOp2::Not, 0, 1, 2));
        c("cnt v1.16b, v2.16b", enc_vec_rr(VecOp2::Cnt, 0, 1, 2));
        c("ext v1.16b, v2.16b, v3.16b, #3", enc_vec_ext(1, 2, 3, 3));
        c("ext v1.16b, v2.16b, v3.16b, #15", enc_vec_ext(1, 2, 3, 15));
        c("addp d1, v2.2d", enc_vec_reduce(VecRedOp::Addp, 3, 1, 2));
        c("faddp s1, v2.2s", enc_vec_reduce(VecRedOp::Faddp, 2, 1, 2));
        c("faddp d1, v2.2d", enc_vec_reduce(VecRedOp::Faddp, 3, 1, 2));
        c("fminnmp d1, v2.2d", enc_vec_reduce(VecRedOp::Fminnmp, 3, 1, 2));
        c("fmaxnmp d1, v2.2d", enc_vec_reduce(VecRedOp::Fmaxnmp, 3, 1, 2));
        c("fminnmv s1, v2.4s", enc_vec_reduce(VecRedOp::Fminnmv, 2, 1, 2));
        c("fmaxnmv s1, v2.4s", enc_vec_reduce(VecRedOp::Fmaxnmv, 2, 1, 2));
        for sz in [2u8, 3] {
            let t = farr(sz);
            for (o, n) in [(O3::Fadd, "fadd"), (O3::Fsub, "fsub"), (O3::Fmul, "fmul"), (O3::Fdiv, "fdiv"), (O3::Fminnm, "fminnm"), (O3::Fmaxnm, "fmaxnm"), (O3::Fcmeq, "fcmeq"), (O3::Fcmgt, "fcmgt"), (O3::Fcmge, "fcmge"), (O3::Faddp, "faddp")] {
                c(&format!("{n} v1.{t}, v2.{t}, v3.{t}"), enc_vec_rrr(o, sz, 1, 2, 3));
            }
            for (o, n) in [
                (VecOp2::Fneg, "fneg"), (VecOp2::Fabs, "fabs"), (VecOp2::Fsqrt, "fsqrt"), (VecOp2::Frintn, "frintn"), (VecOp2::Frintm, "frintm"),
                (VecOp2::Frintp, "frintp"), (VecOp2::Frintz, "frintz"), (VecOp2::Frinta, "frinta"), (VecOp2::Scvtf, "scvtf"), (VecOp2::Ucvtf, "ucvtf"),
                (VecOp2::Fcvtzs, "fcvtzs"), (VecOp2::Fcvtzu, "fcvtzu"),
            ] {
                c(&format!("{n} v1.{t}, v2.{t}"), enc_vec_rr(o, sz, 1, 2));
            }
            for (o, n) in [(VecOp2::Fcmeq0, "fcmeq"), (VecOp2::Fcmgt0, "fcmgt"), (VecOp2::Fcmge0, "fcmge"), (VecOp2::Fcmlt0, "fcmlt"), (VecOp2::Fcmle0, "fcmle")] {
                c(&format!("{n} v1.{t}, v2.{t}, #0.0"), enc_vec_rr(o, sz, 1, 2));
            }
        }
        c("ldr q5, #-8", enc_ldr_q_literal(5, -8));
        c("ldr d5, #64", enc_ldr_fp_literal(3, 5, 64));
        c("ldr s31, #-1048576", enc_ldr_fp_literal(2, 31, -1048576));
        c("ldr q5, #4096", enc_ldr_q_literal(5, 4096));
        // modified immediates
        let mi = |bits: u128| {
            let (op, cmode, imm) = vec_modimm(bits).unwrap_or_else(|| panic!("{bits:#x} not encodable"));
            enc_vec_modimm(7, op, cmode, imm)
        };
        let sp = |lb: u32, x: u128| (0..128 / lb).fold(0u128, |a, i| a | (x << (i * lb)));
        c("movi v7.2d, #0", mi(0));
        c("movi v7.2d, #0xffffffffffffffff", mi(u128::MAX));
        c("movi v7.2d, #0xff00ff0000ff00ff", mi(sp(64, 0xff00ff0000ff00ff)));
        c("movi v7.16b, #0xa5", mi(sp(8, 0xa5)));
        c("movi v7.4s, #0x12", mi(sp(32, 0x12)));
        c("movi v7.4s, #0x12, lsl #8", mi(sp(32, 0x1200)));
        c("movi v7.4s, #0x12, lsl #16", mi(sp(32, 0x12_0000)));
        c("movi v7.4s, #0x80, lsl #24", mi(sp(32, 0x8000_0000)));
        c("mvni v7.4s, #0x80, lsl #24", mi(sp(32, 0x7fff_ffff)));
        c("mvni v7.4s, #0x3", mi(sp(32, 0xffff_fffc)));
        c("movi v7.4s, #0x12, msl #8", mi(sp(32, 0x12ff)));
        c("movi v7.4s, #0x12, msl #16", mi(sp(32, 0x12_ffff)));
        c("mvni v7.4s, #0x12, msl #8", mi(sp(32, !0x12ffu32 as u128)));
        c("movi v7.8h, #0x34", mi(sp(16, 0x34)));
        c("movi v7.8h, #0x34, lsl #8", mi(sp(16, 0x3400)));
        c("mvni v7.8h, #0x34", mi(sp(16, 0xffcb)));
        c("fmov v7.4s, #1.0", mi(sp(32, 1.0f32.to_bits() as u128)));
        c("fmov v7.4s, #-3.0", mi(sp(32, (-3.0f32).to_bits() as u128)));
        c("fmov v7.2d, #2.5", mi(sp(64, 2.5f64.to_bits() as u128)));
        assert!(vec_modimm(sp(32, 0x1234_5678)).is_none());
        assert!(vec_modimm(1).is_none());
    }
    // atomics
    let al = Ordering { acquire: true, release: true };
    let a = Ordering { acquire: true, release: false };
    let l = Ordering { acquire: false, release: true };
    let rx = Ordering { acquire: false, release: false };
    c("ldaddal x1, x2, [x3]", enc_lse(AtomicOp::Add, 3, al, 1, 2, 3));
    c("ldaddab w1, w2, [x3]", enc_lse(AtomicOp::Add, 0, a, 1, 2, 3));
    c("ldclrlh w1, w2, [x3]", enc_lse(AtomicOp::Clr, 1, l, 1, 2, 3));
    c("ldeor w1, w2, [x3]", enc_lse(AtomicOp::Eor, 2, rx, 1, 2, 3));
    c("ldsetal x1, x2, [x3]", enc_lse(AtomicOp::Set, 3, al, 1, 2, 3));
    c("ldsmaxal x1, x2, [x3]", enc_lse(AtomicOp::Smax, 3, al, 1, 2, 3));
    c("ldsminb w1, w2, [x3]", enc_lse(AtomicOp::Smin, 0, rx, 1, 2, 3));
    c("ldumaxa w1, w2, [x3]", enc_lse(AtomicOp::Umax, 2, a, 1, 2, 3));
    c("lduminalh w1, w2, [x3]", enc_lse(AtomicOp::Umin, 1, al, 1, 2, 3));
    c("swpal x1, x2, [x3]", enc_lse(AtomicOp::Swp, 3, al, 1, 2, 3));
    c("swpb w1, w2, [x3]", enc_lse(AtomicOp::Swp, 0, rx, 1, 2, 3));
    c("casal x16, x2, [x3]", enc_cas(3, al, 16, 2, 3));
    c("casa w16, w2, [x3]", enc_cas(2, a, 16, 2, 3));
    c("caslb w16, w2, [x3]", enc_cas(0, l, 16, 2, 3));
    c("cash w16, w2, [x3]", enc_cas(1, rx, 16, 2, 3));
    c("ldar x1, [x2]", enc_ldar(3, 1, 2));
    c("ldarb w1, [x2]", enc_ldar(0, 1, 2));
    c("ldarh w1, [x2]", enc_ldar(1, 1, 2));
    c("stlr w1, [x2]", enc_stlr(2, 1, 2));
    c("stlrb w1, [x2]", enc_stlr(0, 1, 2));
    c("dmb ish", DMB_ISH);
    c("dmb ishld", DMB_ISHLD);
    // control flow
    c("ret", RET);
    c("brk #1", enc_brk(1));
    c("br x16", enc_br(16));
    c("blr x9", enc_blr(9));
    c("nop", NOP);
    c("b #8", enc_b(8));
    c("b #-4", enc_b(-4));
    c("bl #16", enc_bl(16));
    c("b.ne #-8", enc_bcond(Cond::Ne, -8));
    c("b.hs #1024", enc_bcond(Cond::Hs, 1024));
    c("cbz x3, #12", enc_cbz(false, Size::X, 3, 12));
    c("cbnz w3, #-12", enc_cbz(true, Size::W, 3, -12));
    c("tbz x3, #45, #16", enc_tbz(false, 3, 45, 16));
    c("tbnz w3, #3, #-16", enc_tbz(true, 3, 3, -16));
    c("adr x16, #16", enc_adr(16, 16));
    c("adrp x5, #0", enc_adrp(5));
    // patching
    c("b.lt #64", patch_branch(enc_bcond(Cond::Lt, 0), 64).unwrap());
    c("tbz w5, #7, #-32", patch_branch(enc_tbz(false, 5, 7, 0), -32).unwrap());
    c("cbz x5, #4096", patch_branch(enc_cbz(false, Size::X, 5, 0), 4096).unwrap());
    c("b #-1048576", patch_branch(enc_b(0), -1048576).unwrap());
    // constant materialization sequences
    let mut seq = |asm: &str, val: u64, sz: Size| {
        let mut w = Vec::new();
        materialize_const(7, val, sz, |x| w.push(x));
        v.push((asm.to_string(), w));
    };
    seq("mov x7, #0", 0, Size::X);
    seq("mov x7, #-1", u64::MAX, Size::X);
    seq("mov w7, #-1", 0xffff_ffff, Size::W);
    seq("mov x7, #0x12340000", 0x1234_0000, Size::X);
    seq("mov x7, #-2", (-2i64) as u64, Size::X);
    seq("mov x7, #0x5555555555555555", 0x5555_5555_5555_5555, Size::X);
    seq("movn w7, #0x1234", 0xffff_edcb, Size::X);
    seq("movn w7, #0x1234, lsl #16", 0xedcb_ffff, Size::X);
    seq("orr w7, wzr, #0x55555555", 0x5555_5555, Size::X);
    seq("movz x7, #0x5678\nmovk x7, #0x1234, lsl #16", 0x1234_5678, Size::X);
    seq("movn x7, #0xa987\nmovk x7, #0xedcc, lsl #16", 0xffff_ffff_edcc_5678, Size::X);
    seq("movz x7, #0xdef0\nmovk x7, #0x9abc, lsl #16\nmovk x7, #0x5678, lsl #32\nmovk x7, #0x1234, lsl #48", 0x1234_5678_9abc_def0, Size::X);
    seq("mov x7, #0xfefefefefefefefe\nmovk x7, #0xfeff", 0xfefe_fefe_fefe_feff, Size::X);
    seq("mov x7, #0xdfdfdfdfdfdfdfdf\nmovk x7, #0xdfe0", 0xdfdf_dfdf_dfdf_dfe0, Size::X);
    seq("mov x7, #0x3333333333333333\nmovk x7, #0x1234, lsl #32", 0x3333_1234_3333_3333, Size::X);
    seq("mov x7, #0x4444444444444444\norr x7, x7, #0x1818181818181818", 0x5c5c_5c5c_5c5c_5c5c, Size::X);
    v
}

#[test]
fn encodings_match_assembler() {
    let cases = cases();
    let mut asm = String::from(".text\n");
    for (a, _) in &cases {
        asm.push_str(a);
        asm.push('\n');
    }
    let Some(words) = assemble(&asm) else {
        eprintln!("skipping: no assembler");
        return;
    };
    let mut k = 0;
    let mut bad = Vec::new();
    for (a, ours) in &cases {
        let theirs = &words[k..k + ours.len()];
        if theirs != &ours[..] {
            bad.push(format!(
                "{a}: ours {:08x?} assembler {:08x?}",
                ours,
                theirs
            ));
        }
        k += ours.len();
    }
    assert_eq!(k, words.len(), "instruction count mismatch");
    assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad.join("\n"));
}

#[test]
fn vector_rbit_encoding_words_match_assembler() {
    // Apple assembler: `rbit v1.16b, v2.16b` = 0x6E60_5841,
    // `rbit v31.16b, v30.16b` = 0x6E60_5BDF.
    assert_eq!(enc_vec_rr(VecOp2::Rbit, 0, 1, 2), 0x6E60_5841);
    assert_eq!(enc_vec_rr(VecOp2::Rbit, 0, 31, 30), 0x6E60_5BDF);
}

#[test]
fn logical_imm_roundtrip() {
    // Decode every encodable pattern and re-encode it.
    fn decode(n: u32, immr: u32, imms: u32, reg: u32) -> Option<u64> {
        let x = (n << 6) | (!imms & 0x3f);
        if x < 2 {
            return None;
        }
        let len = 31 - x.leading_zeros();
        let esize = 1u32 << len;
        let levels = esize - 1;
        let s = imms & levels;
        let r = immr & levels;
        if s == levels {
            return None;
        }
        let welem: u64 = (1u64 << (s + 1)) - 1;
        let elem = if esize == 64 { welem.rotate_right(r) } else {
            let m = (1u64 << esize) - 1;
            ((welem >> r) | (welem << (esize - r))) & m
        };
        let mut v = 0u64;
        let mut i = 0;
        while i < reg {
            v |= elem << i;
            i += esize;
        }
        Some(v)
    }
    for reg in [32u32, 64] {
        for n in 0..(if reg == 64 { 2 } else { 1 }) {
            for immr in 0..64 {
                for imms in 0..64 {
                    if let Some(val) = decode(n, immr, imms, reg) {
                        let enc = logical_imm(val, reg).unwrap_or_else(|| panic!("{val:#x}/{reg} not re-encodable"));
                        let (n2, r2, s2) = ((enc >> 12) as u32, ((enc >> 6) & 63) as u32, (enc & 63) as u32);
                        assert_eq!(decode(n2, r2, s2, reg), Some(val), "{val:#x}");
                    }
                }
            }
        }
    }
}

#[test]
fn materialized_constants_have_their_value() {
    // Runs the emitted movz/movn/movk/orr sequence.
    fn bitmask(n: u32, immr: u32, imms: u32) -> u64 {
        let x = (n << 6) | (!imms & 0x3f);
        let esize = 1u32 << (31 - x.leading_zeros());
        let (s, r) = (imms & (esize - 1), immr & (esize - 1));
        let welem: u64 = (1u64 << (s + 1)) - 1;
        let elem = if esize == 64 { welem.rotate_right(r) } else { ((welem >> r) | (welem << (esize - r))) & ((1u64 << esize) - 1) };
        (0..64).step_by(esize as usize).fold(0, |v, i| v | elem << i)
    }
    fn run(words: &[u32]) -> u64 {
        let mut x = 0xdead_beef_dead_beefu64;
        for &w in words {
            assert_eq!(w & 31, 7);
            if (w >> 23) & 0x3f == 0b100101 {
                let (opc, hw, imm) = ((w >> 29) & 3, (w >> 21) & 3, ((w >> 5) & 0xffff) as u64);
                x = match opc {
                    0 => !(imm << (16 * hw)),
                    2 => imm << (16 * hw),
                    3 => (x & !(0xffffu64 << (16 * hw))) | imm << (16 * hw),
                    _ => panic!("{w:#x}"),
                };
            } else {
                assert_eq!((w >> 23) & 0x3f, 0b100100, "{w:#x}");
                assert_eq!((w >> 29) & 3, 1, "orr");
                let m = bitmask((w >> 22) & 1, (w >> 16) & 63, (w >> 10) & 63);
                let rn = (w >> 5) & 31;
                x = if rn == 31 { m } else { assert_eq!(rn, 7); x | m };
            }
            if w >> 31 == 0 {
                x &= u32::MAX as u64;
            }
        }
        x
    }
    let mut vals: Vec<u64> = vec![0, 1, u64::MAX, 0x5c5c_5c5c_5c5c_5c5c, 0xfefe_fefe_fefe_feff, 0xdfdf_dfdf_dfdf_dfe0, 0x0101_0101_0101_0101, 0x8080_8080_8080_8080];
    for b in 0..=255u64 {
        vals.push(b * 0x0101_0101_0101_0101);
        vals.push((b * 0x0101_0101_0101_0101) ^ 0x1f);
        vals.push((b * 0x0001_0001_0001_0001) ^ (b << 40));
    }
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..20000 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        vals.push(s);
        vals.push(s & 0xffff_ffff);
        vals.push(0xffff_0000 | (s & 0xffff));
        vals.push(s & 0xffff_0000_ffff_0000);
        vals.push(((s & 0xffff) * 0x0001_0001_0001_0001) ^ ((s >> 48) << 32));
    }
    for v in vals {
        let mut w = Vec::new();
        materialize_const(7, v, Size::X, |x| w.push(x));
        assert!(!w.is_empty() && w.len() <= 4, "{v:#x}");
        assert_eq!(run(&w), v, "{v:#x}: {w:08x?}");
    }
    let n = |v: u64| const_cost(v, Size::X);
    assert_eq!((n(0x5c5c_5c5c_5c5c_5c5c), n(0xfefe_fefe_fefe_feff), n(0xdfdf_dfdf_dfdf_dfe0)), (2, 2, 2));
}

#[test]
fn shifted_low_field_uses_one_bitfield_insert() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;

    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for (arg_ty, narrow, k, width, single) in [
        ("i8", "v2 = uext.i64 v0", 56, 8, true),
        ("i16", "v2 = uext.i64 v0", 12, 16, true),
        ("i8", "v2 = sext.i64 v0", 12, 52, false),
        ("i64", "v1 = iconst.i64 31\n  v2 = band v1, v0", 3, 5, true),
        ("i64", "v1 = iconst.i64 247\n  v2 = band v0, v1", 12, 52, false),
    ] {
        let m = parse_module(&format!("func @pack({arg_ty}) -> i64 export {{\nblock0(v0: {arg_ty}):\n  {narrow}\n  v3 = iconst.i64 {k}\n  v4 = ishl v2, v3\n  return v4\n}}")).unwrap();
        let f = m.body(m.decls.func_by_name("pack").unwrap()).unwrap();
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        let field = enc_bfm(false, Size::X, 0, 0, 64-k, width-1);
        let registers = (31 << 5) | 31;
        assert!(code.as_chunks::<4>().0.iter().any(|w| u32::from_le_bytes(*w) & !registers == field));
        assert_eq!(code.len() == 8, single, "{code:02x?}"); // UBFIZ and RET.
    }
}

#[test]
fn masked_shift_selects_a_bitfield_extract() {
    use forge_aarch64::abi::Platform;
    use forge_aarch64::lower::{Lower, LowerCtx};
    use forge_ir::parse::parse_module;

    // The high nibble is the inline string length. Lower bits of the
    // mask do not survive the shift, but a hole inside the field does.
    for (mask, extract) in [(0xf0, true), (0xf3, true), (0xd0, false)] {
        let m = parse_module(&format!(
            "func @length(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = iconst.i64 {mask}\n  v2 = band v0, v1\n  v3 = iconst.i64 4\n  v4 = ushr v2, v3\n  return v4\n}}"
        )).unwrap();
        let f = m.body(m.decls.func_by_name("length").unwrap()).unwrap();
        let mut c = LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: true, fp16: true, x18: false, cur_block: 0 }.run().unwrap();
        assert_eq!(c.insts.iter().any(|i| matches!(i, MInst::Bfm { signed: false, sz: Size::X, immr: 4, imms: 7, .. })), extract);
    }
}

#[test]
fn subtraction_and_comparison_share_flags() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;

    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for (ty, size) in [("i32", Size::W), ("i64", Size::X)] {
        for (left, right, fuse) in [("v0", "v1", true), ("v1", "v0", false), ("v2", "v1", false)] {
            let source = format!("func @diff({ty}, {ty}) -> {ty} export {{
block0(v0: {ty}, v1: {ty}):
  v2 = isub v0, v1
  v3 = icmp ult {left}, {right}
  v4 = select v3, v2, v1
  return v4
}}");
            let m = parse_module(&source).unwrap();
            let f = m.body(m.decls.func_by_name("diff").unwrap()).unwrap();
            let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
            let subs = enc_alu_rrr(AluOp::Subs, size, 0, 0, 0);
            let regs = (31 << 16) | (31 << 5) | 31;
            let fused = code.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w))
                .any(|w| w & !regs == subs && w & 31 != 31);
            assert_eq!(fused, fuse, "{source} {code:02x?}");
        }
    }
}

#[test]
fn eight_reflected_crc_steps_use_one_crc_instruction_on_apple_silicon() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    use std::fmt::Write;

    for (poly, op) in [(0xedb8_8320u32, AluOp::Crc32b), (0x82f6_3b78, AluOp::Crc32cb)] {
        for (triple, wrong_bit, expect_crc, byte) in [
            ("aarch64-apple-darwin", false, true, false),
            ("aarch64-apple-darwin", false, true, true),
            ("aarch64-apple-darwin", true, false, false),
            ("aarch64-unknown-linux-gnu", false, false, false),
        ] {
            let (args, params) = if byte { ("i32, i8", "v0: i32, v43: i8") } else { ("i32", "v0: i32") };
            let mut ir = format!("func @update({args}) -> i32 export {{\nblock0({params}):\n  v1 = iconst.i32 1\n  v2 = iconst.i32 {poly}\n");
            let mut state = 0;
            if byte {
                ir.push_str("  v44 = uext.i32 v43\n  v45 = bxor v0, v44\n");
                state = 45;
            }
            let mut bit_source = state;
            for i in 0..8 {
                let s = 3 + i * 5;
                if wrong_bit && i == 4 {
                    bit_source = 0;
                }
                writeln!(ir, "  v{s} = ushr v{state}, v1").unwrap();
                writeln!(ir, "  v{} = band v{bit_source}, v1", s + 1).unwrap();
                writeln!(ir, "  v{} = ineg.i32 v{}", s + 2, s + 1).unwrap();
                writeln!(ir, "  v{} = band v2, v{}", s + 3, s + 2).unwrap();
                writeln!(ir, "  v{} = bxor v{s}, v{}", s + 4, s + 3).unwrap();
                state = s + 4;
                bit_source = if i % 2 == 0 { state } else { s };
            }
            writeln!(ir, "  return v{state}\n}}").unwrap();
            let m = parse_module(&ir).unwrap();
            let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
            let f = m.body(m.decls.func_by_name("update").unwrap()).unwrap();
            let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
            let crc = enc_alu_rrr(op, Size::W, 0, 0, if byte { 1 } else { 31 });
            let count = code.as_chunks::<4>().0.iter().filter(|bytes| u32::from_le_bytes(**bytes) & !0x3ff == crc).count();
            assert_eq!(count, usize::from(expect_crc), "{triple} wrong_bit={wrong_bit}");
            if expect_crc { assert_eq!(code.len(), 8, "crc32b and ret"); }
        }
    }
}

#[test]
fn negated_scaled_index_uses_shifted_subtraction() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for (ty, sz) in [("i32", Size::W), ("i64", Size::X)] {
        for (operation, opcode) in [("iadd", AluOp::Sub), ("isub", AluOp::Add)] {
            for k in [0, 1, 3, if ty == "i32" { 31 } else { 63 }] {
                let m = parse_module(&format!("func @index({ty}, {ty}) -> {ty} export {{
block0(v0: {ty}, v1: {ty}):
  v2 = ineg.{ty} v1
  v3 = iconst.{ty} {k}
  v4 = ishl v2, v3
  v5 = {operation} v0, v4
  return v5
}}")).unwrap();
                let f = m.body(m.decls.func_by_name("index").unwrap()).unwrap();
                let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
                let registers = (31 << 16) | (31 << 5) | 31;
                let expected = enc_alu_rrr_shift(opcode, sz, 0, 0, 0, ShiftOp::Lsl, k as u8);
                assert_eq!(code.len(), 8, "{ty} {operation} {k}: {code:02x?}");
                assert_eq!(u32::from_le_bytes(code[..4].try_into().unwrap()) & !registers, expected);
            }
        }
    }
}

#[test]
fn lse_compare_exchange_uses_the_result_register_when_safe() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for (expected, new, address, instructions) in [(0, 1, 2, 2), (1, 0, 2, 4), (1, 2, 0, 4)] {
        let m = parse_module(&format!("func @swap(i64, i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64, v2: i64):\n  old = atomic_cas.i64 acqrel v{address}, v{expected}, v{new}\n  return old\n}}\n")).unwrap();
        let f = m.body(m.decls.func_by_name("swap").unwrap()).unwrap();
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        assert_eq!(code.len(), instructions * 4, "{expected} {new} {address}: {code:02x?}");
    }
}

#[test]
fn medium_record_copies_keep_caller_registers_live() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let m = parse_module("func @copy(i64, i64) export {\nblock0(dst: i64, src: i64):\n  bytes = iconst.i64 256\n  memcpy dst, src, bytes\n  return\n}\n").unwrap();
    let f = m.body(m.decls.func_by_name("copy").unwrap()).unwrap();
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    assert!(code.relocs.is_empty(), "{:?}", code.relocs);
}

#[test]
fn left_shifts_discard_the_bits_added_by_an_extension() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for extension in ["uext", "sext"] {
        for combine in [false, true] {
            let tail = if combine { "  result = bor y, shifted\n  return result" } else { "  return shifted" };
            let m = parse_module(&format!("func @pack(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  low = trunc.i32 x\n  wide = {extension}.i64 low\n  amount = iconst.i64 32\n  shifted = ishl wide, amount\n{tail}\n}}\n")).unwrap();
            let f = m.body(m.decls.func_by_name("pack").unwrap()).unwrap();
            let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
            assert_eq!(code.len(), 8, "{extension} combine={combine}: {code:02x?}");
        }
    }
}

#[test]
fn word_selections_need_no_separate_zero_extension() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for operation in ["select flag, a, b", "smin a, b", "umax a, b"] {
        let m = parse_module(&format!("func @choose(i32, i32, i8) -> i64 export {{\nblock0(a: i32, b: i32, flag: i8):\n  chosen = {operation}\n  wide = uext.i64 chosen\n  return wide\n}}\n")).unwrap();
        let f = m.body(m.decls.func_by_name("choose").unwrap()).unwrap();
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        let copies = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
            .filter(|w| w & 0xffe0_ffe0 == 0x2a00_03e0).count();
        assert_eq!(copies, 0, "{operation}: {code:02x?}");
    }
}

#[test]
fn loop_parameters_keep_their_zero_extended_registers() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let m = parse_module("func @count(i64, i32) -> i64 export {\nblock0(p: i64, limit: i32):\n  seed = load.i32 p\n  jump block1(seed)\nblock1(n: i32):\n  one = iconst.i32 1\n  next = iadd n, one\n  more = icmp ult next, limit\n  brif more, block1(next), block2(n)\nblock2(result: i32):\n  wide = uext.i64 result\n  return wide\n}\n").unwrap();
    let f = m.body(m.decls.func_by_name("count").unwrap()).unwrap();
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    let copies = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
        .filter(|w| w & 0xffe0_ffe0 == 0x2a00_03e0).count();
    assert_eq!(copies, 0, "{code:02x?}");
}

#[test]
fn loop_increment_reuses_the_index_register_after_address_uses() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let m = parse_module("func @equal_words(i64, i64, i64) -> i8 export {\nblock0(a: i64, b: i64, n: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  shift = iconst.i64 3\n  jump block1(zero)\nblock1(i: i64):\n  more = icmp ult i, n\n  brif more, block2, block3\nblock2:\n  next = iadd i, one\n  offset = ishl i, shift\n  ap = iadd a, offset\n  bp = iadd b, offset\n  av = load.i64 ap\n  bv = load.i64 bp\n  same = icmp eq av, bv\n  brif same, block1(next), block4\nblock3:\n  yes = iconst.i8 1\n  return yes\nblock4:\n  no = iconst.i8 0\n  return no\n}\n").unwrap();
    let f = m.body(m.decls.func_by_name("equal_words").unwrap()).unwrap();
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    let copies = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
        .filter(|w| w & 0xffe0_ffe0 == 0xaa00_03e0).count();
    assert_eq!(copies, 0, "{code:02x?}");
}

#[test]
fn low_half_comparisons_do_not_duplicate_the_unused_high_half() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for (lane, bytes) in [(0, 8), (1, 16)] {
        let m = parse_module(&format!("func @compare(f64, v128) -> f64 export {{\nblock0(word: f64, mask: v128):\n  v = splat.f64x2 word\n  c = vicmp.i8x16 eq v, mask\n  r = extractlane.f64x2 c, {lane}\n  return r\n}}\n")).unwrap();
        let f = m.body(m.decls.func_by_name("compare").unwrap()).unwrap();
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        assert_eq!(code.len(), bytes, "lane {lane}: {code:02x?}");
    }
}

#[test]
fn ordinary_returns_do_not_branch_to_a_shared_epilogue() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let m = parse_module("decl @observe(i64) -> i64 import\nfunc @choose(i64, i64, i64, i64) -> i64 export {\nblock0(x: i64, y: i64, z: i64, w: i64):\n  flag = call @observe(x)\n  brif flag, block1, block2\nblock1:\n  a = iadd y, z\n  return a\nblock2:\n  b = iadd z, w\n  return b\n}\n").unwrap();
    let f = m.body(m.decls.func_by_name("choose").unwrap()).unwrap();
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    let returns = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).filter(|&w| w == 0xd65f03c0).count();
    assert_eq!(returns, 2, "{code:02x?}");
}

/// Four returns, each after its own instruction, with three values kept
/// in callee-saved registers across the calls (a four-instruction
/// epilogue).
const MANY_RETURNS: &str = "decl @observe(i64) -> i64 import
func @pick(i64, i64, i64, i64) -> i64 export {
block0(x: i64, y: i64, z: i64, w: i64):
  f1 = call @observe(x)
  brif f1, block1, block2
block1:
  r1 = iadd y, z
  return r1
block2:
  f2 = call @observe(y)
  brif f2, block3, block4
block3:
  r2 = isub z, w
  return r2
block4:
  f3 = call @observe(z)
  brif f3, block5, block6
block5:
  r3 = imul w, y
  return r3
block6:
  r4 = bxor y, w
  return r4
}
";

fn compile_one(triple: &str, src: &str, name: &str) -> forge_codegen::CompiledFunction {
    use forge_codegen::{CodegenContext, Triple};
    let m = forge_ir::parse::parse_module(src).unwrap();
    let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
    let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap()
}

fn code_words(code: &[u8]) -> Vec<u32> {
    code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

const RET_WORD: u32 = 0xd65f_03c0;

/// `w` restores the frame: `ldp ..., [sp]` (any form) or `sub sp, x29, #cs`.
fn restores(w: u32) -> bool {
    w & 0x3840_03e0 == 0x2840_03e0 || w & 0xffc0_03ff == 0xd100_03bf
}

#[test]
fn empty_branch_target_keeps_its_fallthrough_exit() {
    use forge_codegen::{CodegenContext, Triple};

    // Forwarding block3 makes both arms of block2 fall through to block4.
    // For p = 0 the entry branch still lands at the start of block2.
    let ir = r#"
func @f(i32) export {
block0(p: i32):
  brif p, block1, block2
block1:
  return
block2:
  brif p, block3, block4
block3:
  jump block4
block4:
  return
}
"#;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let traps = ir.replace("return", "trap 1");
    for (src, exit) in [(ir, RET), (traps.as_str(), enc_brk(1))] {
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        for fast in [false, true] {
            let mut ctx = CodegenContext::new();
            ctx.fast = fast;
            let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap();
            let words = code_words(&cf.code);
            let expected = [enc_cbz(false, Size::W, 0, 8), exit, exit];
            assert_eq!(words, expected, "fast={fast}: {words:08x?}");
        }
    }
}

#[test]
fn many_hot_returns_share_the_first_epilogue() {
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let code = code_words(&compile_one(triple, MANY_RETURNS, "pick").code);
        let returns = code.iter().filter(|&&w| w == RET_WORD).count();
        assert_eq!(returns, 1, "{triple}: {code:08x?}");
        // The other three returns are `b` to the copy (or to a short tail
        // merged in front of it, such as a shared `mov x0, ..`): its
        // `ldp x29, x30` is reached from four places but emitted once.
        let ret = code.iter().position(|&w| w == RET_WORD).unwrap();
        let mut start = ret;
        while start > 0 && restores(code[start - 1]) {
            start -= 1;
        }
        assert!(ret - start >= 2, "{triple}: a callee-saved pair and fp/lr: {code:08x?}");
        let into_epilogue = code
            .iter()
            .enumerate()
            .filter(|&(i, &w)| {
                let target = i as i64 + ((w << 6) as i32 >> 6) as i64;
                w & 0xfc00_0000 == 0x1400_0000 && (start as i64 - 4..=start as i64).contains(&target)
            })
            .count();
        assert_eq!(into_epilogue, 3, "{triple}: {code:08x?}");
    }
}

#[test]
fn a_cold_return_branches_to_the_hot_epilogue() {
    let src = "decl @observe(i64) -> i64 import\nfunc @choose(i64, i64, i64, i64) -> i64 export {\nblock0(x: i64, y: i64, z: i64, w: i64):\n  flag = call @observe(x)\n  brif flag, block1, block2\nblock1:\n  a = iadd y, z\n  return a\nblock2: cold\n  b = iadd z, w\n  return b\n}\n";
    let code = code_words(&compile_one("aarch64-apple-darwin", src, "choose").code);
    let returns = code.iter().filter(|&&w| w == RET_WORD).count();
    assert_eq!(returns, 1, "{code:08x?}");
    // The hot return keeps its copy: it falls through into it.
    let ret = code.iter().position(|&w| w == RET_WORD).unwrap();
    let last_b = code.iter().rposition(|&w| w & 0xfc00_0000 == 0x1400_0000).unwrap();
    assert!(last_b > ret, "the cold block comes last and branches back: {code:08x?}");
}

#[test]
fn shared_epilogues_keep_windows_unwind_epilogues_exact() {
    use forge_codegen::UnwindInfo;
    let cf = compile_one("aarch64-pc-windows-msvc", MANY_RETURNS, "pick");
    let code = code_words(&cf.code);
    let UnwindInfo::WindowsArm64 { epilogues, .. } = &cf.unwind else { panic!("{:?}", cf.unwind) };
    // Each recorded epilogue is one contiguous restore sequence (an
    // optional `sub sp, x29, #cs`, then `ldp ..., [sp]`) ending in `ret`;
    // the returns that branch to it are body instructions, not epilogues.
    let mut ends = Vec::new();
    for &start in epilogues.iter() {
        assert_eq!(start % 4, 0);
        let s = start as usize / 4;
        let r = s + code[s..].iter().position(|&w| w == RET_WORD).expect("epilogue without ret");
        assert!(r > s && code[s..r].iter().all(|&w| restores(w)), "epilogue at {start}: {code:08x?}");
        ends.push(r);
    }
    let rets: Vec<usize> = code.iter().enumerate().filter(|&(_, &w)| w == RET_WORD).map(|(i, _)| i).collect();
    ends.sort_unstable();
    assert_eq!(ends, rets, "{epilogues:?} {code:08x?}");
    assert_eq!(rets.len(), 1, "{code:08x?}");
}

#[test]
fn wide_indexed_accesses_share_a_base_and_fold_the_scale() {
    let src = r#"func @lookup(i64, i64) -> i64 export {
block0(i: i64, j: i64):
  three = iconst.i64 3
  x = ishl i, three
  base = iconst.i64 70373039144960
  p = iadd x, base
  a = load.i64 p
  y = ishl j, three
  field = iconst.i64 70373039144984
  q = iadd field, y
  store a, q-8
  return a
}
"#;
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        let words = |src: &str| code_words(&compile_one(triple, src, "lookup").code);
        let code = words(src);
        // MOVZ base; LDR [base, i, LSL #3]; ADD tmp, base, j, LSL #3; STR [tmp, #16].
        let bases: Vec<_> = code.iter().filter(|&&w| w & !31 == 0xd2c8_0020).collect();
        assert_eq!(bases.len(), 1, "{triple}: {code:08x?}");
        let rn = (bases[0] & 31) << 5;
        assert!(code.iter().any(|&w| w & 0xffe0_ffe0 == 0xf860_7800 | rn), "{code:08x?}");
        let add = code.iter().find(|&&w| w & 0xffe0_ffe0 == 0x8b00_0c00 | rn).unwrap();
        assert!(code.iter().any(|&w| w & !31 == 0xf900_0800 | ((add & 31) << 5)), "{code:08x?}");

        // A shared shift remains available to an integer user.
        let shared = words(&src.replace("return a", "z = bxor a, x\n  return z"));
        assert!(shared.iter().any(|&w| w & 0xffe0_fc00 == 0xf860_7800), "{shared:08x?}");
        // Do not keep a rematerialized base live through a call.
        let call = format!("decl @observe(i64) import\n{}", src.replace("  y = ", "  call @observe(a)\n  y = "));
        let code = words(&call);
        assert_eq!(code.iter().filter(|&&w| w & !31 == 0xd2c8_0020).count(), 2, "{code:08x?}");
        // A shared address, incompatible shift, or ordinary field cannot use this fold.
        for other in [
            src.replace("return a", "return p"),
            src.replace("iconst.i64 3\n", "iconst.i64 2\n"),
            src.replace("70373039144960", "4096"),
        ] {
            let code = words(&other);
            assert!(!code.iter().any(|&w| w & 0xffe0_fc00 == 0xf860_7800), "{other}\n{code:08x?}");
        }
    }
}

#[test]
fn wide_indexed_displacement_limits() {
    let load = |base: i64, offset: i32| {
        let src = format!("func @get(i64) -> i64 export {{
block0(i: i64):
  k = iconst.i64 {base}
  n = iconst.i64 3
  x = ishl i, n
  p = iadd k, x
  a = load.i64 volatile p{offset:+}
  return a
}}
");
        code_words(&compile_one("aarch64-apple-darwin", &src, "get").code)
    };
    let base = 0x4001_0000_0000;
    for off in [255, 256, 257, 32760, 32768] {
        let code = load(base, off);
        let word = match off {
            255 => 0xf84f_f000, // LDUR #255
            256 => 0xf940_8000, // LDR #256
            32760 => 0xf97f_fc00, // LDR #4095 * 8
            _ => 0xf860_7800, // Unencodable field: use the full constant.
        };
        let mask = if word == 0xf860_7800 { 0xffe0_fc00 } else { 0xffff_fc00 };
        assert!(code.iter().any(|&w| w & mask == word), "{off}: {code:08x?}");
    }
    // Combine the address and the signed memory offset modulo 2^64.
    assert_eq!(load(i64::MAX, 1), load(i64::MIN, 0));
    assert_eq!(load(-base + 24, -8), load(-base, 16));
}

#[test]
fn large_field_offsets_use_a_shifted_page_and_small_displacement() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for ty in ["i8", "i16", "i32", "i64", "f64"] {
        for off in [0x123458i64, -0x123458, 0x123003, 0x123ffe] {
            for store in [false, true] {
                let body = if store { format!("  store value, p{off:+}\n  return\n") }
                    else { format!("  value = load.{ty} p{off:+}\n  return value\n") };
                let sig = if store { format!("i64, {ty}) export {{\nblock0(p: i64, value: {ty}):") }
                    else { format!("i64) -> {ty} export {{\nblock0(p: i64):") };
                let m = parse_module(&format!("func @access({sig}\n{body}}}\n")).unwrap();
                let f = m.body(m.decls.func_by_name("access").unwrap()).unwrap();
                let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
                assert_eq!(code.len(), 12, "{ty} {off} store={store}: {code:02x?}");
            }
        }
    }
}

#[test]
fn large_addends_use_two_immediates_when_the_constant_is_not_shared() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for ty in ["i32", "i64"] {
        for k in [0x123458i64, -0x123458] {
            for op in ["iadd", "isub"] {
                let m = parse_module(&format!("func @offset({ty}) -> {ty} export {{\nblock0(p: {ty}):\n  k = iconst.{ty} {k}\n  r = {op} p, k\n  return r\n}}\n")).unwrap();
                let f = m.body(m.decls.func_by_name("offset").unwrap()).unwrap();
                let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
                assert_eq!(code.len(), 12, "{ty} {op} {k}: {code:02x?}");
            }
        }
    }
}

#[test]
fn nearby_large_fields_share_the_adjusted_base() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let m = parse_module("func @fields(i64, i64, i64, i64, i64) -> i64, i64, i64, i64 export {\nblock0(x0: i64, x1: i64, x2: i64, x3: i64, p: i64):\n  a = load.i64 p+1191936\n  b = load.i64 p+1191944\n  c = load.i64 p+1191968\n  d = load.i64 p+1191976\n  return a, b, c, d\n}\n").unwrap();
    let f = m.body(m.decls.func_by_name("fields").unwrap()).unwrap();
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    assert_eq!(code.len(), 16, "{code:02x?}");
}

#[test]
fn adjusted_field_addresses_survive_a_single_predecessor_branch() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let m = parse_module("func @fields(i64, i64) -> i64 export {\nblock0(p: i64, tag: i64):\n  a = load.i64 p+1191936\n  brif tag, block1, block2\nblock1:\n  b = load.i64 p+1191968\n  c = iadd a, b\n  return c\nblock2:\n  return a\n}\n").unwrap();
    let f = m.body(m.decls.func_by_name("fields").unwrap()).unwrap();
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    let bases = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
        .filter(|w| w & 0xffc0_001f == 0x9140_0011).count();
    assert_eq!(bases, 1, "{code:02x?}");
}

#[test]
fn expensive_integer_constants_use_one_literal_load() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let bits = 0x1234_5678_9abc_def0u64;
    let m = parse_module(&format!("func @constant() -> i64 export {{\nblock0:\n  v = iconst.i64 {bits}\n  return v\n}}\n")).unwrap();
    let f = m.body(m.decls.func_by_name("constant").unwrap()).unwrap();
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    let word = u32::from_le_bytes(code[..4].try_into().unwrap());
    assert_eq!(word & 0xff00_0000, 0x5800_0000, "{code:02x?}");
    let offset = (((word >> 5) & 0x7ffff) * 4) as usize;
    assert_eq!(u64::from_le_bytes(code[offset..offset + 8].try_into().unwrap()), bits);
}

#[test]
fn exhaustive_jump_tables_do_not_test_the_unreachable_default() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for unreachable in [false, true] {
        let mut m = parse_module("func @dispatch(i64, i64) -> i64 export {\nblock0(tag: i64, p: i64):\n  switch tag, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n  a = load.i64 p\n  return a\nblock2:\n  b = load.i64 p+8\n  return b\nblock3:\n  c = load.i64 p+16\n  return c\nblock4:\n  d = load.i64 p+32\n  return d\nblock5:\n  trap 1\n}\n").unwrap();
        m.decls.unreachable_traps = unreachable;
        let f = m.body(m.decls.func_by_name("dispatch").unwrap()).unwrap();
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        let bounds = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
            .filter(|w| w & 0xff00_0010 == 0x5400_0000).count();
        assert_eq!(bounds, usize::from(!unreachable), "{code:02x?}");
    }
}

#[test]
fn identical_jump_table_targets_collapse_after_tail_merging() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let m = parse_module("func @dispatch(i64) -> i64 export {\nblock0(tag: i64):\n  switch tag, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n  a = iconst.i64 42\n  jump block6(a)\nblock2:\n  b = iconst.i64 42\n  jump block6(b)\nblock3:\n  c = iconst.i64 42\n  jump block6(c)\nblock4:\n  d = iconst.i64 42\n  jump block6(d)\nblock5:\n  miss = iconst.i64 7\n  return miss\nblock6(result: i64):\n  return result\n}\n").unwrap();
    let f = m.body(m.decls.func_by_name("dispatch").unwrap()).unwrap();
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    let indirect = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
        .filter(|w| w & 0xffff_fc1f == 0xd61f_0000).count();
    assert_eq!(indirect, 0, "{code:02x?}");
}

/// `match len & 3 { 0 => {}, 1 => .., 2 => .., 3 => .. }` storing the bytes
/// left after a copy, as `miniz_oxide`'s `transfer` does, with `cases`
/// arms (the last ones store at further offsets).
fn storing_switch(cases: u32) -> String {
    use std::fmt::Write as _;
    let list = (0..cases).map(|k| format!("{k}: block{}", k + 1)).collect::<Vec<_>>().join(", ");
    let mut ir = format!("func @tail(i64, i64, i8) export {{\nblock0(n: i64, p: i64, b: i8):\n  switch n, block{} [{list}]\n", cases + 1);
    for k in 0..cases {
        writeln!(ir, "block{}:", k + 1).unwrap();
        for at in 0..k {
            writeln!(ir, "  store b, p+{at}").unwrap();
        }
        ir.push_str("  return\n");
    }
    write!(ir, "block{}:\n  return\n}}\n", cases + 1).unwrap();
    ir
}

#[test]
fn small_switches_over_stores_branch_on_compares() {
    let indirect = |w: &[u32]| w.iter().filter(|&&w| w & 0xffff_fc1f == 0xd61f_0000).count();
    for triple in AARCH64_TARGETS {
        let few = code_words(&compile_one(triple, &storing_switch(4), "tail").code);
        assert_eq!(indirect(&few), 0, "{triple}: {few:08x?}");
        let many = code_words(&compile_one(triple, &storing_switch(10), "tail").code);
        assert_eq!(indirect(&many), 1, "{triple}: {many:08x?}");
    }
}

#[test]
fn boolean_comparisons_use_conditional_compare() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for op in ["band", "bor"] {
        let m = parse_module(&format!("func @compare(i64, i64, i64, i64) -> i8 export {{\nblock0(a: i64, b: i64, c: i64, d: i64):\n  x = icmp slt a, b\n  y = icmp uge c, d\n  z = {op} x, y\n  return z\n}}\n")).unwrap();
        let f = m.body(m.decls.func_by_name("compare").unwrap()).unwrap();
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        let ccmp = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
            .filter(|w| w & 0x7fe0_0c10 == 0x7a40_0000).count();
        assert_eq!(ccmp, 1, "{op}: {code:02x?}");
    }
}


#[test]
fn multiplies_by_a_successor_are_one_madd() {
    use forge_aarch64::abi::Platform;
    use forge_aarch64::lower::{Lower, LowerCtx};
    use forge_ir::parse::parse_module;

    let lower = |body: &str| -> Vec<MInst> {
        let src = format!("func @f(i32, i32) -> i32 export {{\nblock0(x: i32, y: i32):\n{body}}}\n");
        let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let mut c = LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: true, fp16: true, x18: false, cur_block: 0 }.run().unwrap();
        std::mem::take(&mut c.insts)
    };
    // `s * (s + 1)`: `madd s, s, s`, no `add #1`; `x * (1 + y)` too.
    let madd = |v: &[MInst]| v.iter().filter(|i| matches!(**i, MInst::AluRRRR { op: Alu3Op::Madd, rn, ra, .. } if rn == ra)).count();
    for body in ["  o = iconst.i32 1\n  t = iadd x, o\n  r = imul x, t\n  return r\n", "  o = iconst.i32 1\n  t = iadd o, y\n  r = imul t, x\n  return r\n"] {
        let v = lower(body);
        assert_eq!((madd(&v), v.iter().filter(|i| matches!(i, MInst::AluRRImm12 { .. })).count()), (1, 0), "{v:?}");
    }
    // `x + 1` is read again: `add; mul`.
    let v = lower("  o = iconst.i32 1\n  t = iadd y, o\n  r0 = imul x, t\n  r = bxor r0, t\n  return r\n");
    assert_eq!(madd(&v), 0, "{v:?}");
}

#[test]
fn accumulate_multiply_and_shift_is_madd_plus_shifted_add() {
    use forge_aarch64::abi::Platform;
    use forge_aarch64::lower::{Lower, LowerCtx};
    use forge_ir::parse::parse_module;

    let lower = |ty: &str, body: &str| -> Vec<MInst> {
        let src = format!("func @f({ty}, {ty}, {ty}, {ty}) -> {ty} export {{\nblock0(acc: {ty}, a: {ty}, b: {ty}, x: {ty}):\n{body}}}\n");
        let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let mut c = LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: true, fp16: true, x18: false, cur_block: 0 }.run().unwrap();
        std::mem::take(&mut c.insts)
    };
    for (ty, sz) in [("i64", Size::X), ("i32", Size::W)] {
        for (op, shift) in [("ushr", ShiftOp::Lsr), ("sshr", ShiftOp::Asr), ("ishl", ShiftOp::Lsl)] {
            let body = format!("  p = imul a, b\n  k = iconst.{ty} 11\n  s = {op} x, k\n  t = iadd p, s\n  r = iadd acc, t\n  return r\n");
            let v = lower(ty, &body);
            let madd = v.iter().find(|i| matches!(i, MInst::AluRRRR { op: Alu3Op::Madd, sz: s, .. } if *s == sz)).copied().unwrap_or_else(|| panic!("{ty} {op}: no madd: {v:?}"));
            let MInst::AluRRRR { rd, .. } = madd else { unreachable!() };
            assert!(v.iter().any(|i| matches!(*i, MInst::AluRRRShift { op: AluOp::Add, sz: s, rn, shift: sh, amt: 11, .. } if s == sz && rn == rd && sh == shift)), "{ty} {op}: {v:?}");
            assert!(!v.iter().any(|i| matches!(*i, MInst::Bfm { rn, immr: 11, .. } if rn == rd)), "{ty} {op}: standalone shift left in: {v:?}");
        }
    }
    // Shared inner addition and shared shift keep the generic lowering.
    let shared = lower("i64", "  p = imul a, b\n  k = iconst.i64 11\n  s = ushr x, k\n  t = iadd p, s\n  r = iadd acc, t\n  y = bxor t, s\n  return y\n");
    assert!(!shared.iter().any(|i| matches!(i, MInst::AluRRRShift { op: AluOp::Add, .. })), "{shared:?}");
    // A single-use non-hoisted constant factor must keep the generic
    // strength-reduced shifted adds, not become a materialized `madd`.
    let constant = lower("i64", "  c = iconst.i64 24\n  p = imul a, c\n  k = iconst.i64 11\n  s = ushr x, k\n  t = iadd p, s\n  r = iadd acc, t\n  return r\n");
    assert!(!constant.iter().any(|i| matches!(i, MInst::AluRRRR { op: Alu3Op::Madd | Alu3Op::Msub, .. })), "{constant:?}");
}

#[test]
fn flags_feed_selects_and_increments_without_a_cset() {
    use forge_aarch64::abi::Platform;
    use forge_aarch64::lower::{Lower, LowerCtx};
    use forge_aarch64::regs::zr;
    use forge_ir::parse::parse_module;

    let lower = |params: &str, body: &str| -> Vec<MInst> {
        let types = params.split(", ").map(|p| p.split(": ").nth(1).unwrap()).collect::<Vec<_>>().join(", ");
        let src = format!("func @f({types}) -> i64 export {{\nblock0({params}):\n{body}}}\n");
        let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let mut c = LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: true, fp16: true, x18: false, cur_block: 0 }.run().unwrap();
        std::mem::take(&mut c.insts)
    };
    // `cset` is `csinc rd, zr, zr`; `cinc` is `csinc rd, rn, rn`; `tst` is `ands zr`.
    let count = |v: &[MInst], p: &dyn Fn(&MInst) -> bool| v.iter().filter(|&i| p(i)).count();
    let cset = |i: &MInst| matches!(*i, MInst::CSel { op: CselOp::Csinc, rn, rm, .. } if rn == zr() && rm == zr());
    let cinc = |i: &MInst| matches!(*i, MInst::CSel { op: CselOp::Csinc, rn, rm, .. } if rn == rm && rn != zr());
    let csel = |i: &MInst| matches!(*i, MInst::CSel { op: CselOp::Csel, .. });
    let tst = |i: &MInst| matches!(*i, MInst::AluRRImmLogic { op: AluOp::Ands, rd, .. } if rd == zr());
    let cmp = |i: &MInst| matches!(*i, MInst::AluRRR { op: AluOp::Subs, rd, .. } if rd == zr());
    let arith = |op: AluOp| move |i: &MInst| matches!(*i, MInst::AluRRR { op: o, rd, .. } | MInst::AluRRImm12 { op: o, rd, .. } if o == op && rd != zr());

    // A compare shared by a select and `n += c as usize` (a stable sort's
    // partition step): compared at each (the emitter drops the repeat),
    // `csel` and `cinc`, no 0/1 value.
    let part = "  c = icmp slt a, b\n  s = select c, x, b\n  e = uext.i64 c\n  m = iadd n, e\n  r = bxor s, m\n  return r\n";
    let v = lower("a: i64, b: i64, x: i64, n: i64", part);
    assert_eq!((count(&v, &cset), count(&v, &cinc), count(&v, &csel), count(&v, &cmp)), (0, 1, 1, 2), "{v:?}");

    // Shared by a select and the block's branch: the branch compares too.
    let selbr = "  c = icmp ult a, b\n  s = select c, x, b\n  brif c, block1, block2\nblock1:\n  return s\nblock2:\n  k = iconst.i64 7\n  t = iadd s, k\n  return t\n";
    let v = lower("a: i64, b: i64, x: i64", selbr);
    assert_eq!((count(&v, &cset), count(&v, &cmp)), (0, 2), "{v:?}");
    assert!(v.iter().any(|i| matches!(i, MInst::CondBr { kind: CondBrKind::Cond(_), .. })), "{v:?}");

    // The compare also has a use that needs its value: the 0/1 value
    // stays, and the increment adds it (no compare made again for it).
    let kept = "  c = icmp slt a, b\n  s = select c, x, b\n  e = uext.i64 c\n  m = iadd n, e\n  r = bxor s, m\n  w = uext.i64 c\n  y = bxor r, w\n  return y\n";
    let v = lower("a: i64, b: i64, x: i64, n: i64", kept);
    assert_eq!((count(&v, &cset), count(&v, &cinc)), (1, 0), "{v:?}");

    // `saturating_sub`: `subs; csel`.
    let satsub = "  v, f = usub_overflow a, b\n  z = iconst.i64 0\n  r = select f, z, v\n  return r\n";
    let v = lower("a: i64, b: i64", satsub);
    assert_eq!((count(&v, &cset), count(&v, &tst), count(&v, &arith(AluOp::Subs)), count(&v, &csel)), (0, 0, 1, 1), "{v:?}");

    // The carry into the high half of a 128-bit sum: `adds; adc`, the
    // `adc` right after the `adds` (nothing between them touches NZCV).
    let carry = "  lo, c = uadd_overflow alo, blo\n  cx = uext.i64 c\n  t = iadd ahi, bhi\n  hi = iadd t, cx\n  r = bxor hi, lo\n  return r\n";
    let v = lower("alo: i64, ahi: i64, blo: i64, bhi: i64", carry);
    let adc = |op: AluOp| move |i: &MInst| matches!(*i, MInst::AluRRR { op: o, .. } if o == op);
    assert_eq!(
        (count(&v, &cset), count(&v, &cinc), count(&v, &arith(AluOp::Add)), count(&v, &arith(AluOp::Adds)), count(&v, &adc(AluOp::Adc))),
        (0, 0, 0, 1, 1),
        "{v:?}"
    );
    let at = v.iter().position(|i| adc(AluOp::Adc)(i)).unwrap();
    assert!(arith(AluOp::Adds)(&v[at - 1]), "{v:?}");
    // The other way round, and with a sum whose operands are both read.
    let swapped = carry.replace("hi = iadd t, cx", "hi = iadd cx, t");
    let v = lower("alo: i64, ahi: i64, blo: i64, bhi: i64", &swapped);
    assert_eq!((count(&v, &cinc), count(&v, &adc(AluOp::Adc))), (0, 1), "{v:?}");
    // The sum of the high halves is used elsewhere too: it stays, `cinc`.
    let shared = carry.replace("r = bxor hi, lo", "r0 = bxor hi, lo\n  r = bxor r0, t");
    let v = lower("alo: i64, ahi: i64, blo: i64, bhi: i64", &shared);
    assert_eq!((count(&v, &cinc), count(&v, &adc(AluOp::Adc)), count(&v, &arith(AluOp::Add))), (1, 0, 1), "{v:?}");
    // Two carries into one high half (`c1 += c0 >> 51` after `c1`'s own
    // last product): `adc` for the first, `cinc` for the second; no 0/1
    // value in a register.
    let two = "  lo, c = uadd_overflow alo, blo\n  cx = uext.i64 c\n  t = iadd ahi, bhi\n  hi = iadd t, cx\n  lo2, c2 = uadd_overflow lo, k\n  cx2 = uext.i64 c2\n  hi2 = iadd hi, cx2\n  r = bxor hi2, lo2\n  return r\n";
    let v = lower("alo: i64, ahi: i64, blo: i64, bhi: i64, k: i64", two);
    assert_eq!(
        (count(&v, &cset), count(&v, &cinc), count(&v, &arith(AluOp::Add)), count(&v, &adc(AluOp::Adc)), count(&v, &arith(AluOp::Adds))),
        (0, 1, 0, 1, 2),
        "{v:?}"
    );
    // A widened word is no 0/1 value: `adc` takes it.
    let wide = "  lo, c = uadd_overflow alo, blo\n  cx = uext.i64 c\n  w = trunc.i32 bhi\n  wx = uext.i64 w\n  t = iadd ahi, wx\n  hi = iadd t, cx\n  r = bxor hi, lo\n  return r\n";
    let v = lower("alo: i64, ahi: i64, blo: i64, bhi: i64", wide);
    assert_eq!((count(&v, &cinc), count(&v, &adc(AluOp::Adc))), (0, 1), "{v:?}");
    // A borrow is no carry: `x + borrow` stays `subs; cinc lo`.
    let borrow_add = "  lo, c = usub_overflow alo, blo\n  cx = uext.i64 c\n  t = iadd ahi, bhi\n  hi = iadd t, cx\n  r = bxor hi, lo\n  return r\n";
    let v = lower("alo: i64, ahi: i64, blo: i64, bhi: i64", borrow_add);
    assert_eq!((count(&v, &cinc), count(&v, &adc(AluOp::Adc)), count(&v, &adc(AluOp::Sbc))), (1, 0, 0), "{v:?}");
    // The borrow out of the low half of a 128-bit difference: `subs; sbc`.
    let borrow = "  lo, c = usub_overflow alo, blo\n  cx = uext.i64 c\n  t = isub ahi, bhi\n  hi = isub t, cx\n  r = bxor hi, lo\n  return r\n";
    let v = lower("alo: i64, ahi: i64, blo: i64, bhi: i64", borrow);
    assert_eq!(
        (count(&v, &cset), count(&v, &arith(AluOp::Sub)), count(&v, &arith(AluOp::Subs)), count(&v, &adc(AluOp::Sbc))),
        (0, 0, 1, 1),
        "{v:?}"
    );
    let at = v.iter().position(|i| adc(AluOp::Sbc)(i)).unwrap();
    assert!(arith(AluOp::Subs)(&v[at - 1]), "{v:?}");
    // `x - borrow` alone: `sbc x, xzr`; `0 - borrow`: `sbc xzr, xzr`.
    let minus = "  lo, c = usub_overflow a, b\n  cx = uext.i64 c\n  hi = isub x, cx\n  r = bxor hi, lo\n  return r\n";
    let v = lower("a: i64, b: i64, x: i64", minus);
    assert!(v.iter().any(|i| matches!(*i, MInst::AluRRR { op: AluOp::Sbc, rm, rn, .. } if rm == zr() && rn != zr())), "{v:?}");
    assert_eq!(count(&v, &cset), 0, "{v:?}");
    let v = lower("a: i64, b: i64, x: i64", &minus.replace("hi = isub x, cx", "z = iconst.i64 0\n  hi = isub z, cx"));
    assert!(v.iter().any(|i| matches!(*i, MInst::AluRRR { op: AluOp::Sbc, rm, rn, .. } if rm == zr() && rn == zr())), "{v:?}");
    // A carry is no borrow: `x - carry` takes the 0/1 value.
    let v = lower("a: i64, b: i64, x: i64", &minus.replace("usub_overflow", "uadd_overflow"));
    assert_eq!(count(&v, &adc(AluOp::Sbc)), 0, "{v:?}");

    // A select sunk into the jump that passes it on: the subtraction must
    // stay before `w`, which reads its value, so its flag is made and tested.
    let sunk = "  v, f = usub_overflow a, b\n  z = iconst.i64 0\n  s = select f, z, v\n  w = iadd v, v\n  y = imul w, w\n  jump block1(s, w, y)\nblock1(p: i64, q: i64, u: i64):\n  r1 = bxor p, q\n  r = bxor r1, u\n  return r\n";
    let v = lower("a: i64, b: i64", sunk);
    assert_eq!(count(&v, &cset), 1, "{v:?}");
    let sub = v.iter().position(|i| arith(AluOp::Subs)(i)).expect("subs");
    let add = v.iter().position(|i| matches!(*i, MInst::AluRRR { op: AluOp::Add, .. })).expect("add");
    assert!(sub < add, "{v:?}");
}

/// Constants that need no register:
/// - an overflow op of a constant whose negation is an immediate is the
///   opposite operation of that immediate (`x + (-1)`: `subs x, #1`), which
///   sets the same flags; the sign bit, whose negation is itself, stays a
///   register;
/// - adding or subtracting the sign bit flips it: `eor`;
/// - min/max against 0, 1 or all ones: `cmp`/`cmn` with an immediate and
///   `csel`/`csinc`/`csinv` of the zero register, the constant either side.
#[test]
fn small_negative_and_sign_bit_constants_need_no_register() {
    use forge_aarch64::abi::Platform;
    use forge_aarch64::lower::{Lower, LowerCtx};
    use forge_aarch64::regs::zr;
    use forge_ir::parse::parse_module;

    let lower = |params: &str, ret: &str, body: &str| -> Vec<MInst> {
        let types = params.split(", ").map(|p| p.split(": ").nth(1).unwrap()).collect::<Vec<_>>().join(", ");
        let src = format!("func @f({types}) -> {ret} export {{\nblock0({params}):\n{body}}}\n");
        let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let mut c = LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: true, fp16: true, x18: false, cur_block: 0 }.run().unwrap();
        std::mem::take(&mut c.insts)
    };
    let size = |ty: &str| if ty == "i64" { Size::X } else { Size::W };
    let consts = |v: &[MInst]| v.iter().filter(|i| matches!(i, MInst::LoadConst { .. })).count();
    let imm = |v: &[MInst], op: AluOp, sz: Size, n: u16, shifted: bool| {
        v.iter()
            .filter(|i| matches!(**i, MInst::AluRRImm12 { op: o, sz: s, imm, lsl12, .. } if o == op && s == sz && imm == n && lsl12 == shifted))
            .count()
    };

    for (op, ty, k, want, n, shifted) in [
        ("sadd_overflow", "i64", "-1", AluOp::Subs, 1, false),
        ("uadd_overflow", "i32", "-1", AluOp::Subs, 1, false),
        ("uadd_overflow", "i64", "-4095", AluOp::Subs, 4095, false),
        ("usub_overflow", "i64", "-4096", AluOp::Adds, 1, true),
        ("ssub_overflow", "i32", "-5", AluOp::Adds, 5, false),
        ("ssub_overflow", "i64", "7", AluOp::Subs, 7, false),
    ] {
        let body = format!("  k = iconst.{ty} {k}\n  v, o = {op} a, k\n  e = uext.{ty} o\n  r = bxor v, e\n  return r\n");
        let v = lower(&format!("a: {ty}"), ty, &body);
        assert_eq!((consts(&v), imm(&v, want, size(ty), n, shifted)), (0, 1), "{op}.{ty} {k}: {v:?}");
    }
    for (ty, k) in [("i64", "0x8000000000000000"), ("i32", "0x80000000")] {
        let body = format!("  k = iconst.{ty} {k}\n  v, o = sadd_overflow a, k\n  e = uext.{ty} o\n  r = bxor v, e\n  return r\n");
        let v = lower(&format!("a: {ty}"), ty, &body);
        assert_eq!(consts(&v), 1, "sadd_overflow.{ty} {k}: {v:?}");
    }

    for (op, ty, k) in [
        ("iadd", "i64", "0x8000000000000000"),
        ("isub", "i64", "-9223372036854775808"),
        ("iadd", "i32", "0x80000000"),
        ("isub", "i32", "-2147483648"),
    ] {
        let v = lower(&format!("a: {ty}"), ty, &format!("  k = iconst.{ty} {k}\n  r = {op} a, k\n  return r\n"));
        let eor = v.iter().filter(|i| matches!(**i, MInst::AluRRImmLogic { op: AluOp::Eor, sz, .. } if sz == size(ty))).count();
        assert_eq!((consts(&v), eor), (0, 1), "{op}.{ty} {k}: {v:?}");
    }

    let sel = |v: &[MInst], op: CselOp| v.iter().filter(|i| matches!(**i, MInst::CSel { op: o, rm, .. } if o == op && rm == zr())).count();
    for (op, ty, k, cmp, n, csel) in [
        ("smax", "i64", "0", AluOp::Subs, 0, CselOp::Csel),
        ("umax", "i64", "1", AluOp::Subs, 1, CselOp::Csinc),
        ("umin", "i32", "1", AluOp::Subs, 1, CselOp::Csinc),
        ("smin", "i64", "-1", AluOp::Adds, 1, CselOp::Csinv),
        ("smax", "i32", "-1", AluOp::Adds, 1, CselOp::Csinv),
    ] {
        for swap in [false, true] {
            let expr = if swap { format!("{op} k, a") } else { format!("{op} a, k") };
            let v = lower(&format!("a: {ty}"), ty, &format!("  k = iconst.{ty} {k}\n  r = {expr}\n  return r\n"));
            assert_eq!((consts(&v), imm(&v, cmp, size(ty), n, false), sel(&v, csel)), (0, 1, 1), "{expr}.{ty} {k}: {v:?}");
        }
    }
    // Any other constant is a register, as before.
    let v = lower("a: i64", "i64", "  k = iconst.i64 2\n  r = umax a, k\n  return r\n");
    assert_eq!(consts(&v), 1, "{v:?}");
}

/// `sbfm`, `bfm` or `ubfm` (`lsl`, `lsr`, `asr`, `ubfx`, ...).
fn is_bitfield(w: u32) -> bool {
    w & 0x1f80_0000 == 0x1300_0000
}

/// The bit a `tbz` or `tbnz` tests.
fn tested_bit(w: u32) -> Option<u32> {
    (w & 0x7e00_0000 == 0x3600_0000).then_some(((w >> 31) << 5) | ((w >> 19) & 31))
}

/// `tst rn, #imm` (`ands zr, rn, #imm`).
fn is_tst_imm(w: u32) -> bool {
    w & 0x7f80_001f == 0x7200_001f
}

/// `and rd, rn, #imm`.
fn is_and_imm(w: u32) -> bool {
    w & 0x7f80_0000 == 0x1200_0000
}

#[test]
fn single_bits_are_read_in_place() {
    let words = |src: &str| code_words(&compile_one("aarch64-apple-darwin", src, "f").code);
    // Bit 62 through a right shift, as a value: `ubfx x0, x0, #62, #1`,
    // no compare and `cset`.
    for (shift, k, mask) in [("ushr", 62, 1), ("sshr", 60, 4), ("ushr", 59, 8)] {
        let w = words(&format!(
            "func @f(i64) -> i64 export {{\nblock0(a: i64):\n  k = iconst.i64 {k}\n  s = {shift} a, k\n  m = iconst.i64 {mask}\n  t = band s, m\n  z = iconst.i64 0\n  c = icmp ne t, z\n  r = uext.i64 c\n  return r\n}}\n"
        ));
        assert_eq!(w.len(), 2, "{shift} {k} {mask}: {w:08x?}");
        assert_eq!(w[0] & !0x3ff, 0xd37e_f800, "{shift} {k} {mask}: {w:08x?}");
        assert_eq!(w[1], RET_WORD);
    }
    // As a branch: `tbz`/`tbnz x0, #62`, no extraction.
    for cc in ["eq", "ne"] {
        let w = words(&format!(
            "func @f(i64, i64, i64) -> i64 export {{\nblock0(a: i64, b: i64, d: i64):\n  k = iconst.i64 62\n  s = ushr a, k\n  m = iconst.i64 1\n  t = band s, m\n  z = iconst.i64 0\n  c = icmp {cc} t, z\n  brif c, block1, block2\nblock1:\n  return b\nblock2:\n  return d\n}}\n"
        ));
        assert_eq!(w.iter().filter_map(|&w| tested_bit(w)).collect::<Vec<_>>(), [62], "{cc}: {w:08x?}");
        assert!(!w.iter().any(|&w| is_bitfield(w)), "{cc}: {w:08x?}");
    }
}

#[test]
fn masked_conditions_test_the_mask_without_making_it() {
    let words = |src: &str| code_words(&compile_one("aarch64-apple-darwin", src, "f").code);
    for (ty, mask) in [("i64", "0xff0"), ("i64", "0x8000000000000000"), ("i32", "0x30")] {
        // `select (a & m) == 0, d, b`, and `select a & m, b, d`.
        for pick in [format!("  z = iconst.{ty} 0\n  c = icmp eq t, z\n  r = select c, d, b\n"), "  r = select t, b, d\n".to_string()] {
            let src = format!(
                "func @f({ty}, i64, i64) -> i64 export {{\nblock0(a: {ty}, b: i64, d: i64):\n  m = iconst.{ty} {mask}\n  t = band a, m\n{pick}  return r\n}}\n"
            );
            let w = words(&src);
            let tst = w.iter().filter(|&&w| is_tst_imm(w)).count();
            assert_eq!((tst, w.iter().any(|&w| is_and_imm(w))), (1, false), "{src}{w:08x?}");
        }
    }
}

#[test]
fn shared_left_shifts_fold_into_additions() {
    for (k, folded) in [(3u32, true), (5, false)] {
        let src = format!(
            "func @f(i64, i64, i64) -> i64 export {{\nblock0(a: i64, b: i64, d: i64):\n  k = iconst.i64 {k}\n  t = ishl a, k\n  x = iadd b, t\n  y = isub d, t\n  r = bxor x, y\n  return r\n}}\n"
        );
        let w = code_words(&compile_one("aarch64-apple-darwin", &src, "f").code);
        // `add`/`sub` (shifted register) with `lsl #k`.
        let shifted = w.iter().filter(|&&w| w & 0x1f20_0000 == 0x0b00_0000 && (w >> 22) & 3 == 0 && (w >> 10) & 63 == k).count();
        let lsl = w.iter().any(|&w| is_bitfield(w));
        assert_eq!((shifted, lsl), if folded { (2, false) } else { (0, true) }, "{k}: {w:08x?}");
    }
}

/// `a` with bits 2, 3 and 24 tested: bit 2 over ~48 KB of code, bit 24 to
/// a trap after it, bit 3 to the next block. The 48 KB (`block4`) add `a`
/// to `a + b` 11 999 times.
fn far_and_near_bit_tests() -> String {
    let mut src = String::from(
        "func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  m4 = iconst.i64 4\n  t4 = band a, m4\n  z4 = iconst.i64 0\n  c4 = icmp ne t4, z4\n  brif c4, block5, block1\n\
         block1:\n  m8 = iconst.i64 8\n  t8 = band a, m8\n  z8 = iconst.i64 0\n  c8 = icmp ne t8, z8\n  brif c8, block2, block3\n\
         block2:\n  r2 = isub a, b\n  return r2\n\
         block3:\n  mt = iconst.i64 0x1000000\n  tt = band a, mt\n  zt = iconst.i64 0\n  ct = icmp ne tt, zt\n  brif ct, block6, block4\n\
         block4:\n  x0 = iadd a, b\n",
    );
    for k in 1..12_000 {
        src += &format!("  x{k} = iadd x{}, a\n", k - 1);
    }
    src += "  return x11999\nblock5:\n  r5 = iadd a, a\n  return r5\nblock6:\n  trap 1\n}\n";
    src
}

#[test]
fn only_the_bit_tests_out_of_reach_hop_over_a_branch() {
    let w = code_words(&compile_one("aarch64-apple-darwin", &far_and_near_bit_tests(), "f").code);
    // `tbz`/`tbnz +8; b far` for the two out of reach (32 KB); the near
    // one stays a single instruction.
    let hop = |i: usize| (w[i] >> 5) & 0x3fff == 2 && w[i + 1] & 0xfc00_0000 == 0x1400_0000;
    let tests: Vec<(u32, bool)> = (0..w.len()).filter_map(|i| tested_bit(w[i]).map(|bit| (bit, hop(i)))).collect();
    assert_eq!(tests, [(2, true), (3, false), (24, true)]);
}

/// Fix the physical registers so these emission tests exercise the requested
/// overlap or copy chain independently of allocator preferences.
fn check_emission(blocks: &[&[MInst]], asm: &str) {
    use forge_aarch64::emit::{EmitCtx, finish};
    use forge_aarch64::lower::{LowerCtx, MBlock};
    use forge_aarch64::regs::{reg_env, x};

    let module = forge_ir::parse::parse_module("func @f(i64) -> i64 export {\nblock0(a: i64):\n  return a\n}\n").unwrap();
    let (_, f) = module.defined_funcs().next().unwrap();
    let mut lc = LowerCtx::default();
    lc.call_infos.push(CallInfo { uses: forge_codegen::PRegSet::EMPTY.with(x(0)), ..Default::default() });
    for (id, block) in blocks.iter().enumerate() {
        let start = lc.insts.len() as u32;
        lc.insts.extend_from_slice(block);
        lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
        lc.emit_seq.push(id as u32);
    }
    lc.num_mblock_ids = blocks.len() as u32;
    let cf = finish(&mut lc, &mut EmitCtx::default(), &reg_env(false), f, &module.decls).unwrap();
    let words = code_words(&cf.code);
    check_assembly(&words, asm);
}

fn check_assembly(words: &[u32], asm: &str) {
    assert_eq!(words.len(), asm.lines().count(), "{asm}\n{words:08x?}");
    if let Some(expected) = assemble(asm) {
        assert_eq!(words, expected, "{asm}\n{words:08x?}");
    }
}

#[test]
fn copies_use_the_final_destination_or_the_original_live_source() {
    use forge_aarch64::regs::xr;
    let mov = |d, s| MInst::Mov { rd: xr(d), rm: xr(s) };
    let store = |t, n| MInst::Store { op: StoreOp::X64, rt: xr(t), mem: AMode::RegOff { rn: xr(n), off: 0 } };
    let add = |d, n| MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(d), rn: xr(n), imm: 7, lsl12: false };
    let ret = MInst::Ret { info: 0 };
    check_emission(&[&[add(9, 1), mov(10, 9), mov(0, 10), ret]], "add x0, x1, #7\nret");
    check_emission(&[&[mov(9, 2), mov(10, 9), store(9, 1), store(10, 0), ret]],
        "mov x9, x2\nmov x10, x2\nstr x9, [x1]\nstr x10, [x0]\nret");
    // When the old value has a second reader, it survives a write to its root.
    check_emission(&[&[mov(9, 2), add(2, 1), store(9, 1), mov(0, 9), ret]],
        "mov x9, x2\nadd x2, x1, #7\nstr x9, [x1]\nmov x0, x9\nret");
    check_emission(&[&[mov(9, 2), add(2, 1), mov(0, 9), ret]], "mov x0, x2\nadd x2, x1, #7\nret");
    // Retargeting the load must preserve an earlier store's input and base.
    let load = MInst::Load { op: LoadOp::X64, rd: xr(9), mem: AMode::RegOff { rn: xr(1), off: 0 } };
    check_emission(&[&[load, store(3, 1), mov(0, 9), ret]], "ldr x0, [x1]\nstr x3, [x1]\nret");
    check_emission(&[&[load, store(3, 0), mov(0, 9), ret]], "ldr x9, [x1]\nstr x3, [x0]\nmov x0, x9\nret");
    // The branch successor still reads the intermediate.
    check_emission(&[&[mov(9, 2), mov(0, 9), MInst::Jump { target: 1 }], &[store(9, 1), ret]],
        "mov x9, x2\nmov x0, x2\nstr x9, [x1]\nret");
}

#[test]
fn constants_reuse_full_register_values() {
    use forge_aarch64::regs::xr;
    let load = |d, sz, value| MInst::LoadConst { sz, rd: xr(d), value };
    let store = |t, off| MInst::Store { op: StoreOp::X64, rt: xr(t), mem: AMode::RegOff { rn: xr(1), off } };
    let ret = MInst::Ret { info: 0 };
    check_emission(&[&[
        load(9, Size::X, 0x12345678), store(9, 0), load(9, Size::W, 0xffff_ffff_1234_5678), store(9, 8),
        load(0, Size::X, 0x12345678), ret,
    ]], "mov x9, #0x5678\nmovk x9, #0x1234, lsl #16\nstr x9, [x1]\nstr x9, [x1, #8]\nmov x0, x9\nret");
    check_emission(&[&[load(0, Size::X, u64::MAX), store(0, 0), load(0, Size::W, u64::MAX), ret]],
        "mov x0, #-1\nstr x0, [x1]\nmov w0, #-1\nret");
}

#[test]
fn result_compares_share_only_the_flags_the_condition_reads() {
    use forge_aarch64::regs::{xr, zr};
    let sub = |op, d, n, k| MInst::AluRRImm12 { op, sz: Size::X, rd: d, rn: xr(n), imm: k, lsl12: false };
    let select = |cond| MInst::CSel { op: CselOp::Csel, sz: Size::X, cond, rd: xr(0), rn: xr(9), rm: xr(2) };
    let ret = MInst::Ret { info: 0 };
    for (cond, asm) in [(Cond::Eq, "subs x9, x1, #7\ncsel x0, x9, x2, eq\nret"),
        (Cond::Hs, "sub x9, x1, #7\ncmp x9, #0\ncsel x0, x9, x2, hs\nret")] {
        check_emission(&[&[sub(AluOp::Sub, xr(9), 1, 7), sub(AluOp::Subs, zr(), 9, 0), select(cond), ret]], asm);
    }
    check_emission(&[&[sub(AluOp::Sub, xr(9), 1, 7), sub(AluOp::Subs, zr(), 1, 7), select(Cond::Hs), ret]],
        "subs x9, x1, #7\ncsel x0, x9, x2, hs\nret");
    for (op, mnemonic) in [(AluOp::Add, "adds"), (AluOp::Ands, "ands")] {
        let alu = MInst::AluRRR { op, sz: Size::X, rd: xr(9), rn: xr(1), rm: xr(2) };
        check_emission(&[&[alu, sub(AluOp::Subs, zr(), 9, 0), select(Cond::Ne), ret]],
            &format!("{mnemonic} x9, x1, x2\ncsel x0, x9, x2, ne\nret"));
    }

}

#[test]
fn paired_accesses_write_back_scaled_positive_and_negative_offsets() {
    use forge_aarch64::regs::{vr, xr};
    let ret = MInst::Ret { info: 0 };
    for (op, fp, spelling, k) in [
        (LoadOp::U32, false, "w", 252), (LoadOp::X64, false, "x", -512), (LoadOp::F32, true, "s", -256),
        (LoadOp::F64, true, "d", 504), (LoadOp::Q128, true, "q", 1008),
    ] {
        let reg = if fp { vr } else { xr };
        let bump = MInst::AluRRImm12 { op: if k > 0 { AluOp::Add } else { AluOp::Sub }, sz: Size::X,
            rd: xr(0), rn: xr(0), imm: i32::unsigned_abs(k) as u16, lsl12: false };
        let load = |off| MInst::LoadPair { op, rd1: reg(2), rd2: reg(3), mem: AMode::RegOff { rn: xr(0), off } };
        let asm = format!("ldp {spelling}2, {spelling}3, [x0], #{k}\nret");
        check_emission(&[&[load(0), bump, ret]], &asm);
        check_emission(&[&[bump, load(-i64::from(k)), ret]], &asm);
    }
    let post = MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(0), rn: xr(0), imm: 32, lsl12: false };
    let store = |a, b| MInst::StorePair { op: StoreOp::Q128, rt1: vr(a), rt2: vr(b), mem: AMode::RegOff { rn: xr(0), off: 0 } };
    check_emission(&[&[store(0, 1), post, ret]], "stp q0, q1, [x0], #32\nret");
    let overlap = MInst::StorePair { op: StoreOp::X64, rt1: xr(1), rt2: xr(0), mem: AMode::RegOff { rn: xr(0), off: 0 } };
    check_emission(&[&[overlap, post, ret]], "stp x1, x0, [x0]\nadd x0, x0, #32\nret");
}

#[test]
fn unsigned_loads_discard_only_masks_covering_every_result_bit() {
    for (ty, mask, asm) in [
        ("i8", 255, "ldrb w0, [x0]\nret"),
        ("i16", 65535, "ldrh w0, [x0]\nret"),
        ("i16", 255, "ldrh w9, [x0]\nand x0, x9, #0xff\nret"),
    ] {
        let src = format!("func @f(i64) -> i64 export {{\nblock0(p: i64):\n  v = load.{ty} p\n  x = uext.i64 v\n  k = iconst.i64 {mask}\n  r = band x, k\n  return r\n}}");
        let words = code_words(&compile_one("aarch64-apple-darwin", &src, "f").code);
        check_assembly(&words, asm);
    }
    let src = "func @f(i32, i32) -> i64 export {\nblock0(a: i32, b: i32):\n  w = band a, b\n  x = uext.i64 w\n  return x\n}";
    check_assembly(&code_words(&compile_one("aarch64-apple-darwin", src, "f").code), "and w0, w0, w1\nret");
}

#[test]
fn scaled_word_extensions_fold_into_arithmetic_and_memory_operands() {
    for (extend, ext) in [("sext", "sxtw"), ("uext", "uxtw")] {
        for (last, asm) in [
            ("r = iadd base, scaled", format!("add x0, x0, w1, {ext} #3\nret")),
            ("r = isub base, scaled", format!("sub x0, x0, w1, {ext} #3\nret")),
            ("p = iadd scaled, base\n  r = load.i64 p", format!("ldr x0, [x0, w1, {ext} #3]\nret")),
        ] {
            let src = format!("func @f(i64, i32) -> i64 export {{\nblock0(base: i64, idx: i32):\n  x = {extend}.i64 idx\n  k = iconst.i64 3\n  scaled = ishl x, k\n  {last}\n  return r\n}}");
            let words = code_words(&compile_one("aarch64-apple-darwin", &src, "f").code);
            check_assembly(&words, &asm);
        }
    }
}

#[test]
fn a_join_forgets_constants_known_on_only_one_incoming_edge() {
    use forge_aarch64::regs::xr;
    let load = |value| MInst::LoadConst { sz: Size::X, rd: xr(9), value };
    let store = |n| MInst::Store { op: StoreOp::X64, rt: xr(9), mem: AMode::RegOff { rn: xr(n), off: 0 } };
    check_emission(&[
        &[MInst::CondBr { kind: CondBrKind::NotZero(xr(0), Size::X), taken: 2, not_taken: 1 }],
        &[load(11), store(1), MInst::Jump { target: 3 }],
        &[load(19), store(2), MInst::Jump { target: 3 }],
        &[load(19), store(3), MInst::Ret { info: 0 }],
    ], "cbnz x0, 1f\nmov x9, #11\nstr x9, [x1]\nb 2f\n1: mov x9, #19\nstr x9, [x2]\n2: mov x9, #19\nstr x9, [x3]\nret");
}

#[test]
fn register_shifts_read_only_the_architectural_count_bits() {
    for (ty, reg, mask) in [("i32", "w", 31), ("i64", "x", 63)] {
        for (op, asm) in [("ishl", "lsl"), ("ushr", "lsr"), ("sshr", "asr"), ("rotr", "ror")] {
            let src = format!("func @f({ty}, {ty}) -> {ty} export {{
block0(a: {ty}, n: {ty}):
  k = iconst.{ty} {mask}
  m = band n, k
  r = {op} a, m
  return r
}}");
            check_assembly(&code_words(&compile_one("aarch64-apple-darwin", &src, "f").code),
                &format!("{asm} {reg}0, {reg}0, {reg}1\nret"));
        }
    }
    // A missing count bit changes the shift (e.g. n=32). A masked
    // value returned to another reader still needs its own definition.
    for (mask, tail) in [(31, "return r"), (63, "store m, p\n  return r")] {
        let src = format!("func @f(i64, i64, i64) -> i64 export {{
block0(a: i64, n: i64, p: i64):
  k = iconst.i64 {mask}
  m = band n, k
  r = ishl a, m
  {tail}
}}");
        let w = code_words(&compile_one("aarch64-apple-darwin", &src, "f").code);
        assert!(w.iter().copied().any(is_and_imm), "{w:08x?}");
        let shift = w.iter().copied().find(|w| w & 0xffe0_fc00 == 0x9ac0_2000).unwrap();
        assert_eq!((shift >> 16) & 31 == 1, mask == 63, "{w:08x?}");
    }
}

#[test]
fn negated_bit_positions_use_a_single_right_rotate() {
    for triple in AARCH64_TARGETS {
        let src = "func @f(i64) -> i64 export {
block0(x: i64):
  bits = clz.i64 x
  n = trunc.i32 bits
  width = iconst.i32 64
  left = isub width, n
  count = uext.i64 left
  one = iconst.i64 1
  r = ishl one, count
  return r
}";
        let w = code_words(&compile_one(triple, src, "f").code);
        assert_eq!(w.len(), 4, "{triple} {w:08x?}");
        let rotate = w[2];
        let (bit, count) = ((rotate >> 5) & 31, (rotate >> 16) & 31);
        let init = format!("mov x{bit}, #1");
        let count_def = format!("clz x{count}, x0");
        let (first, second) = if w[0] & 0xffff_fc00 == 0xdac0_1000 {
            (&count_def, &init)
        } else { (&init, &count_def) };
        let asm = format!("{first}\n{second}\nror x0, x{bit}, x{count}\nret");
        if let Some(reference) = assemble_for(triple, &asm) { assert_eq!(w, reference, "{triple}"); }

        let src = "func @f(i32, i32) -> i32 export {
block0(x: i32, n: i32):
  neg = ineg.i32 n
  r = rotl x, neg
  return r
}";
        let w = code_words(&compile_one(triple, src, "f").code);
        if let Some(reference) = assemble_for(triple, "ror w0, w0, w1\nret") { assert_eq!(w, reference, "{triple}"); }
    }
}

#[test]
fn shifts_rotate_only_a_single_low_bit_and_preserve_shared_counts() {
    for (bit, k, keep, rotates) in [(2, 32, false, false), (1, 31, false, true), (1, 31, true, false), (1, 32, true, true)] {
        let use_count = if keep { "store count, p" } else { "" };
        let src = format!("func @f(i32, i64) -> i32 export {{
block0(n: i32, p: i64):
  k = iconst.i32 {k}
  count = isub k, n
  {use_count}
  bit = iconst.i32 {bit}
  r = ishl bit, count
  return r
}}");
        let w = code_words(&compile_one(AARCH64_TARGETS[0], &src, "f").code);
        assert_eq!(w.iter().any(|w| w & 0x7fe0_fc00 == 0x4b00_0000), keep || !rotates, "{w:08x?}");
        if rotates && k == 31 {
            let ror = w.iter().find(|w| *w & 0xffe0_fc00 == enc_alu_rrr(AluOp::Rorv, Size::W, 0, 0, 0)).unwrap();
            let rd = (ror >> 5) & 31;
            assert!(w.contains(&enc_movwide(2, Size::W, rd, 0x8000, 1)), "{w:08x?}");
        }
        let op = if rotates { AluOp::Rorv } else { AluOp::Lslv };
        assert!(w.iter().any(|w| w & 0xffe0_fc00 == enc_alu_rrr(op, Size::W, 0, 0, 0)), "{w:08x?}");
    }
}

#[test]
fn legalized_wide_shift_tests_bit_six_in_place() {
    let src = "func @f(i128) -> i128 export {
block0(n: i128):
  one = iconst.i128 1
  r = ishl one, n
  return r
}";
    let w = code_words(&compile_one("aarch64-apple-darwin", src, "f").code);
    let tst = enc_logic_imm(AluOp::Ands, Size::X, 31, 0, logical_imm(64, 64).unwrap());
    assert_eq!(w.iter().filter(|&&i| i & !(31 << 5) == tst).count(), 1, "{w:08x?}");
    assert!(!w.iter().any(|&i| is_and_imm(i) || is_bitfield(i)), "{w:08x?}");
    assert_eq!(w.iter().filter(|&&i| i & 0xffe0_0c00 == 0x9a80_0000).count(), 2, "{w:08x?}");
}

#[test]
fn independent_instructions_and_multiple_selects_share_nz_flags() {
    use forge_aarch64::regs::{xr, zr};
    let add = MInst::AluRRR { op: AluOp::Add, sz: Size::W, rd: xr(9), rn: xr(1), rm: xr(2) };
    let store = MInst::Store { op: StoreOp::W32, rt: xr(9), mem: AMode::RegOff { rn: xr(3), off: 0 } };
    let cmp = MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: xr(9), imm: 0, lsl12: false };
    let sel = |rd, cond| MInst::CSel { op: CselOp::Csel, sz: Size::W, cond, rd: xr(rd), rn: xr(1), rm: xr(2) };
    let ret = MInst::Ret { info: 0 };
    check_emission(&[&[add, store, cmp, sel(1, Cond::Eq), sel(0, Cond::Mi), ret]],
        "adds w9, w1, w2\nstr w9, [x3]\ncsel w1, w1, w2, eq\ncsel w0, w1, w2, mi\nret");
    check_emission(&[&[add, store, cmp, sel(1, Cond::Eq), sel(0, Cond::Vs), ret]],
        "add w9, w1, w2\nstr w9, [x3]\ncmp w9, #0\ncsel w1, w1, w2, eq\ncsel w0, w1, w2, vs\nret");
}

#[test]
fn aligned_allocation_bounds_branch_on_the_sign_bit() {
    for (ty, bits) in [("i32", 32), ("i64", 64)] {
        let sign = 1u64 << (bits - 1);
        for (calc, k, below_sign, folded) in [
            ("ishl n, k", 3, 8, true),
            ("ishl n, k", bits + 2, 8, false),
            ("imul k, n", 24, 8, true),
            ("imul n, k", 12, 8, false),
            ("umul_overflow n, k", 40, 8, true),
            ("band n, k", -8, 9, false),
        ] {
            for cc in ["ugt", "ule"] {
                let result = if calc.starts_with("umul") { "p, overflow" } else { "p" };
                let src = format!("func @f({ty}, {ty}) -> {ty} export {{
block0(n: {ty}, other: {ty}):
  k = iconst.{ty} {k}
  {result} = {calc}
  max = iconst.{ty} {}
  c = icmp {cc} p, max
  brif c, block1, block2
block1:
  return p
block2:
  return other
}}", sign - below_sign);
                let w = code_words(&compile_one("aarch64-apple-darwin", &src, "f").code);
                assert_eq!(w.iter().any(|&w| tested_bit(w) == Some(bits as u32 - 1)), folded, "{src}\n{w:08x?}");
            }
        }
    }
}

#[test]
fn dense_switch_loads_its_case_values_with_a_byte_index() {
    let src = "func @f(i64, i64) -> i32 export {
block0(tag: i64, p: i64):
  switch tag, block7 [2: block1, 3: block2, 4: block3, 5: block4, 6: block5, 7: block3, 8: block4, 9: block5, 10: block2]
block1:
  a = iconst.i32 8
  jump block6(a)
block2:
  b = iconst.i32 16
  jump block6(b)
block3:
  c = iconst.i32 32
  jump block6(c)
block4:
  d = iconst.i32 64
  jump block6(d)
block5:
  e = iconst.i32 128
  jump block6(e)
block6(r: i32):
  store r, p
  return r
block7:
  z = iconst.i32 3
  return z
}";
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        let cf = compile_one(triple, src, "f");
        let w = code_words(&cf.code);
        let pc = w.iter().position(|&w| w & 0x9f00_001f == 0x1000_0010).unwrap();
        assert_ne!(w[pc + 2], enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2), "{triple} {w:08x?}");
        let table = cf.code.windows(9).position(|v| v == [8, 16, 32, 64, 128, 32, 64, 128, 16]).unwrap();
        let offset = table as i64 - 4 * pc as i64;
        let idx = (w[pc + 1] >> 16) & 31;
        let rd = w[pc + 1] & 31;
        check_assembly(&w[pc..pc + 2], &format!("adr x16, .+{offset}\nldrb w{rd}, [x16, x{idx}]"));
        assert!(w[..pc].iter().any(|&w| w & 0xff00_0010 == 0x5400_0000), "{triple} lost default guard");
        assert!(cf.relocs.is_empty());
    }
}

const AARCH64_TARGETS: [&str; 3] = [
    "aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc",
];

const SIDE_EXIT_SWITCH: &str = "func @mixed(i64) -> i64 export {
block0(tag: i64):
  switch tag, block5 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block3]
block1:
  a = iconst.i64 8
  return a
block2:
  b = iconst.i64 16
  return b
block3:
  c = iconst.i64 32
  return c
block4:
  d = iconst.i64 64
  return d
block5:
  k = iconst.i64 100
  r = iadd tag, k
  return r
}";

#[test]
fn nonconstant_switch_case_keeps_its_input() {
    for (first, marker, branch) in [(8, 0, "cbz x17"), (0, 1, "tbnz w17, #0")] {
        let src = SIDE_EXIT_SWITCH.replace("iconst.i64 8", &format!("iconst.i64 {first}"));
        for triple in AARCH64_TARGETS {
            let cf = compile_one(triple, &src, "mixed");
            let words = code_words(&cf.code);
            let adr = words.iter().position(|w| w & 0x9f00_001f == 0x1000_0010).unwrap();
            let table = cf.code.windows(6).position(|v| v == [first, 16, 32, 64, marker, 32]).unwrap();
            let side = words.iter().position(|w| *w == enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 100, false)).unwrap();
            let data_delta = table as i64 - 4 * adr as i64;
            let side_delta = 4 * (side as i64 - adr as i64 - 2);
            let asm = format!("adr x16, .+{data_delta}\nldrb w17, [x16, x0]\n{branch}, .{side_delta:+}\nmov x0, x17");
            if let Some(expected) = assemble_for(triple, &asm) {
                assert_eq!(&words[adr..adr + 4], expected, "{triple}");
            }
        }
    }
}

const LOOKUP_VALUES: [(&str, &str, [u64; 4]); 9] = [
    ("ldrb", "w", [0, 255, 17, 201]),
    ("ldrsb", "w", [0xffff_ff80, 127, 0xffff_ffff, 0]),
    ("ldrsb", "x", [-128i64 as u64, 127, u64::MAX, 0]),
    ("ldrh", "w", [0, 256, 65535, 777]),
    ("ldrsh", "w", [0xffff_8000, 32767, 0xffff_9000, 200]),
    ("ldrsh", "x", [-32768i64 as u64, 32767, -17i64 as u64, 256]),
    ("ldr", "w", [0x01ff_cc04, 0x1214_7856, 0xffff_ffff, 0x1020_0408]),
    ("ldrsw", "x", [-1_048_000i64 as u64, 1_000_000, i32::MIN as i64 as u64, -17i64 as u64]),
    ("ldr", "x", [0x1234_5678_9abc_def0, 0xfffe_10f0_1234_6789, 0x8000_0000_4000_0000, 0x00df_0000_2000_3333]),
];

fn constant_switch(name: &str, values: [u64; 4]) -> String {
    constant_cases(name, &[0, 1, 2, 3], &values)
}

fn constant_cases(name: &str, tags: &[u32], values: &[u64]) -> String {
    use std::fmt::Write as _;
    assert_eq!(tags.len(), values.len());
    let miss = tags.len() + 1;
    let cases = tags.iter().enumerate().map(|(i, tag)| format!("{tag}: block{}", i + 1)).collect::<Vec<_>>().join(", ");
    let mut ir = format!("func @{name}(i32) -> i64 export {{\nblock0(tag: i32):\n  switch tag, block{miss} [{cases}]\n");
    for (i, v) in (1..).zip(values) {
        writeln!(ir, "block{i}:\n  v{i} = iconst.i64 {v}\n  return v{i}").unwrap();
    }
    write!(ir, "block{miss}:\n  miss = iconst.i64 37\n  return miss\n}}").unwrap();
    ir
}

#[test]
fn returning_switches_use_the_narrowest_lossless_lookup() {
    for triple in AARCH64_TARGETS {
        for (case, (mnemonic, reg, values)) in LOOKUP_VALUES.into_iter().enumerate() {
            let cf = compile_one(triple, &constant_switch("pick", values), "pick");
            let words = code_words(&cf.code);
            assert!(!words.contains(&enc_br(16)), "{triple} {case}: {words:08x?}");
            let adr = words.iter().position(|&w| w & 0x9f00_001f == 0x1000_0010).unwrap();
            let off = ((words[adr] >> 5 & 0x7ffff) as usize) * 4;
            let k = adr * 4 + off;
            let log2 = match case { 0..=2 => 0, 3..=5 => 1, 6..=7 => 2, _ => 3 };
            let width = 1 << log2;
            let idx = (words[adr + 1] >> 16) & 31;
            let rd = words[adr + 1] & 31;
            let suffix = if log2 == 0 { String::new() } else { format!(" #{log2}") };
            let asm = format!("adr x16, .+{off}\n{mnemonic} {reg}{rd}, [x16, w{idx}, uxtw{suffix}]");
            if let Some(expected) = assemble_for(triple, &asm) {
                assert_eq!(&words[adr..adr + 2], expected, "{triple}: {asm}");
            }
            assert_eq!(words[adr + 2], RET_WORD);
            assert_eq!(k % width, 0);
            assert_eq!(cf.code.len(), (k + 4 * width).next_multiple_of(4), "{triple} {case}: dead literals");
            for (i, n) in values.into_iter().enumerate() {
                assert_eq!(&cf.code[k + width * i..k + width * (i + 1)], &n.to_le_bytes()[..width]);
            }
            assert!(cf.relocs.is_empty());
        }
    }
}

#[test]
fn two_dispatches_address_the_same_value_array() {
    use std::fmt::Write as _;
    let table = [17u8, 99, 23, 201];
    let mut src = String::from("func @pick(i32, i32) -> i64 export {\nblock0(a: i32, b: i32):\n");
    for (index, first, join) in [("a", 1, 6), ("b", 7, 12)] {
        let miss = first + table.len();
        let cases = (0..table.len()).map(|i| format!("{i}: block{}", first + i)).collect::<Vec<_>>().join(", ");
        writeln!(src, "  switch {index}, block{miss} [{cases}]").unwrap();
        for (i, &v) in table.iter().chain([&77]).enumerate() {
            let n = first + i;
            writeln!(src, "block{n}:\n  v{n} = iconst.i64 {v}\n  jump block{join}(v{n})").unwrap();
        }
        writeln!(src, "block{join}(r{join}: i64):").unwrap();
    }
    src.push_str("  sum = iadd r6, r12\n  return sum\n}");
    for triple in AARCH64_TARGETS {
        let cf = compile_one(triple, &src, "pick");
        let w = code_words(&cf.code);
        let arrays: Vec<_> = cf.code.windows(4).enumerate().filter(|(_, v)| *v == table).collect();
        assert_eq!(arrays.len(), 1, "{triple} {w:08x?}");
        let adrs: Vec<_> = w.iter().enumerate().filter(|(_, w)| *w & 0x9f00_001f == 0x1000_0010).collect();
        assert_eq!(adrs.len(), 2, "{triple} {w:08x?}");
        for (pc, adr) in adrs {
            let off = arrays[0].0 - 4 * pc;
            if let Some(reference) = assemble_for(triple, &format!("adr x16, .+{off}")) {
                assert_eq!(*adr, reference[0], "{triple}");
            }
        }
    }
}

const PAIR_VALUES: [u64; 4] = [0x0102_0304, 1 << 50, 0x0102_0304, 1 << 50];

#[test]
fn constant_pair_switches_use_register_bitmaps() {
    for triple in AARCH64_TARGETS {
        for (values, boolean) in [([0, 1, 0, 1], true), (PAIR_VALUES, false)] {
            let cf = compile_one(triple, &constant_switch("pick", values), "pick");
            let w = code_words(&cf.code);
            assert_eq!(w.len(), cf.num_insts as usize, "{triple}: {w:08x?}");
            assert!(!w.contains(&enc_br(16)), "{triple}: {w:08x?}");
            let lsr = w.iter().position(|&w| w == enc_alu_rrr(AluOp::Lsrv, Size::W, 16, 16, 0)).unwrap();
            if boolean
                && let Some(expected) = assemble_for(triple, "mov w16, #10\nlsr w16, w16, w0\nubfx w0, w16, #0, #1")
            {
                assert_eq!(&w[lsr - 1..lsr + 2], expected, "{triple}");
            }
        }
    }
}

const HOLED_TAGS: [u32; 6] = [10, 11, 12, 14, 15, 16];
const HOLED_VALUES: [u64; 6] = [1, 2, 3, 4, 5, 6];

#[test]
fn lookup_copies_the_value_of_a_shared_default_into_holes() {
    let src = constant_cases("holed", &HOLED_TAGS, &HOLED_VALUES);
    for triple in AARCH64_TARGETS {
        let cf = compile_one(triple, &src, "holed");
        let w = code_words(&cf.code);
        assert!(!w.contains(&enc_br(16)), "{triple}: {w:08x?}");
        assert!(cf.code.ends_with(&[1, 2, 3, 37, 4, 5, 6, 0]), "{triple}: {w:08x?}");
    }
}

const MEMBERSHIP_SWITCH: &str = "func @member(i64, i64, i64) -> i64 export {
block0(tag: i64, hit: i64, miss: i64):
  switch tag, block2(miss) [1001: block1(hit), 1005: block1(hit), 1064: block1(hit)]
block1(r: i64):
  return r
block2(d: i64):
  return d
}";

const RANGE_SWITCH: &str = "func @range(i64, i64, i64) -> i64 export {
block0(tag: i64, hit: i64, miss: i64):
  switch tag, block2(miss) [100: block1(hit), 101: block1(hit), 102: block1(hit), 103: block1(hit)]
block1(r: i64):
  return r
block2(d: i64):
  return d
}";

const TWO_TARGET_SWITCH: &str = "func @two_targets(i64, i64, i64, i64) -> i64 export {
block0(tag: i64, first: i64, second: i64, miss: i64):
  switch tag, block3(miss) [0: block1(first), 1: block2(second), 2: block1(first), 3: block2(second), 4: block1(first)]
block1(a: i64):
  return a
block2(b: i64):
  return b
block3(d: i64):
  return d
}";

/// Key 0 lies below two explicit targets and reaches the default.
const NONZERO_TARGETS_SWITCH: &str = "func @nonzero_targets(i64) -> i64 export {
block0(tag: i64):
  switch tag, block3 [1: block1, 2: block2, 3: block1]
block1:
  a = iconst.i64 41
  return a
block2:
  b = iconst.i64 55
  return b
block3:
  d = iconst.i64 69
  return d
}";

const SWITCH_ARGUMENTS: &str = "func @switch_args(i8, i64, i64) -> i64 export {
block0(tag: i8, a: i64, b: i64):
  switch tag, block2(b) [1: block1(a), 1: block1(b), 2: block1(b), 3: block1(a), 4: block1(b), 5: block1(a), 300: block1(a)]
block1(r: i64):
  return r
block2(miss: i64):
  return miss
}";

const SPARSE_SWITCH: &str = "func @sparse(i32, i64) -> i64 export {
block0(tag: i32, p: i64):
  switch tag, block6 [0: block1, 2: block2, 5: block3, 8: block4, 11: block5]
block1:
  a = load.i64 p
  return a
block2:
  b = load.i64 p+8
  return b
block3:
  c = load.i64 p+16
  return c
block4:
  d = load.i64 p+24
  return d
block5:
  e = load.i64 p+32
  return e
block6:
  z = iconst.i64 99
  return z
}";

fn dense_switch() -> String {
    SPARSE_SWITCH.replace("@sparse", "@dense")
        .replace("2: block2, 5: block3, 8: block4, 11: block5", "1: block2, 2: block3, 3: block4, 4: block5")
        // Unevenly spaced loads keep their arms.
        .replace("p+32", "p+40")
}

/// `cases` arms that each `load` from `p + first + step * i`.
#[allow(clippy::too_many_arguments)]
fn load_switch(name: &str, sel: &str, base: u64, cases: i64, load: &str, first: i64, step: i64, float: bool) -> String {
    use std::fmt::Write as _;
    let ret = if float { "f64" } else { "i64" };
    let miss = cases + 1;
    let list = (0..cases).map(|i| format!("{}: block{}", base + i as u64, i + 1)).collect::<Vec<_>>().join(", ");
    let mut ir = format!("func @{name}({sel}, i64) -> {ret} export {{\nblock0(tag: {sel}, p: i64):\n  switch tag, block{miss} [{list}]\n");
    for i in 0..cases {
        let off = first + step * i;
        writeln!(ir, "block{}:\n  v{i} = {load} p{}{off}\n  return v{i}", i + 1, if off < 0 { "" } else { "+" }).unwrap();
    }
    let zero = if float { "fconst.f64 0x4058c00000000000" } else { "iconst.i64 99" };
    write!(ir, "block{miss}:\n  miss = {zero}\n  return miss\n}}").unwrap();
    ir
}

#[test]
fn switches_over_evenly_spaced_loads_index_the_base() {
    for triple in AARCH64_TARGETS {
        for (src, asm, words) in [
            (load_switch("f", "i64", 0, 4, "load.i64", 0, 8, false), "ldr x0, [x1, x0, lsl #3]", 5),
            (load_switch("f", "i32", 0, 4, "load.i64", 0, 8, false), "ldr x0, [x1, w0, uxtw #3]", 5),
            (load_switch("f", "i64", 0, 9, "load.f64", 0, 8, true), "ldr d0, [x1, x0, lsl #3]", 0),
            (load_switch("f", "i64", 0, 4, "load.i64", 8, 16, false), "add x16, x1, x0, uxtx #4\nldr x0, [x16, #8]", 0),
        ] {
            let cf = compile_one(triple, &src, "f");
            let w = code_words(&cf.code);
            assert!(!w.contains(&enc_br(16)), "{triple}: {w:08x?}");
            if words != 0 { assert!(w.len() <= words + 2, "{triple}: {w:08x?}"); }
            // The load stays behind the bounds check.
            let guard = w.iter().position(|w| w & 0xff00_0010 == 0x5400_0000).unwrap();
            if let Some(expected) = assemble_for(triple, asm) {
                let at = w.windows(expected.len()).position(|x| x == expected);
                assert!(at.is_some_and(|at| at > guard), "{triple} {asm}: {w:08x?}");
            }
        }
        for (first, step, asm) in [
            (0i64, 1, "mov w0, w0"),
            (0, 8, "ubfiz x0, x0, #3, #32"),
            (3, 4, "mov w16, #3\nadd x0, x16, w0, uxtw #2"),
            (90, -8, "mov w16, #90\nsub x0, x16, w0, uxtw #3"),
            (-24, 8, "mov x16, #-24\nadd x0, x16, w0, uxtw #3"),
            (5, -24, "mov w16, #-24\nmov w17, #5\nsmaddl x0, w0, w16, x17"),
        ] {
            let values: Vec<u64> = (0..6).map(|i| (first + step * i) as u64).collect();
            let cf = compile_one(triple, &constant_cases("f", &[0, 1, 2, 3, 4, 5], &values), "f");
            let w = code_words(&cf.code);
            assert!(!w.contains(&enc_br(16)), "{triple}: {w:08x?}");
            assert_eq!(w.len(), cf.num_insts as usize, "{triple}: {w:08x?}");
            if let Some(expected) = assemble_for(triple, asm) {
                assert!(w.windows(expected.len()).any(|x| x == expected), "{triple} {asm}: {w:08x?}");
            }
        }
    }
}

#[test]
fn grouped_switches_use_direct_branches_and_bitmaps() {
    for triple in AARCH64_TARGETS {
        for (name, src, mask) in [
            ("member", MEMBERSHIP_SWITCH, true),
            ("range", RANGE_SWITCH, false),
            ("two_targets", TWO_TARGET_SWITCH, true),
            ("nonzero_targets", NONZERO_TARGETS_SWITCH, true),
            ("switch_args", SWITCH_ARGUMENTS, true),
        ] {
            let cf = compile_one(triple, src, name);
            let w = code_words(&cf.code);
            assert_eq!(w.len(), cf.num_insts as usize, "{triple} {name}: {w:08x?}");
            assert!(!w.contains(&enc_br(16)), "{triple} {name}: {w:08x?}");
            assert_eq!(w.iter().any(|&w| tested_bit(w) == Some(0)), mask, "{triple} {name}: {w:08x?}");
            if mask {
                let lsr = *w.iter().find(|&&w| w & 0x7fe0_fc00 == 0x1ac0_2400).unwrap();
                let dst = lsr & 31;
                let rn = lsr >> 5 & 31;
                let rm = lsr >> 16 & 31;
                let reg = if lsr >> 31 == 0 { "w" } else { "x" };
                let asm = format!("lsr {reg}{dst}, {reg}{rn}, {reg}{rm}");
                if let Some(expected) = assemble_for(triple, &asm) { assert_eq!([lsr], expected.as_slice()); }
            }
            if name == "range" {
                assert_eq!(w.iter().filter(|&&w| w & 0xff00_0010 == 0x5400_0000).count(), 1, "{triple}: {w:08x?}");
            }
        }
    }
}

#[test]
fn five_in_range_cases_dispatch_on_selector_bits() {
    let src = dense_switch();
    for triple in AARCH64_TARGETS {
        let cf = compile_one(triple, &src, "dense");
        let w = code_words(&cf.code);
        assert_eq!(w.len(), cf.num_insts as usize, "{triple}: {w:08x?}");
        assert!(!w.contains(&enc_br(16)), "{triple}: {w:08x?}");
        assert!(w.iter().any(|&w| tested_bit(w) == Some(2)), "{triple}: {w:08x?}");
        let decision = *w.iter().find(|&&w| tested_bit(w) == Some(1)).unwrap();
        let mnemonic = if decision & (1 << 24) == 0 { "tbz" } else { "tbnz" };
        let reg = decision & 31;
        if let Some(expected) = assemble_for(triple, &format!("{mnemonic} w{reg}, #1, .+12")) {
            assert_eq!([decision], expected.as_slice());
        }
    }
}

#[test]
fn register_masks_feed_tests_and_superset_masks_disappear() {
    let reg_test = "func @f(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  m = band a, b
  z = iconst.i64 0
  c = icmp ne m, z
  brif c, block1, block2
block1:
  return a
block2:
  return b
}";
    let masked = "func @f(i64) -> i64 export {
block0(x: i64):
  a = iconst.i64 6148914691236517205
  y = band x, a
  b = iconst.i64 8608480567731124087
  r = band y, b
  return r
}";
    for triple in AARCH64_TARGETS {
        let w = code_words(&compile_one(triple, reg_test, "f").code);
        assert_eq!(w[0], enc_alu_rrr(AluOp::Ands, Size::X, 31, 0, 1));
        let w = code_words(&compile_one(triple, masked, "f").code);
        if let Some(expected) = assemble_for(triple, "and x0, x0, #0x5555555555555555\nret") {
            assert_eq!(w, expected, "{triple}");
        }
    }
}

#[test]
fn conditional_compares_read_zero_directly() {
    let src = "func @f(i64, i64, i64) -> i8 export {
block0(a: i64, b: i64, c: i64):
  first = icmp slt a, b
  z = iconst.i64 0
  second = icmp eq c, z
  both = band first, second
  return both
}";
    let asm = "cmp x0, x1\nccmp x2, xzr, #0, lt\ncset w0, eq\nret";
    for triple in AARCH64_TARGETS {
        let w = code_words(&compile_one(triple, src, "f").code);
        assert_eq!(w[1], enc_ccmp(Size::X, 2, 31, 0, Cond::Lt));
        if let Some(expected) = assemble_for(triple, asm) { assert_eq!(w, expected, "{triple}"); }
    }
}

#[test]
fn acquire_and_float_conversion_write_the_return_register() {
    use forge_aarch64::regs::{vr, xr};
    let copy = MInst::Mov { rd: xr(0), rm: xr(9) };
    let ret = MInst::Ret { info: 0 };
    check_emission(&[&[MInst::LoadAcquire { size: 3, rt: xr(9), rn: xr(1) }, copy, ret]], "ldar x0, [x1]\nret");
    check_emission(&[&[
        MInst::FpuToInt { signed: true, isz: Size::X, fsz: FSize::D, rd: xr(9), rn: vr(1) }, copy, ret,
    ]], "fcvtzs x0, d1\nret");
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn optimized_switches_execute_on_arm64() {
    use std::fmt::Write as _;
    use std::fs;
    use std::path::PathBuf;

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    let path = std::env::temp_dir().join(format!("forge-aarch64-switch-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let dir = TempDir(path);
    let mut asm = String::from(".text\n");
    let mut emit = |name: &str, src: &str| {
        let cf = compile_one(AARCH64_TARGETS[0], src, name);
        assert!(cf.relocs.is_empty());
        writeln!(asm, ".p2align {}\n.globl _{name}\n_{name}:", cf.align.trailing_zeros()).unwrap();
        for w in code_words(&cf.code) { writeln!(asm, ".long 0x{w:08x}").unwrap(); }
    };
    let mut decls = String::new();
    let mut checks = String::new();
    for (i, (first, step)) in [(0i64, 1), (0, 8), (7, 1), (-5, 1), (3, 4), (90, -8), (-24, 8), (5, -24), (0, 10)].into_iter().enumerate() {
        let name = format!("even_{i}");
        let values: Vec<u64> = (0..6).map(|k| (first + step * k) as u64).collect();
        emit(&name, &constant_cases(&name, &[2, 3, 4, 5, 6, 7], &values));
        writeln!(decls, "int64_t {name}(uint32_t);").unwrap();
        for k in -1..7 {
            let expected = if (0..6).contains(&k) { first + step * k } else { 37 };
            writeln!(checks, "assert({name}({}) == {expected});", k + 2).unwrap();
        }
        writeln!(checks, "assert({name}(0) == 37 && {name}(UINT32_MAX) == 37);").unwrap();
    }
    // Each word and its neighbours stay behind the guard: out of range
    // reads nothing (the pointer is null).
    for (i, (sel, base, first, step)) in [("i64", 0, 0, 8i64), ("i32", 0, 0, 8), ("i32", 5, 8, 16), ("i64", 5, 24, -8), ("i8", 3, -16, 8)].into_iter().enumerate() {
        let name = format!("loads_{i}");
        emit(&name, &load_switch(&name, sel, base, 4, "load.i64", first, step, false));
        let ty = match sel { "i64" => "uint64_t", "i32" => "uint32_t", _ => "uint8_t" };
        writeln!(decls, "uint64_t {name}({ty}, const uint64_t *);").unwrap();
        for k in 0..4 {
            let byte = first + step * k;
            writeln!(checks, "assert({name}({}, words + 2) == words[{}]);", base as i64 + k, 2 + byte / 8).unwrap();
        }
        writeln!(checks, "assert({name}({}, 0) == 99 && {name}(({ty})-1, 0) == 99 && {name}(({ty})({base} - 1), 0) == 99);", base + 4).unwrap();
    }
    for (i, values) in LOOKUP_VALUES.map(|(_, _, values)| values).into_iter()
        .chain([[0, 1, 0, 1], PAIR_VALUES]).enumerate()
    {
        let name = format!("lookup_{i}");
        emit(&name, &constant_switch(&name, values));
        writeln!(decls, "uint64_t {name}(uint32_t);").unwrap();
        for (tag, value) in values.into_iter().enumerate() {
            writeln!(checks, "assert({name}({tag}) == UINT64_C({value}));").unwrap();
        }
        writeln!(checks, "assert({name}(4) == 37 && {name}(UINT32_MAX) == 37);").unwrap();
    }
    emit("member", MEMBERSHIP_SWITCH);
    emit("mixed", SIDE_EXIT_SWITCH);
    emit("mixed_zero", &SIDE_EXIT_SWITCH.replace("@mixed(", "@mixed_zero(").replace("iconst.i64 8", "iconst.i64 0"));
    emit("range", RANGE_SWITCH);
    emit("two_targets", TWO_TARGET_SWITCH);
    emit("nonzero_targets", NONZERO_TARGETS_SWITCH);
    emit("switch_args", SWITCH_ARGUMENTS);
    emit("sparse", SPARSE_SWITCH);
    emit("dense", &dense_switch());
    emit("holed", &constant_cases("holed", &HOLED_TAGS, &HOLED_VALUES));
    let c = format!("#include <assert.h>
#include <stdint.h>
{decls}
uint64_t member(uint64_t, uint64_t, uint64_t);
uint64_t mixed(uint64_t);
uint64_t mixed_zero(uint64_t);
uint64_t range(uint64_t, uint64_t, uint64_t);
uint64_t two_targets(uint64_t, uint64_t, uint64_t, uint64_t);
uint64_t nonzero_targets(uint64_t);
uint64_t switch_args(uint8_t, uint64_t, uint64_t);
uint64_t sparse(uint32_t, const uint64_t *);
uint64_t dense(uint32_t, const uint64_t *);
uint64_t holed(uint32_t);
int main(void) {{
  const uint64_t words[] = {{1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011}};
  {checks}
  const uint64_t mixed_values[] = {{8, 16, 32, 64, 104, 32, 106}};
  for (unsigned i = 0; i < 7; ++i) {{
    assert(mixed(i) == mixed_values[i]);
    assert(mixed_zero(i) == (i ? mixed_values[i] : 0));
  }}
  assert(mixed(UINT64_MAX) == 99 && mixed_zero(UINT64_MAX) == 99);
  for (uint64_t i = 998; i < 1135; ++i) {{
    uint64_t expected = (i == 1001 || i == 1005 || i == 1064) ? 8 : 19;
    assert(member(i, 8, 19) == expected);
  }}
  assert(member(UINT64_MAX, 8, 19) == 19);
  for (uint64_t i = 98; i < 106; ++i)
    assert(range(i, 42, 81) == (i >= 100 && i <= 103 ? 42 : 81));
  for (uint64_t i = 0; i < 80; ++i)
    assert(two_targets(i, 41, 55, 69) == (i > 4 ? 69 : (i & 1 ? 55 : 41)));
  const uint64_t nonzero_values[] = {{69, 41, 55, 41, 69}};
  for (unsigned i = 0; i < 5; ++i)
    assert(nonzero_targets(i) == nonzero_values[i]);
  assert(nonzero_targets(64) == 69 && nonzero_targets(65) == 69 && nonzero_targets(UINT64_MAX) == 69);
  for (unsigned i = 0; i <= UINT8_MAX; ++i)
    assert(switch_args(i, 17, 26) == (i == 1 || i == 3 || i == 5 ? 17 : 26));
  const uint64_t data[] = {{10, 11, 12, 13, 14, 15}};
  for (uint32_t i = 0; i < 15; ++i)
    assert(sparse(i, data) == (i == 0 ? 10 : i == 2 ? 11 : i == 5 ? 12 : i == 8 ? 13 : i == 11 ? 14 : 99));
  assert(sparse(UINT32_MAX, data) == 99);
  for (uint32_t i = 0; i < 25; ++i)
    assert(dense(i, data) == (i < 4 ? data[i] : i == 4 ? 15 : 99));
  for (uint32_t i = 9; i <= 17; ++i)
    assert(holed(i) == (i >= 10 && i <= 12 ? i - 9 : i >= 14 && i <= 16 ? i - 10 : 37));
  return 0;
}}");
    fs::write(dir.0.join("switches.s"), asm).unwrap();
    fs::write(dir.0.join("test.c"), c).unwrap();
    let cc = Command::new("cc").current_dir(&dir.0).args(["switches.s", "test.c", "-o", "test"]).output().unwrap();
    assert!(cc.status.success(), "{}", String::from_utf8_lossy(&cc.stderr));
    let test = Command::new(dir.0.join("test")).output().unwrap();
    assert!(test.status.success(), "{}", String::from_utf8_lossy(&test.stderr));
}

/// Copy `n` bytes from `p` to a slot, to a second slot, then to `q`. With
/// `pad`, two large slots push the others out of every pair's reach.
fn slot_copies(name: &str, n: u32, align: u32, pad: u32) -> String {
    let mut slots = String::new();
    if pad != 0 { slots += &format!("ss0 = slot {pad} align 8\n  "); }
    let k = u32::from(pad != 0);
    slots += &format!("ss{k} = slot {n} align {align}\n  ss{} = slot {n} align {align}\n", k + 1);
    let touch = if pad != 0 { "  z = stack_addr ss0\n  store.i64 p, z\n  zz = load.i64 z\n  call @use(zz)\n" } else { "" };
    format!("decl @use(i64) import\nfunc @{name}(i64, i64) export {{\n  {slots}block0(p: i64, q: i64):\n{touch}  a = stack_addr ss{k}\n  b = stack_addr ss{}\n  n = iconst.i64 {n}\n  memcpy a, p, n\n  memcpy b, a, n\n  memcpy q, b, n\n  return\n}}\n", k + 1)
}

/// Copy `n` bytes from `p` to a slot, to a second slot `gap` bytes further
/// up the frame, then to `q`: the two slots can be out of each other's
/// reach and of sp's.
fn split_slot_copies(name: &str, n: u32, gap: u32) -> String {
    format!(
        "decl @use(i64) import\nfunc @{name}(i64, i64) export {{\n  ss0 = slot {n} align 16\n  ss1 = slot {gap} align 8\n  ss2 = slot {n} align 16\nblock0(p: i64, q: i64):\n  z = stack_addr ss1\n  store.i64 p, z\n  zz = load.i64 z\n  call @use(zz)\n  a = stack_addr ss0\n  b = stack_addr ss2\n  n = iconst.i64 {n}\n  memcpy a, p, n\n  memcpy b, a, n\n  memcpy q, b, n\n  return\n}}\n"
    )
}

/// Zero `n` bytes of a slot above a `pad`-byte one, then copy them to `q`.
fn padded_zero_fill(name: &str, n: u32, pad: u32) -> String {
    format!(
        "decl @use(i64) import\nfunc @{name}(i64) export {{\n  ss0 = slot {pad} align 8\n  ss1 = slot {n} align 16\nblock0(q: i64):\n  g = stack_addr ss0\n  store.i64 q, g\n  gv = load.i64 g\n  call @use(gv)\n  a = stack_addr ss1\n  z = iconst.i8 0\n  n = iconst.i64 {n}\n  memset a, z, n\n  memcpy q, a, n\n  return\n}}\n"
    )
}

/// `add xN, sp|x29, #imm` into a register the allocator hands out (not the
/// scratch x16/x17, not sp or x29 themselves).
fn allocatable_frame_addresses(w: &[u32]) -> usize {
    w.iter().filter(|&&w| w & 0xff00_0000 == 0x9100_0000 && matches!(w >> 5 & 31, 29 | 31) && !matches!(w & 31, 16 | 17 | 29 | 31)).count()
}

#[test]
fn inline_copies_keep_far_stack_slots_out_of_registers() {
    for triple in AARCH64_TARGETS {
        for n in [32, 48, 64, 72, 128, 200, 384] {
            for gap in [600, 1500, 5000] {
                let cf = compile_one(triple, &split_slot_copies("f", n, gap), "f");
                let w = code_words(&cf.code);
                assert_eq!(allocatable_frame_addresses(&w), 0, "{triple} {n} {gap}: {w:08x?}");
            }
        }
        for n in [64, 72, 80, 128, 192] {
            for pad in [600, 1500, 5000] {
                let cf = compile_one(triple, &padded_zero_fill("f", n, pad), "f");
                let w = code_words(&cf.code);
                assert_eq!(allocatable_frame_addresses(&w), 0, "{triple} {n} {pad}: {w:08x?}");
            }
        }
    }
}

#[test]
fn inline_copies_address_stack_slots_directly() {
    for triple in AARCH64_TARGETS {
        for (n, align, asm) in [
            (64, 8, "ldp q0, q1, [sp]\nstp q0, q1, [sp, #64]"),
            (16, 8, "ldp x16, x17, [sp]\nstp x16, x17, [sp, #16]"),
            (24, 8, "ldp x16, x17, [sp]\nstp x16, x17, [sp, #24]"),
            (8, 8, "ldr x16, [sp]\nstr x16, [sp, #8]"),
            (5, 4, "ldr w16, [sp]\nstr w16, [sp, #8]"),
        ] {
            let cf = compile_one(triple, &slot_copies("f", n, align, 0), "f");
            let w = code_words(&cf.code);
            // No `add xN, sp, #off` but the frame's own.
            let addresses = w.iter().filter(|&&w| w & 0xff80_03e0 == 0x9100_03e0 && !matches!(w & 31, 29 | 31)).count();
            assert_eq!(addresses, 0, "{triple} {n}: {w:08x?}");
            if let Some(expected) = assemble_for(triple, asm) {
                // The vector registers are the allocator's choice.
                let mask = if n == 64 { !0x7c1f } else { !0 };
                assert!(
                    w.windows(expected.len()).any(|x| x.iter().zip(&expected).all(|(a, b)| a & mask == b & mask)),
                    "{triple} {n}: {w:08x?}"
                );
            }
        }
        // A byte-aligned slot could put a pair at an unencodable offset.
        let cf = compile_one(triple, &slot_copies("f", 16, 1, 0), "f");
        assert!(code_words(&cf.code).iter().any(|w| w & 0xff80_03e0 == 0x9100_03e0));
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn slot_copies_and_fills_execute_on_arm64() {
    use std::fmt::Write as _;
    let mut asm = String::from(".text\n");
    let (mut decls, mut checks) = (String::new(), String::new());
    let mut emit = |name: &str, src: &str| {
        let cf = compile_one(AARCH64_TARGETS[0], src, name);
        writeln!(asm, ".p2align {}\n.globl _{name}\n_{name}:", cf.align.trailing_zeros()).unwrap();
        for (i, w) in code_words(&cf.code).into_iter().enumerate() {
            match cf.relocs.iter().find(|r| r.offset as usize == 4 * i) {
                Some(_) => asm.push_str("bl _use\n"),
                None => writeln!(asm, ".long 0x{w:08x}").unwrap(),
            }
        }
    };
    for n in (1..=40).chain([47, 48, 63, 64, 65, 80, 96, 111, 128, 200, 255, 256, 383, 384]) {
        for align in [1, 4, 8, 16] {
            for pad in [0, 200, 1000, 40000] {
                let name = format!("copy_{n}_{align}_{pad}");
                emit(&name, &slot_copies(&name, n, align, pad));
                writeln!(decls, "void {name}(const void *, void *);").unwrap();
                writeln!(checks, "check({name}, {n});").unwrap();
            }
        }
        if n >= 32 {
            for gap in [600, 1500, 5000, 70000] {
                let name = format!("split_{n}_{gap}");
                emit(&name, &split_slot_copies(&name, n, gap));
                writeln!(decls, "void {name}(const void *, void *);").unwrap();
                writeln!(checks, "check({name}, {n});").unwrap();
            }
        }
        if (64..=192).contains(&n) {
            for pad in [600, 1500, 5000, 70000] {
                let name = format!("zero_{n}_{pad}");
                emit(&name, &padded_zero_fill(&name, n, pad));
                writeln!(decls, "void {name}(void *);").unwrap();
                writeln!(checks, "memset(out, 1, 512); {name}(out); for (int i = 0; i < 512; ++i) assert(out[i] == (i < {n} ? 0 : 1));").unwrap();
            }
        }
        if n <= 16 {
            // Overlapping moves within a slot of a large frame, both ways.
            for (d, s) in [(0, 3), (3, 0), (4, 5), (5, 4), (0, 16), (16, 0)] {
                let name = format!("move_{n}_{d}_{s}");
                emit(&name, &format!("func @{name}(i64, i64) export {{\n  ss0 = slot 4000 align 8\n  ss1 = slot 64 align 16\nblock0(p: i64, q: i64):\n  g = stack_addr ss0\n  store.i64 p, g\n  a = stack_addr ss1\n  c = iconst.i64 64\n  memcpy a, p, c\n  ad = stack_addr ss1+{d}\n  as = stack_addr ss1+{s}\n  n = iconst.i64 {n}\n  memmove ad, as, n\n  memcpy q, a, c\n  return\n}}\n"));
                writeln!(decls, "void {name}(const void *, void *);").unwrap();
                writeln!(checks, "{{ unsigned char want[64]; memcpy(want, in, 64); memmove(want + {d}, want + {s}, {n}); memset(out, 0xee, 512); {name}(in, out); assert(memcmp(out, want, 64) == 0); }}").unwrap();
            }
        }
        if n <= 192 {
            let name = format!("zero_{n}");
            emit(&name, &format!("func @{name}(i64) export {{\n  ss0 = slot 8 align 8\n  ss1 = slot {n} align 8\nblock0(q: i64):\n  g = stack_addr ss0\n  gv = iconst.i64 -1\n  store.i64 gv, g\n  a = stack_addr ss1\n  z = iconst.i8 0\n  n = iconst.i64 {n}\n  memset a, z, n\n  memcpy q, a, n\n  gw = load.i64 g\n  store.i64 gw, q+200\n  return\n}}\n"));
            writeln!(decls, "void {name}(void *);").unwrap();
            writeln!(checks, "memset(out, 1, 512); {name}(out); for (int i = 0; i < 512; ++i) assert(out[i] == (i < {n} ? 0 : i >= 200 && i < 208 ? 255 : 1));").unwrap();
        }
    }
    let path = std::env::temp_dir().join(format!("forge-aarch64-slots-{}", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    let c = format!("#include <assert.h>
#include <string.h>
#include <stdint.h>
{decls}
static unsigned char in[512], out[512];
void use(uint64_t x) {{ assert(x == (uint64_t)in || x == (uint64_t)out); volatile unsigned char junk[64]; for (int i = 0; i < 64; ++i) junk[i] = 0xa5; }}
static void check(void (*f)(const void *, void *), int n) {{
  memset(out, 0xee, 512);
  f(in, out + 8);
  for (int i = 0; i < 512; ++i) assert(out[i] == (i >= 8 && i < n + 8 ? in[i - 8] : 0xee));
}}
int main(void) {{
  for (int i = 0; i < 512; ++i) in[i] = (unsigned char)(i * 7 + (i >> 8) + 3);
  {checks}
  return 0;
}}");
    std::fs::write(path.join("slots.s"), asm).unwrap();
    std::fs::write(path.join("test.c"), c).unwrap();
    let cc = Command::new("cc").current_dir(&path).args(["slots.s", "test.c", "-o", "test"]).output().unwrap();
    let run = cc.status.success().then(|| Command::new(path.join("test")).output().unwrap());
    std::fs::remove_dir_all(&path).unwrap();
    assert!(cc.status.success(), "{}", String::from_utf8_lossy(&cc.stderr));
    let run = run.unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn distant_subtraction_and_comparison_share_flags() {
    // `a.abs_diff(b)`: the compare after the second subtraction recomputes
    // the first one: `subs; sub; csel`, no `cmp`.
    for (ty, size) in [("i32", Size::W), ("i64", Size::X)] {
        let src = format!("func @f({ty}, {ty}) -> {ty} export {{\nblock0(a: {ty}, b: {ty}):\n  d = isub a, b\n  e = isub b, a\n  c = icmp uge a, b\n  s = select c, d, e\n  return s\n}}\n");
        let w = code_words(&compile_one(AARCH64_TARGETS[0], &src, "f").code);
        let subs = enc_alu_rrr(AluOp::Subs, size, 0, 0, 0);
        let fields = (31 << 16) | (31 << 5) | 31;
        let fused = w.iter().filter(|&&w| w & !fields == subs && w & 31 != 31 && w >> 5 & 31 == 0 && w >> 16 & 31 == 1).count();
        let compares = w.iter().filter(|&&w| w & !fields == subs && w & 31 == 31).count();
        assert_eq!((fused, compares, w.len()), (1, 0, 4), "{ty}: {w:08x?}");
    }
}

/// Two fills of zero bytes, `n` at `p` and `m` at `q`, with a call between
/// them when `call`.
fn two_zero_fills(name: &str, n: u32, m: u32, call: bool) -> String {
    let call = if call { "  call @use(p)\n" } else { "" };
    format!(
        "decl @use(i64) import\nfunc @{name}(i64, i64) export {{\nblock0(p: i64, q: i64):\n  z = iconst.i8 0\n  n = iconst.i64 {n}\n  m = iconst.i64 {m}\n  memset p, z, n\n{call}  memset q, z, m\n  return\n}}\n"
    )
}

fn is_zero_vector(w: u32) -> bool {
    // movi vN.2d, #0 / movi vN.16b, #0
    matches!(w & !31, 0x6f00_e400 | 0x4f00_e400)
}

fn is_stp_xzr(w: u32) -> bool {
    w & 0x7fc0_7c1f == 0x2900_7c1f && w >> 31 == 1
}

#[test]
fn zero_fills_share_one_zeroed_vector_register() {
    for triple in AARCH64_TARGETS {
        // (n, m, call between): `movi`s, `stp xzr, xzr`s, instructions.
        for (n, m, call, movi, stp_xzr, insts) in [
            // Alone, 32 to 63 bytes take as many `xzr` stores as `movi` and
            // `q` stores, except 41-47 and 57-63.
            (32, 0, false, 0, 2, 2),
            (40, 0, false, 0, 3, 3),
            (44, 0, false, 1, 0, 3),
            (48, 0, false, 0, 3, 3),
            (56, 0, false, 0, 4, 4),
            (60, 0, false, 1, 0, 4),
            // Two of them share the register.
            (32, 32, false, 1, 0, 3),
            (48, 32, false, 1, 0, 4),
            (64, 64, false, 1, 0, 5),
            (64, 40, false, 1, 0, 5),
            // Unless a call clobbers it between.
            (32, 32, true, 0, 4, 5),
            (64, 64, true, 2, 0, 7),
        ] {
            let w = code_words(&compile_one(triple, &two_zero_fills("f", n, m, call), "f").code);
            let body: Vec<u32> = w.iter().copied().filter(|&w| w != RET_WORD).collect();
            let got = (body.iter().filter(|&&w| is_zero_vector(w)).count(), body.iter().filter(|&&w| is_stp_xzr(w)).count());
            assert_eq!(got, (movi, stp_xzr), "{triple} {n} {m} {call}: {w:08x?}");
            if !call {
                assert_eq!(body.len(), insts, "{triple} {n} {m}: {w:08x?}");
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn zero_fills_and_fused_compares_execute_on_arm64() {
    use std::fmt::Write as _;
    let mut asm = String::from(".text\n");
    let (mut decls, mut checks) = (String::new(), String::new());
    let mut emit = |name: &str, src: &str| {
        let cf = compile_one(AARCH64_TARGETS[0], src, name);
        writeln!(asm, ".p2align {}\n.globl _{name}\n_{name}:", cf.align.trailing_zeros()).unwrap();
        for (i, w) in code_words(&cf.code).into_iter().enumerate() {
            match cf.relocs.iter().find(|r| r.offset as usize == 4 * i) {
                Some(_) => asm.push_str("bl _use\n"),
                None => writeln!(asm, ".long 0x{w:08x}").unwrap(),
            }
        }
    };
    let sizes = (32..=63).chain([64, 80, 96, 192]);
    for n in sizes.clone() {
        for m in [0, 32, 40, 48, 63, 64, 100] {
            for call in [false, true] {
                let name = format!("zero_{n}_{m}_{}", call as u8);
                emit(&name, &two_zero_fills(&name, n, m, call));
                writeln!(decls, "void {name}(void *, void *);").unwrap();
                for (dp, dq) in [(0, 0), (1, 3), (8, 15)] {
                    writeln!(checks, "fill({name}, {n}, {m}, {dp}, {dq});").unwrap();
                }
            }
        }
    }
    for (ty, c) in [("i32", "int32_t"), ("i64", "int64_t")] {
        for (cc, op) in [("uge", ">="), ("ult", "<"), ("ugt", ">"), ("sge", ">="), ("slt", "<")] {
            let name = format!("diff_{ty}_{cc}");
            emit(&name, &format!("func @{name}({ty}, {ty}) -> {ty} export {{\nblock0(a: {ty}, b: {ty}):\n  d = isub a, b\n  e = isub b, a\n  c = icmp {cc} a, b\n  s = select c, d, e\n  return s\n}}\n"));
            let u = if cc.starts_with('u') { format!("u{c}") } else { c.to_string() };
            writeln!(decls, "{c} {name}({c}, {c});").unwrap();
            writeln!(checks, "for (int i = 0; i < NV; ++i) for (int j = 0; j < NV; ++j) {{ {c} a = ({c})vals[i], b = ({c})vals[j]; {c} want = ({u})a {op} ({u})b ? ({c})((u{c})a - (u{c})b) : ({c})((u{c})b - (u{c})a); assert({name}(a, b) == want); }}").unwrap();
        }
    }
    // A byte compare that two selects read.
    emit("bytes", "func @bytes(i8, i8, i64, i64) -> i64 export {\nblock0(a: i8, b: i8, x: i64, y: i64):\n  c = icmp ult a, b\n  s = select c, x, y\n  t = select c, y, x\n  u = isub s, t\n  return u\n}\n");
    writeln!(decls, "int64_t bytes(uint32_t, uint32_t, int64_t, int64_t);").unwrap();
    writeln!(checks, "for (int i = 0; i < NV; ++i) for (int j = 0; j < NV; ++j) {{ uint32_t a = (uint32_t)vals[i], b = (uint32_t)vals[j]; int64_t want = (uint8_t)a < (uint8_t)b ? 5 - 9 : 9 - 5; assert(bytes(a, b, 5, 9) == want); }}").unwrap();
    let path = std::env::temp_dir().join(format!("forge-aarch64-zero-cmp-{}", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    let c = format!("#include <assert.h>
#include <string.h>
#include <stdint.h>
{decls}
static unsigned char out[1024];
static const uint64_t vals[] = {{0, 1, 2, 0x7f, 0x80, 0xff, 0x100, 0x1ff, 0x7fffffff, 0x80000000, 0xffffffff, 0x100000000, 0x7fffffffffffffff, 0x8000000000000000, 0xffffffffffffffff, 0x123456789abcdef0}};
enum {{ NV = sizeof vals / sizeof vals[0] }};
void use(uint64_t x) {{
  (void)x;
  __asm__ volatile(\"movi v0.16b, #0xa5\\n movi v1.16b, #0xa5\\n movi v2.16b, #0xa5\\n movi v3.16b, #0xa5\\n movi v4.16b, #0xa5\\n movi v5.16b, #0xa5\\n movi v6.16b, #0xa5\\n movi v7.16b, #0xa5\\n movi v16.16b, #0xa5\\n movi v17.16b, #0xa5\\n movi v18.16b, #0xa5\\n movi v19.16b, #0xa5\\n movi v20.16b, #0xa5\\n movi v21.16b, #0xa5\\n movi v22.16b, #0xa5\\n movi v23.16b, #0xa5\\n movi v24.16b, #0xa5\\n movi v25.16b, #0xa5\\n movi v26.16b, #0xa5\\n movi v27.16b, #0xa5\\n movi v28.16b, #0xa5\\n movi v29.16b, #0xa5\\n movi v30.16b, #0xa5\\n movi v31.16b, #0xa5\"
    ::: \"v0\", \"v1\", \"v2\", \"v3\", \"v4\", \"v5\", \"v6\", \"v7\", \"v16\", \"v17\", \"v18\", \"v19\", \"v20\", \"v21\", \"v22\", \"v23\", \"v24\", \"v25\", \"v26\", \"v27\", \"v28\", \"v29\", \"v30\", \"v31\");
}}
static void fill(void (*f)(void *, void *), int n, int m, int dp, int dq) {{
  memset(out, 0xee, sizeof out);
  unsigned char *p = out + 16 + dp, *q = out + 512 + dq;
  f(p, q);
  for (int i = 0; i < (int)sizeof out; ++i) {{
    unsigned char *b = out + i;
    int zero = (b >= p && b < p + n) || (b >= q && b < q + m);
    assert(out[i] == (zero ? 0 : 0xee));
  }}
}}
int main(void) {{
  {checks}
  return 0;
}}");
    std::fs::write(path.join("code.s"), asm).unwrap();
    std::fs::write(path.join("test.c"), c).unwrap();
    let cc = Command::new("cc").current_dir(&path).args(["code.s", "test.c", "-o", "test"]).output().unwrap();
    let run = cc.status.success().then(|| Command::new(path.join("test")).output().unwrap());
    std::fs::remove_dir_all(&path).unwrap();
    assert!(cc.status.success(), "{}", String::from_utf8_lossy(&cc.stderr));
    let run = run.unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
}

/// Stores of i64 zero at `p + off` for each `(off)` of `first`, then `mid`
/// (IR lines), then at `p + off` for `rest`; `@use(p)` first when `call`.
/// Returns `t` (which `mid` may define) or `q`. With `slot`, `p` is a
/// 128-byte stack slot copied to `q` at the end.
fn zero_fields(name: &str, first: &[i64], mid: &str, rest: &[i64], slot: bool) -> String {
    let mut body = String::new();
    let (head, tail) = if slot {
        ("  ss0 = slot 128 align 16\n", "  p = stack_addr ss0\n")
    } else {
        ("", "")
    };
    body.push_str(tail);
    body.push_str("  z = iconst.i64 0\n");
    for o in first {
        body.push_str(&format!("  store.i64 z, p+{o}\n"));
    }
    body.push_str(mid);
    for o in rest {
        body.push_str(&format!("  store.i64 z, p+{o}\n"));
    }
    let ret = if mid.contains("t = ") { "t" } else { "q" };
    if slot {
        body.push_str("  n = iconst.i64 128\n  memcpy q, p, n\n");
        format!("decl @use(i64) import\nfunc @{name}(i64, i64) -> i64 export {{\n{head}block0(r: i64, q: i64):\n{body}  return {ret}\n}}\n")
    } else {
        format!("decl @use(i64) import\nfunc @{name}(i64, i64) -> i64 export {{\nblock0(p: i64, q: i64):\n{body}  return {ret}\n}}\n")
    }
}

fn is_stp_q(w: u32) -> bool {
    w & 0xffc0_0000 == 0xad00_0000
}

type ZeroFieldCase = (&'static str, Vec<i64>, &'static str, Vec<i64>, bool);

/// The cases of `zero_fields`: (name, first, mid, rest, slot).
fn zero_field_cases() -> Vec<ZeroFieldCase> {
    let span = |lo: i64, hi: i64| (lo..hi).step_by(8).collect::<Vec<i64>>();
    vec![
        // 64 bytes out of order, arithmetic between.
        ("shuffled", vec![32, 0, 48, 8], "  t = iadd q, q\n", vec![56, 16, 40, 24], false),
        // 32 bytes alone: two `stp xzr` (a `movi` + `stp q` saves nothing).
        ("alone32", span(0, 32), "", vec![], false),
        // Two 32-byte runs share one zeroed register.
        ("two32", span(0, 32), "", span(64, 96), false),
        // 96 bytes on a stack slot.
        ("slot96", span(0, 48), "  t = iadd q, q\n", span(48, 96), true),
        // A load between: the stores on each side stay there.
        ("load", span(0, 32), "  t = load.i64 q+200\n", span(32, 64), false),
        // A volatile load between.
        ("volatile", span(0, 32), "  t = load.i64 volatile q+200\n", span(32, 64), false),
        // A store of 7 over bytes already zeroed, then more zeroes: the
        // 7 stays.
        ("overlap", vec![0, 8, 16, 24, 40], "  s = iconst.i64 7\n  store.i64 s, p+40\n", vec![32, 48, 56], false),
        // A call between clobbers the vector registers.
        ("call", span(0, 64), "  call @use(q)\n", span(64, 128), false),
        // Chunks apart, or at 8 mod 16: no `stp q`.
        ("apart", vec![0, 8, 32, 40, 64, 72, 96, 104], "", vec![], false),
        ("odd", span(8, 72), "", vec![], false),
    ]
}

#[test]
fn zero_field_stores_become_q_pairs() {
    for triple in AARCH64_TARGETS {
        for (name, first, mid, rest, slot) in zero_field_cases() {
            let w = code_words(&compile_one(triple, &zero_fields(name, &first, mid, &rest, slot), name).code);
            let count = |f: fn(u32) -> bool| w.iter().filter(|&&w| f(w)).count();
            let got = (count(is_zero_vector), count(is_stp_q), count(is_stp_xzr));
            let want = match name {
                "shuffled" => (1, 2, 0),
                "alone32" => (0, 0, 2),
                "two32" => (1, 2, 0),
                "load" | "volatile" => (1, 2, 0),
                "apart" => (0, 0, 4),
                "odd" => (0, 0, 4),
                _ => continue,
            };
            assert_eq!(got, want, "{triple} {name}: {w:08x?}");
            if matches!(name, "load" | "volatile") {
                // The load is between the two `stp q`.
                let qs: Vec<usize> = (0..w.len()).filter(|&i| is_stp_q(w[i])).collect();
                let ld = (0..w.len()).find(|&i| w[i] & 0xffc0_0000 == 0xf940_0000).unwrap();
                assert!(qs[0] < ld && ld < qs[1], "{triple} {name}: {w:08x?}");
            }
        }
    }
}

/// Inline copies and zero fills of `n` bytes (from 32) end with one 8-byte
/// access when up to 8 bytes are left, rather than an overlapping `q`.
#[test]
fn short_tails_of_vector_copies_and_fills_are_x_registers() {
    let is_ldr_q = |w: u32| w & 0xffc0_0000 == 0x3dc0_0000 || w & 0xffe0_0c00 == 0x3cc0_0000;
    let is_ldr_x = |w: u32| w & 0xffc0_0000 == 0xf940_0000 || w & 0xffe0_0c00 == 0xf840_0000;
    for triple in AARCH64_TARGETS {
        for n in [40, 72, 100] {
            let src = format!("func @f(i64, i64) export {{\nblock0(p: i64, q: i64):\n  n = iconst.i64 {n}\n  memcpy q, p, n\n  return\n}}\n");
            let w = code_words(&compile_one(triple, &src, "f").code);
            let (q, x) = (w.iter().filter(|&&w| is_ldr_q(w)).count(), w.iter().filter(|&&w| is_ldr_x(w)).count());
            assert_eq!((q, x), (0, 1), "{triple} copy {n}: {w:08x?}");
        }
        let src = "func @f(i64) export {\nblock0(p: i64):\n  z = iconst.i8 0\n  n = iconst.i64 72\n  memset p, z, n\n  return\n}\n";
        let w = code_words(&compile_one(triple, src, "f").code);
        let str_xzr = |w: u32| w & 0xffc0_001f == 0xf900_001f || w & 0xffe0_0c1f == 0xf800_001f;
        assert_eq!((w.iter().filter(|&&w| is_stp_q(w)).count(), w.iter().filter(|&&w| str_xzr(w)).count(), w.len()), (2, 1, 5), "{triple}: {w:08x?}");
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn zero_field_runs_and_copy_tails_execute_on_arm64() {
    use std::fmt::Write as _;
    let mut asm = String::from(".text\n");
    let (mut decls, mut checks) = (String::new(), String::new());
    let mut emit = |name: &str, src: &str| {
        let cf = compile_one(AARCH64_TARGETS[0], src, name);
        writeln!(asm, ".p2align {}\n.globl _{name}\n_{name}:", cf.align.trailing_zeros()).unwrap();
        for (i, w) in code_words(&cf.code).into_iter().enumerate() {
            match cf.relocs.iter().find(|r| r.offset as usize == 4 * i) {
                Some(_) => asm.push_str("bl _use\n"),
                None => writeln!(asm, ".long 0x{w:08x}").unwrap(),
            }
        }
    };
    for (name, first, mid, rest, slot) in zero_field_cases() {
        let name = &format!("qz_{name}");
        emit(name, &zero_fields(name, &first, mid, &rest, slot));
        writeln!(decls, "uint64_t {name}(void *, void *);").unwrap();
        // The bytes zeroed, and those set to 7.
        let zeroed: Vec<i64> = first.iter().chain(&rest).copied().filter(|&o| !(name == "qz_overlap" && o == 40)).collect();
        let list = zeroed.iter().map(|o| o.to_string()).collect::<Vec<_>>().join(", ");
        let sevens = if name == "qz_overlap" { 40 } else { -1 };
        // What it returns: q, 2 * q, or the marker it loads.
        let ret = if mid.contains("load") { 2 } else if mid.contains("iadd") { 1 } else { 0 };
        writeln!(checks, "{{ static const int z[] = {{{list}}}; check({name}, z, sizeof z / sizeof z[0], {sevens}, {slot}, {ret}); }}", slot = slot as u8).unwrap();
    }
    for n in [32, 40, 48, 56, 63, 64, 72, 100, 104] {
        let name = format!("copy_{n}");
        emit(&name, &format!("decl @use(i64) import\nfunc @{name}(i64, i64) export {{\n  ss0 = slot {n} align 16\nblock0(p: i64, q: i64):\n  a = stack_addr ss0\n  n = iconst.i64 {n}\n  memcpy a, p, n\n  call @use(p)\n  memcpy q, a, n\n  return\n}}\n"));
        writeln!(decls, "void {name}(const void *, void *);").unwrap();
        writeln!(checks, "copy({name}, {n});").unwrap();
        let name = format!("fill_{n}");
        emit(&name, &format!("func @{name}(i64) export {{\nblock0(p: i64):\n  z = iconst.i8 0\n  n = iconst.i64 {n}\n  memset p, z, n\n  return\n}}\n"));
        writeln!(decls, "void {name}(void *);").unwrap();
        writeln!(checks, "fill({name}, {n});").unwrap();
    }
    let path = std::env::temp_dir().join(format!("forge-aarch64-qzero-{}", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    let c = format!("#include <assert.h>
#include <string.h>
#include <stdint.h>
{decls}
static unsigned char in[256], out[512];
void use(uint64_t x) {{
  (void)x;
  __asm__ volatile(\"movi v0.16b, #0xa5\\n movi v1.16b, #0xa5\\n movi v2.16b, #0xa5\\n movi v3.16b, #0xa5\\n movi v4.16b, #0xa5\\n movi v5.16b, #0xa5\\n movi v6.16b, #0xa5\\n movi v7.16b, #0xa5\\n movi v16.16b, #0xa5\\n movi v17.16b, #0xa5\\n movi v18.16b, #0xa5\\n movi v19.16b, #0xa5\\n movi v20.16b, #0xa5\\n movi v21.16b, #0xa5\\n movi v22.16b, #0xa5\\n movi v23.16b, #0xa5\\n movi v24.16b, #0xa5\\n movi v25.16b, #0xa5\\n movi v26.16b, #0xa5\\n movi v27.16b, #0xa5\\n movi v28.16b, #0xa5\\n movi v29.16b, #0xa5\\n movi v30.16b, #0xa5\\n movi v31.16b, #0xa5\"
    ::: \"v0\", \"v1\", \"v2\", \"v3\", \"v4\", \"v5\", \"v6\", \"v7\", \"v16\", \"v17\", \"v18\", \"v19\", \"v20\", \"v21\", \"v22\", \"v23\", \"v24\", \"v25\", \"v26\", \"v27\", \"v28\", \"v29\", \"v30\", \"v31\");
}}
/* p is out + 16 (or a slot copied to q); q is out + 256, holding a marker at +200. */
static void check(uint64_t (*f)(void *, void *), const int *z, int nz, int sevens, int slot, int ret) {{
  memset(out, 0xee, sizeof out);
  unsigned char *p = out + 16, *q = out + 256;
  uint64_t marker = 0x1122334455667788ull;
  memcpy(q + 200, &marker, 8);
  uint64_t got = f(p, q);
  assert(got == (ret == 2 ? marker : ret == 1 ? 2 * (uint64_t)q : (uint64_t)q));
  unsigned char *base = slot ? q : p;
  for (int i = 0; i < 128; ++i) {{
    int zero = 0;
    for (int k = 0; k < nz; ++k) zero |= i >= z[k] && i < z[k] + 8;
    int seven = sevens >= 0 && i >= sevens && i < sevens + 8;
    unsigned char expect = seven ? (i == sevens ? 7 : 0) : zero ? 0 : 0xee;
    if (slot && !zero && !seven) continue; /* uninitialized slot bytes */
    assert(base[i] == expect);
  }}
  if (!slot) for (int i = 128; i < 240; ++i) assert(out[16 + i] == 0xee);
}}
static void copy(void (*f)(const void *, void *), int n) {{
  memset(out, 0xee, sizeof out);
  f(in + 3, out + 8);
  for (int i = 0; i < (int)sizeof out; ++i) assert(out[i] == (i >= 8 && i < n + 8 ? in[i - 5] : 0xee));
}}
static void fill(void (*f)(void *), int n) {{
  memset(out, 0xee, sizeof out);
  f(out + 24);
  for (int i = 0; i < (int)sizeof out; ++i) assert(out[i] == (i >= 24 && i < n + 24 ? 0 : 0xee));
}}
int main(void) {{
  for (int i = 0; i < 256; ++i) in[i] = (unsigned char)(i * 7 + 3);
  {checks}
  return 0;
}}");
    std::fs::write(path.join("code.s"), asm).unwrap();
    std::fs::write(path.join("test.c"), c).unwrap();
    let cc = Command::new("cc").current_dir(&path).args(["code.s", "test.c", "-o", "test"]).output().unwrap();
    let run = cc.status.success().then(|| Command::new(path.join("test")).output().unwrap());
    std::fs::remove_dir_all(&path).unwrap();
    assert!(cc.status.success(), "{}", String::from_utf8_lossy(&cc.stderr));
    let run = run.unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn bitfield_insert_and_extract_lower_to_bfi_bfxil_and_extr() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let words = |src: &str, name: &str| -> Vec<u32> {
        let m = parse_module(src).unwrap();
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
    };

    // `(base & ~0xff00) | ((src & 0xff) << 8)` -> `bfi`
    let w_bfi = words(
        "func @ins(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  m1 = iconst.i32 4294902015\n  m2 = iconst.i32 255\n  k = iconst.i32 8\n  c = band a, m1\n  s = band b, m2\n  sh = ishl s, k\n  r = bor c, sh\n  return r\n}\n",
        "ins",
    );
    assert!(w_bfi.iter().any(|&w| w & 0x7f80_0000 == 0x3300_0000), "expected bfi: {w_bfi:#x?}");

    // `(hi << 56) | (lo >> 8)` -> two-source `extr`
    let w_extr = words(
        "func @ext(i64, i64) -> i64 export {\nblock0(hi: i64, lo: i64):\n  k1 = iconst.i64 56\n  k2 = iconst.i64 8\n  a = ishl hi, k1\n  b = ushr lo, k2\n  r = bor a, b\n  return r\n}\n",
        "ext",
    );
    assert!(w_extr.iter().any(|&w| w & 0xffe0_0000 == 0x93c0_0000), "expected extr: {w_extr:#x?}");

    // `cset` + `uext` + `shl #8` + `bor` -> `bfi` without `uxtb`
    let w_pack = words(
        "func @pack(i32, i8) -> i32 export {\nblock0(x: i32, b: i8):\n  z = iconst.i32 0\n  c = icmp ne x, z\n  c32 = uext.i32 c\n  b32 = uext.i32 b\n  k = iconst.i32 8\n  sh = ishl b32, k\n  r = bor c32, sh\n  return r\n}\n",
        "pack",
    );
    assert!(w_pack.iter().any(|&w| w & 0x7f80_0000 == 0x3300_0000), "expected bfi: {w_pack:#x?}");
}

#[test]
fn boolean_compare_uses_ccmp_immediate() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let m = parse_module(
        "func @both(i64, i64) -> i32 export {\nblock0(a: i64, b: i64):\n  k1 = iconst.i64 3\n  k2 = iconst.i64 7\n  c1 = icmp slt a, k1\n  c2 = icmp eq b, k2\n  ok = band c1, c2\n  t = iconst.i32 1\n  f = iconst.i32 0\n  r = select ok, t, f\n  return r\n}\n",
    )
    .unwrap();
    let f = m.body(m.decls.func_by_name("both").unwrap()).unwrap();
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    let words: Vec<u32> = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    assert!(words.iter().any(|&w| w & 0x7fe0_0c10 == 0x7a40_0800), "expected ccmp #imm: {words:#x?}");
}

#[test]
fn three_insn_constant_pricing_pools_only_when_reused() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let bits = 0x0000_1234_5678_9abcu64;
    let m1 = parse_module(&format!("func @one() -> i64 export {{\nblock0:\n  v = iconst.i64 {bits}\n  return v\n}}\n")).unwrap();
    let f1 = m1.body(m1.decls.func_by_name("one").unwrap()).unwrap();
    let c1 = isa.compile_function(&m1.decls, f1, &mut CodegenContext::default()).unwrap().code;
    let w1: Vec<u32> = c1.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    assert!(!w1.iter().any(|&w| w & 0xff00_0000 == 0x5800_0000), "single-use cost-3 const should stay inline: {w1:#x?}");
    assert_eq!(c1.len(), 16);
}

#[test]
fn vector_umax_sub_fuses_to_neon_uqsub() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    for (shape, sz_bits) in [("i8x16", 0u32 << 22), ("i16x8", 1u32 << 22)] {
        let src = format!(
            "func @sat(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  m = vumax.{shape} a, b\n  r = visub.{shape} m, b\n  return r\n}}\n"
        );
        let m = parse_module(&src).unwrap();
        let f = m.body(m.decls.func_by_name("sat").unwrap()).unwrap();
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        let words: Vec<u32> = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        // `uqsub Vd.<T>, Vn.<T>, Vm.<T>`: 0x6e20_2c00 | (size << 22)
        let expected = 0x6e20_2c00 | sz_bits;
        assert!(
            words.iter().any(|&w| w & 0xffe0_fc00 == expected),
            "{shape}: expected uqsub ({expected:#x}): {words:#x?}"
        );
    }
}

/// `pmull`, `pmull2` and the `eor` that follows them, over every register
/// in each position.
#[test]
fn pmull_encodings_match_the_assembler() {
    let mut regs: Vec<(u32, u32, u32)> = vec![(0, 0, 0), (31, 31, 31), (17, 0, 2), (18, 16, 1), (5, 5, 9), (9, 5, 9), (7, 3, 3)];
    for r in 0..32 {
        regs.extend([(r, (r * 7 + 3) % 32, (r * 13 + 5) % 32), ((r * 11 + 1) % 32, r, (r * 5 + 2) % 32), ((r * 3 + 4) % 32, (r * 9 + 6) % 32, r)]);
    }
    let mut asm = String::from(".arch_extension aes\n");
    let mut want = Vec::new();
    for &(d, n, m) in &regs {
        asm += &format!("pmull v{d}.1q, v{n}.1d, v{m}.1d\npmull2 v{d}.1q, v{n}.2d, v{m}.2d\neor v{d}.16b, v{n}.16b, v{m}.16b\n");
        want.extend([enc_crypto(CryptoOp::Pmull64, d, n, m, 0), enc_crypto(CryptoOp::Pmull2, d, n, m, 0), enc_vec_rrr(VecOp3::Eor, 0, d, n, m)]);
    }
    let Some(got) = assemble(&asm) else { return };
    assert_eq!(got.len(), want.len());
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "{:?} #{}: assembler {g:08x}, encoder {w:08x}", regs[k / 3], k % 3);
    }
}

/// SHA-3 (`xar`, `eor3`, `bcax`, `rax1`) encodings across every register and
/// every 6-bit rotate immediate `0..64`, plus `CryptoOp::from_name` parsing
/// and lowering of `__forge_a64_xar_*`.
#[test]
fn sha3_encodings_match_the_assembler() {
    for imm in 0..64u8 {
        assert_eq!(CryptoOp::from_name(&format!("xar_{imm}")), Some(CryptoOp::Xar(imm)));
        assert!(!CryptoOp::Xar(imm).destructive());
    }
    for bad in ["xar", "xar_", "xar_00", "xar_01", "xar_64", "xar_128", "xar_255", "xar_-1", "xar_+1", "xar_abc"] {
        assert_eq!(CryptoOp::from_name(bad), None, "unexpectedly parsed `{bad}`");
    }

    let mut asm = String::from(".arch_extension sha3\n");
    let mut want = Vec::new();
    let mut labels = Vec::new();

    // Every immediate 0..64 with varied registers covering all 0..32.
    for imm in 0..64u8 {
        let d = (u32::from(imm) * 5 + 1) % 32;
        let n = (u32::from(imm) * 7 + 3) % 32;
        let m = (u32::from(imm) * 11 + 13) % 32;
        asm += &format!("xar v{d}.2d, v{n}.2d, v{m}.2d, #{imm}\n");
        want.push(enc_crypto(CryptoOp::Xar(imm), d, n, m, 0));
        labels.push(format!("xar v{d}.2d, v{n}.2d, v{m}.2d, #{imm}"));
    }
    // Every register in each operand position for edge immediates plus eor3/bcax/rax1.
    for r in 0..32u32 {
        let d = r;
        let n = (r * 7 + 3) % 32;
        let m = (r * 13 + 5) % 32;
        let a = (r * 17 + 11) % 32;
        for imm in [0u8, 1, 7, 32, 63] {
            asm += &format!("xar v{d}.2d, v{n}.2d, v{m}.2d, #{imm}\n");
            want.push(enc_crypto(CryptoOp::Xar(imm), d, n, m, 0));
            labels.push(format!("xar v{d}.2d, v{n}.2d, v{m}.2d, #{imm}"));
        }
        asm += &format!(
            "eor3 v{d}.16b, v{n}.16b, v{m}.16b, v{a}.16b\n\
             bcax v{d}.16b, v{n}.16b, v{m}.16b, v{a}.16b\n\
             rax1 v{d}.2d, v{n}.2d, v{m}.2d\n"
        );
        want.extend([
            enc_crypto(CryptoOp::Eor3, d, n, m, a),
            enc_crypto(CryptoOp::Bcax, d, n, m, a),
            enc_crypto(CryptoOp::Rax1, d, n, m, 0),
        ]);
        labels.extend([
            format!("eor3 v{d}, v{n}, v{m}, v{a}"),
            format!("bcax v{d}, v{n}, v{m}, v{a}"),
            format!("rax1 v{d}, v{n}, v{m}"),
        ]);
    }
    let Some(got) = assemble(&asm) else { return };
    assert_eq!(got.len(), want.len());
    for (k, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "{}: assembler {g:08x}, encoder {w:08x}", labels[k]);
    }

    // Compiling `__forge_a64_xar_63(a, b)` emits `xar v0.2d, v0.2d, v1.2d, #63; ret`
    // directly, reusing v0 with no extra vector move.
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;
    let ir = "\
decl @__forge_a64_xar_63(v128, v128) -> v128 import
func @f(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  r = call @__forge_a64_xar_63(a, b)
  return r
}
";
    let m = parse_module(ir).unwrap();
    verify_module(&m).unwrap();
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    let words: Vec<u32> = code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    assert_eq!(
        words,
        vec![enc_crypto(CryptoOp::Xar(63), 0, 0, 1, 0), 0xD65F_03C0],
        "expected single xar + ret, got {words:#x?}"
    );
}

#[test]
fn loop_selects_share_a_mask_test_and_hoist_local_addresses() {
    let src = "data @a local rodata align 8 zero 16 reloc 8 @left
data @b local rodata align 8 zero 16 reloc 8 @right
func @left(i64) -> i64 local {
block0(x: i64):
  return x
}
func @right(i64) -> i64 local {
block0(x: i64):
  r = iadd x, x
  return r
}
func @dispatch(i64, i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(n: i64, x: i64, y: i64):
  jump block1(n)
block1(i: i64):
  a = symbol_addr @a
  b = symbol_addr @b
  mask = iconst.i64 3
  t = band i, mask
  arg = select t, x, y
  table = select t, a, b
  fp = load.i64 table+8
  val = call_indirect sig0, fp(arg)
  one = iconst.i64 1
  next = isub i, one
  brif next, block1(next), block2
block2:
  return val
}";
    let cf = compile_one("aarch64-apple-darwin", src, "dispatch");
    let w = code_words(&cf.code);
    // A backwards B.cond or CB(N)Z has the sign bit of imm19 set.
    let (at, &br) = w.iter().enumerate()
        .find(|&(_, &w)| w & 0xff80_0010 == 0x5480_0000 || w & 0x7e80_0000 == 0x3480_0000)
        .unwrap();
    let start = (at as i32 + ((br << 8) as i32 >> 13)) as usize;
    assert_eq!(cf.relocs.len(), 4);
    assert!(cf.relocs.iter().all(|r| (r.offset as usize) < start * 4 && matches!(r.target, forge_codegen::RelocTarget::Func(_))), "{w:08x?}");
    assert!(!w[start..at].iter().any(|&w| w & 0xffc0_0000 == 0xf940_0000), "{w:08x?}");
    for other in [
        src.replacen("local rodata", "local data", 1),
        src.replacen("local rodata", "weak rodata", 1),
        src.replace("table+8", "table+4"),
        src.replace("load.i64 table", "load.i64 volatile table"),
        src.replace("reloc 8 @left", "reloc 8 @left+1"),
    ] {
        let cf = compile_one("aarch64-apple-darwin", &other, "dispatch");
        assert!(cf.relocs.iter().any(|r| matches!(r.target, forge_codegen::RelocTarget::Data(_))), "{other}");
    }
    assert_eq!(w[start..at].iter().filter(|&&w| is_tst_imm(w)).count(), 1, "{w:08x?}");
    assert!(!w[start..at].iter().any(|&w| w & 0x7fff_001f == 0x7100_001f), "{w:08x?}");
}

#[test]
fn shared_mask_preserves_a_non_condition_use() {
    let src = "func @f(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64):
  mask = iconst.i64 0xff0
  t = band a, mask
  x = select t, b, c
  r = iadd t, x
  return r
}";
    let w = code_words(&compile_one("aarch64-apple-darwin", src, "f").code);
    // Either an AND, or an ANDS whose result register is live.
    assert!(w.iter().any(|&w| is_and_imm(w) || (w & 0x7f80_0000 == 0x7200_0000 && w & 31 != 31)), "{w:08x?}");
}

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
struct ExecBuf {
    ptr: *mut u8,
    len: usize,
}

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
impl ExecBuf {
    fn new(words: &[u32]) -> Self {
        use std::ffi::c_void;
        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            #[cfg(target_os = "macos")]
            fn pthread_jit_write_protect_np(enabled: i32);
            #[cfg(target_os = "macos")]
            fn sys_icache_invalidate(start: *mut c_void, len: usize);
            #[cfg(target_os = "linux")]
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        }
        let byte_len = words.len() * 4;
        let len = byte_len.max(1).next_multiple_of(65536);
        #[cfg(target_os = "macos")]
        unsafe {
            const PROT_RWX: i32 = 1 | 2 | 4;
            const MAP_PRIVATE_ANON_JIT: i32 = 0x0002 | 0x1000 | 0x0800;
            let ptr = mmap(std::ptr::null_mut(), len, PROT_RWX, MAP_PRIVATE_ANON_JIT, -1, 0);
            assert!(!ptr.is_null() && ptr as isize != -1, "mmap failed");
            pthread_jit_write_protect_np(0);
            std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, ptr as *mut u8, byte_len);
            pthread_jit_write_protect_np(1);
            sys_icache_invalidate(ptr, byte_len);
            Self { ptr: ptr as *mut u8, len }
        }
        #[cfg(target_os = "linux")]
        unsafe {
            const PROT_RW: i32 = 1 | 2;
            const PROT_RX: i32 = 1 | 4;
            const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
            let ptr = mmap(std::ptr::null_mut(), len, PROT_RW, MAP_PRIVATE_ANON, -1, 0);
            assert!(!ptr.is_null() && ptr as isize != -1, "mmap failed");
            std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, ptr as *mut u8, byte_len);
            assert_eq!(mprotect(ptr, len, PROT_RX), 0, "mprotect failed");
            let mut p = ptr as usize;
            let end = p + byte_len;
            while p < end {
                std::arch::asm!("dc cvau, {p}", p = in(reg) p, options(nostack, preserves_flags));
                p += 4;
            }
            std::arch::asm!("dsb ish", options(nostack, preserves_flags));
            let mut p = ptr as usize;
            while p < end {
                std::arch::asm!("ic ivau, {p}", p = in(reg) p, options(nostack, preserves_flags));
                p += 4;
            }
            std::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
            Self { ptr: ptr as *mut u8, len }
        }
    }
}

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
impl Drop for ExecBuf {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        unsafe { munmap(self.ptr as *mut _, self.len) };
    }
}

/// `__forge_a64_fjcvtzs` lowers to `FJCVTZS Wd, Dn` (`0x1e7e0000 | (rn << 5) | rd`)
/// and executes JavaScript ToInt32 semantics natively when `jsconv` is present.
#[test]
fn fjcvtzs_encoding_and_execution() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    const FJCVTZS_BASE: u32 = 0x1e7e_0000;
    const RET: u32 = 0xD65F_03C0;

    // Cross-check the bit encoding against the system assembler when available.
    if let Some(got) = assemble(".arch armv8.3-a\nfjcvtzs w0, d0\nfjcvtzs w0, d2\nfjcvtzs w7, d15\nfjcvtzs w29, d31\n") {
        assert_eq!(
            got,
            vec![
                FJCVTZS_BASE,
                FJCVTZS_BASE | (2 << 5),
                FJCVTZS_BASE | (15 << 5) | 7,
                FJCVTZS_BASE | (31 << 5) | 29,
            ]
        );
    }

    let ir = "\
decl @__forge_a64_fjcvtzs(f64) -> i32 import
func @jcvt0(f64) -> i32 export {
block0(x: f64):
  r = call @__forge_a64_fjcvtzs(x)
  return r
}
func @jcvt2(f64, f64, f64) -> i32 export {
block0(_a: f64, _b: f64, x: f64):
  r = call @__forge_a64_fjcvtzs(x)
  return r
}
";
    let m = parse_module(ir).unwrap();
    verify_module(&m).unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());

    let f0 = m.body(m.decls.func_by_name("jcvt0").unwrap()).unwrap();
    let w0 = code_words(&isa.compile_function(&m.decls, f0, &mut CodegenContext::default()).unwrap().code);
    assert_eq!(w0, vec![FJCVTZS_BASE, RET], "expected `fjcvtzs w0, d0; ret`, got {w0:08x?}");

    let f2 = m.body(m.decls.func_by_name("jcvt2").unwrap()).unwrap();
    let w2 = code_words(&isa.compile_function(&m.decls, f2, &mut CodegenContext::default()).unwrap().code);
    assert_eq!(w2, vec![FJCVTZS_BASE | (2 << 5), RET], "expected `fjcvtzs w0, d2; ret`, got {w2:08x?}");

    #[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
    if std::arch::is_aarch64_feature_detected!("jsconv") {
        let buf0 = ExecBuf::new(&w0);
        let buf2 = ExecBuf::new(&w2);
        let fn0: extern "C" fn(f64) -> i32 = unsafe { std::mem::transmute(buf0.ptr) };
        let fn2: extern "C" fn(f64, f64, f64) -> i32 = unsafe { std::mem::transmute(buf2.ptr) };
        for (x, expected) in [
            (-0.0_f64, 0_i32),
            (0.0, 0),
            (42.0, 42),
            (42.75, 42),
            (-42.75, -42),
            (2_147_483_648.0, i32::MIN),
            (-2_147_483_649.0, i32::MAX),
            (4_294_967_297.5, 1),
            (-4_294_967_297.5, -1),
            (f64::MAX, 0),
            (f64::INFINITY, 0),
            (f64::NEG_INFINITY, 0),
            (f64::NAN, 0),
        ] {
            assert_eq!(fn0(x), expected, "jcvt0({x})");
            assert_eq!(fn2(1.25, -3.5, x), expected, "jcvt2({x})");
        }
    }
}

/// `FJCVTZS` overwrites NZCV (`Z=1` on exact conversion, `Z=0` otherwise, `N=C=V=0`).
/// A compare feeding selects and branches across `__forge_a64_fjcvtzs` must never
/// reuse pre-`FJCVTZS` flags (tested in both fast/O0 and optimized codegen).
#[test]
fn fjcvtzs_clobbers_nzcv_flags_safely() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    let is_fjcvtzs = |w: u32| (w & 0xffff_fc00) == 0x1e7e_0000;
    // Flag-setting compare/test (`subs`/`adds`/`ands`) or materialized boolean branch (`cbz`/`cbnz`/`tbz`/`tbnz`).
    let is_flag_setter = |w: u32| {
        let op24_30 = (w >> 24) & 0x7f;
        matches!(op24_30, 0x2b | 0x6b | 0x31 | 0x71 | 0x6a | 0x72)
    };
    let is_cond_select_or_br = |w: u32| {
        (w & 0x7fe0_0c00) == 0x1a80_0000 // CSEL/CSINC/CSINV/CSNEG
            || (w & 0xff00_0010) == 0x5400_0000 // B.cond
    };

    for (name, cmp_op, expect_cmp) in [
        ("eq_clobber", "icmp eq", (|a: i64, b: i64| a == b) as fn(i64, i64) -> bool),
        ("slt_clobber", "icmp slt", (|a: i64, b: i64| a < b) as fn(i64, i64) -> bool),
    ] {
        let ir = format!(
            "\
decl @__forge_a64_fjcvtzs(f64) -> i32 import
func @{name}(i64, i64, f64) -> i64 export {{
block0(a: i64, b: i64, x: f64):
  c = {cmp_op} a, b
  k1 = iconst.i64 100
  k2 = iconst.i64 200
  pre = select c, k1, k2
  j = call @__forge_a64_fjcvtzs(x)
  je = sext.i64 j
  k3 = iconst.i64 1000
  k4 = iconst.i64 2000
  post = select c, k3, k4
  brif c, block1, block2
block1:
  s1 = iadd pre, post
  r1 = iadd s1, je
  t1 = iconst.i64 10000
  out1 = iadd r1, t1
  return out1
block2:
  s2 = iadd pre, post
  r2 = iadd s2, je
  t2 = iconst.i64 20000
  out2 = iadd r2, t2
  return out2
}}
"
        );
        let m = parse_module(&ir).unwrap();
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());

        for fast in [true, false] {
            let mut ctx = CodegenContext::default();
            ctx.fast = fast;
            let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap();
            assert!(cf.relocs.is_empty(), "{name} fast={fast}: unexpected relocs");
            let w = code_words(&cf.code);
            let fj_idx = w.iter().position(|&ins| is_fjcvtzs(ins))
                .unwrap_or_else(|| panic!("{name} fast={fast}: missing FJCVTZS in {w:08x?}"));

            // Any CSEL / B.cond after FJCVTZS must be preceded by a fresh
            // flag-setting instruction after FJCVTZS (never reusing stale flags).
            let mut flags_recomputed = false;
            for &ins in &w[fj_idx + 1..] {
                if is_flag_setter(ins) {
                    flags_recomputed = true;
                } else if is_cond_select_or_br(ins) {
                    assert!(
                        flags_recomputed,
                        "{name} fast={fast}: cond op {ins:08x} after FJCVTZS without recomputed flags in {w:08x?}"
                    );
                }
            }

            #[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
            if std::arch::is_aarch64_feature_detected!("jsconv") {
                let buf = ExecBuf::new(&w);
                let func: extern "C" fn(i64, i64, f64) -> i64 = unsafe { std::mem::transmute(buf.ptr) };
                for (a, b) in [(5, 5), (5, 6), (6, 5), (-3, 2), (2, -3)] {
                    let cond = expect_cmp(a, b);
                    let branch_sum = if cond { 100 + 1000 + 10000 } else { 200 + 2000 + 20000 };
                    for (x, j_want) in [
                        (42.0_f64, 42_i64),            // exact: FJCVTZS sets Z=1
                        (42.5, 42),                    // inexact: FJCVTZS sets Z=0
                        (-0.0, 0),                     // -0.0: FJCVTZS sets Z=0
                        (2_147_483_648.0, i32::MIN as i64),
                        (f64::NAN, 0),                 // NaN: FJCVTZS sets Z=0
                    ] {
                        assert_eq!(
                            func(a, b, x),
                            branch_sum + j_want,
                            "{name} fast={fast} a={a} b={b} x={x}"
                        );
                    }
                }
            }
            let _ = expect_cmp;
        }
    }
}

#[test]
fn dot_mmla_encodings_match_system_assembler() {
    let cases = [
        ("sdot v0.2s, v0.8b, v0.8b", enc_vec_dot_mmla(DotMmlaOp::Sdot2s, 0, 0, 0)),
        ("sdot v1.2s, v2.8b, v3.8b", enc_vec_dot_mmla(DotMmlaOp::Sdot2s, 1, 2, 3)),
        ("sdot v31.2s, v30.8b, v29.8b", enc_vec_dot_mmla(DotMmlaOp::Sdot2s, 31, 30, 29)),
        ("sdot v0.4s, v0.16b, v0.16b", enc_vec_dot_mmla(DotMmlaOp::Sdot4s, 0, 0, 0)),
        ("sdot v1.4s, v2.16b, v3.16b", enc_vec_dot_mmla(DotMmlaOp::Sdot4s, 1, 2, 3)),
        ("sdot v31.4s, v30.16b, v29.16b", enc_vec_dot_mmla(DotMmlaOp::Sdot4s, 31, 30, 29)),
        ("udot v0.2s, v0.8b, v0.8b", enc_vec_dot_mmla(DotMmlaOp::Udot2s, 0, 0, 0)),
        ("udot v1.2s, v2.8b, v3.8b", enc_vec_dot_mmla(DotMmlaOp::Udot2s, 1, 2, 3)),
        ("udot v31.2s, v30.8b, v29.8b", enc_vec_dot_mmla(DotMmlaOp::Udot2s, 31, 30, 29)),
        ("udot v0.4s, v0.16b, v0.16b", enc_vec_dot_mmla(DotMmlaOp::Udot4s, 0, 0, 0)),
        ("udot v1.4s, v2.16b, v3.16b", enc_vec_dot_mmla(DotMmlaOp::Udot4s, 1, 2, 3)),
        ("udot v31.4s, v30.16b, v29.16b", enc_vec_dot_mmla(DotMmlaOp::Udot4s, 31, 30, 29)),
        ("usdot v0.2s, v0.8b, v0.8b", enc_vec_dot_mmla(DotMmlaOp::Usdot2s, 0, 0, 0)),
        ("usdot v1.2s, v2.8b, v3.8b", enc_vec_dot_mmla(DotMmlaOp::Usdot2s, 1, 2, 3)),
        ("usdot v31.2s, v30.8b, v29.8b", enc_vec_dot_mmla(DotMmlaOp::Usdot2s, 31, 30, 29)),
        ("usdot v0.4s, v0.16b, v0.16b", enc_vec_dot_mmla(DotMmlaOp::Usdot4s, 0, 0, 0)),
        ("usdot v1.4s, v2.16b, v3.16b", enc_vec_dot_mmla(DotMmlaOp::Usdot4s, 1, 2, 3)),
        ("usdot v31.4s, v30.16b, v29.16b", enc_vec_dot_mmla(DotMmlaOp::Usdot4s, 31, 30, 29)),
        ("smmla v0.4s, v0.16b, v0.16b", enc_vec_dot_mmla(DotMmlaOp::Smmla, 0, 0, 0)),
        ("smmla v1.4s, v2.16b, v3.16b", enc_vec_dot_mmla(DotMmlaOp::Smmla, 1, 2, 3)),
        ("smmla v31.4s, v30.16b, v29.16b", enc_vec_dot_mmla(DotMmlaOp::Smmla, 31, 30, 29)),
        ("ummla v0.4s, v0.16b, v0.16b", enc_vec_dot_mmla(DotMmlaOp::Ummla, 0, 0, 0)),
        ("ummla v1.4s, v2.16b, v3.16b", enc_vec_dot_mmla(DotMmlaOp::Ummla, 1, 2, 3)),
        ("ummla v31.4s, v30.16b, v29.16b", enc_vec_dot_mmla(DotMmlaOp::Ummla, 31, 30, 29)),
        ("usmmla v0.4s, v0.16b, v0.16b", enc_vec_dot_mmla(DotMmlaOp::Usmmla, 0, 0, 0)),
        ("usmmla v1.4s, v2.16b, v3.16b", enc_vec_dot_mmla(DotMmlaOp::Usmmla, 1, 2, 3)),
        ("usmmla v31.4s, v30.16b, v29.16b", enc_vec_dot_mmla(DotMmlaOp::Usmmla, 31, 30, 29)),
    ];
    let mut asm = String::from(".arch_extension dotprod\n.arch_extension i8mm\n.text\n");
    for (text, _) in &cases {
        asm.push_str(text);
        asm.push('\n');
    }
    let Some(expected) = assemble(&asm) else { return };
    assert_eq!(expected.len(), cases.len());
    for ((text, got), want) in cases.iter().zip(expected) {
        assert_eq!(*got, want, "encoding mismatch for `{text}`: got 0x{got:08x}, want 0x{want:08x}");
    }
}

#[test]
fn dot_mmla_ir_lowering_and_low64() {
    use forge_codegen::{CodegenContext, Triple};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    // 8-byte sdot_2s skips `dup v.2d, v.d[0]` via low64_src,
    // and 16-byte smmla coalesces rd == acc with zero mov instructions.
    let src = "
decl @__forge_a64_sdot_2s(v128, v128, v128) -> v128 import
decl @__forge_a64_smmla(v128, v128, v128) -> v128 import
func @dot2s(f64, f64, f64) -> f64 export {
block0(acc: f64, a: f64, b: f64):
  va = splat.f64x2 acc
  vb = splat.f64x2 a
  vc = splat.f64x2 b
  r = call @__forge_a64_sdot_2s(va, vb, vc)
  out = extractlane.f64x2 r, 0
  return out
}
func @smmla_reuse(v128, v128, v128) -> v128 export {
block0(acc: v128, a: v128, b: v128):
  r = call @__forge_a64_smmla(acc, a, b)
  return r
}
";
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());

    let f_dot = m.body(m.decls.func_by_name("dot2s").unwrap()).unwrap();
    let cf_dot = isa.compile_function(&m.decls, f_dot, &mut CodegenContext::default()).unwrap();
    assert!(cf_dot.relocs.is_empty());
    let w_dot = code_words(&cf_dot.code);
    assert_eq!(w_dot.iter().filter(|&&w| w & 0xFFE0_FC00 == 0x0E80_9400).count(), 1, "{w_dot:08x?}");
    assert!(!w_dot.iter().any(|&w| w & 0xBFE0_FC00 == 0x0E00_0400), "unexpected dup in dot2s: {w_dot:08x?}");

    let f_mmla = m.body(m.decls.func_by_name("smmla_reuse").unwrap()).unwrap();
    let cf_mmla = isa.compile_function(&m.decls, f_mmla, &mut CodegenContext::default()).unwrap();
    assert!(cf_mmla.relocs.is_empty());
    let w_mmla = code_words(&cf_mmla.code);
    assert_eq!(w_mmla, [enc_vec_dot_mmla(DotMmlaOp::Smmla, 0, 1, 2), 0xD65F_03C0], "{w_mmla:08x?}");
}

#[test]
fn wave2c_bics_and_shifted_tst_lowering() {
    let check = |src: &str, name: &str, asm: &str| {
        for triple in AARCH64_TARGETS {
            let w = code_words(&compile_one(triple, src, name).code);
            if let Some(expected) = assemble_for(triple, asm) {
                assert_eq!(w, expected, "{name} ({triple}): got {w:08x?}, want {expected:08x?}");
            }
        }
    };

    // `(a & ~b) == 0` -> `bics xzr, x0, x1; cset w0, eq; ret`
    check(
        "func @bics64(i64, i64) -> i8 export {
block0(a: i64, b: i64):
  nb = bnot.i64 b
  m = band a, nb
  z = iconst.i64 0
  r = icmp eq m, z
  return r
}",
        "bics64",
        "bics xzr, x0, x1\ncset w0, eq\nret",
    );

    // `(a & ~(b >> 3)) != 0` -> `bics xzr, x0, x1, lsr #3; cset w0, ne; ret`
    check(
        "func @bics_lsr(i64, i64) -> i8 export {
block0(a: i64, b: i64):
  k = iconst.i64 3
  s = ushr b, k
  nb = bnot.i64 s
  m = band a, nb
  z = iconst.i64 0
  r = icmp ne m, z
  return r
}",
        "bics_lsr",
        "bics xzr, x0, x1, lsr #3\ncset w0, ne\nret",
    );

    // `(a & ~(rotr(b, 7))) <s 0` -> `bics xzr, x0, x1, ror #7; cset w0, lt; ret`
    check(
        "func @bics_ror_slt(i64, i64) -> i8 export {
block0(a: i64, b: i64):
  k = iconst.i64 7
  s = rotr b, k
  nb = bnot.i64 s
  m = band a, nb
  z = iconst.i64 0
  r = icmp slt m, z
  return r
}",
        "bics_ror_slt",
        "bics xzr, x0, x1, ror #7\ncset w0, lt\nret",
    );

    // `(a & (b >> 5)) == 0` -> `tst x0, x1, lsr #5; cset w0, eq; ret`
    check(
        "func @tst_lsr(i64, i64) -> i8 export {
block0(a: i64, b: i64):
  k = iconst.i64 5
  s = ushr b, k
  m = band a, s
  z = iconst.i64 0
  r = icmp eq m, z
  return r
}",
        "tst_lsr",
        "tst x0, x1, lsr #5\ncset w0, eq\nret",
    );

    // `(a & rotr(b, 11)) != 0` -> `tst x0, x1, ror #11; cset w0, ne; ret`
    check(
        "func @tst_ror(i64, i64) -> i8 export {
block0(a: i64, b: i64):
  k = iconst.i64 11
  s = rotr b, k
  m = band a, s
  z = iconst.i64 0
  r = icmp ne m, z
  return r
}",
        "tst_ror",
        "tst x0, x1, ror #11\ncset w0, ne\nret",
    );

    // Live `a & ~b` with signed `> 0` fuses `bic` + `cmp #0` into `bics` (10-cond V=0 fusion).
    check(
        "func @bics_live_sgt(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64):
  nb = bnot.i64 b
  m = band a, nb
  z = iconst.i64 0
  gt = icmp sgt m, z
  r = select gt, m, c
  return r
}",
        "bics_live_sgt",
        "bics x9, x0, x1\ncsel x0, x9, x2, gt\nret",
    );

    // Narrow BICS safety guard: dirty LHS `a` with zext RHS `b` (load.i8) MUST NOT emit raw `bics wzr, w0, w...`.
    let dirty_lhs = "func @bics_narrow_dirty_lhs(i8, i64) -> i8 export {
block0(a: i8, p: i64):
  b = load.i8 p
  nb = bnot.i8 b
  m = band a, nb
  z = iconst.i8 0
  r = icmp eq m, z
  return r
}";
    let w_dirty = code_words(&compile_one("aarch64-apple-darwin", dirty_lhs, "bics_narrow_dirty_lhs").code);
    // Must not fuse into `bics wzr, ...` directly on unextended `a`: `tst w, #0xff` must mask low 8 bits.
    assert!(
        !w_dirty.iter().any(|&w| w & 0x7fe0_001f == 0x6a20_001f),
        "unsafe narrow bics with dirty lhs: {w_dirty:08x?}"
    );

    // Narrow BICS positive: zext LHS `a` (load.i8) with dirty RHS `b` IS sound and emits `bics wzr`.
    let clean_lhs = "func @bics_narrow_clean_lhs(i64, i8) -> i8 export {
block0(p: i64, b: i8):
  a = load.i8 p
  nb = bnot.i8 b
  m = band a, nb
  z = iconst.i8 0
  r = icmp eq m, z
  return r
}";
    let w_clean = code_words(&compile_one("aarch64-apple-darwin", clean_lhs, "bics_narrow_clean_lhs").code);
    assert!(
        w_clean.iter().any(|&w| w & 0x7fe0_001f == 0x6a20_001f),
        "expected narrow bics with clean lhs: {w_clean:08x?}"
    );
}

#[test]
fn wave2c_shifted_bic_orn_eon_mvn_neg() {
    let check = |src: &str, name: &str, asm: &str| {
        for triple in AARCH64_TARGETS {
            let w = code_words(&compile_one(triple, src, name).code);
            if let Some(expected) = assemble_for(triple, asm) {
                assert_eq!(w, expected, "{name} ({triple}): got {w:08x?}, want {expected:08x?}");
            }
        }
    };

    check(
        "func @bic_lsr(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  k = iconst.i64 4
  s = ushr b, k
  nb = bnot.i64 s
  r = band a, nb
  return r
}",
        "bic_lsr",
        "bic x0, x0, x1, lsr #4\nret",
    );

    check(
        "func @orn_asr(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  k = iconst.i64 5
  s = sshr b, k
  nb = bnot.i64 s
  r = bor a, nb
  return r
}",
        "orn_asr",
        "orn x0, x0, x1, asr #5\nret",
    );

    check(
        "func @eon_ror(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  k = iconst.i32 9
  s = rotr b, k
  nb = bnot.i32 s
  r = bxor a, nb
  return r
}",
        "eon_ror",
        "eon w0, w0, w1, ror #9\nret",
    );

    check(
        "func @mvn_lsr(i64) -> i64 export {
block0(x: i64):
  k = iconst.i64 3
  s = ushr x, k
  r = bnot.i64 s
  return r
}",
        "mvn_lsr",
        "mvn x0, x0, lsr #3\nret",
    );

    check(
        "func @mvn_ror(i64) -> i64 export {
block0(x: i64):
  k = iconst.i64 7
  s = rotr x, k
  r = bnot.i64 s
  return r
}",
        "mvn_ror",
        "mvn x0, x0, ror #7\nret",
    );

    check(
        "func @neg_asr(i64) -> i64 export {
block0(x: i64):
  k = iconst.i64 6
  s = sshr x, k
  r = ineg.i64 s
  return r
}",
        "neg_asr",
        "neg x0, x0, asr #6\nret",
    );

    // Narrow i8 safety guard: `~(x >> 1)` MUST NOT fold `lsr #1` into `mvn w0, w0, lsr #1`.
    let narrow_mvn = "func @mvn_lsr_i8(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 1
  s = ushr x, k
  r = bnot.i8 s
  return r
}";
    let w_narrow = code_words(&compile_one("aarch64-apple-darwin", narrow_mvn, "mvn_lsr_i8").code);
    assert!(
        !w_narrow.iter().any(|&w| w == enc_alu_rrr_shift(AluOp::Orn, Size::W, 0, 31, 0, ShiftOp::Lsr, 1)),
        "unsafe narrow lsr folded into mvn: {w_narrow:08x?}"
    );
}

#[test]
fn wave2c_csetm_sbc_adc_from_cmp() {
    let check = |src: &str, name: &str, asm: &str| {
        for triple in AARCH64_TARGETS {
            let w = code_words(&compile_one(triple, src, name).code);
            if let Some(expected) = assemble_for(triple, asm) {
                assert_eq!(w, expected, "{name} ({triple}): got {w:08x?}, want {expected:08x?}");
            }
        }
    };

    // CSETM from `-(uext(icmp))`, `0 - uext(icmp)`, and `-(uext(fcmp))`.
    check(
        "func @csetm_ineg(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = icmp slt a, b
  e = uext.i64 c
  r = ineg.i64 e
  return r
}",
        "csetm_ineg",
        "cmp x0, x1\ncsetm x0, lt\nret",
    );

    check(
        "func @csetm_sub0(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  c = icmp eq a, b
  e = uext.i32 c
  z = iconst.i32 0
  r = isub z, e
  return r
}",
        "csetm_sub0",
        "cmp w0, w1\ncsetm w0, eq\nret",
    );

    check(
        "func @csetm_fcmp(f64, f64) -> i64 export {
block0(a: f64, b: f64):
  c = fcmp lt a, b
  e = uext.i64 c
  r = ineg.i64 e
  return r
}",
        "csetm_fcmp",
        "fcmp d0, d1\ncsetm x0, mi\nret",
    );

    // SBC from `Icmp`: `x - uext(a <u b)`, `(p - q) - uext(a <u b)`, `(p - q) - uext(a >u b)`, `x - uext(a != 0)`, `x - uext(a == 0)`.
    check(
        "func @sbc_ult_single(i64, i64, i64) -> i64 export {
block0(x: i64, a: i64, b: i64):
  c = icmp ult a, b
  e = uext.i64 c
  r = isub x, e
  return r
}",
        "sbc_ult_single",
        "cmp x1, x2\nsbc x0, x0, xzr\nret",
    );

    check(
        "func @sbc_ult_pair(i64, i64, i64, i64) -> i64 export {
block0(p: i64, q: i64, a: i64, b: i64):
  d = isub p, q
  c = icmp ult a, b
  e = uext.i64 c
  r = isub d, e
  return r
}",
        "sbc_ult_pair",
        "cmp x2, x3\nsbc x0, x0, x1\nret",
    );

    check(
        "func @sbc_ugt_pair(i64, i64, i64, i64) -> i64 export {
block0(p: i64, q: i64, a: i64, b: i64):
  d = isub p, q
  c = icmp ugt a, b
  e = uext.i64 c
  r = isub d, e
  return r
}",
        "sbc_ugt_pair",
        "cmp x3, x2\nsbc x0, x0, x1\nret",
    );

    check(
        "func @sbc_ne0(i64, i64) -> i64 export {
block0(x: i64, a: i64):
  z = iconst.i64 0
  c = icmp ne a, z
  e = uext.i64 c
  r = isub x, e
  return r
}",
        "sbc_ne0",
        "cmp xzr, x1\nsbc x0, x0, xzr\nret",
    );

    check(
        "func @sbc_eq0(i64, i64) -> i64 export {
block0(x: i64, a: i64):
  z = iconst.i64 0
  c = icmp eq a, z
  e = uext.i64 c
  r = isub x, e
  return r
}",
        "sbc_eq0",
        "cmp x1, #1\nsbc x0, x0, xzr\nret",
    );

    // ADC from `Icmp`: `(p + q) + uext(a >=u b)`, `(p + q) + uext(a <=u b)`, `(p + q) + uext(a != 0)`, `(p + q) + uext(a == 0)`.
    check(
        "func @adc_uge_pair(i64, i64, i64, i64) -> i64 export {
block0(p: i64, q: i64, a: i64, b: i64):
  s = iadd p, q
  c = icmp uge a, b
  e = uext.i64 c
  r = iadd s, e
  return r
}",
        "adc_uge_pair",
        "cmp x2, x3\nadc x0, x0, x1\nret",
    );

    check(
        "func @adc_ule_pair(i64, i64, i64, i64) -> i64 export {
block0(p: i64, q: i64, a: i64, b: i64):
  s = iadd p, q
  c = icmp ule a, b
  e = uext.i64 c
  r = iadd s, e
  return r
}",
        "adc_ule_pair",
        "cmp x3, x2\nadc x0, x0, x1\nret",
    );

    check(
        "func @adc_ne0_pair(i64, i64, i64) -> i64 export {
block0(p: i64, q: i64, a: i64):
  s = iadd p, q
  z = iconst.i64 0
  c = icmp ne a, z
  e = uext.i64 c
  r = iadd s, e
  return r
}",
        "adc_ne0_pair",
        "cmp x2, #1\nadc x0, x0, x1\nret",
    );

    check(
        "func @adc_eq0_pair(i64, i64, i64) -> i64 export {
block0(p: i64, q: i64, a: i64):
  s = iadd p, q
  z = iconst.i64 0
  c = icmp eq a, z
  e = uext.i64 c
  r = iadd s, e
  return r
}",
        "adc_eq0_pair",
        "cmp xzr, x2\nadc x0, x0, x1\nret",
    );
}

#[test]
fn wave2c_ccmn_fccmp_and_csel_pair_swap() {
    let check = |src: &str, name: &str, asm: &str| {
        for triple in AARCH64_TARGETS {
            let w = code_words(&compile_one(triple, src, name).code);
            if let Some(expected) = assemble_for(triple, asm) {
                assert_eq!(w, expected, "{name} ({triple}): got {w:08x?}, want {expected:08x?}");
            }
        }
    };

    // CCMN #1 (64-bit) and CCMN #31 (32-bit).
    check(
        "func @ccmn64(i64, i64) -> i8 export {
block0(a: i64, b: i64):
  k1 = iconst.i64 3
  k2 = iconst.i64 -1
  c1 = icmp slt a, k1
  c2 = icmp eq b, k2
  r = band c1, c2
  return r
}",
        "ccmn64",
        "cmp x0, #3\nccmn x1, #1, #0, lt\ncset w0, eq\nret",
    );

    check(
        "func @ccmn32_or(i32, i32) -> i8 export {
block0(a: i32, b: i32):
  k1 = iconst.i32 3
  k2 = iconst.i32 -31
  c1 = icmp slt a, k1
  c2 = icmp eq b, k2
  r = bor c1, c2
  return r
}",
        "ccmn32_or",
        "cmp w0, #3\nccmn w1, #31, #4, ge\ncset w0, eq\nret",
    );

    // Narrow signed i8 CCMN #5 is sound (operands are sign-extended to 32-bit).
    let narrow_signed_ccmn = "func @ccmn_i8_signed(i8, i8) -> i8 export {
block0(a: i8, b: i8):
  k1 = iconst.i8 3
  k2 = iconst.i8 -5
  c1 = icmp slt a, k1
  c2 = icmp slt b, k2
  r = band c1, c2
  return r
}";
    let w_i8s = code_words(&compile_one("aarch64-apple-darwin", narrow_signed_ccmn, "ccmn_i8_signed").code);
    assert!(
        w_i8s.iter().any(|&w| w & 0xffe0_0c10 == 0x3a40_0800 && ((w >> 16) & 31) == 5),
        "expected w-form ccmn #5 for signed i8: {w_i8s:08x?}"
    );

    // Safety guard: narrow UNSIGNED i8 `b == 255` MUST NEVER emit `ccmn #1`!
    let narrow_unsigned = "func @no_ccmn_i8_unsigned(i8, i8) -> i8 export {
block0(a: i8, b: i8):
  k1 = iconst.i8 3
  k2 = iconst.i8 255
  c1 = icmp ult a, k1
  c2 = icmp eq b, k2
  r = band c1, c2
  return r
}";
    let w_i8u = code_words(&compile_one("aarch64-apple-darwin", narrow_unsigned, "no_ccmn_i8_unsigned").code);
    assert!(
        !w_i8u.iter().any(|&w| w & 0x7fe0_0c10 == 0x3a40_0800),
        "unsafe ccmn emitted for narrow unsigned i8 == 255: {w_i8u:08x?}"
    );

    // Safety guard: `-32` is out of imm5 range -> MUST NOT emit `ccmn`.
    let out_of_range = "func @no_ccmn_m32(i64, i64) -> i8 export {
block0(a: i64, b: i64):
  k1 = iconst.i64 3
  k2 = iconst.i64 -32
  c1 = icmp slt a, k1
  c2 = icmp eq b, k2
  r = band c1, c2
  return r
}";
    let w_m32 = code_words(&compile_one("aarch64-apple-darwin", out_of_range, "no_ccmn_m32").code);
    assert!(
        !w_m32.iter().any(|&w| w & 0x7fe0_0c10 == 0x3a40_0800),
        "unexpected ccmn for -32: {w_m32:08x?}"
    );

    // FCCMP: `fcmp && fcmp`, `fcmp || fcmp`, and `icmp (#1000) && fcmp`.
    check(
        "func @fccmp_and(f64, f64, f64, f64) -> i8 export {
block0(a: f64, b: f64, c: f64, d: f64):
  c1 = fcmp lt a, b
  c2 = fcmp lt c, d
  r = band c1, c2
  return r
}",
        "fccmp_and",
        "fcmp d0, d1\nfccmp d2, d3, #0, mi\ncset w0, mi\nret",
    );

    check(
        "func @fccmp_or(f32, f32, f32, f32) -> i8 export {
block0(a: f32, b: f32, c: f32, d: f32):
  c1 = fcmp eq a, b
  c2 = fcmp gt c, d
  r = bor c1, c2
  return r
}",
        "fccmp_or",
        "fcmp s0, s1\nfccmp s2, s3, #0, ne\ncset w0, gt\nret",
    );

    check(
        "func @icmp_fccmp(i64, f64, f64) -> i8 export {
block0(a: i64, x: f64, y: f64):
  k = iconst.i64 1000
  c1 = icmp slt a, k
  c2 = fcmp lt x, y
  r = band c1, c2
  return r
}",
        "icmp_fccmp",
        "cmp x0, #1000\nfccmp d0, d1, #0, lt\ncset w0, mi\nret",
    );

    // `csel_pair` cheaper-constant swap:
    // -0x3_0000 costs 2 insns, +0x3_0000 costs 1 insn (`movz x, #3, lsl #16`).
    check(
        "func @csel_swap_neg(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = icmp eq a, b
  lo = iconst.i64 -196608
  hi = iconst.i64 196608
  r = select c, lo, hi
  return r
}",
        "csel_swap_neg",
        "mov x9, #196608\ncmp x0, x1\ncsneg x0, x9, x9, ne\nret",
    );

    // 0xffff_ffff_0000_1234 costs 2 insns, its bitwise NOT 0x0000_0000_ffff_edcb costs 1 (`movn w, #0x1234`).
    check(
        "func @csel_swap_inv(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = icmp eq a, b
  x = iconst.i64 -4294962636
  y = iconst.i64 4294962635
  r = select c, x, y
  return r
}",
        "csel_swap_inv",
        "mov w9, #-4661\ncmp x0, x1\ncsinv x0, x9, x9, ne\nret",
    );
}
