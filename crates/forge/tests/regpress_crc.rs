//! x86-64 codegen regression test for `regpress` (Refs #1536):
//! a slicing-by-16 CRC32C loop optimized with `forge-opt` and compiled by
//! `forge-x86_64` must have zero stack spills and zero `SymbolAddr`
//! rematerializations in the loop body.

use forge_codegen::{Loc, RelocTarget};
use forge_interp::{Val, check_refines, run_outcome};
use forge_ir::*;
use forge_opt::{InlinePolicy, OptLevel, optimize_module_hooked_for_target};
use forge_x86_64::emit::{self, EmitCtx};
use forge_x86_64::inst::MInst;
use forge_x86_64::lower::{Lower, LowerCtx};
use forge_x86_64::regs;

fn slicing16_crc_loop_ir() -> String {
    let mut tbl_bytes = String::new();
    let mut state: u32 = 0x82f6_3b78;
    for _ in 0..(16 * 256) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        for b in state.to_le_bytes() {
            tbl_bytes.push_str(&format!("\\{b:02x}"));
        }
    }
    let mut s = format!(
        "data @TABLE local rodata align 4 = \"{tbl_bytes}\"\n\
         func @crc32c_slice16(i64, i64, i32) -> i32 export {{\n\
         block0(ptr: i64, len: i64, crc: i32):\n\
           c16 = iconst.i64 16\n\
           tbl = symbol_addr @TABLE\n\
           c2 = iconst.i64 2\n\
           s8 = iconst.i32 8\n\
           s16 = iconst.i32 16\n\
           s24 = iconst.i32 24\n\
           has16 = icmp uge len, c16\n\
           brif has16, block1(ptr, len, crc), block2(crc)\n\
         block1(cur: i64, rem: i64, acc: i32):\n\
           w0 = load.i32 notrap cur\n\
           w1 = load.i32 notrap cur+4\n\
           w2 = load.i32 notrap cur+8\n\
           w3 = load.i32 notrap cur+12\n\
           a = bxor w0, acc\n\
           b0 = bswap.i32 a\n\
           b1 = bswap.i32 w1\n\
           b2 = bswap.i32 w2\n\
           b3 = bswap.i32 w3\n"
    );
    // Extract all 16 bytes early (matching Rust `to_be_bytes()` after SROA).
    for w in 0..4 {
        s.push_str(&format!("  sh{w}_1 = ushr b{w}, s8\n"));
        s.push_str(&format!("  sh{w}_2 = ushr b{w}, s16\n"));
        s.push_str(&format!("  sh{w}_3 = ushr b{w}, s24\n"));
    }
    for w in 0..4 {
        s.push_str(&format!("  t{w}_0 = trunc.i8 b{w}\n"));
        s.push_str(&format!("  t{w}_1 = trunc.i8 sh{w}_1\n"));
        s.push_str(&format!("  t{w}_2 = trunc.i8 sh{w}_2\n"));
        s.push_str(&format!("  t{w}_3 = trunc.i8 sh{w}_3\n"));
    }
    let mut prev: Option<String> = None;
    let mut row = 0usize;
    for w in (0..4).rev() {
        for k in 0..4 {
            let off = row * 1024;
            s.push_str(&format!("  u{row} = uext.i64 t{w}_{k}\n"));
            s.push_str(&format!("  idx{row} = ishl u{row}, c2\n"));
            s.push_str(&format!("  addr{row} = iadd tbl, idx{row}\n"));
            if off == 0 {
                s.push_str(&format!("  v{row} = load.i32 notrap addr{row}\n"));
            } else {
                s.push_str(&format!("  v{row} = load.i32 notrap addr{row}+{off}\n"));
            }
            if let Some(p) = prev {
                s.push_str(&format!("  x{row} = bxor {p}, v{row}\n"));
                prev = Some(format!("x{row}"));
            } else {
                prev = Some(format!("v{row}"));
            }
            row += 1;
        }
    }
    s.push_str(&format!(
        "  next_cur = iadd cur, c16\n\
           next_rem = isub rem, c16\n\
           more = icmp uge next_rem, c16\n\
           brif more, block1(next_cur, next_rem, {}), block2({})\n\
         block2(res: i32):\n\
           b_tail = trunc.i8 res\n\
           u_tail = uext.i64 b_tail\n\
           idx_tail = ishl u_tail, c2\n\
           addr_tail = iadd tbl, idx_tail\n\
           v_tail = load.i32 notrap addr_tail\n\
           out = bxor res, v_tail\n\
           return out\n\
         }}\n",
        prev.as_deref().unwrap(),
        prev.as_deref().unwrap(),
    ));
    s
}

fn compile_x64(m: &Module, id: FuncId) -> (LowerCtx, EmitCtx, forge_codegen::CompiledFunction) {
    let f = m.body(id).unwrap();
    let mut lc = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut lc, darwin: false, cur_block: 0, cur_pos: 0 }
        .run()
        .unwrap();
    let mut ec = EmitCtx::default();
    let env = regs::reg_env();
    let cf = emit::finish(&mut lc, &mut ec, &env, f, &m.decls, false).unwrap();
    (lc, ec, cf)
}

#[test]
fn slicing16_crc_loop_has_zero_spills_and_zero_symbol_remat() {
    let ir = slicing16_crc_loop_ir();
    let mut orig = forge_ir::parse::parse_module(&ir).unwrap();
    orig.decls.x86_64 = true;
    forge_ir::verify::verify_module(&orig).unwrap();
    let id = orig.decls.func_by_name("crc32c_slice16").unwrap();

    // Baseline before optimization: confirm the un-sunk loop spills AND
    // rematerializes `SymbolAddr` inside the loop body on x86-64.
    let (_, ec_before, cf_before) = compile_x64(&orig, id);
    assert!(
        ec_before.ra_out.num_spill_slots > 0,
        "expected un-sunk slicing-by-16 loop to spill on x86-64"
    );
    let data_relocs_before = cf_before
        .relocs
        .iter()
        .filter(|r| matches!(r.target, RelocTarget::Data(_)))
        .count();
    assert!(
        data_relocs_before > 1,
        "expected un-sunk loop to rematerialize TABLE inside the loop, got {data_relocs_before} reloc(s)"
    );

    // Optimize at O3 for x86-64 (runs reassoc + fsched/regpress) and compile.
    let mut opt = orig.clone();
    optimize_module_hooked_for_target(
        &mut opt,
        OptLevel::O3,
        None,
        "x86_64-unknown-linux-gnu",
        InlinePolicy::Default,
    );
    forge_ir::verify::verify_module(&opt).unwrap();

    let (lc, ec, cf) = compile_x64(&opt, id);

    // Zero stack spill slots and zero stack spill/reload moves anywhere in the function.
    assert_eq!(
        ec.ra_out.num_spill_slots, 0,
        "expected 0 spill slots after regpress, got {}",
        ec.ra_out.num_spill_slots
    );
    let stack_edits = ec
        .ra_out
        .edits
        .iter()
        .filter(|e| matches!(e.from, Loc::Stack(_)) || matches!(e.to, Loc::Stack(_)))
        .count();
    assert_eq!(stack_edits, 0, "expected 0 stack spill/reload edits, got {stack_edits}");

    // Single hoisted `leaq TABLE(%rip)` relocation in the preheader, none inside the loop.
    let data_relocs = cf
        .relocs
        .iter()
        .filter(|r| matches!(r.target, RelocTarget::Data(_)))
        .count();
    assert_eq!(
        data_relocs, 1,
        "expected exactly 1 hoisted TABLE relocation (0 loop rematerializations), got {data_relocs}"
    );
    let f_opt = opt.body(id).unwrap();
    let entry_block = f_opt.layout[0].index() as u32;
    let mut checked_loop_block = false;
    for mb in &lc.mblocks {
        if mb.ir_block != u32::MAX && mb.ir_block != entry_block {
            let ir_b = Block::new(mb.ir_block as usize);
            if f_opt.successors(ir_b).contains(&ir_b) {
                checked_loop_block = true;
                let sym_in_loop = lc.insts[mb.start as usize..mb.end as usize]
                    .iter()
                    .any(|mi| matches!(mi, MInst::SymbolAddr { .. }));
                assert!(!sym_in_loop, "expected no SymbolAddr inside loop body block {}", mb.ir_block);
            }
        }
    }
    assert!(checked_loop_block, "expected to find the CRC loop body block");

    // Verify semantic equivalence on 64 bytes (4 loop iterations) via interpreter.
    let mut w_orig = orig.clone();
    let mut w_opt = opt.clone();
    let add_driver = |m: &mut Module| -> FuncId {
        let sig = Signature {
            params: vec![AbiParam::new(Type::I64), AbiParam::new(Type::I32)],
            returns: vec![AbiParam::new(Type::I32)],
            ..Default::default()
        };
        let did = m.declare_func("driver", sig.clone(), Linkage::Export);
        let mut df = Function::new("driver", sig);
        let slot = df.create_stack_slot(64, 8);
        let bb = df.append_block();
        let seed = df.append_block_param(bb, Type::I64);
        let crc = df.append_block_param(bb, Type::I32);
        let p = df.make_inst(InstData::StackAddr { slot, offset: 0 }, &[Type::I64]);
        df.append_inst(bb, p);
        let pv = df.first_result(p);
        let mut cur_v = seed;
        let k = df.make_inst(InstData::Iconst { ty: Type::I64, imm: 0x9e37_79b9_7f4a_7c15u64 as i64 }, &[Type::I64]);
        df.append_inst(bb, k);
        let kv = df.first_result(k);
        for off in (0..64).step_by(8) {
            let next = df.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [cur_v, kv] }, &[Type::I64]);
            df.append_inst(bb, next);
            cur_v = df.first_result(next);
            let st = df.make_inst(InstData::Store { value: cur_v, addr: pv, offset: off, flags: MemFlags::NOTRAP }, &[]);
            df.append_inst(bb, st);
        }
        let len_i = df.make_inst(InstData::Iconst { ty: Type::I64, imm: 64 }, &[Type::I64]);
        df.append_inst(bb, len_i);
        let lenv = df.first_result(len_i);
        let args = df.make_list(&[pv, lenv, crc]);
        let call = df.make_inst(InstData::Call { callee: id, args }, &[Type::I32]);
        df.append_inst(bb, call);
        let rv = df.first_result(call);
        let rets = df.make_list(&[rv]);
        let ret = df.make_inst(InstData::Return { args: rets }, &[]);
        df.append_inst(bb, ret);
        m.define_func(did, df);
        did
    };
    let d_orig = add_driver(&mut w_orig);
    let d_opt = add_driver(&mut w_opt);
    for (seed, crc) in [(0x1122_3344_5566_7788u64, 0xffff_ffffu32), (0xdead_beef_cafe_babe, 0x1234_5678)] {
        let args = [Val::new(Type::I64, seed as u128), Val::new(Type::I32, crc as u128)];
        check_refines(
            &run_outcome(&w_orig, d_orig, &args, 100_000),
            &run_outcome(&w_opt, d_opt, &args, 100_000),
        )
        .unwrap();
    }
}
