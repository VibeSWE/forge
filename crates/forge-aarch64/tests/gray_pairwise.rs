//! Widening adjacent bytes and narrowing rounded halfwords without tables.

use forge_aarch64::abi::Platform;
use forge_aarch64::encode::enc_vec_shift_imm;
use forge_aarch64::inst::{MInst, VecAccOp, VecOp2, VecOp3, VecShiftOp};
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;

fn lower(body: &str) -> Vec<MInst> {
    let src = format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n{body}\n return r\n}}");
    let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    c.insts
}

#[test]
fn widening_deinterleave_sum_uses_uaddlp() {
    let ir = " z = vconst 0, 0
 e = shuffle a, z, [0,2,4,6,8,10,12,14,16,16,16,16,16,16,16,16]
 o = shuffle a, z, [1,3,5,7,9,11,13,15,16,16,16,16,16,16,16,16]
 x = shuffle e, z, [0,16,1,16,2,16,3,16,4,16,5,16,6,16,7,16]
 y = shuffle o, z, [0,16,1,16,2,16,3,16,4,16,5,16,6,16,7,16]
 r = viadd.i16x8 y, x";
    let serial = ir.replace(" r = viadd.i16x8 y, x", " t = viadd.i16x8 b, x\n r = viadd.i16x8 t, y");
    let v = lower(&serial);
    assert!(v.iter().any(|i| matches!(i, MInst::VecAccum { op: VecAccOp::Uadalp, size: 0, .. })), "{v:?}");
    assert!(!v.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Tbl, .. })), "{v:?}");
    let v = lower(ir);
    let uaddlp = |i: &MInst| matches!(i, MInst::VecRR { op: VecOp2::Uaddlp, size: 0, .. });
    assert_eq!(v.iter().filter(|i| uaddlp(i)).count(), 1, "{v:?}");
    assert!(!v.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Tbl, .. })), "{v:?}");
    for bad in [
        ir.replace("shuffle a, z, [1,", "shuffle b, z, [1,"),
        ir.replace("[1,3,5,7", "[1,2,5,7"),
        ir.replace("0,16,1,16,2", "0,8,1,16,2").replace("vconst 0, 0", "vconst 255, 255"),
        ir.replace(" r = viadd.i16x8 y, x", " t = viadd.i16x8 y, x\n r = vbxor.i16x8 t, x"),
    ] {
        assert!(!lower(&bad).iter().any(uaddlp), "{bad}");
    }
}

#[test]
fn shift_and_narrow_selects_rshrn_only_for_the_matching_bias() {
    for (size, shape, spacing, enc) in [
        (0, "i16x8", 1, 0x0f0e_8c20),
        (1, "i32x4", 2, 0x0f1e_8c20),
        (2, "i64x2", 4, 0x0f3e_8c20),
    ] {
        let splat = (0..4 / spacing).map(|i| 2u64 << (16 * spacing * i)).sum::<u64>();
        let mask = (0..8).map(|i| 2 * (i / spacing) * spacing + i % spacing)
            .chain([16; 8]).map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
        let ir = format!(" z = vconst 0, 0\n k = vconst {splat}, {splat}\n x = viadd.{shape} a, k\n y = vushr.{shape} x, k\n r = shuffle y, z, [{mask}]");
        let v = lower(&ir);
        assert!(v.iter().any(|i| matches!(i, MInst::VecShiftImm { op: VecShiftOp::Rshrn, size: s, amt: 2, .. } if *s == size)), "{v:?}");
        assert_eq!(enc_vec_shift_imm(VecShiftOp::Rshrn, size, 0, 1, 2), enc);
        let bad = ir.replace(&format!("x = viadd.{shape} a, k"), &format!("x = viadd.{shape} a, z"));
        assert!(!lower(&bad).iter().any(|i| matches!(i, MInst::VecShiftImm { op: VecShiftOp::Rshrn, .. })));
    }
}
