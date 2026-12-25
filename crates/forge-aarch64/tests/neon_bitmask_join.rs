//! Join two 16-byte sign masks using the two operands of NEON ADDP.
use forge_aarch64::abi::Platform;
use forge_aarch64::inst::*;
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_codegen::Reg;
use forge_ir::parse::parse_module;

fn lower(body: &str, end: &str, result: &str) -> Vec<MInst> {
    let src = format!("func @join(v128, v128, i64){result} export {{\nblock0(a: v128, b: v128, p: i64):\n{body}\n{end}\n}}");
    let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    c.insts
}

fn pairwise(v: &[MInst]) -> Vec<(Reg, Reg, Reg)> {
    v.iter().filter_map(|i| match *i {
        MInst::VecRRR { op: VecOp3::Addp, size: 0, rd, rn, rm } => Some((rd, rn, rm)),
        _ => None,
    }).collect()
}

const JOIN: &str = "
 x = vbitmask.i8x16 a
 y = vbitmask.i8x16 b
 k = iconst.i32 16
 hi = ishl y, k
 r = bor hi, x
";

const COMPARISON_JOIN: &str = "
 xcmp = vicmp.i8x16 ugt a, b
 ycmp = vicmp.i8x16 ugt b, a
 x = vbitmask.i8x16 xcmp
 y = vbitmask.i8x16 ycmp
 xt = trunc.i16 x
 yt = trunc.i16 y
 x0 = uext.i32 xt
 y0 = uext.i32 yt
 k = iconst.i32 16
 hi = ishl y0, k
 r = bor x0, hi
";

#[test]
fn generic_sign_masks_return_the_low_word() {
    let v = lower(JOIN, " return r", " -> i32");
    let pairs = pairwise(&v);
    assert_eq!(pairs.len(), 3, "{v:?}");
    assert_ne!(pairs[0].1, pairs[0].2);
    assert_eq!((pairs[1].1, pairs[1].2), (pairs[0].0, pairs[0].0));
    assert_eq!((pairs[2].1, pairs[2].2), (pairs[1].0, pairs[1].0));
    assert_eq!(v.iter().filter(|i| matches!(i, MInst::VecShiftImm { op: VecShiftOp::Sshr, size: 0, amt: 7, .. })).count(), 2);
    assert!(v.iter().any(|i| matches!(i, MInst::MovFromFpu { sz: FSize::S, rn, .. } if *rn == pairs[2].0)));
}

#[test]
fn comparison_mask_round_trip_stores_directly() {
    let v = lower(COMPARISON_JOIN, " store notrap r, p\n return", "");
    let pairs = pairwise(&v);
    assert_eq!(pairs.len(), 3, "{v:?}");
    assert!(!v.iter().any(|i| matches!(i, MInst::VecShiftImm { op: VecShiftOp::Sshr, .. } | MInst::MovFromFpu { .. })));
    assert!(v.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::F32, rt, .. } if *rt == pairs[2].0)));
}

#[test]
fn volatile_store_keeps_gpr_store_and_does_not_fold_to_simd() {
    let v = lower(COMPARISON_JOIN, " store volatile r, p\n return", "");
    let pairs = pairwise(&v);
    assert_eq!(pairs.len(), 3, "{v:?}");
    assert!(
        !v.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::F32, .. })),
        "volatile u32 store must not fold into SIMD str s: {v:?}"
    );
    assert!(
        v.iter().any(|i| matches!(i, MInst::MovFromFpu { sz: FSize::S, rn, .. } if *rn == pairs[2].0)),
        "expected fmov from SIMD register before volatile GPR store: {v:?}"
    );
    assert!(
        v.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::W32, .. })),
        "expected GPR str w for volatile u32 store: {v:?}"
    );
}

#[test]
fn shared_masks_and_a_non_join_shift_keep_existing_lowering() {
    let v = lower(&JOIN.replace("i32 16", "i32 15"), " return r", " -> i32");
    assert!(pairwise(&v).is_empty(), "{v:?}");
    let v = lower(JOIN, " store x, p\n return r", " -> i32");
    assert!(pairwise(&v).is_empty(), "{v:?}");
}
