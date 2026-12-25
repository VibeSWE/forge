//! A split carry/half/parity unsigned rounding average selects NEON URHADD.

use forge_aarch64::abi::Platform;
use forge_aarch64::encode::enc_vec_rrr;
use forge_aarch64::inst::{MInst, VecOp3};
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;

fn lower(body: &str) -> Vec<MInst> {
    let src = format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n{body}\n  return r\n}}");
    let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    c.insts
}

fn urhadd(v: &[MInst]) -> Vec<u8> {
    v.iter().filter_map(|i| match *i {
        MInst::VecRRR { op: VecOp3::Urhadd, size, .. } => Some(size),
        _ => None,
    }).collect()
}

#[test]
fn rounded_average_selects_a_single_urhadd_for_bytes_halfwords_and_words() {
    for (size, shape, one) in [
        (0, "i8x16", 0x0101_0101_0101_0101u64),
        (1, "i16x8", 0x0001_0001_0001_0001),
        (2, "i32x4", 0x0000_0001_0000_0001),
    ] {
        let two = 2 * one;
        let leaves = format!("  k1 = vconst {one}, {one}\n  k2 = vconst {two}, {two}\n  x = vbxor.{shape} b, a\n  c = vband.{shape} a, b\n  h = vushr.{shape} x, k1\n  p = vband.{shape} k1, x");
        for (x, y, z) in [("h", "c", "p"), ("p", "h", "c"), ("c", "p", "h")] {
            let body = format!("{leaves}\n  s = viadd.{shape} {x}, {y}\n  r = viadd.{shape} {z}, s");
            let v = lower(&body);
            assert_eq!(urhadd(&v), [size], "{v:?}");
            assert!(!v.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Add | VecOp3::Eor | VecOp3::And, .. })), "{v:?}");

            for wrong in [
                body.replace("x, k1", "x, k2"),
                body.replace("k1, x", "k2, x"),
                body.replace("a, b", "a, a"),
                body.replace("vushr", "vsshr"),
            ] {
                assert!(urhadd(&lower(&wrong)).is_empty(), "{wrong}");
            }

            // An outside XOR consumer still needs its result.
            let shared = body.replace("  r =", "  avg =") + &format!("\n  r = vbxor.{shape} avg, x");
            let v = lower(&shared);
            assert_eq!(urhadd(&v), [size], "{v:?}");
            assert_eq!(v.iter().filter(|i| matches!(i, MInst::VecRRR { op: VecOp3::Eor, .. })).count(), 2, "{v:?}");
        }
    }
}

#[test]
fn rounded_average_does_not_select_an_unallocated_64_bit_lane_form() {
    let v = lower("  one = vconst 1, 1\n  x = vbxor.i64x2 a, b\n  c = vband.i64x2 a, b\n  h = vushr.i64x2 x, one\n  p = vband.i64x2 x, one\n  s = viadd.i64x2 h, c\n  r = viadd.i64x2 s, p");
    assert!(urhadd(&v).is_empty(), "{v:?}");
}

#[test]
fn urhadd_machine_encoding_matches_all_three_allocated_arrangements() {
    for (size, bits) in [0x6e22_1420, 0x6e62_1420, 0x6ea2_1420].into_iter().enumerate() {
        assert_eq!(enc_vec_rrr(VecOp3::Urhadd, size as u8, 0, 1, 2), bits);
    }
}
