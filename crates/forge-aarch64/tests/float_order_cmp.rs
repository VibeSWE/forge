//! Ordered/unordered masks need only check the variable when the other
//! operand is a constant without NaN lanes.

mod common;

use common::narrow::{compile, count};

fn cmp(shape: &str, pred: &str, prep: &str, args: &str) -> Vec<u32> {
    compile(&format!("func @f(i64, i64, i64) export {{
block0(p: i64, q: i64, o: i64):
  x = load.v128 notrap p
{prep}
  r = vfcmp.{shape} {pred} {args}
  store r, o
  return
}}"))
}

fn is_fcmeq(w: u32) -> bool {
    w & 0xffa0_fc00 == 0x4e20_e400
}

#[test]
fn known_nonnan_constant_uses_one_comparison() {
    for (shape, splat, mixed) in [
        ("f32x4", "  k = fconst.f32 0xff800000\n  z = splat.f32x4 k", "  z = vconst 0xff80000080000000, 0x7f8000003f800000"),
        ("f64x2", "  k = fconst.f64 0x7ff0000000000000\n  z = splat.f64x2 k", "  z = vconst 0xfff0000000000000, 0x3ff0000000000000"),
    ] {
        for pred in ["ord", "uno"] {
            let expected = cmp(shape, pred, "", "x, x");
            assert_eq!(count(&expected, is_fcmeq), 1, "{expected:08x?}");
            for prep in [splat, mixed] {
                for args in ["x, z", "z, x"] {
                    assert_eq!(cmp(shape, pred, prep, args), expected, "{shape} {pred} {args}");
                }
            }
        }
    }
}

#[test]
fn checks_both_operands_when_any_constant_lane_may_be_nan() {
    for (shape, qnan, snan) in [
        ("f32x4", "  z = vconst 0x7fc000003f800000, 0", "  z = vconst 0x7f8000013f800000, 0"),
        ("f64x2", "  z = vconst 0x7ff8000000000001, 0", "  z = vconst 0x7ff0000000000001, 0"),
    ] {
        for pred in ["ord", "uno"] {
            for prep in [qnan, snan, "  z = load.v128 notrap q"] {
                let code = cmp(shape, pred, prep, "x, z");
                assert_eq!(count(&code, is_fcmeq), 2, "{shape} {pred} {prep}: {code:08x?}");
            }
        }
    }
}
