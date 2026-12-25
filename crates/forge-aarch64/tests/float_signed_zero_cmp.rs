//! Either sign of zero uses the NEON compare-with-zero instruction.

mod common;

use common::narrow::compile;

fn cmp(shape: &str, pred: &str, c: &str, left: bool) -> Vec<u32> {
    let args = if left { "z, x" } else { "x, z" };
    compile(&format!("func @f(i64, i64) export {{
block0(p: i64, o: i64):
  x = load.v128 notrap p
{c}
  r = vfcmp.{shape} {pred} {args}
  store r, o
  return
}}"))
}

#[test]
fn signed_and_mixed_zero_lanes_match_positive_zero_codegen() {
    for (shape, negative, mixed, nonzero) in [
        ("f32x4", "  k = fconst.f32 0x80000000\n  z = splat.f32x4 k", "  z = vconst 0x8000000000000000, 0x0000000080000000",
            "  z = vconst 0x800000003f800000, 0"),
        ("f64x2", "  k = fconst.f64 0x8000000000000000\n  z = splat.f64x2 k", "  z = vconst 0, 0x8000000000000000",
            "  z = vconst 0xbff0000000000000, 0"),
    ] {
        for pred in ["eq", "ne", "lt", "le", "gt", "ge"] {
            for left in [false, true] {
                let positive = cmp(shape, pred, "  z = vconst 0, 0", left);
                assert_eq!(cmp(shape, pred, negative, left), positive, "{shape} {pred} left={left}");
                assert_eq!(cmp(shape, pred, mixed, left), positive, "{shape} {pred} left={left}");
                assert_ne!(cmp(shape, pred, nonzero, left), positive, "{shape} {pred} left={left}");
            }
        }
    }
}
