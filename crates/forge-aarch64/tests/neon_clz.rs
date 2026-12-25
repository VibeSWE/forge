//! Packed lane-wise leading-zero count.

mod common;

use common::narrow::compile;
use forge_ir::{parse::parse_module, verify::verify_module};

#[test]
fn clz_has_a_native_128_bit_encoding_at_each_supported_lane_width() {
    for (shape, expected) in [
        ("i8x16", 0x6e20_4800),
        ("i16x8", 0x6e60_4800),
        ("i32x4", 0x6ea0_4800),
    ] {
        let ir = format!(
            "func @f(v128) -> v128 export {{\nblock0(x: v128):\n  y = vclz.{shape} x\n  return y\n}}"
        );
        let words = compile(&ir);
        assert_eq!(
            words.iter().filter(|&&w| w & 0xffff_fc00 == expected).count(),
            1,
            "{shape}: {words:08x?}"
        );
    }
}

#[test]
fn clz_has_no_64_bit_lane_form() {
    let m = parse_module(
        "func @f(v128) -> v128 export {\nblock0(x: v128):\n  y = vclz.i64x2 x\n  return y\n}",
    )
    .unwrap();
    assert!(verify_module(&m).is_err());
}
