//! Select NEON ABS for a signed comparison and wrapping negation.

mod common;

use common::narrow::{compile, count};

fn is_abs(w: u32) -> bool {
    w & 0xff3f_fc00 == 0x4e20_b800
}

fn kernel(shape: &str, neg_shape: &str, cmp: &str, arms: &str, extra: &str) -> String {
    format!("func @f(i64, i64) -> i64 export {{
block0(src: i64, dst: i64):
  x = load.v128 notrap src
  z = vconst 0, 0
  m = vicmp.{shape} {cmp}
  n = vineg.{neg_shape} x
  r = vselect m, {arms}
  store notrap r, dst
{extra}  zero = iconst.i64 0
  return zero
}}")
}

#[test]
fn selects_wrapping_abs_at_each_lane_width() {
    for (size, shape) in ["i8x16", "i16x8", "i32x4", "i64x2"].into_iter().enumerate() {
        for (cmp, arms) in [("slt x, z", "n, x"), ("sle x, z", "n, x"), ("sgt x, z", "x, n"), ("sle z, x", "x, n")] {
            let code = compile(&kernel(shape, shape, cmp, arms, ""));
            assert_eq!(count(&code, is_abs), 1, "{code:08x?}");
            let word = code.into_iter().find(|&w| is_abs(w)).unwrap();
            assert_eq!(((word >> 22) & 3) as usize, size);
        }
    }
}

#[test]
fn skips_incorrect_or_shared_inputs() {
    for (neg_shape, cmp, arms, extra) in [
        ("i32x4", "ult x, z", "n, x", ""),
        ("i32x4", "slt x, z", "x, n", ""),
        ("i16x8", "slt x, z", "n, x", ""),
        ("i32x4", "slt x, z", "n, x", "  store notrap n, dst+16\n"),
        ("i32x4", "slt x, z", "n, x", "  store notrap m, dst+16\n"),
    ] {
        let code = compile(&kernel("i32x4", neg_shape, cmp, arms, extra));
        assert_eq!(count(&code, is_abs), 0, "{code:08x?}");
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn abs_executes_with_min_and_signed_values() {
    use common::guards::Jit;

    #[repr(align(16))]
    struct Lanes([i32; 4]);
    let input = Lanes([i32::MIN, -1234567, 0, i32::MAX]);
    let mut output = Lanes([7; 4]);
    let code = compile(&kernel("i32x4", "i32x4", "slt x, z", "n, x", ""));
    let jit = Jit::new(&code);
    assert_eq!(jit.call([input.0.as_ptr() as u64, output.0.as_mut_ptr() as u64, 0, 0]), 0);
    assert_eq!(output.0, input.0.map(i32::wrapping_abs));
}
