//! Fold packed AND followed by a nonzero test into CMTST.

mod common;

use common::narrow::{compile, count};

fn is_and(w: u32) -> bool {
    w & 0xffe0_fc00 == 0x4e20_1c00
}

fn is_cmtst(w: u32) -> bool {
    w & 0xff20_fc00 == 0x4e20_8c00
}

fn kernel(and_shape: &str, cmp_shape: &str, cmp: &str, zero: u64, extra: &str) -> String {
    format!("func @f(i64, i64, i64) -> i64 export {{
block0(p: i64, q: i64, dst: i64):
  x = load.v128 notrap p
  y = load.v128 notrap q
  m = vband.{and_shape} x, y
  z = vconst {zero}, 0
  r = vicmp.{cmp_shape} {cmp}
  store notrap r, dst
{extra}  zero = iconst.i64 0
  return zero
}}")
}

#[test]
fn selects_cmtst_at_each_lane_width() {
    for (size, shape) in ["i8x16", "i16x8", "i32x4", "i64x2"].into_iter().enumerate() {
        for cmp in ["ne m, z", "ne z, m", "ugt m, z", "ult z, m"] {
            let code = compile(&kernel(shape, shape, cmp, 0, ""));
            assert_eq!(count(&code, is_and), 0, "{code:08x?}");
            assert_eq!(count(&code, is_cmtst), 1, "{code:08x?}");
            let word = code.into_iter().find(|&w| is_cmtst(w)).unwrap();
            assert_eq!(((word >> 22) & 3) as usize, size);
        }
    }
}

#[test]
fn keeps_and_for_other_compares_or_shared_values() {
    for (and_shape, cmp, zero, extra) in [
        ("i32x4", "eq m, z", 0, ""),
        ("i32x4", "ne m, z", 1, ""),
        ("i32x4", "sgt m, z", 0, ""),
        ("i16x8", "ne m, z", 0, ""),
        ("i32x4", "ne m, z", 0, "  store notrap m, dst+16\n"),
    ] {
        let code = compile(&kernel(and_shape, "i32x4", cmp, zero, extra));
        assert_eq!(count(&code, is_and), 1, "{code:08x?}");
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn tests_each_lane_for_intersection() {
    use common::guards::Jit;

    #[repr(align(16))]
    struct Lanes([u32; 4]);
    let x = Lanes([1, 0, 1 << 31, 0x1010]);
    let y = Lanes([2, u32::MAX, 1 << 31, 0x11]);
    let mut out = Lanes([7; 4]);
    let code = compile(&kernel("i32x4", "i32x4", "ne m, z", 0, ""));
    let jit = Jit::new(&code);
    assert_eq!(jit.call([x.0.as_ptr() as u64, y.0.as_ptr() as u64, out.0.as_mut_ptr() as u64, 0]), 0);
    assert_eq!(out.0, [0, 0, u32::MAX, u32::MAX]);
}
