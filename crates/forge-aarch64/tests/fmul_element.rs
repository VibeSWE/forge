//! Select the f32 NEON by-element multiply without a separate DUP.

mod common;

use common::narrow::{compile, count};

fn is_fmul_elem_s(w: u32) -> bool {
    w & 0xffc0_f400 == 0x4f80_9000
}

fn is_fmul_vector_s(w: u32) -> bool {
    w & 0xffe0_fc00 == 0x6e20_dc00
}

fn is_dup_elem(w: u32) -> bool {
    w & 0xbfe0_fc00 == 0x0e00_0400
}

fn kernel(src: &str, args: &str, extra: &str) -> String {
    format!("func @f(i64, i64, i64) export {{
block0(p: i64, q: i64, o: i64):
  x = load.v128 notrap p
{src}
  scale = splat.f32x4 k
  r = vfmul.f32x4 {args}
  store r, o
{extra}  return
}}")
}

#[test]
fn f32_element_multiply_uses_each_lane() {
    for lane in 0..4u8 {
        let ir = kernel(&format!("  y = load.v128 notrap q\n  k = extractlane.f32x4 y, {lane}"), "x, scale", "");
        let code = compile(&ir);
        let words: Vec<_> = code.iter().copied().filter(|&w| is_fmul_elem_s(w)).collect();
        assert_eq!(words.len(), 1, "{code:08x?}");
        assert_eq!(((words[0] >> 21) & 1) | (((words[0] >> 11) & 1) << 1), u32::from(lane), "{code:08x?}");
        assert_eq!(count(&code, is_dup_elem), 0, "{code:08x?}");
        assert_eq!(count(&code, is_fmul_vector_s), 0, "{code:08x?}");
    }
}

#[test]
fn f32_element_multiply_accepts_scalar_argument() {
    let code = compile("func @f(i64, f32, i64) export {
block0(p: i64, k: f32, o: i64):
  x = load.v128 notrap p
  scale = splat.f32x4 k
  r = vfmul.f32x4 x, scale
  store r, o
  return
}");
    assert_eq!(count(&code, is_fmul_elem_s), 1, "{code:08x?}");
    assert_eq!(count(&code, is_dup_elem), 0, "{code:08x?}");
}

#[test]
fn f32_element_multiply_keeps_strict_and_shared_fallbacks() {
    let source = "  y = load.v128 notrap q\n  k = extractlane.f32x4 y, 3";
    for (src, args, extra) in [
        (source, "scale, x", ""),
        (source, "x, scale", "  store scale, o+16\n"),
        ("  k = load.f32 notrap q", "x, scale", ""),
    ] {
        let code = compile(&kernel(src, args, extra));
        assert_eq!(count(&code, is_fmul_elem_s), 0, "{code:08x?}");
        assert_eq!(count(&code, is_fmul_vector_s), 1, "{code:08x?}");
    }
}
