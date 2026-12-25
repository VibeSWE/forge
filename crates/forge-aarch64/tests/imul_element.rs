//! Select the i32 NEON by-element multiply for an exact single-use lane shuffle.

mod common;

use common::narrow::{compile, count};

fn is_mul_elem_s(w: u32) -> bool {
    w & 0xffc0_f400 == 0x4f80_8000
}

fn is_mul_vector_s(w: u32) -> bool {
    w & 0xffe0_fc00 == 0x4ea0_9c00
}

fn is_dup_elem(w: u32) -> bool {
    w & 0xbfe0_fc00 == 0x0e00_0400
}

fn kernel(indices: &str, extra: &str, args: &str) -> String {
    format!("func @f(i64, i64, i64) export {{\nblock0(p: i64, q: i64, o: i64):\n  x = load.v128 notrap p\n  y = load.v128 notrap q\n  s = shuffle x, y, [{indices}]\n  r = vimul.i32x4 {args}\n  store r, o\n{extra}  return\n}}")
}

#[test]
fn i32x4_multiply_by_each_repeated_lane_uses_lane_form() {
    for lane in 0..4u8 {
        for (base, operands) in [(16, "x, s"), (0, "s, y")] {
            let indices = (0..16)
                .map(|i| (base + usize::from(lane) * 4 + i % 4).to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let code = compile(&kernel(&indices, "", operands));
            let words: Vec<_> = code.iter().copied().filter(|&w| is_mul_elem_s(w)).collect();
            assert_eq!(words.len(), 1, "{code:08x?}");
            assert_eq!(((words[0] >> 21) & 1) | (((words[0] >> 11) & 1) << 1), u32::from(lane), "{code:08x?}");
            assert_eq!(count(&code, is_dup_elem), 0, "{code:08x?}");
            assert_eq!(count(&code, is_mul_vector_s), 0, "{code:08x?}");
        }
    }
}

#[test]
fn shared_or_non_repeated_shuffle_keeps_vector_multiply_fallback() {
    let lane_indices = (0..16).map(|i| 4 + i % 4).map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
    let shared = kernel(&lane_indices, "  store s, o+16\n", "x, s");
    let code = compile(&shared);
    assert_eq!(count(&code, is_mul_elem_s), 0, "{code:08x?}");
    assert_eq!(count(&code, is_mul_vector_s), 1, "{code:08x?}");

    let not_splat = (0..16).map(|i| (i / 4 * 4 + 4 + i % 4).to_string()).collect::<Vec<_>>().join(", ");
    let code = compile(&kernel(&not_splat, "", "x, s"));
    assert_eq!(count(&code, is_mul_elem_s), 0, "{code:08x?}");
    assert_eq!(count(&code, is_mul_vector_s), 1, "{code:08x?}");
}
