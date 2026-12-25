//! Immediate ORR/BIC are destructive and accept one byte per halfword or word.

mod common;

use common::narrow::{compile, count};

fn is_logic_imm(w: u32) -> bool {
    matches!(w & 0xdff8_9c00, 0x4f00_1400 | 0x4f00_9400) && (w >> 12) & 15 <= 11
}

fn kernel(op: &str, mask: [u64; 2], extra: &str) -> String {
    format!("func @f(i64, i64) -> i64 export {{
block0(p: i64, dst: i64):
  x = load.v128 notrap p
  k = vconst {}, {}
  r = {op}.i32x4 x, k
  store notrap r, dst
{extra}  zero = iconst.i64 0
  return zero
}}", mask[0], mask[1])
}

#[test]
fn selects_only_encodable_masks() {
    for (bits, cmode, imm) in [
        (0x0000_00ff_0000_00ff, 1, 0xff),
        (0x0000_5a00_0000_5a00, 3, 0x5a),
        (0x005a_0000_005a_0000, 5, 0x5a),
        (0x5a00_0000_5a00_0000, 7, 0x5a),
        (0x005a_005a_005a_005a, 9, 0x5a),
        (0x5a00_5a00_5a00_5a00, 11, 0x5a),
    ] {
        for (op, bic) in [("vbor", false), ("vband", true)] {
            let code = compile(&kernel(op, [if bic { !bits } else { bits }; 2], ""));
            assert_eq!(count(&code, is_logic_imm), 1, "{code:08x?}");
            let w = code.into_iter().find(|&w| is_logic_imm(w)).unwrap();
            assert_eq!((w >> 12) & 15, cmode);
            assert_eq!(((w >> 11) & 0xe0) | ((w >> 5) & 31), imm);
            assert_eq!((w >> 29) & 1, u32::from(bic));
            assert_eq!(w & 0xffff_ffe0, forge_aarch64::encode::enc_vec_modimm(0, u8::from(bic), cmode as u8, imm as u8));
        }
    }
}

#[test]
fn keeps_register_logic_for_other_masks_and_shared_inputs() {
    for (mask, extra) in [
        ([0x005a_0000_005a_0000, 0], ""),
        ([0x0101_0101_0101_0101; 2], ""),
        ([0x005a_0000_005a_0000; 2], "  store notrap x, dst+16\n"),
        ([0x005a_0000_005a_0000; 2], "  store notrap k, dst+16\n"),
    ] {
        let code = compile(&kernel("vbor", mask, extra));
        assert_eq!(count(&code, is_logic_imm), 0, "{code:08x?}");
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn executes_or_and_clear_bits() {
    use common::guards::Jit;

    #[repr(align(16))]
    struct Lanes([u32; 4]);
    let x = Lanes([0, u32::MAX, 0x4321_7654, 0x7654_3210]);
    let mut out = Lanes([7; 4]);
    let mask = 0x005a_0000u32;
    for (op, k) in [("vbor", mask), ("vband", !mask)] {
        let code = compile(&kernel(op, [u64::from(k) * 0x0000_0001_0000_0001; 2], ""));
        let jit = Jit::new(&code);
        assert_eq!(jit.call([x.0.as_ptr() as u64, out.0.as_mut_ptr() as u64, 0, 0]), 0);
        assert_eq!(out.0, x.0.map(|x| if op == "vbor" { x | k } else { x & k }));
    }
}
