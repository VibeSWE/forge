//! Packed constant right shift plus wrapping add folds to USRA/SSRA.

mod common;

use common::guards::{RET, emit};
use forge_aarch64::encode::*;
use forge_aarch64::inst::*;
use forge_aarch64::regs::vr;
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

fn compile(src: &str) -> Vec<u32> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let cf = isa
        .compile_function(&m.decls, f, &mut CodegenContext::default())
        .unwrap();
    cf.code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn splat(bits: u32, lane_bits: u32) -> String {
    let lane_mask = (1u128 << lane_bits) - 1;
    let bits = u128::from(bits) & lane_mask;
    let value = (0..128 / lane_bits).fold(0u128, |all, lane| all | bits << (lane * lane_bits));
    format!("vconst {:#x}, {:#x}", value as u64, (value >> 64) as u64)
}

fn function(shape: &str, op: &str, count: &str, reversed: bool) -> String {
    let (lhs, rhs) = if reversed {
        ("shifted", "acc")
    } else {
        ("acc", "shifted")
    };
    format!(
        "func @f(v128, v128) -> v128 export {{\n\
         block0(x: v128, acc: v128):\n\
           c = {count}\n\
           shifted = v{op}.{shape} x, c\n\
           out = viadd.{shape} {lhs}, {rhs}\n\
           return out\n\
         }}"
    )
}

fn shift_acc_words(code: &[u32], signed: bool, size: u8, amount: u8) -> Vec<u32> {
    let mask = !((31) | (31 << 5) | (0x3f << 16));
    let base = enc_vec_shift_acc(signed, size, 0, 0, amount) & mask;
    code.iter().copied().filter(|w| w & mask == base).collect()
}

#[test]
fn uniform_nonzero_masked_right_shifts_fold_in_both_operand_orders() {
    for (shape, size, lane_bits, amounts) in [
        ("i8x16", 0, 8, [1, 3]),
        ("i16x8", 1, 16, [1, 7]),
        ("i32x4", 2, 32, [1, 25]),
        ("i64x2", 3, 64, [1, 57]),
    ] {
        for (op, signed) in [("ushr", false), ("sshr", true)] {
            for amount in amounts {
                for reversed in [false, true] {
                    let amount = amount as u8;
                    let code = compile(&function(
                        shape,
                        op,
                        &splat(amount.into(), lane_bits),
                        reversed,
                    ));
                    let words = shift_acc_words(&code, signed, size, amount);
                    assert_eq!(
                        words.len(),
                        1,
                        "{shape} {op} #{amount} reversed={reversed}: {code:08x?}"
                    );
                    let mask = !((31) | (31 << 5) | (0x3f << 16));
                    assert_eq!(
                        words[0] & mask,
                        enc_vec_shift_acc(signed, size, 0, 0, amount) & mask
                    );
                    assert!(lane_bits >= u32::from(amount));
                }
            }
        }
    }
}

#[test]
fn zero_after_mask_and_nonuniform_counts_keep_the_shift_and_add() {
    for amount in [0, 8, 16, 32, 64] {
        let code = compile(&function("i8x16", "ushr", &splat(amount, 8), false));
        assert!(
            shift_acc_words(&code, false, 0, 0).is_empty(),
            "#{}: {code:08x?}",
            amount
        );
    }
    let nonuniform = function("i32x4", "ushr", "vconst 0x1900000019, 0x190000001a", false);
    let code = compile(&nonuniform);
    assert!(
        shift_acc_words(&code, false, 2, 25).is_empty(),
        "{code:08x?}"
    );
}

#[test]
fn a_shared_shift_result_is_not_folded() {
    let src = format!(
        "func @f(v128, v128) -> v128 export {{\n\
         block0(x: v128, acc: v128):\n\
           c = {}\n\
           shifted = vushr.i32x4 x, c\n\
           sum = viadd.i32x4 acc, shifted\n\
           other = vbxor.i32x4 shifted, x\n\
           out = vbxor.i32x4 sum, other\n\
           return out\n\
         }}",
        splat(25, 32)
    );
    let code = compile(&src);
    assert!(
        shift_acc_words(&code, false, 2, 25).is_empty(),
        "{code:08x?}"
    );
}

#[test]
fn long_add_fold_keeps_priority_over_shift_accumulate() {
    // Pairwise extension is eligible for UADDLP and must continue to win
    // rather than being mistaken for a packed right shift.
    let src = "func @f(v128) -> v128 export {
block0(x: v128):
  low = vconst 0xff00ff00ff00ff, 0xff00ff00ff00ff
  count = vconst 0x8000800080008, 0x8000800080008
  even = vband.i16x8 x, low
  odd = vushr.i16x8 x, count
  sum = viadd.i16x8 even, odd
  return sum
}";
    let code = compile(src);
    let mask = !((31) | (31 << 5));
    let base = enc_vec_rr(VecOp2::Uaddlp, 0, 0, 0) & mask;
    assert!(code.iter().any(|w| w & mask == base), "{code:08x?}");
}

#[test]
fn late_emission_preserves_accumulator_when_destination_overlaps_source() {
    for signed in [false, true] {
        for d in 1..=3 {
            for acc in 1..=3 {
                for rn in 1..=3 {
                    let mi = MInst::VecShiftAccum {
                        signed,
                        size: 2,
                        rd: vr(d),
                        acc: vr(acc),
                        rn: vr(rn),
                        amt: 25,
                    };
                    let code = emit(&[&[mi, RET]]);
                    let body = &code[..code.len() - 1];
                    let want = if d == acc {
                        vec![enc_vec_shift_acc(signed, 2, d.into(), rn.into(), 25)]
                    } else if d == rn {
                        let shift = if signed {
                            VecShiftOp::Sshr
                        } else {
                            VecShiftOp::Ushr
                        };
                        vec![
                            enc_vec_shift_imm(shift, 2, d.into(), rn.into(), 25),
                            enc_vec_rrr(VecOp3::Add, 2, d.into(), d.into(), acc.into()),
                        ]
                    } else {
                        vec![
                            enc_vmov16b(d.into(), acc.into()),
                            enc_vec_shift_acc(signed, 2, d.into(), rn.into(), 25),
                        ]
                    };
                    assert_eq!(body, want, "signed={signed} d={d} acc={acc} rn={rn}");
                }
            }
        }
    }
}

#[test]
fn right_shift_count_is_masked_per_lane_width() {
    // Distinct lane values are acceptable only when their masked shift counts
    // agree, because IR shifts use the lane-width modulus.
    let src = function("i32x4", "ushr", "vconst 0x3900000019, 0x5900000079", false);
    let code = compile(&src);
    assert!(
        !shift_acc_words(&code, false, 2, 25).is_empty(),
        "{code:08x?}"
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn native_usra_ssra_match_wrapping_scalar_oracles() {
    use common::guards::Jit;

    #[repr(align(16))]
    struct V([u8; 16]);

    for (shape, op, lane_bits, count, signed) in [
        ("i8x16", "ushr", 8u32, 3u32, false),
        ("i8x16", "sshr", 8, 3, true),
        ("i16x8", "ushr", 16, 7, false),
        ("i16x8", "sshr", 16, 7, true),
        ("i32x4", "ushr", 32, 25, false),
        ("i32x4", "sshr", 32, 25, true),
        ("i64x2", "ushr", 64, 57, false),
        ("i64x2", "sshr", 64, 57, true),
    ] {
        let src = format!(
            "func @f(i64, i64, i64) -> i64 export {{\n\
             block0(xp: i64, ap: i64, op: i64):\n\
               x = load.v128 notrap xp\n\
               acc = load.v128 notrap ap\n\
               c = {}\n\
               shifted = v{op}.{shape} x, c\n\
               sum = viadd.{shape} acc, shifted\n\
               store notrap sum, op\n\
               z = iconst.i64 0\n\
               return z\n\
             }}",
            splat(count, lane_bits)
        );
        let code = compile(&src);
        let jit = Jit::new(&code);
        let mut x = V([0; 16]);
        let mut acc = V([0; 16]);
        let mut out = V([0; 16]);
        for i in 0..16 {
            x.0[i] = (i as u8).wrapping_mul(37).wrapping_add(0x91);
            acc.0[i] = (i as u8).wrapping_mul(19).wrapping_add(0xf3);
        }
        jit.call([
            x.0.as_ptr() as u64,
            acc.0.as_ptr() as u64,
            out.0.as_mut_ptr() as u64,
            0,
        ]);
        let lane_bytes = (lane_bits / 8) as usize;
        for i in (0..16).step_by(lane_bytes) {
            let mut xb = [0u8; 8];
            let mut ab = [0u8; 8];
            xb[..lane_bytes].copy_from_slice(&x.0[i..i + lane_bytes]);
            ab[..lane_bytes].copy_from_slice(&acc.0[i..i + lane_bytes]);
            let x_lane = u64::from_le_bytes(xb);
            let a_lane = u64::from_le_bytes(ab);
            let mask = if lane_bits == 64 {
                u64::MAX
            } else {
                (1u64 << lane_bits) - 1
            };
            let shifted = if signed {
                (((x_lane << (64 - lane_bits)) as i64 >> (64 - lane_bits)) >> count) as u64
            } else {
                x_lane >> count
            };
            let want = a_lane.wrapping_add(shifted) & mask;
            let got = u64::from_le_bytes({
                let mut b = [0u8; 8];
                b[..lane_bytes].copy_from_slice(&out.0[i..i + lane_bytes]);
                b
            });
            assert_eq!(got, want, "{shape} {op} lane {i}");
        }
    }
}
