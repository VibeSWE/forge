//! Unsigned-byte extrema difference, widened by adjacent pair sums.

use forge_codegen::{CodegenContext, TargetIsa, Triple};
use forge_x86_64::X64Isa;

#[test]
fn exact_byte_sad_cone_folds_to_one_instruction() {
    for (feat, vt, b, h, w, q) in [
        ("", "v128", "i8x16", "i16x8", "i32x4", "i64x2"),
        ("target_features \"avx2\"", "v256", "i8x32", "i16x16", "i32x8", "i64x4"),
    ] {
        let ir = format!(
            r#"
func @sad(i64, i64) -> {vt} export {feat} {{
block0(ap: i64, bp: i64):
  a = load.{vt} notrap ap
  b = load.{vt} notrap bp
  hi = vumax.{b} a, b
  lo = vumin.{b} b, a
  dif = visub.{b} hi, lo
  mask16 = iconst.i16 255
  shift16 = iconst.i16 8
  m16 = splat.{h} mask16
  s16 = splat.{h} shift16
  lo16 = vband.{h} dif, m16
  hi16 = vushr.{h} dif, s16
  hsum = viadd.{h} lo16, hi16
  mask32 = iconst.i32 65535
  shift32 = iconst.i32 16
  m32 = splat.{w} mask32
  s32 = splat.{w} shift32
  lo32 = vband.{w} hsum, m32
  hi32 = vushr.{w} hsum, s32
  wsum = viadd.{w} lo32, hi32
  mask64 = iconst.i64 4294967295
  shift64 = iconst.i64 32
  m64 = splat.{q} mask64
  s64 = splat.{q} shift64
  lo64 = vband.{q} wsum, m64
  hi64 = vushr.{q} wsum, s64
  qsum = viadd.{q} lo64, hi64
  return qsum
}}
"#
        );
        let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let compile = |ir: &str| {
            let m = forge_ir::parse::parse_module(ir).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code
        };
        let code = compile(&ir);
        if feat.is_empty() {
            assert_eq!(code.windows(2).filter(|op| *op == [0x0f, 0xf6]).count(), 1, "{code:02x?}");
        } else {
            // VEX.256.66.0F PSADBW; at least one byte load folds directly
            // into the unaligned memory operand (ModRM mode is not 11).
            let vex_sad: Vec<_> = code.windows(4).filter(|x| x[0] == 0xc5 && x[1] & 7 == 5 && x[2] == 0xf6).collect();
            assert_eq!(vex_sad.len(), 1, "{code:02x?}");
            assert_ne!(vex_sad[0][3] & 0xc0, 0xc0, "{code:02x?}");
        }
        // On SSE2, byte min/max are opcodes 0xDA and 0xDE in map 0F;
        // on AVX2 both have VEX.66.0F forms. Neither may survive the fold.
        assert!(!code.windows(2).any(|x| x[0] == 0x0f && matches!(x[1], 0xda | 0xde)), "{code:02x?}");
        assert!(!code.windows(3).any(|x| x[0] == 0xc5 && matches!(x[2], 0xda | 0xde)), "{code:02x?}");

        // A different input pair must not fold to a two-input SAD.
        // It can still use the SAD-against-zero widening.
        let control = compile(&ir.replace(
            &format!("lo = vumin.{b} b, a"),
            &format!("mask = vbxor.{b} a, b
  lo = vumin.{b} b, mask"),
        ));
        assert!(control.len() > code.len(), "{control:02x?} vs {code:02x?}");
    }
}
