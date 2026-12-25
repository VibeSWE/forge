//! Native AVX2 VPGATHERDD with a register mask and signed vector indices.

use forge_codegen::{CodegenContext, CodegenError, TargetIsa, Triple};
use forge_x86_64::X64Isa;

#[test]
fn gather_encoding_covers_all_scale_fields_and_vsib_register_extensions() {
    // Cross-checked with GNU as: YMM4 is an actual index; the R13 base
    // needs disp8=0; RSP/R12 use SIB; ymm12 tests VEX.X.
    for ((dst, base, index, mask, shift), expected) in [
        ((0, 0, 4, 7, 0), &[0xc4, 0xe2, 0x45, 0x90, 0x04, 0x20][..]),
        ((9, 12, 1, 10, 1), &[0xc4, 0x42, 0x2d, 0x90, 0x0c, 0x4c]),
        ((1, 4, 12, 3, 2), &[0xc4, 0xa2, 0x65, 0x90, 0x0c, 0xa4]),
        ((14, 13, 2, 15, 3), &[0xc4, 0x42, 0x05, 0x90, 0x74, 0xd5, 0x00]),
    ] {
        let mut code = Vec::new();
        use forge_x86_64::encode::{VexMap, VexPp, vex_vsib};
        vex_vsib(&mut code, VexMap::Of38, VexPp::P66, false, true, 0x90, dst, mask, base, index, shift, 0);
        assert_eq!(code, expected);
    }
}

#[test]
fn gather_respects_feature_gating_and_distinct_registers_on_both_abis() {
    // One SSA value is simultaneously the passthrough, index and mask. The
    // hardware operands must still be three distinct physical YMM registers.
    let ir = |feat: &str| {
        let wide_loads = if feat.contains("avx512") {
            "  a = load.v512 inputs+64\n  b = load.v512 inputs+128\n  c = viadd.i32x16 a, b"
        } else {
            ""
        };
        let wide_store = if wide_loads.is_empty() { "" } else { "  store c, output+64" };
        format!(
            r#"
decl @__forge_x86_vpgatherdd_256_2(v256, i64, v256, v256) -> v256 import
func @gather(i64, i64, i64) export target_features "{feat}" {{
block0(base: i64, inputs: i64, output: i64):
  v = load.v256 inputs
{wide_loads}
  r = call @__forge_x86_vpgatherdd_256_2(v, base, v, v)
  store r, output
  store v, output+32
{wide_store}
  return
}}
"#
        )
    };
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let isa = X64Isa::new(Triple::parse(triple).unwrap());
        let compile = |feature| {
            let m = forge_ir::parse::parse_module(&ir(feature)).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            isa.compile_function(&m.decls, f, &mut CodegenContext::default())
        };
        assert!(matches!(compile("avx"), Err(CodegenError::Unsupported(_))));
        for feat in ["avx2", "avx2,avx512f,avx512vl"] {
            let code = compile(feat).unwrap().code;
            let ops: Vec<_> = code
                .windows(6)
                .filter(|w| w[0] == 0xc4 && w[1] & 0x1f == 2 && w[2] & 0x87 == 5 && w[3] == 0x90)
                .collect();
            assert_eq!(ops.len(), 1, "{triple} {feat}: {code:02x?}");
            let w = ops[0];
            let d = ((w[4] >> 3) & 7) | ((!w[1] >> 4) & 8);
            let i = ((w[5] >> 3) & 7) | ((!w[1] >> 3) & 8);
            let m = (!w[2] >> 3) & 15;
            assert!(d != i && d != m && i != m, "{triple} {feat}: {w:02x?}");
            assert_eq!(w[5] >> 6, 2);
        }
    }
}
