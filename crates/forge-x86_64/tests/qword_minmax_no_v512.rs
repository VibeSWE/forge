//! `FORGE_NO_V512=1` suppresses EVEX qword min/max (`vpminsq`, `vpmaxsq`,
//! `vpminuq`, `vpmaxuq`) at 128 and 256 bits, including folded memory loads
//! and horizontal vector reductions.
//! (A test binary of its own: the knob is read once.)

use forge_codegen::{CodegenContext, TargetIsa, Triple};
use forge_x86_64::X64Isa;

#[test]
fn no_v512_suppresses_evex_qword_minmax() {
    // SAFETY: the only test of this binary, before any code is compiled.
    unsafe { std::env::set_var("FORGE_NO_V512", "1") };
    let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    for (ty, shape) in [("v128", "i64x2"), ("v256", "i64x4")] {
        for (op, opc) in [("smin", 0x39u8), ("umin", 0x3bu8), ("smax", 0x3du8), ("umax", 0x3fu8)] {
            let ir = format!(
                r#"
func @f(ptr, {ty}) -> i64 export target_features "avx512f,avx512vl" {{
block0(p: ptr, seed: {ty}):
  x = load.{ty} notrap p
  v = v{op}.{shape} seed, x
  r = vreduce_{op}.{shape} v
  return r
}}
"#
            );
            let module = forge_ir::parse::parse_module(&ir).unwrap();
            forge_ir::verify::verify_module(&module).unwrap();
            let (_, body) = module.defined_funcs().next().unwrap();
            let compiled = isa.compile_function(&module.decls, body, &mut CodegenContext::default()).unwrap();
            // EVEX.66.0F38.W1 opcode (vpminsq/vpminuq/vpmaxsq/vpmaxuq):
            // 0x62, P0 (mm=02), P1 (W=1, bit2=1, pp=01 -> 0x85), P2, opcode.
            let has_evex_minmax = compiled
                .code
                .windows(5)
                .any(|w| w[0] == 0x62 && (w[1] & 0x0f) == 0x02 && (w[2] & 0x87) == 0x85 && w[4] == opc);
            assert!(
                !has_evex_minmax,
                "{op}.{shape} emitted EVEX opcode {opc:#04x} under FORGE_NO_V512=1: {:02x?}",
                compiled.code
            );
        }
    }
}
