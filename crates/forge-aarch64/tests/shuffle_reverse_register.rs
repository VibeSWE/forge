//! Full-lane reversal outside a loop needs no table mask.
use forge_aarch64::{
    encode::{enc_ldr_q_literal, enc_vec_ext, enc_vec_rr},
    inst::VecOp2,
};
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

#[test]
fn register_reversal_avoids_literal_load() {
    for (size, es) in [1usize, 2, 4].into_iter().enumerate() {
        let mask = (0..16)
            .map(|i| (i ^ (16 - es)).to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let ir = format!(
            "func @rev(v128) -> v128 export {{\nblock0(v: v128):\n r = shuffle v, v, [{mask}]\n return r\n}}"
        );
        let m = parse_module(&ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        for triple in [
            "aarch64-apple-darwin",
            "aarch64-unknown-linux-gnu",
            "aarch64-pc-windows-msvc",
        ] {
            let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
            let cf = isa
                .compile_function(&m.decls, f, &mut CodegenContext::default())
                .unwrap();
            let words: Vec<u32> = cf
                .code
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            assert!(
                words
                    .iter()
                    .any(|w| w & !0x3ff == enc_vec_rr(VecOp2::Rev64, size as u8, 0, 0)),
                "{triple}: {words:08x?}"
            );
            assert!(
                words
                    .iter()
                    .any(|w| w & !0x1f_03ff == enc_vec_ext(0, 0, 0, 8)),
                "{triple}: {words:08x?}"
            );
            assert!(
                !words
                    .iter()
                    .any(|w| w & 0xff00_0000 == enc_ldr_q_literal(0, 0)),
                "{triple}: {words:08x?}"
            );
        }
    }
}
