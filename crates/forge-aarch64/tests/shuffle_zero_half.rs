//! Select a D lane while clearing the high half of the result.
use forge_aarch64::encode::enc_dup_elem;
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

#[test]
fn shuffle_zero_half_uses_scalar_dup() {
    for lane in 0..2u8 {
        for swap in [false, true] {
            for zero in [false, true] {
                let mut ir = String::from("func @keep(v128) -> v128 export {\nblock0(v: v128):\n");
                ir += if zero {
                    " z = vconst 0, 0\n"
                } else {
                    " z = vconst 0xffff, 0xffff\n"
                };
                let (data, pad) = if swap { (16, 0) } else { (0, 16) };
                // Deliberately use unrelated byte positions of the zero vector.
                let mask = (data + lane * 8..data + lane * 8 + 8)
                    .chain((0..8).map(|i| pad + (i * 7) % 16));
                let mask = mask.map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
                let args = if swap { "z, v" } else { "v, z" };
                ir += &format!(" r = shuffle {args}, [{mask}]\n return r\n}}");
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
                    assert_eq!(
                        words
                            .iter()
                            .any(|w| w & !0x3ff == enc_dup_elem(3, 0, 0, lane, true)),
                        zero,
                        "{triple}: {words:08x?}"
                    );
                }
            }
        }
    }
}
