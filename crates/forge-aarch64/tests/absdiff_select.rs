//! Ordinary lane compares and wrapping subtraction become one NEON ABD.
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

fn compile(shape: &str, cond: &str, arms: &str, extra: &str) -> Vec<u32> {
    let src = format!("func @f(v128, v128) -> v128 export {{
block0(a: v128, b: v128):
    m = vicmp.{shape} {cond} a, b
    x = visub.{shape} a, b
    y = visub.{shape} b, a
    z = vselect m, {arms}
    {extra}
}}");
    let m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default())
        .unwrap()
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect()
}

fn count(code: &[u32], signed: bool, size: u32) -> usize {
    let op = (if signed { 0x4e20_7400 } else { 0x6e20_7400 }) | (size << 22);
    code.iter().filter(|&&w| w & 0xffe0_fc00 == op).count()
}

#[test]
fn select_of_ordered_subtracts_is_absdiff() {
    for (size, shape) in ["i8x16", "i16x8", "i32x4"].into_iter().enumerate() {
        for (cond, arms, signed) in [
            ("ult", "y, x", false), ("uge", "x, y", false),
            ("sgt", "x, y", true), ("sle", "y, x", true),
        ] {
            let c = compile(shape, cond, arms, "return z");
            assert_eq!(count(&c, signed, size as u32), 1, "{shape} {cond}: {c:x?}");
            assert_eq!(c.len(), 2, "{shape} {cond}: {c:x?}");
        }
    }
}

#[test]
fn wrong_direction_wrong_width_and_shared_subtract_do_not_fold() {
    for (shape, cond, arms, extra) in [
        ("i8x16", "ult", "x, y", "return z"),
        ("i8x16", "slt", "x, y", "return z"),
        ("i8x16", "sge", "y, x", "return z"),
        ("i8x16", "eq", "x, y", "return z"),
        ("i64x2", "ult", "y, x", "return z"),
        ("i8x16", "ult", "y, x", "r = viadd.i8x16 z, x\n    return r"),
    ] {
        let c = compile(shape, cond, arms, extra);
        // An inverted fold would be the signed or the unsigned form, in any width.
        let abds: usize = [false, true].into_iter().flat_map(|s| (0..4).map(move |z| (s, z))).map(|(s, z)| count(&c, s, z)).sum();
        assert_eq!(abds, 0, "{shape} {cond}: {c:x?}");
    }
}
