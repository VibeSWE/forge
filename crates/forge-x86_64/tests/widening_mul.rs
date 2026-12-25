//! 64-bit lane multiplies whose operands are 32-bit values, the form of
//! `_mm_mul_epu32`, `_mm_mul_epi32` and their AVX2 versions: one `pmuludq`
//! or `pmuldq`, with none of the masks, shifts and extensions that only
//! prepare the high halves these instructions do not read.

use forge_codegen::{CodegenContext, CompiledFunction, TargetIsa, Triple};
use forge_x86_64::X64Isa;

const MASK: &str = "0xffffffff, 0xffffffff";
const RET: u8 = 0xc3;

/// The code of `body` (see [`compile_function`]).
fn compile(ty: &str, features: &str, body: &str) -> Vec<u8> {
    compile_function(ty, features, body).code
}

/// `body` (computing `r` from `a` and `b`) as a System V function of two
/// vectors of type `ty` returning one, with `features`.
fn compile_function(ty: &str, features: &str, body: &str) -> CompiledFunction {
    let attrs = if features.is_empty() { String::new() } else { format!(" target_features \"{features}\"") };
    let ir = format!(
        "decl @__forge_x86_vpmovsxdq_256(v128) -> v256 import\n\
         func @f({ty}, {ty}) -> {ty} export{attrs} {{\nblock0(a: {ty}, b: {ty}):\n{body}\n  return r\n}}\n"
    );
    let m = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// `code` up to its `ret`, which ends it.
#[track_caller]
fn body(code: &[u8], len: usize) -> &[u8] {
    assert!(code.len() == len + 1 && code[len] == RET, "expected {len} bytes and `ret`, got {code:02x?}");
    &code[..len]
}

// The operands arrive in `xmm0`/`ymm0` and `xmm1`/`ymm1`, the result
// leaves in `xmm0`/`ymm0`: the multiply is the whole function.
const PMULUDQ: [u8; 4] = [0x66, 0x0f, 0xf4, 0xc1]; // pmuludq xmm0, xmm1
const PMULDQ: [u8; 5] = [0x66, 0x0f, 0x38, 0x28, 0xc1]; // pmuldq xmm0, xmm1
const VPMULUDQ_X: [u8; 4] = [0xc5, 0xf9, 0xf4, 0xc1]; // vpmuludq xmm0, xmm0, xmm1
const VPMULDQ_X: [u8; 5] = [0xc4, 0xe2, 0x79, 0x28, 0xc1]; // vpmuldq xmm0, xmm0, xmm1
const VPMULUDQ_Y: [u8; 4] = [0xc5, 0xfd, 0xf4, 0xc1]; // vpmuludq ymm0, ymm0, ymm1
const VPMULDQ_Y: [u8; 5] = [0xc4, 0xe2, 0x7d, 0x28, 0xc1]; // vpmuldq ymm0, ymm0, ymm1

#[test]
fn mul_epu32_encodes_as_pmuludq_alone() {
    let epu32 = format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y");
    assert_eq!(body(&compile("v128", "", &epu32), 4), PMULUDQ);
    assert_eq!(body(&compile("v128", "avx", &epu32), 4), VPMULUDQ_X);
    let epu32_256 = format!("  h = vconst {MASK}\n  m = vconcat h, h\n  x = vband.i64x4 a, m\n  y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y");
    assert_eq!(body(&compile("v256", "avx2", &epu32_256), 4), VPMULUDQ_Y);
}

#[test]
fn mul_epi32_encodes_as_pmuldq_alone() {
    const SEXT: &str = "[0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]";
    const DUP: &str = "[0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]";
    let epi32 = format!(
        "  n = vconst 32, 32\n  a1 = shuffle a, a, {SEXT}\n  a2 = shuffle a1, a1, {DUP}\n  x = vsshr.i64x2 a2, n\n  \
         b1 = shuffle b, b, {SEXT}\n  b2 = shuffle b1, b1, {DUP}\n  y = vsshr.i64x2 b2, n\n  r = vimul.i64x2 x, y"
    );
    assert_eq!(body(&compile("v128", "", &epi32), 5), PMULDQ);
    // VEX-encoded in an AVX function, as every other SSE instruction there.
    assert_eq!(body(&compile("v128", "avx", &epi32), 5), VPMULDQ_X);
    const LOW: &str = "[0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]";
    let epi32_256 = format!(
        "  al = vhalf.lo a\n  ah = vhalf.hi a\n  a1 = shuffle al, ah, {LOW}\n  x = call @__forge_x86_vpmovsxdq_256(a1)\n  \
         bl = vhalf.lo b\n  bh = vhalf.hi b\n  b1 = shuffle bl, bh, {LOW}\n  y = call @__forge_x86_vpmovsxdq_256(b1)\n  r = vimul.i64x4 x, y"
    );
    assert_eq!(body(&compile("v256", "avx2", &epi32_256), 5), VPMULDQ_Y);
}

#[test]
fn constant_and_shifted_operands_multiply_without_scalar_code() {
    // A constant with clear high halves is read straight from its aligned
    // 16-byte constant: one `pmuludq xmm0, [rip + constant]`, no scratch register.
    let f = compile_function("v128", "", &format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  k = vconst 0x9e3779b1, 0x9e3779b1\n  r = vimul.i64x2 x, k"));
    assert_eq!(body(&f.code, 8), [0x66, 0x0f, 0xf4, 0x05, 0, 0, 0, 0]);
    let [k] = &f.constants[..] else { panic!("{:?}", f.constants) };
    assert_eq!((&k.bytes[..], &k.refs[..]), (&[0x9e3779b1u64.to_le_bytes(); 2].concat()[..], &[4][..]));
    // `x >> 32` is one `psrlq`.
    let code = compile("v128", "", &format!("  m = vconst {MASK}\n  n = vconst 32, 32\n  x = vushr.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"));
    // psrlq xmm0, 32; pmuludq xmm0, xmm1
    assert_eq!(body(&code, 9), [0x66, 0x0f, 0x73, 0xd0, 0x20, 0x66, 0x0f, 0xf4, 0xc1]);
    // A mask of fewer bits is needed, the one of `mul_epu32` next to it is not.
    // `0xffff` in both 64-bit lanes is read from the aligned 16-byte pool by `pand`'s memory operand.
    let f = compile_function("v128", "", &format!("  m = vconst {MASK}\n  n = vconst 0xffff, 0xffff\n  x = vband.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"));
    assert_eq!(body(&f.code, 12), [0x66, 0x0f, 0xdb, 0x05, 0, 0, 0, 0, 0x66, 0x0f, 0xf4, 0xc1]);
    let [k] = &f.constants[..] else { panic!("{:?}", f.constants) };
    assert_eq!((&k.bytes[..], &k.refs[..]), (&[0xffffu64.to_le_bytes(); 2].concat()[..], &[4][..]));
}

#[test]
fn full_64_bit_multiply_is_not_narrowed() {
    for (ty, features, body) in [("v128", "", "  r = vimul.i64x2 a, b"), ("v256", "avx", "  r = vimul.i64x4 a, b"), ("v256", "avx2", "  r = vimul.i64x4 a, b")] {
        let code = compile(ty, features, body);
        // Every bit of the product: three `pmuludq`, `al bl + ((ah bl + al bh) << 32)`
        // (`lower_mul64`, tests/mul64_lanes.rs runs it), and no lane-by-lane `imul r64, r64`.
        // AVX without AVX2 multiplies each 128-bit half.
        let imul = code.windows(3).filter(|w| w[0] & 0xf8 == 0x48 && w[1..] == [0x0f, 0xaf]).count();
        let pmuludq = code.windows(3).filter(|w| *w == [0x66, 0x0f, 0xf4] || (w[0] == 0xc5 && w[1] & 3 == 1 && w[2] == 0xf4)).count();
        assert_eq!((imul, pmuludq), (0, if features == "avx" { 6 } else { 3 }), "{ty} {features}: {code:02x?}");
    }
}
