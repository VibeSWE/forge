mod common;

use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

fn words(body: &str) -> Vec<u32> {
    let m = parse_module(body).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let c = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    c.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

#[test]
fn scalar_count_pairs_signed_loads_without_pairing_mixed_widths() {
    let src = "func @f(i64) -> i64 export {
block0(p: i64):
  a = load.i32 p
  b = load.i32 p+4
  x = sext.i64 a
  y = sext.i64 b
  r = iadd x, y
  return r
}";
    assert!(words(src).iter().any(|&w| w & 0xffc0_0000 == 0x6940_0000));
    for no in [src.replace("b = load.i32 p+4", "b = load.i32 p+8"), src.replace("y = sext", "y = uext")] {
        assert!(!words(&no).iter().any(|&w| w & 0xffc0_0000 == 0x6940_0000), "{no}");
    }
}

#[test]
fn scalar_count_keeps_architectural_signed_extract_and_sign_count() {
    let src = "func @f(i64) -> i64 export {
block0(v: i64):
  l = iconst.i64 31
  r = iconst.i64 53
  x = ishl v, l
  y = sshr x, r
  return y
}";
    assert_eq!(words(src), [0x9356_8000, 0xd65f_03c0]);
    let cls = "func @f(i64) -> i32 export {
block0(v: i64):
  sh = iconst.i64 63
  arith_sign = sshr v, sh
  x = bxor v, arith_sign
  y = clz.i64 x
  z = trunc.i32 y
  one = iconst.i32 1
  r = isub z, one
  return r
}";
    assert_eq!(words(cls), [0xdac0_1400, 0xd65f_03c0]);
    assert_ne!(words(&cls.replace("63", "62")), [0xdac0_1400, 0xd65f_03c0]);
}

#[test]
fn scalar_count_combines_proven_nonoverlapping_bounded_copy() {
    let src = "func @f(i64, i64) export {
  noalias_args 0 1
  deref_args 0 32 1 32
block0(d: i64, s: i64):
  a = load.i64 notrap s
  b = load.i64 notrap s+8
  c = load.i64 notrap s+16
  e = load.i64 notrap s+24
  store notrap a, d
  store notrap b, d+8
  store notrap c, d+16
  store notrap e, d+24
  return
}";
    let has_q_load = |v: &[u32]| v.iter().any(|&w| w & 0xffc0_0000 == 0xad40_0000);
    assert!(has_q_load(&words(src)));
    for no in [src.replace("  noalias_args 0 1\n", ""), src.replace("0 32 1 32", "0 32 1 31")] {
        assert!(!has_q_load(&words(&no)), "{no}");
    }
}

#[test]
fn scalar_count_extract_inserts_with_no_intermediate_shift() {
    let src = "func @f(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  im = iconst.i64 -256
  mask = iconst.i64 255
  shift = iconst.i64 23
  d = band a, im
  x = ushr b, shift
  y = band x, mask
  z = bor d, y
  return z
}";
    assert_eq!(words(src), [0xb357_7820, 0xd65f_03c0]);
}

#[test]
fn signed_pair_loop_advances_by_two_words() {
    let code = words("func @f(i64, i64, i64) export {
block0(src: i64, dst: i64, pairs: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  step = iconst.i64 8
  wide = iconst.i64 16
  jump block1(src, dst, pairs)
block1(p: i64, q: i64, n: i64):
  a = load.i32 p
  b = load.i32 p+4
  x = sext.i64 a
  y = sext.i64 b
  next = iadd p, step
  store x, q
  store y, q+8
  out = iadd q, wide
  rem = isub n, one
  more = icmp ne rem, zero
  brif more, block1(next, out, rem), block2
block2:
  return
}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let input = [-1i32, i32::MIN, 17, -23];
        let mut output = [0i64; 4];
        let jit = common::guards::Jit::new(&code);
        jit.call([input.as_ptr() as u64, output.as_mut_ptr() as u64, 2, 0]);
        assert_eq!(output, input.map(i64::from), "{code:08x?}");
    }
    // LDPSW Xt1, Xt2, [Xn], #8
    assert!(code.iter().any(|&w| w & 0xffff_8000 == 0x68c1_0000), "{code:08x?}");
}
