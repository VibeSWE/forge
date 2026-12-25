//! Narrow a pair of loads, refine the magnitude, scale it and apply the sign.
//! Compile from the scalar loop so this covers the optimizer and instruction selection.

mod common;

use forge_aarch64::{encode::enc_vec_rrr, inst::VecOp3};
use forge_codegen::{CodegenContext, Triple};
use forge_ir::{parse::parse_module, verify::verify_module};
use forge_opt::{InlinePolicy, OptLevel, optimize_module_hooked_for_target};

fn compile(mask: u32) -> Vec<u32> {
    let flag = mask + 1;
    let ir = format!(r#"
func @reconstruct(i64, i64, i64, i64) -> i64 export {{
block0(src: i64, dst: i64, len: i64, params: i64):
  limit = iconst.i64 8191
  n = band len, limit
  zero = iconst.i64 0
  k = trunc.i32 params
  mask = iconst.i32 {mask}
  lowest = band k, mask
  flag = iconst.i32 {flag}
  f = band k, flag
  z = iconst.i32 0
  enabled = icmp ne f, z
  q = uext.i32 enabled
  hi = iconst.i64 32
  bits = ushr params, hi
  scale = trunc.i32 bits
  step = bitcast.f32 scale
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  two = iconst.i64 2
  a = ishl i, three
  b = ishl i, two
  from = iadd src, a
  to = iadd dst, b
  x = load.i64 notrap from
  m = trunc.i32 x
  top = iconst.i64 63
  high = ushr x, top
  s = trunc.i32 high
  last = iconst.i32 31
  polarity = ishl s, last
  shifted = ushr m, lowest
  inv = bnot.i32 shifted
  delta = band q, inv
  count = iadd lowest, delta
  one = iconst.i32 1
  bit = ishl one, count
  twice = ishl m, one
  refined = bor twice, bit
  value = utof.f32 refined
  scaled = fmul value, step
  raw = bitcast.i32 scaled
  flipped = bxor raw, polarity
  result = select m, flipped, z
  store notrap result, to
  inc = iconst.i64 1
  next = iadd i, inc
  jump block1(next)
block3:
  return n
}}
"#);
    let triple = "aarch64-apple-darwin";
    let mut m = parse_module(&ir).unwrap();
    verify_module(&m).unwrap();
    optimize_module_hooked_for_target(&mut m, OptLevel::O3, None, triple, InlinePolicy::Default);
    verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    assert!(cf.relocs.is_empty());
    cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

#[test]
fn one_full_calculation_per_four_results() {
    for mask in [15, 31] {
        check_loop(&compile(mask));
    }
}

fn check_loop(words: &[u32]) {
    let is = |w: u32, op| w & 0xffe0_fc00 == enc_vec_rrr(op, 2, 0, 0, 0);
    // Find the conditional backedge enclosing UZP1. Its signed imm19
    // displacement is in instructions, relative to the branch itself.
    let body = words.iter().enumerate().find_map(|(end, &w)| {
        if !common::guards::is_bcond(w) {
            return None;
        }
        let delta = ((w as i32) << 8) >> 13;
        let start = end.checked_add_signed(delta as isize)?;
        let body = words.get(start..=end)?;
        body.iter().any(|&w| is(w, VecOp3::Uzp1)).then_some(body)
    }).unwrap_or_else(|| panic!("no packed loop in {words:08x?}"));
    assert!(body.len() <= 23, "{body:08x?}");
    let count = |op| common::narrow::count(body, |w| is(w, op));
    assert_eq!(count(VecOp3::Uzp1), 1);
    assert_eq!(count(VecOp3::Uzp2), 1);
    assert_eq!(count(VecOp3::Fmul), 1);
    assert_eq!(count(VecOp3::Ushl), 0);
    assert_eq!(count(VecOp3::Tbl), 0);
    assert!(count(VecOp3::Cmtst) >= 1);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn reconstruction_matches_scalar_bits_including_tail() {
    for mask in [15, 31] {
        check_reconstruction(mask);
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn check_reconstruction(mask: u32) {
    let jit = common::guards::Jit::new(&compile(mask));
    let mut seed = 0xcafe_babe_1234_5678u64;
    let mut input = [0u64; 4096];
    for x in &mut input {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *x = seed;
    }
    input[..8].copy_from_slice(&[0, 1 << 63, 1, u64::MAX, 1 << 31, 1 << 30, 0x7fff_ffff, 0x8000_0000_0000_0001]);
    let mut out = [0u32; 4098];
    for n in [0, 1, 3, 4, 5, 23, 4096] {
        for k in 0..2 * (mask + 1) {
            let l = k & mask;
            let q = u32::from(k & (mask + 1) != 0);
            for step in [0.375f32, -0.0, f32::from_bits(1), f32::from_bits(0x7fc1_2345)] {
                let params = (u64::from(step.to_bits()) << 32) | u64::from(k);
                out.fill(0xdead_beef);
                let args = [input.as_ptr() as u64, out[1..].as_mut_ptr() as u64, n as u64, params];
                assert_eq!(jit.call(args), n as u64);
                for (i, &x) in input[..n].iter().enumerate() {
                    let m = x as u32;
                    let bit = 1u32.wrapping_shl(l + (q & !(m >> l)));
                    let scaled = ((m << 1) | bit) as f32 * step;
                    let expected = if m == 0 { 0 } else { scaled.to_bits() ^ (((x >> 63) as u32) << 31) };
                    assert_eq!(out[i + 1], expected, "n={n}, i={i}, x={x:x}, l={l}, q={q}, step={step}");
                }
                assert_eq!(out[0], 0xdead_beef);
                assert!(out[n + 1..].iter().all(|&x| x == 0xdead_beef));
            }
        }
    }
}
