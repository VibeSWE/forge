use std::fmt::Write as _;

use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;

use super::*;

fn run(src: &str, name: &str, args: &[Val]) -> Result<Vec<Val>, Trap> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}"));
    verify_module(&m).unwrap();
    let mut it = Interpreter::new(&m);
    it.call(name, args)
}

#[test]
fn loop_sum() {
    let src = r#"
func @sum(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64):
  v4 = icmp ult v2, v0
  brif v4, block2, block3
block2:
  v5 = iadd v3, v2
  v6 = iconst.i64 1
  v7 = iadd v2, v6
  jump block1(v7, v5)
block3:
  return v3
}
"#;
    assert_eq!(run(src, "sum", &[Val::i64(10)]).unwrap(), vec![Val::i64(45)]);
}

#[test]
fn memory_and_calls() {
    let src = r#"
decl @malloc(i64) -> i64 import
data @g local data align 8 = "\01\00\00\00\00\00\00\00"
func @callee(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  v2 = imul v0, v1
  return v2
}
func @main(i64) -> i64, i8 export {
  ss0 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1+8
  v2 = load.i64 v1+8
  v3 = symbol_addr @g
  v4 = load.i64 v3
  v5 = call @callee(v2, v4)
  v6 = iconst.i64 3
  v7 = iadd v5, v6
  store v7, v3
  v8 = iconst.i64 16
  v9 = call @malloc(v8)
  store v7, v9
  v10 = load.i8 v9
  return v7, v10
}
"#;
    let r = run(src, "main", &[Val::i64(4)]).unwrap();
    assert_eq!(r, vec![Val::i64(7), Val::i8(7)]);
}

#[test]
fn oversized_allocation_returns_a_trap() {
    let mut memory = Memory::default();
    assert_eq!(
        memory.malloc(u64::MAX),
        Err(Trap::Host("out of heap memory".into()))
    );
    assert!(memory.heap.is_empty());
    assert!(memory.heap_sizes.is_empty());
}

#[test]
fn calloc_rejects_a_count_size_overflow() {
    let src = "decl @calloc(i64, i64) -> i64 import";
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let mut it = Interpreter::new(&m);
    // The product wraps to 0 in u64; libc's calloc returns NULL on an overflow.
    let r = it.call("calloc", &[Val::i64(1 << 32), Val::i64(1 << 32)]).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].bits, 0);
    assert!(it.mem.heap.is_empty());
    assert!(it.mem.heap_sizes.is_empty());
    // u64::MAX * 2 overflows too: NULL, not a trap.
    let r = it.call("calloc", &[Val::i64(-1), Val::i64(2)]).unwrap();
    assert_eq!(r[0].bits, 0);
    // A product that fits still allocates zeroed memory.
    let r = it.call("calloc", &[Val::i64(4), Val::i64(8)]).unwrap();
    let addr = r[0].bits as u64;
    assert_ne!(addr, 0);
    assert_eq!(it.mem.slice(addr, 32).unwrap(), &[0u8; 32][..]);
}

#[test]
fn ptr32_pointers_round_trip_through_i32_arguments() {
    // In a `ptr32` module a pointer is an `i32`. The callee receives a
    // caller's stack slot and a global through `i32 sret` parameters and
    // stores through them; the caller reads both back. With 64-bit-wide
    // regions every address truncated to 0, so the stores trapped
    // OutOfBounds at address 0 and differential tests of such programs were
    // vacuous (the original counted as UB: anything goes).
    let src = r#"
ptr32
data @g local data align 4 = "\00\00\00\00"
func @fill(i32 sret, i32) local {
block0(v0: i32, v1: i32):
  store notrap aligned v1, v0
  return
}
func @main(i32) -> i32 export {
  ss0 = slot 4 align 4
block0(v0: i32):
  v1 = stack_addr ss0
  call @fill(v1, v0)
  v2 = symbol_addr @g
  v3 = iconst.i32 7
  call @fill(v2, v3)
  v4 = load.i32 notrap stack v1
  v5 = load.i32 notrap v2
  v6 = iadd v4, v5
  return v6
}
"#;
    assert_eq!(run(src, "main", &[Val::i32(35)]).unwrap(), vec![Val::i32(42)]);
}

#[test]
fn ptr32_heap_pointer_fits_in_32_bits() {
    let mut memory = Memory { ptr32: true, ..Default::default() };
    let p = memory.malloc(16).unwrap();
    assert_eq!(p as u32 as u64, p, "heap pointer must survive an i32 round trip");
    memory.write_uint(p, 8, 0x1234_5678).unwrap();
    assert_eq!(memory.read_uint(p, 8).unwrap(), 0x1234_5678);
}

#[test]
fn semantics_edge_cases() {
    use eval::*;
    use forge_ir::{BinaryOp::*, Type::*, UnaryOp::*};
    assert_eq!(binary(Ishl, I32, 1, 33).unwrap(), 2);
    assert_eq!(binary(Sshr, I8, 0x80, 7).unwrap(), 0xff);
    assert_eq!(binary(Rotl, I8, 0x81, 1).unwrap(), 0x03);
    assert_eq!(binary(Rotr, I8, 0x81, 1).unwrap(), 0xc0);
    assert_eq!(binary(Sdiv, I32, (-7i32) as u32 as u128, 2).unwrap(), (-3i32) as u32 as u128);
    assert_eq!(binary(Srem, I32, (-7i32) as u32 as u128, 2).unwrap(), (-1i32) as u32 as u128);
    assert_eq!(binary(Udiv, I8, 5, 0), Err(Trap::DivByZero));
    assert_eq!(binary(Sdiv, I8, 0x80, 0xff), Err(Trap::IntOverflow));
    assert_eq!(binary(Umulhi, I64, u64::MAX as u128, 2).unwrap(), 1);
    assert_eq!(binary(Smulhi, I64, u64::MAX as u128, 2).unwrap(), u64::MAX as u128);
    assert_eq!(binary(Umulhi, I128, u128::MAX, 2).unwrap(), 1);
    assert_eq!(binary(Smulhi, I128, u128::MAX, 2).unwrap(), u128::MAX);
    assert_eq!(unary(Clz, I32, I32, 1), 31);
    assert_eq!(unary(Ctz, I16, I16, 0), 16);
    assert_eq!(unary(Bswap, I32, I32, 0x11223344), 0x44332211);
    assert_eq!(unary(Bitrev, I8, I8, 1), 0x80);
    assert_eq!(unary(Sext, I8, I32, 0x80), 0xffffff80);
    assert_eq!(unary(FToSSat, F64, I8, (1000.0f64).to_bits() as u128), 127);
    assert_eq!(unary(FToUSat, F64, I8, (-5.0f64).to_bits() as u128), 0);
    assert_eq!(unary(FToSSat, F64, I32, f64::NAN.to_bits() as u128), 0);
    assert_eq!(overflow(forge_ir::OverflowOp::Sadd, I8, 127, 1), (0x80, true));
    assert_eq!(overflow(forge_ir::OverflowOp::Usub, I8, 0, 1), (0xff, true));
    assert_eq!(overflow(forge_ir::OverflowOp::Umul, I64, 1 << 32, 1 << 32), (0, true));
    assert!(icmp(forge_ir::IntCC::Slt, I8, 0xff, 0));
    assert!(fcmp(forge_ir::FloatCC::Ne, F64, f64::NAN.to_bits() as u128, 0));
    assert!(!fcmp(forge_ir::FloatCC::Eq, F64, f64::NAN.to_bits() as u128, f64::NAN.to_bits() as u128));
}

#[test]
fn trap_and_oob() {
    let src = r#"
func @t(i64) -> i64 export {
block0(v0: i64):
  v1 = load.i64 v0
  return v1
}
func @u() export {
block0:
  trap 7
}
"#;
    assert!(matches!(run(src, "t", &[Val::i64(0)]), Err(Trap::OutOfBounds { .. })));
    assert_eq!(run(src, "u", &[]), Err(Trap::User(7)));
}

#[test]
fn imports_enforce_their_declared_arity() {
    let src = "decl @malloc(i64) -> i64 import\ndecl @sum(i64, ...) -> i64 import";
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let mut it = Interpreter::new(&m);
    assert_eq!(it.call("malloc", &[]), Err(Trap::BadArity));
    assert_eq!(it.call("malloc", &[Val::i64(1), Val::i64(2)]), Err(Trap::BadArity));
    assert!(it.mem.heap.is_empty());
    assert_eq!(it.call("sum", &[]), Err(Trap::BadArity));
    assert_eq!(it.call("sum", &[Val::i64(1), Val::i64(2)]).unwrap().len(), 1);
}

#[test]
fn generated_programs_verify_and_run() {
    let mut ran = 0;
    for seed in 0..300 {
        let p = progen::generate(seed, &progen::GenConfig::default());
        if let Err(e) = verify_module(&p.module) {
            panic!("seed {seed}: {e}\n{}", p.module);
        }
        for (f, args) in &p.cases {
            let o = run_outcome(&p.module, *f, args, 1_000_000);
            if o.result.is_ok() {
                ran += 1;
            }
        }
    }
    assert!(ran > 100, "too few successful runs: {ran}");
}

#[test]
fn vector_ops() {
    // Round-trips through the printer and checks lane semantics.
    let src = r#"
func @v(i64, f64) -> i64, f64, i32, i64 export {
block0(v0: i64, v1: f64):
  v2 = splat.i64x2 v0
  v3 = vconst 0x5, 0xfffffffffffffffd
  v4 = viadd.i64x2 v2, v3
  v5 = extractlane.i64x2 v4, 1
  v6 = splat.f64x2 v1
  v7 = vfmul.f64x2 v6, v6
  v8 = insertlane.f64x2 v7, v1, 0
  v9 = vreduce_fadd.f64x2 v8
  v10 = vconst 0x200000001, 0x400000003
  v11 = vicmp.i32x4 ugt v10, v10
  v12 = vbnot.i32x4 v11
  v13 = vselect v12, v10, v11
  v14 = shuffle v13, v13, [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]
  v15 = vreduce_umax.i32x4 v14
  v16 = extractlane.i32x4 v14, 0
  v17 = vstof.f64x2 v4
  v18 = vftos_sat.i64x2 v17
  v19 = vreduce_iadd.i64x2 v18
  return v5, v9, v16, v19
}
"#;
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}"));
    verify_module(&m).unwrap();
    let printed = forge_ir::print::module_to_string(&m);
    let m2 = parse_module(&printed).unwrap_or_else(|e| panic!("{e}\n{printed}"));
    assert_eq!(printed, forge_ir::print::module_to_string(&m2));
    let r = run(src, "v", &[Val::i64(10), Val::f64(3.0)]).unwrap();
    assert_eq!(r[0], Val::i64(7));
    assert_eq!(r[1], Val::f64(3.0 + 9.0));
    assert_eq!(r[2], Val::i32(4));
    assert_eq!(r[3], Val::i64(15 + 7));
}

#[test]
fn bitrev_vector_reverses_bits_within_bytes() {
    use eval::*;
    use forge_ir::{Type::*, UnaryOp::*, VecShape::*};
    let bytes = [
        0x12u8, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x01, 0x80, 0x7f, 0xff, 0x00, 0x55, 0xaa, 0x37,
    ];
    let x = u128::from_le_bytes(bytes);
    let expected_bytes: [u8; 16] = std::array::from_fn(|i| bytes[i].reverse_bits());
    let want = u128::from_le_bytes(expected_bytes);
    assert_eq!(vunary(Bitrev, I8x16, x), want);
    for (i, &b) in expected_bytes.iter().enumerate() {
        assert_eq!(lane(I8x16, vunary(Bitrev, I8x16, x), i as u32), b as u128, "byte {i}");
    }
    // The interpreter helper applies the same byte-wise operation to each
    // 128-bit word; these wide shapes are helper coverage, not valid VUnary IR
    // shapes (verification admits Bitrev only on I8x16).
    let hi_bytes: [u8; 16] = std::array::from_fn(|i| (!bytes[i]).reverse_bits());
    let hi = u128::from_le_bytes(hi_bytes);
    assert_eq!(vunary_wide(Bitrev, I8x32, [x, !x, 0, 0]), [want, hi, 0, 0]);
    let words = [x, !x, x ^ want, want];
    let want_words: [u128; 4] = words.map(|w| {
        let b = w.to_le_bytes();
        u128::from_le_bytes(std::array::from_fn(|i| b[i].reverse_bits()))
    });
    assert_eq!(vunary_wide(Bitrev, I8x64, words), want_words);

    // Byte shuffle + byte bit-reversal equals scalar bitrev of each word lane.
    for (w, ty, shape) in [(2usize, I16, I16x8), (4, I32, I32x4)] {
        let mask = std::array::from_fn(|i| i as u8 ^ (w as u8 - 1));
        let mut expected = [0u8; 16];
        for lane_idx in 0..16 / w {
            let mut value = 0u64;
            for b in 0..w {
                value |= (bytes[lane_idx * w + b] as u64) << (8 * b);
            }
            let reversed = value.reverse_bits() >> (64 - 8 * w);
            for b in 0..w {
                expected[lane_idx * w + b] = (reversed >> (8 * b)) as u8;
            }
        }
        let shuffled = shuffle(x, x, &mask);
        let got = vunary(Bitrev, I8x16, shuffled);
        assert_eq!(got, u128::from_le_bytes(expected), "width {w}");
        for lane_idx in 0..16 / w {
            assert_eq!(
                lane(shape, got, lane_idx as u32),
                unary(Bitrev, ty, ty, lane(shape, x, lane_idx as u32)),
                "width {w} lane {lane_idx}"
            );
        }
    }

    let src = r#"
func @f(v128) -> v128 export {
block0(v0: v128):
  v1 = vbitrev.i8x16 v0
  return v1
}
"#;
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let printed = forge_ir::print::module_to_string(&m);
    assert!(printed.contains("vbitrev.i8x16"), "{printed}");
    let r = run(&printed, "f", &[Val::new(Type::V128, x)]).unwrap();
    assert_eq!(r, vec![Val::new(Type::V128, want)]);
}

#[test]
#[cfg(debug_assertions)]
fn stack_object_provenance_allows_accesses_within_an_object() {
    let mut m = Memory::default();
    m.stack.resize(32, 0);
    m.add_stack_object(STACK_BASE, 8);
    m.add_stack_object(STACK_BASE + 8, 8);
    assert!(m.slice(STACK_BASE, 8).is_ok());
    assert!(m.slice(STACK_BASE + 8, 8).is_ok());
    assert!(m.slice_mut(STACK_BASE + 2, 6).is_ok());
}

#[test]
#[cfg(debug_assertions)]
fn stack_object_provenance_only_checks_the_object_an_access_starts_in() {
    let mut m = Memory::default();
    m.stack.resize(48, 0);
    m.add_stack_object(STACK_BASE, 8);
    m.add_stack_object(STACK_BASE + 16, 8);
    // Starts in the gap between two objects: no provenance to extend past.
    assert!(m.slice(STACK_BASE + 8, 16).is_ok());
}

#[test]
#[cfg(debug_assertions)]
fn stack_object_provenance_forgets_finished_frames() {
    let mut m = Memory::default();
    m.stack.resize(32, 0);
    m.add_stack_object(STACK_BASE, 8);
    m.pop_stack_objects(0);
    // The object is gone: a would-be crossing access is no longer checked.
    assert!(m.slice(STACK_BASE + 4, 8).is_ok());
}

#[test]
#[cfg(debug_assertions)]
fn stack_object_provenance_traps_a_cross_object_access() {
    let mut m = Memory::default();
    m.stack.resize(32, 0);
    m.add_stack_object(STACK_BASE, 8);
    m.add_stack_object(STACK_BASE + 8, 8);
    // Starts in the first object and ends in the second.
    assert_eq!(
        m.slice(STACK_BASE + 4, 8).err(),
        Some(Trap::StackProvenance { addr: STACK_BASE + 4, size: 8 })
    );
}

#[test]
#[cfg(debug_assertions)]
fn stack_provenance_traps_a_load_crossing_a_slot() {
    let src = r#"
func @main() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  v0 = stack_addr ss0
  v1 = load.i64 v0+4
  return v1
}
"#;
    assert!(matches!(run(src, "main", &[]), Err(Trap::StackProvenance { .. })));
}

#[test]
fn stack_provenance_allows_a_load_within_a_slot() {
    let src = r#"
func @main() -> i64 export {
  ss0 = slot 16 align 8
block0:
  v0 = stack_addr ss0
  v1 = load.i64 v0+8
  return v1
}
"#;
    assert_eq!(run(src, "main", &[]).unwrap(), vec![Val::i64(0)]);
}

#[test]
#[cfg(debug_assertions)]
fn data_object_provenance_allows_accesses_within_an_object() {
    let mut m = Memory::default();
    m.data.resize(32, 0);
    m.add_data_object(DATA_BASE, 8);
    m.add_data_object(DATA_BASE + 8, 8);
    assert!(m.slice(DATA_BASE, 8).is_ok());
    assert!(m.slice(DATA_BASE + 8, 8).is_ok());
    assert!(m.slice_mut(DATA_BASE + 2, 6).is_ok());
}

#[test]
#[cfg(debug_assertions)]
fn data_object_provenance_traps_a_cross_object_access() {
    let mut m = Memory::default();
    m.data.resize(32, 0);
    m.add_data_object(DATA_BASE, 8);
    m.add_data_object(DATA_BASE + 8, 8);
    // Starts in the first object and ends in the second.
    assert!(matches!(m.slice(DATA_BASE + 4, 8), Err(Trap::ObjectBounds { .. })));
}

#[test]
#[cfg(debug_assertions)]
fn heap_object_provenance_allows_accesses_within_an_object() {
    let mut m = Memory::default();
    let a = m.malloc(16).unwrap();
    let b = m.malloc(16).unwrap();
    assert!(m.slice(a, 16).is_ok());
    assert!(m.slice(b + 4, 12).is_ok());
    assert!(m.slice_mut(a + 2, 6).is_ok());
}

#[test]
#[cfg(debug_assertions)]
fn heap_object_provenance_only_checks_the_object_an_access_starts_in() {
    let mut m = Memory::default();
    let a = m.malloc(8).unwrap();
    let b = m.malloc(8).unwrap();
    // Starts in the alignment gap between two blocks: no provenance.
    assert!(m.slice(a + 8, b - a - 8).is_ok());
}

#[test]
#[cfg(debug_assertions)]
fn heap_object_provenance_traps_a_cross_object_access() {
    let mut m = Memory::default();
    let a = m.malloc(8).unwrap();
    let _ = m.malloc(8).unwrap();
    // Starts in the first block and extends past its end.
    assert!(matches!(m.slice(a + 4, 8), Err(Trap::ObjectBounds { .. })));
}

#[test]
#[cfg(debug_assertions)]
fn heap_provenance_traps_a_load_crossing_an_allocation() {
    let src = r#"
decl @malloc(i64) -> i64 import
func @main() -> i64 export {
block0:
  v0 = iconst.i64 16
  v1 = call @malloc(v0)
  v2 = call @malloc(v0)
  v3 = load.i64 v1+12
  return v3
}
"#;
    assert!(matches!(run(src, "main", &[]), Err(Trap::ObjectBounds { .. })));
}

#[test]
#[cfg(debug_assertions)]
fn heap_provenance_allows_a_load_within_an_allocation() {
    let src = r#"
decl @malloc(i64) -> i64 import
func @main() -> i64 export {
block0:
  v0 = iconst.i64 16
  v1 = call @malloc(v0)
  v2 = load.i64 v1+8
  return v2
}
"#;
    assert_eq!(run(src, "main", &[]).unwrap(), vec![Val::i64(0)]);
}

#[test]
#[cfg(debug_assertions)]
fn heap_provenance_follows_realloc() {
    let src = r#"
decl @malloc(i64) -> i64 import
decl @realloc(i64, i64) -> i64 import
func @main() -> i64 export {
block0:
  v0 = iconst.i64 8
  v1 = call @malloc(v0)
  v2 = iconst.i64 32
  v3 = call @realloc(v1, v2)
  v4 = load.i64 v3+24
  return v4
}
"#;
    assert_eq!(run(src, "main", &[]).unwrap(), vec![Val::i64(0)]);
}

#[test]
#[cfg(debug_assertions)]
fn data_provenance_traps_a_load_crossing_a_global() {
    let src = r#"
data @g0 local data align 1 = "\01\02\03\04"
data @g1 local data align 1 = "\05\06\07\08"
func @main() -> i64 export {
block0:
  v0 = symbol_addr @g0
  v1 = load.i64 v0+2
  return v1
}
"#;
    assert!(matches!(run(src, "main", &[]), Err(Trap::ObjectBounds { .. })));
}

#[test]
#[cfg(debug_assertions)]
fn data_provenance_allows_a_load_within_a_global() {
    let src = r#"
data @g local data align 8 = "\01\00\00\00\00\00\00\00"
func @main() -> i64 export {
block0:
  v0 = symbol_addr @g
  v1 = load.i64 v0
  return v1
}
"#;
    assert_eq!(run(src, "main", &[]).unwrap(), vec![Val::i64(1)]);
}

#[test]
fn scalar_variadic_cursor_starts_after_named_arguments() {
    let src = "func @sum(i32, ...) -> i64 export {
block0(tag: i32):
  p = variadic_start
  a = load.i32 p
  b = load.i64 p+8
  c = uext.i64 a
  r = iadd c, b
  return r
}";
    let m = parse_module(src).unwrap();
    let text = forge_ir::print::module_to_string(&m);
    assert_eq!(run(&text, "sum", &[Val::i32(42), Val::i32(7), Val::i64(11)]).unwrap(), vec![Val::i64(18)]);
    assert!(verify_module(&parse_module(&src.replace("i32, ...", "i32")).unwrap()).is_err());
}

// ------------------------------------------------------- 512-bit vectors

/// A `v512` from its 64 bytes, lowest address first.
fn v512_from_bytes(bytes: [u8; 64]) -> Val {
    Val::v512(std::array::from_fn(|i| u128::from_le_bytes(bytes[16 * i..16 * i + 16].try_into().unwrap())))
}

fn v512_bytes(v: Val) -> [u8; 64] {
    assert_eq!(v.ty, Type::V512);
    let words = v.as_v512();
    std::array::from_fn(|i| words[i / 16].to_le_bytes()[i % 16])
}

/// The lanes of `n` bytes each, zero-extended.
fn lanes_of(bytes: &[u8; 64], n: usize) -> Vec<u64> {
    bytes
        .chunks(n)
        .map(|c| {
            let mut wide = [0u8; 8];
            wide[..n].copy_from_slice(c);
            u64::from_le_bytes(wide)
        })
        .collect()
}

fn bytes_of_lanes(lanes: &[u64], n: usize) -> [u8; 64] {
    assert_eq!(lanes.len() * n, 64);
    std::array::from_fn(|i| lanes[i / n].to_le_bytes()[i % n])
}

/// Deterministic test bytes.
fn xorshift(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

const INT_SHAPES_512: [(&str, &str, Type, usize); 4] =
    [("i8x64", "i8", Type::I8, 1), ("i16x32", "i16", Type::I16, 2), ("i32x16", "i32", Type::I32, 4), ("i64x8", "i64", Type::I64, 8)];

/// Every lane-wise integer operation on the 512-bit shapes, against the
/// same operation done lane by lane on plain integers.
#[test]
fn v512_integer_lanes_match_a_scalar_model() {
    type Model = fn(u64, u64, u32) -> u64;
    let sx = |x: u64, bits: u32| ((x << (64 - bits)) as i64) >> (64 - bits);
    let binary: [(&str, Model); 10] = [
        ("iadd", |x, y, _| x.wrapping_add(y)),
        ("isub", |x, y, _| x.wrapping_sub(y)),
        ("imul", |x, y, _| x.wrapping_mul(y)),
        ("band", |x, y, _| x & y),
        ("bor", |x, y, _| x | y),
        ("bxor", |x, y, _| x ^ y),
        ("umin", |x, y, _| x.min(y)),
        ("umax", |x, y, _| x.max(y)),
        ("smin", |x, y, b| if (((x << (64 - b)) as i64) >> (64 - b)) <= (((y << (64 - b)) as i64) >> (64 - b)) { x } else { y }),
        ("smax", |x, y, b| if (((x << (64 - b)) as i64) >> (64 - b)) >= (((y << (64 - b)) as i64) >> (64 - b)) { x } else { y }),
    ];
    let compare: [(&str, Model); 6] = [
        ("eq", |x, y, _| u64::from(x == y)),
        ("ne", |x, y, _| u64::from(x != y)),
        ("ult", |x, y, _| u64::from(x < y)),
        ("uge", |x, y, _| u64::from(x >= y)),
        ("slt", |x, y, b| u64::from((((x << (64 - b)) as i64) >> (64 - b)) < (((y << (64 - b)) as i64) >> (64 - b)))),
        ("sgt", |x, y, b| u64::from((((x << (64 - b)) as i64) >> (64 - b)) > (((y << (64 - b)) as i64) >> (64 - b)))),
    ];

    let mut seed = 0x9e37_79b9_7f4a_7c15;
    for (shape, lane, lane_ty, n) in INT_SHAPES_512 {
        let bits = 8 * n as u32;
        let lane_mask = u64::MAX >> (64 - bits);
        let mask_ty = if n == 1 { "i64" } else { "i32" };

        let mut src = format!("func @ops(v512, v512) -> {}", ["v512"; 19].join(", "));
        write!(src, ", {mask_ty}, {lane}, {lane}, {lane} export {{\nblock0(a: v512, b: v512):\n").unwrap();
        let mut rets = Vec::new();
        for (op, _) in binary {
            writeln!(src, "  {op} = v{op}.{shape} a, b").unwrap();
            rets.push(op.to_string());
        }
        for (cc, _) in compare {
            writeln!(src, "  {cc} = vicmp.{shape} {cc} a, b").unwrap();
            rets.push(cc.to_string());
        }
        writeln!(src, "  neg = vineg.{shape} a\n  not = vbnot.{shape} a\n  sel = vselect slt, a, b").unwrap();
        writeln!(src, "  mask = vbitmask.{shape} a").unwrap();
        writeln!(src, "  sum = vreduce_iadd.{shape} a\n  top = vreduce_umax.{shape} a\n  low = vreduce_smin.{shape} a").unwrap();
        writeln!(src, "  return {}, neg, not, sel, mask, sum, top, low\n}}", rets.join(", ")).unwrap();

        for round in 0..16 {
            let mut a: [u8; 64] = std::array::from_fn(|_| xorshift(&mut seed) as u8);
            let mut b: [u8; 64] = std::array::from_fn(|_| xorshift(&mut seed) as u8);
            // Equal lanes, and lanes at the ends of the signed range.
            b[..16].copy_from_slice(&a[..16]);
            if round % 2 == 1 {
                a[16..32].fill(0x80);
                b[32..48].fill(0x7f);
                a[48..].fill(0xff);
            }
            let (la, lb) = (lanes_of(&a, n), lanes_of(&b, n));
            let r = run(&src, "ops", &[v512_from_bytes(a), v512_from_bytes(b)]).unwrap();
            assert_eq!(r.len(), 23);

            let lanewise = |f: &dyn Fn(u64, u64) -> u64| {
                bytes_of_lanes(&la.iter().zip(&lb).map(|(&x, &y)| f(x, y) & lane_mask).collect::<Vec<_>>(), n)
            };
            for (i, (op, model)) in binary.into_iter().enumerate() {
                assert_eq!(v512_bytes(r[i]), lanewise(&|x, y| model(x, y, bits)), "v{op}.{shape} round {round}");
            }
            for (i, (cc, model)) in compare.into_iter().enumerate() {
                // A true lane is all ones.
                let want = lanewise(&|x, y| model(x, y, bits).wrapping_neg());
                assert_eq!(v512_bytes(r[10 + i]), want, "vicmp.{shape} {cc} round {round}");
            }
            assert_eq!(v512_bytes(r[16]), lanewise(&|x, _| x.wrapping_neg()), "vineg.{shape}");
            assert_eq!(v512_bytes(r[17]), lanewise(&|x, _| !x), "vbnot.{shape}");
            assert_eq!(v512_bytes(r[18]), lanewise(&|x, y| if sx(x, bits) < sx(y, bits) { x } else { y }), "vselect {shape}");

            // One mask bit per lane, lane 0 in bit 0: the lane's sign bit.
            let mask = la.iter().enumerate().fold(0u64, |m, (i, &x)| m | ((x >> (bits - 1)) << i));
            assert_eq!(r[19], Val::new(if n == 1 { Type::I64 } else { Type::I32 }, mask.into()), "vbitmask.{shape}");
            let sum = la.iter().fold(0u64, |s, &x| s.wrapping_add(x)) & lane_mask;
            assert_eq!(r[20], Val::new(lane_ty, sum.into()), "vreduce_iadd.{shape}");
            assert_eq!(r[21], Val::new(lane_ty, (*la.iter().max().unwrap()).into()), "vreduce_umax.{shape}");
            let low = *la.iter().min_by_key(|&&x| sx(x, bits)).unwrap();
            assert_eq!(r[22], Val::new(lane_ty, low.into()), "vreduce_smin.{shape}");
        }
    }
}

/// `splat`, `extractlane` and `insertlane` reach every lane of a 512-bit
/// vector, and only that lane.
#[test]
fn v512_lane_access_reaches_every_lane() {
    let mut seed = 0x0123_4567_89ab_cdef;
    for (shape, lane, lane_ty, n) in INT_SHAPES_512.into_iter().chain([("f32x16", "f32", Type::F32, 4), ("f64x8", "f64", Type::F64, 8)]) {
        let lanes = 64 / n;
        let bytes: [u8; 64] = std::array::from_fn(|_| xorshift(&mut seed) as u8);
        let v = v512_from_bytes(bytes);
        let scalar = xorshift(&mut seed) & (u64::MAX >> (64 - 8 * n));
        let x = Val::new(lane_ty, scalar.into());
        for k in 0..lanes {
            let src = format!(
                "func @f(v512, {lane}) -> {lane}, v512, v512 export {{\nblock0(a: v512, x: {lane}):\n  \
                 e = extractlane.{shape} a, {k}\n  i = insertlane.{shape} a, x, {k}\n  s = splat.{shape} x\n  \
                 return e, i, s\n}}\n"
            );
            let r = run(&src, "f", &[v, x]).unwrap();
            assert_eq!(r[0], Val::new(lane_ty, lanes_of(&bytes, n)[k].into()), "extractlane.{shape} {k}");
            let mut want = bytes;
            want[k * n..(k + 1) * n].copy_from_slice(&scalar.to_le_bytes()[..n]);
            assert_eq!(v512_bytes(r[1]), want, "insertlane.{shape} {k}");
            assert_eq!(v512_bytes(r[2]), bytes_of_lanes(&vec![scalar; lanes], n), "splat.{shape}");
        }
    }
}

/// Lane-wise float arithmetic, compares and conversions on `f32x16` and
/// `f64x8`, against the scalar operations of the host.
#[test]
fn v512_float_lanes_match_a_scalar_model() {
    let src = r#"
func @f32(v512, v512) -> v512, v512, v512, v512, v512, v512, v512, v512, v512, v512, i32, f32 export {
block0(a: v512, b: v512):
  add = vfadd.f32x16 a, b
  sub = vfsub.f32x16 a, b
  mul = vfmul.f32x16 a, b
  div = vfdiv.f32x16 a, b
  neg = vfneg.f32x16 a
  abs = vfabs.f32x16 a
  root = vsqrt.f32x16 abs
  lt = vfcmp.f32x16 lt a, b
  ints = vftos_sat.i32x16 mul
  back = vstof.f32x16 ints
  mask = vbitmask.i32x16 lt
  sum = vreduce_fadd.f32x16 back
  return add, sub, mul, div, neg, abs, root, lt, ints, back, mask, sum
}
func @f64(v512, v512) -> v512, v512, v512, v512, v512, v512, v512, v512, v512, v512, i32, f64 export {
block0(a: v512, b: v512):
  add = vfadd.f64x8 a, b
  sub = vfsub.f64x8 a, b
  mul = vfmul.f64x8 a, b
  div = vfdiv.f64x8 a, b
  neg = vfneg.f64x8 a
  abs = vfabs.f64x8 a
  root = vsqrt.f64x8 abs
  lt = vfcmp.f64x8 lt a, b
  ints = vftos_sat.i64x8 mul
  back = vstof.f64x8 ints
  mask = vbitmask.i64x8 lt
  sum = vreduce_fadd.f64x8 back
  return add, sub, mul, div, neg, abs, root, lt, ints, back, mask, sum
}
"#;
    // Sixteen values with fractions, both signs, and equal lanes.
    let xs: [f32; 16] = std::array::from_fn(|i| (i as f32 - 7.5) * 1.25);
    let ys: [f32; 16] = std::array::from_fn(|i| if i % 5 == 0 { xs[i] } else { 3.0 - (i as f32) * 0.75 });

    let a32 = bytes_of_lanes(&xs.map(|x| x.to_bits().into()), 4);
    let b32 = bytes_of_lanes(&ys.map(|y| y.to_bits().into()), 4);
    let r = run(src, "f32", &[v512_from_bytes(a32), v512_from_bytes(b32)]).unwrap();
    let f32s = |f: &dyn Fn(f32, f32) -> f32| bytes_of_lanes(&std::array::from_fn::<u64, 16, _>(|i| f(xs[i], ys[i]).to_bits().into()), 4);
    assert_eq!(v512_bytes(r[0]), f32s(&|x, y| x + y), "vfadd.f32x16");
    assert_eq!(v512_bytes(r[1]), f32s(&|x, y| x - y), "vfsub.f32x16");
    assert_eq!(v512_bytes(r[2]), f32s(&|x, y| x * y), "vfmul.f32x16");
    assert_eq!(v512_bytes(r[3]), f32s(&|x, y| x / y), "vfdiv.f32x16");
    assert_eq!(v512_bytes(r[4]), f32s(&|x, _| -x), "vfneg.f32x16");
    assert_eq!(v512_bytes(r[5]), f32s(&|x, _| x.abs()), "vfabs.f32x16");
    assert_eq!(v512_bytes(r[6]), f32s(&|x, _| x.abs().sqrt()), "vsqrt.f32x16");
    let lt: [u64; 16] = std::array::from_fn(|i| if xs[i] < ys[i] { 0xffff_ffff } else { 0 });
    assert_eq!(v512_bytes(r[7]), bytes_of_lanes(&lt, 4), "vfcmp.f32x16 lt");
    let ints: [i32; 16] = std::array::from_fn(|i| (xs[i] * ys[i]) as i32);
    assert_eq!(v512_bytes(r[8]), bytes_of_lanes(&ints.map(|x| u64::from(x as u32)), 4), "vftos_sat.i32x16");
    assert_eq!(v512_bytes(r[9]), bytes_of_lanes(&ints.map(|x| (x as f32).to_bits().into()), 4), "vstof.f32x16");
    let mask = (0..16).fold(0u32, |m, i| m | (u32::from(xs[i] < ys[i]) << i));
    assert_eq!(r[10], Val::i32(mask as i32), "vbitmask.i32x16");
    // Whole numbers of this size add exactly in any order.
    assert_eq!(r[11], Val::f32(ints.iter().map(|&x| x as f32).sum()), "vreduce_fadd.f32x16");

    let xd: [f64; 8] = std::array::from_fn(|i| f64::from(xs[2 * i]) * 1.5);
    let yd: [f64; 8] = std::array::from_fn(|i| f64::from(ys[2 * i + 1]) - 0.5);
    let a64 = bytes_of_lanes(&xd.map(f64::to_bits), 8);
    let b64 = bytes_of_lanes(&yd.map(f64::to_bits), 8);
    let r = run(src, "f64", &[v512_from_bytes(a64), v512_from_bytes(b64)]).unwrap();
    let f64s = |f: &dyn Fn(f64, f64) -> f64| bytes_of_lanes(&std::array::from_fn::<u64, 8, _>(|i| f(xd[i], yd[i]).to_bits()), 8);
    assert_eq!(v512_bytes(r[0]), f64s(&|x, y| x + y), "vfadd.f64x8");
    assert_eq!(v512_bytes(r[1]), f64s(&|x, y| x - y), "vfsub.f64x8");
    assert_eq!(v512_bytes(r[2]), f64s(&|x, y| x * y), "vfmul.f64x8");
    assert_eq!(v512_bytes(r[3]), f64s(&|x, y| x / y), "vfdiv.f64x8");
    assert_eq!(v512_bytes(r[4]), f64s(&|x, _| -x), "vfneg.f64x8");
    assert_eq!(v512_bytes(r[5]), f64s(&|x, _| x.abs()), "vfabs.f64x8");
    assert_eq!(v512_bytes(r[6]), f64s(&|x, _| x.abs().sqrt()), "vsqrt.f64x8");
    let lt: [u64; 8] = std::array::from_fn(|i| if xd[i] < yd[i] { u64::MAX } else { 0 });
    assert_eq!(v512_bytes(r[7]), bytes_of_lanes(&lt, 8), "vfcmp.f64x8 lt");
    let ints: [i64; 8] = std::array::from_fn(|i| (xd[i] * yd[i]) as i64);
    assert_eq!(v512_bytes(r[8]), bytes_of_lanes(&ints.map(|x| x as u64), 8), "vftos_sat.i64x8");
    assert_eq!(v512_bytes(r[9]), bytes_of_lanes(&ints.map(|x| (x as f64).to_bits()), 8), "vstof.f64x8");
    let mask = (0..8).fold(0u32, |m, i| m | (u32::from(xd[i] < yd[i]) << i));
    assert_eq!(r[10], Val::i32(mask as i32), "vbitmask.i64x8");
    assert_eq!(r[11], Val::f64(ints.iter().map(|&x| x as f64).sum()), "vreduce_fadd.f64x8");
}

/// `vconcat` and `vhalf` at both widths, and `v512` through memory: the
/// low half is the low addresses.
#[test]
fn v512_halves_and_memory() {
    let src = r#"
data @bytes local rodata align 64 = "\00\01\02\03\04\05\06\07\08\09\0a\0b\0c\0d\0e\0f\10\11\12\13\14\15\16\17\18\19\1a\1b\1c\1d\1e\1f\20\21\22\23\24\25\26\27\28\29\2a\2b\2c\2d\2e\2f\30\31\32\33\34\35\36\37\38\39\3a\3b\3c\3d\3e\3f"

func @halves(v512) -> v256, v256, v128, v128, v512, v512 export {
block0(a: v512):
  lo = vhalf.lo a
  hi = vhalf.hi a
  q1 = vhalf.hi lo
  q2 = vhalf.lo hi
  swapped = vconcat hi, lo
  mid = vconcat q1, q2
  wide = vconcat mid, mid
  return lo, hi, q1, q2, swapped, wide
}

func @memory(v512) -> v512, i8, i8, i64, v128, v256, v512 export {
  ss0 = slot 128 align 64
block0(a: v512):
  p = stack_addr ss0
  store a, p
  first = load.i8 p
  last = load.i8 p+63
  word = load.i64 p+32
  quarter = load.v128 p+16
  half = load.v256 p+32
  ; Rebuild the vector eight bytes at a time, in reverse order.
  w0 = load.i64 p
  w1 = load.i64 p+8
  w2 = load.i64 p+16
  w3 = load.i64 p+24
  w4 = load.i64 p+32
  w5 = load.i64 p+40
  w6 = load.i64 p+48
  w7 = load.i64 p+56
  store w7, p+64
  store w6, p+72
  store w5, p+80
  store w4, p+88
  store w3, p+96
  store w2, p+104
  store w1, p+112
  store w0, p+120
  reversed = load.v512 p+64
  d = symbol_addr @bytes
  ro = load.v512 d
  return reversed, first, last, word, quarter, half, ro
}

func @unaligned(i64) -> v512 export {
  ss0 = slot 80 align 8
block0(x: i64):
  p = stack_addr ss0
  s = splat.i64x8 x
  store s, p+3
  r = load.v512 p+3
  return r
}
"#;
    let bytes: [u8; 64] = std::array::from_fn(|i| 0xc0 ^ (i as u8).wrapping_mul(7));
    let word = |i: usize| u128::from_le_bytes(bytes[16 * i..16 * i + 16].try_into().unwrap());
    let v = v512_from_bytes(bytes);
    assert_eq!(v.words(), [word(0), word(1), word(2), word(3)]);

    let r = run(src, "halves", &[v]).unwrap();
    assert_eq!(r[0], Val::v256(word(0), word(1)));
    assert_eq!(r[1], Val::v256(word(2), word(3)));
    assert_eq!(r[2], Val::new(Type::V128, word(1)));
    assert_eq!(r[3], Val::new(Type::V128, word(2)));
    assert_eq!(r[4], Val::v512([word(2), word(3), word(0), word(1)]));
    assert_eq!(r[5], Val::v512([word(1), word(2), word(1), word(2)]));

    let r = run(src, "memory", &[v]).unwrap();
    let mut reversed = [0u8; 64];
    for (dst, src) in reversed.chunks_mut(8).zip(bytes.chunks(8).rev()) {
        dst.copy_from_slice(src);
    }
    assert_eq!(v512_bytes(r[0]), reversed);
    assert_eq!(r[1], Val::i8(bytes[0] as i8));
    assert_eq!(r[2], Val::i8(bytes[63] as i8));
    assert_eq!(r[3], Val::u64(u64::from_le_bytes(bytes[32..40].try_into().unwrap())));
    assert_eq!(r[4], Val::new(Type::V128, word(1)));
    assert_eq!(r[5], Val::v256(word(2), word(3)));
    assert_eq!(v512_bytes(r[6]), std::array::from_fn(|i| i as u8));

    let r = run(src, "unaligned", &[Val::i64(0x0102_0304_0506_0708)]).unwrap();
    assert_eq!(v512_bytes(r[0]), bytes_of_lanes(&[0x0102_0304_0506_0708; 8], 8));
}

/// The program generator's `v512` arguments are 512 bits of data, and a
/// value keeps its type's width: narrower values have no upper words.
#[test]
fn v512_values_keep_their_width() {
    let words = [1, 2, 3, 4];
    assert_eq!(Val::v512(words).as_v512(), words);
    assert_eq!(Val::from_words(Type::V512, words), Val::v512(words));
    assert_eq!(Val::from_words(Type::V256, words), Val::v256(1, 2));
    assert_eq!(Val::from_words(Type::V128, words), Val::new(Type::V128, 1));
    assert_eq!(Val::from_words(Type::I64, words), Val::i64(1));
    assert_eq!(Val::v256(1, 2).words(), [1, 2, 0, 0]);
    assert_eq!(Val::zero(Type::V512).words(), [0; 4]);
    assert_ne!(Val::v512([1, 2, 3, 4]), Val::v512([1, 2, 3, 5]));
    assert_eq!(
        format!("{:?}", Val::v512(words)),
        format!("v512:0x{:032x}_{:032x}_{:032x}_{:032x}", 4, 3, 2, 1),
        "the most significant word prints first"
    );

    let mut mem = Memory::default();
    let p = mem.malloc(64).unwrap();
    mem.store(Val::v512(words), p).unwrap();
    assert_eq!(mem.load(Type::V512, p).unwrap(), Val::v512(words));
    assert_eq!(mem.load(Type::V256, p + 32).unwrap(), Val::v256(3, 4));
    assert_eq!(mem.read_uint(p + 48, 8).unwrap(), 4);
    assert!(mem.load(Type::V512, p + 1).is_err(), "a load past the end of the allocation traps");
}

#[test]
fn effective_addr_wraps_at_the_pointer_width() {
    // A ptr32 pointer is an i32: base + offset wraps there. 0xffff_fff8 + 8
    // is 0, not the 64-bit 0x1_0000_0000 that leaves the 32-bit address
    // space.
    let (base, off) = (0xffff_fff8u64, 8i32);
    assert_eq!(effective_addr(base, off, true), 0);
    assert_eq!(effective_addr(base, off, false), 0x1_0000_0000);
    // Ordinary addresses agree.
    assert_eq!(effective_addr(0x1000_0010, 0x20, true), 0x1000_0030);
    assert_eq!(effective_addr(0x1000_0010, 0x20, false), 0x1000_0030);
    // In 64 bits the offset is sign-extended.
    assert_eq!(effective_addr(0x1_0000_0010, -0x10, false), 0x1_0000_0000);
}

#[test]
fn a_ptr32_load_offset_wraps_in_32_bits() {
    // `-16 + 16` is 0 as an i32, which no region holds, so the load traps at
    // 0. Adding the base and offset in 64-bit arithmetic instead gives
    // 0x1_0000_0000, outside the 32-bit address space: the load faults at
    // that address (and with 64-bit-wide regions it would wrongly read the
    // data region).
    let src = r#"
ptr32
func @main(i32) -> i32 export {
block0(v0: i32):
  v1 = load.i32 notrap v0+16
  return v1
}
"#;
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let mut it = Interpreter::new(&m);
    let err = it.call("main", &[Val::i32(-16)]).unwrap_err();
    assert_eq!(err, Trap::OutOfBounds { addr: 0, size: 4 }, "the wrapped address is 0");
}

#[test]
fn zero_length_host_memory_calls_do_not_require_a_pointer() {
    // A zero length touches no memory: like memcpy/memmove/memset (and
    // memcmp), the host shims must not look the pointer up in a region.
    let src = r#"
decl @sink_mem(i64, i64) import
decl @clobber(i64, i64) import
func @main() export {
block0:
  z = iconst.i64 0
  call @sink_mem(z, z)
  call @clobber(z, z)
  return
}
func @bad() export {
block0:
  z = iconst.i64 0
  one = iconst.i64 1
  call @sink_mem(z, one)
  return
}
"#;
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}"));
    verify_module(&m).unwrap();
    let mut it = Interpreter::new(&m);
    it.call("main", &[]).unwrap();
    assert_eq!(it.log.len(), 2);
    assert_eq!(it.log[0].name, "sink_mem");
    assert!(it.log[0].mem.is_empty());
    assert_eq!(it.log[1].name, "clobber");
    assert!(it.log[1].mem.is_empty());
    // A nonzero length still has to name mapped memory.
    assert!(matches!(it.call("bad", &[]), Err(Trap::OutOfBounds { .. })));
}

#[test]
fn byval_argument_of_an_import_is_a_copy() {
    // `byval` is "the address of a private copy" (see `ArgPurpose`): a host
    // that writes through it must not change the caller's object, exactly
    // as a defined callee only modifies the copy `run` makes.
    use std::cell::RefCell;
    use std::rc::Rc;
    let src = r#"
decl @mutate(i64 byval 16 8) import
data @g local data align 8 = "\01\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00"
func @main() -> i64 export {
block0:
  v0 = symbol_addr @g
  call @mutate(v0)
  v1 = load.i64 v0
  return v1
}
"#;
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let mut it = Interpreter::new(&m);
    let seen = Rc::new(RefCell::new(Vec::new()));
    let seen_in = Rc::clone(&seen);
    it.register_host("mutate", move |mem, args| {
        let p = args[0].bits as u64;
        assert_eq!(p % 8, 0, "the copy is aligned like the parameter");
        seen_in.borrow_mut().extend_from_slice(mem.slice(p, 16)?);
        mem.write_uint(p, 8, 0xdead_beef)?;
        Ok(vec![])
    });
    assert_eq!(it.call("main", &[]).unwrap(), vec![Val::i64(1)]);
    assert_eq!(*seen.borrow(), [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn byval_argument_of_a_ptr32_import_is_a_copy_in_the_stack_region() {
    // A `ptr32` module's stack region sits below 2^32, so the copy's address
    // comes from `Memory::stack_base`: the 64-bit `STACK_BASE` truncated to
    // an `i32` is 0, which names no region.
    let src = r#"
ptr32
decl @mutate(i32 byval 8 4) import
data @g local data align 4 = "\01\00\00\00\02\00\00\00"
func @main() -> i32 export {
block0:
  v0 = symbol_addr @g
  call @mutate(v0)
  v1 = load.i32 v0
  return v1
}
"#;
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let mut it = Interpreter::new(&m);
    let stack_base = it.mem.stack_base();
    it.register_host("mutate", move |mem, args| {
        let p = args[0].bits as u64;
        assert!(
            p >= stack_base && p + 8 <= stack_base + mem.stack.len() as u64,
            "the copy lives in the stack region, got {p:#x}"
        );
        assert_eq!(mem.slice(p, 8)?, &[1, 0, 0, 0, 2, 0, 0, 0][..]);
        mem.write_uint(p, 4, 0xdead_beef)?;
        Ok(vec![])
    });
    let stack_len = it.mem.stack.len();
    assert_eq!(it.call("main", &[]).unwrap(), vec![Val::i32(1)]);
    assert_eq!(it.mem.stack.len(), stack_len, "the copy is released after the call");
}

#[test]
fn realloc_of_a_live_block_to_zero_returns_null() {
    let src = r#"
decl @malloc(i64) -> i64 import
decl @realloc(i64, i64) -> i64 import
func @shrink(i64) -> i64 export {
block0(v0: i64):
  p = call @malloc(v0)
  z = iconst.i64 0
  q = call @realloc(p, z)
  return q
}
func @from_null() -> i64 export {
block0:
  z = iconst.i64 0
  q = call @realloc(z, z)
  return q
}
func @grow(i64) -> i64 export {
block0(v0: i64):
  p = call @malloc(v0)
  v = iconst.i64 42
  store v, p
  n = iconst.i64 64
  q = call @realloc(p, n)
  r = load.i64 q
  return r
}
"#;
    // glibc frees the block and returns NULL for realloc(p, 0) of a live p.
    assert_eq!(run(src, "shrink", &[Val::i64(8)]).unwrap(), vec![Val::i64(0)]);
    // realloc(NULL, 0) is malloc(0): a unique non-null pointer.
    assert_ne!(run(src, "from_null", &[]).unwrap(), vec![Val::i64(0)]);
    // A nonzero size still keeps the contents.
    assert_eq!(run(src, "grow", &[Val::i64(8)]).unwrap(), vec![Val::i64(42)]);
}

#[test]
fn memcmp_of_zero_length_needs_no_valid_pointer() {
    let src = "decl @memcmp(i64, i64, i64) -> i32 import\ndecl @bcmp(i64, i64, i64) -> i32 import";
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let mut it = Interpreter::new(&m);
    // Comparing nothing reads nothing: glibc returns 0 for a zero length, and
    // LLVM folds `memcmp(p, q, 0)` to 0, whatever the pointers are. `&[]`'s
    // pointer is dangling, not in any region.
    let dangling = Val::i64(1);
    let zero = Val::i64(0);
    assert_eq!(it.call("memcmp", &[dangling, dangling, zero]).unwrap(), vec![Val::i32(0)]);
    assert_eq!(it.call("bcmp", &[dangling, dangling, zero]).unwrap(), vec![Val::i32(0)]);
    // A real comparison still reads its operands.
    assert_eq!(
        it.call("memcmp", &[dangling, dangling, Val::i64(1)]),
        Err(Trap::OutOfBounds { addr: 1, size: 1 })
    );
}

#[test]
fn lifetime_markers_scope_a_slot() {
    let src = r#"
func @inside(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  lifetime_start ss0
  store x, p
  v = load.i64 p
  lifetime_end ss0
  return v
}
func @write_after_end(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  lifetime_start ss0
  lifetime_end ss0
  store x, p
  return x
}
func @write_before_start(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  store x, p
  lifetime_start ss0
  return x
}
func @restart(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  lifetime_start ss0
  store x, p
  lifetime_start ss0
  v = load.i64 p
  return v
}
func @unscoped(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  store x, p
  lifetime_start ss1
  lifetime_end ss1
  v = load.i64 p
  return v
}
func @recurse(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(n: i64):
  p = stack_addr ss0
  lifetime_start ss0
  store n, p
  brif n, block1, block2
block1:
  one = iconst.i64 1
  m = isub n, one
  r = call @recurse(m)
  jump block2
block2:
  v = load.i64 p
  lifetime_end ss0
  return v
}
"#;
    let x = Val::i64(0x1234_5678);
    assert_eq!(run(src, "inside", &[x]).unwrap(), vec![x]);
    for dead in ["write_after_end", "write_before_start"] {
        let t = run(src, dead, &[x]).unwrap_err();
        assert!(matches!(t, Trap::DeadSlot { .. }) && t.is_ub(), "{dead}: {t:?}");
    }
    // A start (of a live slot too) leaves undefined bytes behind.
    assert_ne!(run(src, "restart", &[x]).unwrap(), vec![x]);
    assert_eq!(run(src, "unscoped", &[x]).unwrap(), vec![x]);
    // Each activation has a slot of its own, dead until its start.
    assert_eq!(run(src, "recurse", &[Val::i64(5)]).unwrap(), vec![Val::i64(5)]);
}
