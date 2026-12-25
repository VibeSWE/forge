mod common;

#[test]
fn add_and_branch() {
    require_cc!();
    let ir = r#"
func @add(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iadd v0, v1
  return v2
}
func @max(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = icmp sgt v0, v1
  brif v2, block1, block2
block1:
  return v0
block2:
  return v1
}
func @sum(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64):
  v4 = icmp slt v2, v0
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
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t add(int64_t, int64_t);
int64_t max(int64_t, int64_t);
int64_t sum(int64_t);
int main() {
  printf("%lld %lld %lld %lld\n", add(40, 2), max(-3, 7), max(9, 2), sum(100));
  return 0;
}
"#;
    assert_eq!(common::run("add", ir, c), "42 7 9 4950\n");
}

#[test]
fn unresolved_weak_symbol_addresses_are_null() {
    if !common::test_triple().contains("linux") {
        return;
    }
    require_cc!();
    let ir = r#"
decl @forge_missing_fn() weak_import
data @forge_missing_data weak_import data align 1 = ""
func @weak_fn_is_null() -> i8 export {
block0:
  addr = symbol_addr @forge_missing_fn
  zero = iconst.i64 0
  result = icmp eq addr, zero
  return result
}
func @weak_data_addr() -> i64 export {
block0:
  addr = symbol_addr @forge_missing_data
  return addr
}
"#;
    let c = r#"
#include <stdint.h>
uint8_t weak_fn_is_null(void);
uintptr_t weak_data_addr(void);
int main(void) {
  return !weak_fn_is_null() || weak_data_addr() != 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("weak_address", ir, c, opt), "", "{opt:?}");
    }
}

/// The moves of an inner loop's exit edge that goes back to the outer loop's
/// header are emitted out of line: the inner loop's test falls through into
/// its body instead of jumping over them every iteration. Nothing falls
/// into them, so they then stand right after the jump to them (the inner
/// loop's exit), which is gone.
#[test]
fn inner_loop_exit_edge_to_the_outer_header_is_out_of_line() {
    require_cc!();
    let ir = r#"
func @nest(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64):
  v4 = icmp ult v2, v0
  brif v4, block2, block5
block2:
  v5 = iconst.i64 1
  v6 = iadd v2, v5
  jump block3(v1, v3)
block3(v7: i64, v8: i64):
  v9 = icmp ult v7, v0
  brif v9, block4, block1(v6, v8)
block4:
  v10 = imul v7, v2
  v11 = bxor v8, v10
  v12 = iadd v7, v5
  jump block3(v12, v11)
block5:
  return v3
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t nest(int64_t);
int main() {
  printf("%lld %lld %lld\n", nest(0), nest(5), nest(100));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("nest", ir, c, opt), "0 28 13452\n", "{opt:?}");
    }
    let obj = common::tmpdir().join(format!("nest-dis-{}.o", std::process::id()));
    std::fs::write(&obj, common::compile_ir(ir, forge::OptLevel::O2)).unwrap();
    let dis = common::disasm(&obj);
    // (No disassembler: nothing to check.)
    if !dis.is_empty() {
        // The inner loop's test branches back to its body and falls out
        // into the edge's moves and their jump back to the outer header:
        // with the jump into the inner loop, at most two `b` in all (one
        // when the inner loop's test is copied ahead of its entry).
        let lines: Vec<&str> = dis.lines().filter(|l| l.contains('\t')).collect();
        let test = lines.iter().rposition(|l| l.contains("\tb.")).unwrap();
        assert!(lines[test + 1].contains("\tmov\t") && lines[test + 2].contains("\tb\t"), "exit edge after the inner loop:\n{dis}");
        assert!(dis.matches("\tb\t").count() <= 2, "no jump to the exit edge:\n{dis}");
    }
}

/// `for x in &v { sum += x.a; other += x.b }`: the iterator advances its
/// pointer first. The element is read through the advanced pointer
/// (`bump`), and the first field's load absorbs the increment: one
/// post-index load, no `add` and no `mov` on the back edge.
#[test]
fn an_iterator_step_is_a_post_index_load() {
    require_cc!();
    let ir = r#"
func @sum(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v0, v2)
block1(v3: i64, v4: i64):
  v5 = icmp eq v3, v1
  brif v5, block3, block2
block2:
  v6 = iconst.i64 16
  v7 = iadd v3, v6
  v8 = load.i64 v3
  v9 = load.i64 v3+8
  v10 = iadd v4, v8
  v11 = bxor v10, v9
  jump block1(v7, v11)
block3:
  return v4
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t sum(int64_t *, int64_t *);
int main() {
  int64_t a[8] = {1, 2, 3, 4, 5, 6, 7, 9};
  printf("%lld %lld %lld\n", sum(a, a), sum(a, a + 2), sum(a, a + 8));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("sum", ir, c, opt), "0 3 1\n", "{opt:?}");
    }
    let obj = common::tmpdir().join(format!("sum-dis-{}.o", std::process::id()));
    std::fs::write(&obj, common::compile_ir(ir, forge::OptLevel::O2)).unwrap();
    let dis = common::disasm(&obj);
    // (No disassembler, or another target: nothing to check.)
    if !dis.is_empty() && cfg!(target_arch = "aarch64") && std::env::var_os("FORGE_TEST_TRIPLE").is_none() {
        // The loop: from its first instruction to the branch back.
        let lines: Vec<&str> = dis.lines().filter(|l| l.contains('\t')).collect();
        let back = lines.iter().rposition(|l| l.contains("\tb.")).unwrap();
        let first = lines.iter().position(|l| l.contains("\tb.")).unwrap() + 1;
        let body = lines[first..back].join("\n");
        assert!(body.contains("], #0x10"), "post-index load:\n{dis}");
        assert!(!body.contains("\tmov\t"), "no move in the loop:\n{dis}");
        assert_eq!(body.matches("\tadd\t").count(), 1, "only the sum's add:\n{dis}");
    }
}

/// `(crc & 1).wrapping_neg()`, the mask of a bit-at-a-time CRC: one
/// `sbfx`, also for the bit of a value that was shifted right (the shift
/// then folds into the `eor` that uses it).
#[test]
fn a_negated_bit_is_a_sign_extract() {
    require_cc!();
    let ir = r#"
func @crc8(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 1
  v3 = iconst.i32 -306674912
  v4 = bxor v0, v1
  v5 = band v4, v2
  v6 = ineg.i32 v5
  v7 = ushr v4, v2
  v8 = band v6, v3
  v9 = bxor v7, v8
  v10 = band v7, v2
  v11 = ineg.i32 v10
  v12 = ushr v9, v2
  v13 = band v11, v3
  v14 = bxor v12, v13
  return v14
}
func @bits(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 1
  v3 = iconst.i64 63
  v4 = sshr v0, v3
  v5 = band v4, v2
  v6 = ineg.i64 v5
  v7 = iconst.i64 17
  v8 = ushr v1, v7
  v9 = band v2, v8
  v10 = ineg.i64 v9
  v11 = iadd v8, v10
  v12 = bxor v6, v11
  return v12
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
uint32_t crc8(uint32_t, uint32_t);
int64_t bits(int64_t, int64_t);
static uint32_t ref2(uint32_t crc, uint32_t byte) {
  crc ^= byte;
  for (int i = 0; i < 2; i++) { uint32_t m = -(crc & 1); crc = (crc >> 1) ^ (0xedb88320u & m); }
  return crc;
}
static int64_t refb(int64_t a, int64_t b) {
  int64_t s = (int64_t)((uint64_t)b >> 17);
  return (-((a >> 63) & 1)) ^ (s + -(s & 1));
}
int main() {
  uint32_t xs[5] = {0, 1, 0xffffffffu, 0x12345678u, 0x80000003u};
  int64_t ys[5] = {0, -1, 0x20000, 0x7fffffffffffffffLL, (int64_t)0x8000000000060000ULL};
  int ok = 1;
  for (int i = 0; i < 5; i++) for (int j = 0; j < 5; j++) {
    ok &= crc8(xs[i], xs[j]) == ref2(xs[i], xs[j]);
    ok &= bits(ys[i], ys[j]) == refb(ys[i], ys[j]);
  }
  printf("%d %u %lld\n", ok, crc8(0xffffffffu, 0x61), (long long)bits(-1, 0x60000));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2, forge::OptLevel::O3] {
        let out = common::run_opt("crc8", ir, c, opt);
        assert!(out.starts_with("1 "), "{opt:?}: {out}");
    }
    let obj = common::tmpdir().join(format!("crc8-dis-{}.o", std::process::id()));
    std::fs::write(&obj, common::compile_ir(ir, forge::OptLevel::O2)).unwrap();
    let dis = common::disasm(&obj);
    if !dis.is_empty() && cfg!(target_arch = "aarch64") && std::env::var_os("FORGE_TEST_TRIPLE").is_none() {
        // (`bits` is folded further before it gets here: an `asr` and a `sub`.)
        assert_eq!(dis.matches("\tsbfx\t").count(), 2, "sign extracts:\n{dis}");
        assert!(dis.contains("lsr #1"), "the shift is an operand of the eor:\n{dis}");
        assert!(!dis.contains("\tneg\t"), "no negation left:\n{dis}");
    }
}

/// A SipHash round: `v1 = v1.rotate_left(13) ^ v0` is one `eor` with a
/// rotated operand; a rotation whose result is added, or kept, is not.
#[test]
fn a_rotation_folds_into_a_logical_operand() {
    require_cc!();
    let ir = r#"
func @round(i64, i64, i32, i32) -> i64 export {
block0(v0: i64, v1: i64, v2: i32, v3: i32):
  v4 = iconst.i64 13
  v5 = iconst.i64 32
  v6 = iadd v0, v1
  v7 = rotl v1, v4
  v8 = bxor v7, v6
  v9 = rotl v6, v5
  v10 = iadd v9, v8
  v11 = iconst.i32 7
  v12 = rotr v2, v11
  v13 = bor v3, v12
  v14 = iconst.i32 21
  v15 = rotl v3, v14
  v16 = band v15, v13
  v17 = uext.i64 v16
  v18 = bxor v10, v17
  return v18
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
uint64_t round(uint64_t, uint64_t, uint32_t, uint32_t);
static uint64_t rl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint32_t rl32(uint32_t x, int k) { return (x << k) | (x >> (32 - k)); }
static uint64_t ref(uint64_t a, uint64_t b, uint32_t c, uint32_t d) {
  uint64_t s = a + b;
  uint64_t x = rl(b, 13) ^ s;
  uint64_t y = rl(s, 32) + x;
  uint32_t o = d | rl32(c, 32 - 7);
  uint32_t n = rl32(d, 21) & o;
  return y ^ n;
}
int main() {
  uint64_t xs[4] = {0, 1, 0x0123456789abcdefULL, 0xffffffff80000001ULL};
  uint32_t ys[3] = {0, 0x80000001u, 0xdeadbeefu};
  int ok = 1;
  for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++)
    ok &= round(xs[i], xs[j], ys[k], ys[l]) == ref(xs[i], xs[j], ys[k], ys[l]);
  printf("%d %llx\n", ok, (unsigned long long)round(xs[2], xs[3], ys[2], ys[1]));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2, forge::OptLevel::O3] {
        let out = common::run_opt("round", ir, c, opt);
        assert!(out.starts_with("1 "), "{opt:?}: {out}");
    }
    let obj = common::tmpdir().join(format!("round-dis-{}.o", std::process::id()));
    std::fs::write(&obj, common::compile_ir(ir, forge::OptLevel::O2)).unwrap();
    let dis = common::disasm(&obj);
    if !dis.is_empty() && cfg!(target_arch = "aarch64") && std::env::var_os("FORGE_TEST_TRIPLE").is_none() {
        // Three rotations are operands (`ror #51`, `ror #7`, `ror #11`); the
        // one that is added stays an instruction.
        assert_eq!(dis.matches("ror #").count(), 3, "rotated operands:\n{dis}");
        assert_eq!(dis.matches("\tror\t").count(), 1, "the added rotation:\n{dis}");
    }
}

/// `base.sub(index)` for 20-byte elements is `base + (-index) * 20`: a
/// multiply-subtract, not a negation and a multiply-add.
#[test]
fn a_negated_factor_turns_madd_into_msub() {
    require_cc!();
    let ir = r#"
func @bucket(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 20
  v4 = ineg.i64 v1
  v5 = imul v4, v3
  v6 = iadd v0, v5
  v7 = ineg.i64 v2
  v8 = imul v1, v7
  v9 = isub v6, v8
  return v9
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
uint64_t bucket(uint64_t, uint64_t, uint64_t);
int main() {
  uint64_t xs[4] = {0, 7, 0x123456789abcULL, 0xfffffffffffffff0ULL};
  int ok = 1;
  for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++)
    ok &= bucket(xs[i], xs[j], xs[k]) == xs[i] - xs[j] * 20 + xs[j] * xs[k];
  printf("%d %llu\n", ok, (unsigned long long)bucket(1000, 7, 3));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("bucket", ir, c, opt), "1 881\n", "{opt:?}");
    }
    let obj = common::tmpdir().join(format!("bucket-dis-{}.o", std::process::id()));
    std::fs::write(&obj, common::compile_ir(ir, forge::OptLevel::O2)).unwrap();
    let dis = common::disasm(&obj);
    if !dis.is_empty() && cfg!(target_arch = "aarch64") && std::env::var_os("FORGE_TEST_TRIPLE").is_none() {
        assert!(dis.contains("\tmsub\t") && dis.contains("\tmadd\t"), "msub then madd:\n{dis}");
        assert!(!dis.contains("\tneg\t"), "no negation left:\n{dis}");
    }
}

/// Adjacent 32-bit loads and stores off one base become `ldp w`/`stp w`.
#[test]
fn adjacent_32_bit_accesses_are_paired() {
    require_cc!();
    let ir = r#"
func @swap32(i64, i64) export {
block0(v0: i64, v1: i64):
  v2 = load.i32 v0
  v3 = load.i32 v0+4
  store v3, v1
  store v2, v1+4
  return
}
func @far32(i64, i64) export {
block0(v0: i64, v1: i64):
  v2 = load.i32 v0+1024
  v3 = load.i32 v0+1028
  store v2, v1+2000
  store v3, v1+2004
  return
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
void swap32(uint32_t *, uint32_t *);
void far32(uint32_t *, uint32_t *);
int main() {
  uint32_t a[2] = {0x80000001u, 7}, b[2] = {0, 0};
  static uint32_t big[600], out[600];
  swap32(a, b);
  big[256] = 11; big[257] = 0xfffffff0u;
  far32(big, out);
  printf("%u %u %u %u\n", b[0], b[1], out[500], out[501]);
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("pair32", ir, c, opt), "7 2147483649 11 4294967280\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert!(dis.contains("ldp\tw") && dis.contains("stp\tw"), "32-bit accesses should pair:\n{dis}");
    }
}

/// A narrow block param that only receives zero-extended values (constants
/// here: a drop flag) is tested without masking it first.
#[test]
fn flag_params_are_tested_without_a_mask() {
    require_cc!();
    let ir = r#"
decl @c_side(i64) -> i64 import
func @flags(i64, i64) -> i64 export {
block0(a: i64, n: i64):
  z = iconst.i64 0
  c = icmp eq a, z
  brif c, block1, block2
block1:
  k1 = iconst.i8 0
  jump block3(k1)
block2:
  k2 = iconst.i8 -1
  jump block3(k2)
block3(f: i8):
  r = call @c_side(n)
  brif f, block4, block5
block4:
  h = iconst.i64 100
  s = iadd r, h
  return s
block5:
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t flags(int64_t, int64_t);
int64_t c_side(int64_t x) { return x * 3; }
int main(void) { printf("%lld %lld\n", flags(0, 5), flags(7, 5)); return 0; }
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("flags", ir, c, opt), "15 115\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if dis.contains("x29") {
        assert!(!dis.contains("tst\t"), "the flag needs no mask:\n{dis}");
        assert!(dis.contains("cbz\tw") || dis.contains("cbnz\tw"), "one branch on the flag:\n{dis}");
    }
}

/// `len.checked_mul(24)` then a branch: the product overflows when the
/// high half of the full product is not zero, which `cbnz` tests.
#[test]
fn a_branch_on_an_unsigned_multiplication_overflowing_tests_the_high_half() {
    require_cc!();
    let ir = r#"
func @mul24(i64) -> i64 export {
block0(n: i64):
  k = iconst.i64 24
  p, o = umul_overflow n, k
  brif o, block1, block2
block1:
  m = iconst.i64 -1
  return m
block2:
  return p
}
func @fits(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  p, o = umul_overflow a, b
  brif o, block1, block2
block1:
  z = iconst.i64 0
  return z
block2:
  one = iconst.i64 1
  return one
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t mul24(uint64_t);
int64_t fits(uint64_t, uint64_t);
int main(void) {
  printf("%lld %lld %lld %lld %lld\n", mul24(0), mul24(7), mul24(0x0aaaaaaaaaaaaaaaull), mul24(0x0aaaaaaaaaaaaaabull), mul24(~0ull));
  printf("%lld %lld %lld %lld\n", fits(1ull << 32, 1ull << 31), fits(1ull << 32, 1ull << 32), fits(~0ull, 1), fits(~0ull, 2));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("mul24", ir, c, opt), "0 168 -16 -1 -1\n1 0 1 0\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if dis.contains("x29") || dis.contains("umulh") {
        assert!(dis.contains("umulh"), "{dis}");
        assert!(dis.contains("cbnz\tx") || dis.contains("cbz\tx"), "a branch on the high half:\n{dis}");
        // `fits` does not use the product: no `mul` for it.
        assert_eq!(dis.matches("\tmul\t").count() + dis.matches("\tmadd\t").count(), 1, "{dis}");
    }
}

/// `len.checked_add(7)`, `n.checked_sub(1)`: the constant is an immediate
/// of the flag-setting instruction.
#[test]
fn an_overflow_checked_addition_of_a_small_constant_takes_an_immediate() {
    require_cc!();
    let ir = r#"
func @add7(i64) -> i64 export {
block0(n: i64):
  k = iconst.i64 7
  p, o = uadd_overflow n, k
  brif o, block1, block2
block1:
  m = iconst.i64 123
  return m
block2:
  return p
}
func @dec(i32) -> i32 export {
block0(n: i32):
  k = iconst.i32 1
  p, o = usub_overflow n, k
  brif o, block1, block2
block1:
  m = iconst.i32 77
  return m
block2:
  return p
}
func @sadd(i64) -> i64 export {
block0(n: i64):
  k = iconst.i64 4096
  p, o = sadd_overflow n, k
  brif o, block1, block2
block1:
  m = iconst.i64 5
  return m
block2:
  return p
}
func @add9(i64) -> i64 export {
block0(n: i64):
  k = iconst.i64 9
  p, o = uadd_overflow k, n
  brif o, block1, block2
block1:
  m = iconst.i64 321
  return m
block2:
  return p
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t add7(uint64_t);
int32_t dec(uint32_t);
int64_t sadd(int64_t);
int64_t add9(uint64_t);
int main(void) {
  printf("%lld %lld %lld %lld\n", add7(0), add7(~0ull - 7), add7(~0ull - 6), add7(~0ull));
  printf("%d %d %d\n", dec(0), dec(1), dec(0x80000000u));
  printf("%lld %lld %lld\n", sadd(-4096), sadd(INT64_MAX - 4096), sadd(INT64_MAX - 4095));
  printf("%lld %lld %lld\n", add9(1), add9(~0ull - 9), add9(~0ull - 8));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("add7", ir, c, opt), "7 -1 123 123\n77 0 2147483647\n0 9223372036854775807 5\n10 -1 321\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if dis.contains("x29") || dis.contains("adds") {
        assert!(dis.contains("adds\tx0, x0, #0x7") || dis.contains("adds\tx0, x0, #7"), "{dis}");
        // The constant of a sum is an immediate on either side.
        assert!(dis.contains("adds\tx0, x0, #0x9") || dis.contains("adds\tx0, x0, #9"), "{dis}");
        assert!(dis.contains("subs\tw0, w0, #0x1") || dis.contains("subs\tw0, w0, #1"), "{dis}");
        assert!(dis.contains("lsl #12"), "{dis}");
    }
}

/// Flags read where they are set, with no 0/1 value in between:
/// - a compare shared by a select and `n += c as usize` (a stable sort's
///   partition step) or by a select and a branch: `cmp; csel; cinc` and
///   `cmp; csel; b.cc`, the repeated compare dropped, no `cset`;
/// - a select on an overflow flag (`saturating_sub`, `saturating_add`):
///   `subs; csel`, not `subs; cset; tst; csel`;
/// - the carry into the high half of an `i128` sum: `adds; adc`.
#[test]
fn flags_feed_selects_and_increments_without_a_cset() {
    require_cc!();
    let ir = r#"
func @part(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, x: i64, n: i64):
  c = icmp slt a, b
  s = select c, x, b
  e = uext.i64 c
  m = iadd n, e
  r = bxor s, m
  return r
}
func @selbr(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, x: i64):
  c = icmp ult a, b
  s = select c, x, b
  brif c, block1, block2
block1:
  return s
block2:
  k = iconst.i64 7
  t = iadd s, k
  return t
}
func @satsub(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  v, f = usub_overflow a, b
  z = iconst.i64 0
  r = select f, z, v
  return r
}
func @satadd(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  v, f = uadd_overflow a, b
  m = iconst.i32 -1
  r = select f, m, v
  return r
}
func @satsub3(i64) -> i64 export {
block0(a: i64):
  k = iconst.i64 3
  v, f = usub_overflow a, k
  z = iconst.i64 0
  r = select f, z, v
  return r
}
func @carry(i64, i64, i64, i64) -> i64 export {
block0(alo: i64, ahi: i64, blo: i64, bhi: i64):
  lo, c = uadd_overflow alo, blo
  cx = uext.i64 c
  t = iadd ahi, bhi
  hi = iadd t, cx
  r = bxor hi, lo
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
uint64_t part(int64_t, int64_t, uint64_t, uint64_t);
uint64_t selbr(uint64_t, uint64_t, uint64_t);
uint64_t satsub(uint64_t, uint64_t);
uint32_t satadd(uint32_t, uint32_t);
uint64_t satsub3(uint64_t);
uint64_t carry(uint64_t, uint64_t, uint64_t, uint64_t);
int main(void) {
  printf("part %llx %llx %llx\n", (unsigned long long)part(1, 2, 10, 5), (unsigned long long)part(3, 2, 10, 5),
         (unsigned long long)part(-1, 0, 10, 5));
  printf("selbr %llx %llx %llx\n", (unsigned long long)selbr(1, 2, 10), (unsigned long long)selbr(3, 2, 10),
         (unsigned long long)selbr(~0ull, 2, 10));
  printf("satsub %llx %llx %llx %llx\n", (unsigned long long)satsub(5, 3), (unsigned long long)satsub(3, 5),
         (unsigned long long)satsub(0, 0), (unsigned long long)satsub(~0ull, 1));
  printf("satadd %x %x %x %x\n", satadd(1, 2), satadd(0xffffffffu, 1), satadd(0x80000000u, 0x7fffffffu),
         satadd(0x80000000u, 0x80000000u));
  printf("satsub3 %llx %llx %llx %llx\n", (unsigned long long)satsub3(10), (unsigned long long)satsub3(3),
         (unsigned long long)satsub3(2), (unsigned long long)satsub3(0));
  printf("carry %llx %llx %llx\n", (unsigned long long)carry(1, 2, 3, 4), (unsigned long long)carry(~0ull, 2, 1, 4),
         (unsigned long long)carry(~0ull, ~0ull, ~0ull, 0));
  return 0;
}
"#;
    let want = "part c 7 c\nselbr a 9 9\nsatsub 2 0 0 fffffffffffffffe\nsatadd 3 ffffffff ffffffff ffffffff\n\
                satsub3 7 0 0 0\ncarry 2 7 fffffffffffffffe\n";
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("flagsel", ir, c, opt), want, "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() && common::aarch64() {
        assert!(!dis.contains("cset\t"), "no 0/1 value is made:\n{dis}");
        assert!(!dis.contains("tst\t"), "no 0/1 value is tested:\n{dis}");
        let n = |a: &str, b: &str| dis.matches(a).count() + dis.matches(b).count();
        assert_eq!(n("cinc\t", "csinc\t"), 1, "part:\n{dis}");
        assert_eq!(dis.matches("adc\t").count(), 1, "carry:\n{dis}");
        // One compare each in `part` and `selbr`: the repeated one is dropped.
        assert_eq!(dis.matches("cmp\t").count(), 2, "{dis}");
        assert_eq!(dis.matches("subs\t").count(), 2, "satsub, satsub3:\n{dis}");
        assert_eq!(dis.matches("adds\t").count(), 2, "satadd, carry:\n{dis}");
    }
}

/// `x.saturating_add(1)` passed to a jump (the start of a range loop) while
/// the wrapped sum `x + 1` is also read before the jump. The select is sunk
/// to the jump; the add it reads the carry of must not move there with it
/// when an instruction before the jump reads the sum: the sum would be
/// read before it is defined ("vreg used before its definition").
/// - `between`: the sum read by an instruction of its own;
/// - `sibling`: by another jump argument, sunk to the jump ahead of the select;
/// - `onlyjump`: by the jump itself only (the add may move: no read before it);
/// - `range`: a loop from the saturated start, the sum read in its body.
#[test]
fn saturating_add_sunk_into_a_jump_keeps_its_sum_defined_before_its_reads() {
    require_cc!();
    let ir = r#"
func @between(i32, i32) -> i32 export {
block0(a: i32, n: i32):
  one = iconst.i32 1
  v, o = uadd_overflow a, one
  m = iconst.i32 -1
  s = select o, m, v
  d = isub n, v
  jump block1(s)
block1(x: i32):
  r = bxor x, d
  return r
}
func @sibling(i32, i32) -> i32 export {
block0(a: i32, n: i32):
  one = iconst.i32 1
  v, o = uadd_overflow a, one
  m = iconst.i32 -1
  s = select o, m, v
  d = isub n, v
  jump block1(d, s)
block1(x: i32, y: i32):
  k = iconst.i32 3
  y3 = imul y, k
  r = bxor x, y3
  return r
}
func @onlyjump(i32, i32) -> i32 export {
block0(a: i32, n: i32):
  one = iconst.i32 1
  v, o = uadd_overflow a, one
  m = iconst.i32 -1
  s = select o, m, v
  jump block1(s, v)
block1(x: i32, y: i32):
  k = iconst.i32 3
  y3 = imul y, k
  r = bxor x, y3
  r2 = iadd r, n
  return r2
}
func @range(i32, i32) -> i32 export {
block0(a: i32, n: i32):
  one = iconst.i32 1
  v, o = uadd_overflow a, one
  m = iconst.i32 -1
  s = select o, m, v
  d = isub n, v
  z = iconst.i32 0
  jump block1(s, z)
block1(i: i32, acc: i32):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  t = iadd acc, d
  u = bxor t, i
  i2 = iadd i, one
  jump block1(i2, u)
block3:
  return acc
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
uint32_t between(uint32_t, uint32_t);
uint32_t sibling(uint32_t, uint32_t);
uint32_t onlyjump(uint32_t, uint32_t);
uint32_t range(uint32_t, uint32_t);
static uint32_t sat(uint32_t a) { return a == 0xffffffffu ? a : a + 1; }
static uint32_t r_between(uint32_t a, uint32_t n) { return sat(a) ^ (n - (a + 1)); }
static uint32_t r_sibling(uint32_t a, uint32_t n) { return (n - (a + 1)) ^ (sat(a) * 3); }
static uint32_t r_onlyjump(uint32_t a, uint32_t n) { return (sat(a) ^ ((a + 1) * 3)) + n; }
static uint32_t r_range(uint32_t a, uint32_t n) {
  uint32_t d = n - (a + 1), acc = 0;
  for (uint32_t i = sat(a); i < n; i++) acc = (acc + d) ^ i;
  return acc;
}
int main(void) {
  static const uint32_t in[][2] = {{1, 10}, {0xffffffffu, 5}, {0xfffffffeu, 0}, {7, 40}, {0, 0}, {0x7fffffffu, 3}, {0xfffffffeu, 0xffffffffu}};
  int bad = 0;
  for (unsigned k = 0; k < sizeof in / sizeof in[0]; k++) {
    uint32_t a = in[k][0], n = in[k][1];
    if (between(a, n) != r_between(a, n)) { printf("between %x %x: %x\n", a, n, between(a, n)); bad = 1; }
    if (sibling(a, n) != r_sibling(a, n)) { printf("sibling %x %x: %x\n", a, n, sibling(a, n)); bad = 1; }
    if (onlyjump(a, n) != r_onlyjump(a, n)) { printf("onlyjump %x %x: %x\n", a, n, onlyjump(a, n)); bad = 1; }
    if (range(a, n) != r_range(a, n)) { printf("range %x %x: %x\n", a, n, range(a, n)); bad = 1; }
  }
  printf(bad ? "bad\n" : "ok\n");
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("satjump", ir, c, opt), "ok\n", "{opt:?}");
    }
}

/// Both words of a 64-bit product passed to a jump, one of them also read
/// by a jump argument sunk ahead of the other. Both words come from one
/// `mul` only when that does not define a word after a read of it ("vreg
/// used before its definition").
/// - `hifirst`/`lofirst`: the high/low word read by `w + 1`, sunk first;
/// - `shifirst`/`slofirst`: the same with the signed high word;
/// - `onlyjump`: both words read by the jump only (one `mul`).
#[test]
fn product_words_sunk_into_a_jump_are_defined_before_their_reads() {
    require_cc!();
    let ir = r#"
func @hifirst(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  hi = umulhi a, b
  one = iconst.i64 1
  s = iadd hi, one
  lo = imul a, b
  jump block1(s, lo)
block1(x: i64, y: i64):
  r = bxor x, y
  return r
}
func @lofirst(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  lo = imul a, b
  one = iconst.i64 1
  s = iadd lo, one
  hi = umulhi a, b
  jump block1(s, hi)
block1(x: i64, y: i64):
  r = bxor x, y
  return r
}
func @shifirst(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  hi = smulhi a, b
  one = iconst.i64 1
  s = iadd hi, one
  lo = imul a, b
  jump block1(s, lo)
block1(x: i64, y: i64):
  r = bxor x, y
  return r
}
func @slofirst(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  lo = imul a, b
  one = iconst.i64 1
  s = iadd lo, one
  hi = smulhi a, b
  jump block1(s, hi)
block1(x: i64, y: i64):
  r = bxor x, y
  return r
}
func @onlyjump(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  hi = umulhi a, b
  lo = imul a, b
  jump block1(lo, hi)
block1(x: i64, y: i64):
  k = iconst.i64 3
  y3 = imul y, k
  r = bxor x, y3
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
uint64_t hifirst(uint64_t, uint64_t);
uint64_t lofirst(uint64_t, uint64_t);
uint64_t shifirst(uint64_t, uint64_t);
uint64_t slofirst(uint64_t, uint64_t);
uint64_t onlyjump(uint64_t, uint64_t);
static uint64_t uhi(uint64_t a, uint64_t b) { return (uint64_t)(((unsigned __int128)a * b) >> 64); }
static uint64_t shi(uint64_t a, uint64_t b) { return (uint64_t)(((__int128)(int64_t)a * (int64_t)b) >> 64); }
int main(void) {
  static const uint64_t in[][2] = {
    {3, 5}, {0xffffffffffffffffu, 0xffffffffffffffffu}, {0x8000000000000000u, 2}, {0x123456789abcdef0u, 0xfedcba9876543210u},
    {0, 7}, {0xffffffffffffffffu, 3}, {0x7fffffffffffffffu, 0x7fffffffffffffffu}, {0x8000000000000000u, 0x8000000000000000u},
  };
  int bad = 0;
  for (unsigned k = 0; k < sizeof in / sizeof in[0]; k++) {
    uint64_t a = in[k][0], b = in[k][1], lo = a * b;
    if (hifirst(a, b) != ((uhi(a, b) + 1) ^ lo)) { printf("hifirst %llx %llx\n", (unsigned long long)a, (unsigned long long)b); bad = 1; }
    if (lofirst(a, b) != ((lo + 1) ^ uhi(a, b))) { printf("lofirst %llx %llx\n", (unsigned long long)a, (unsigned long long)b); bad = 1; }
    if (shifirst(a, b) != ((shi(a, b) + 1) ^ lo)) { printf("shifirst %llx %llx\n", (unsigned long long)a, (unsigned long long)b); bad = 1; }
    if (slofirst(a, b) != ((lo + 1) ^ shi(a, b))) { printf("slofirst %llx %llx\n", (unsigned long long)a, (unsigned long long)b); bad = 1; }
    if (onlyjump(a, b) != (lo ^ (uhi(a, b) * 3))) { printf("onlyjump %llx %llx\n", (unsigned long long)a, (unsigned long long)b); bad = 1; }
  }
  printf(bad ? "bad\n" : "ok\n");
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("mulwordsjump", ir, c, opt), "ok\n", "{opt:?}");
    }
}

/// A loop entered at its test copied ahead of it (see `rotate_loops`), with
/// an index that starts at zero, compares with the zero just moved into the
/// index: the copy is one `cbz` (`mov x9, #0; cbz x0, exit`), not `mov x9,
/// #0; cmp x0, x9; b.ls exit`. And constants that need no register: an
/// overflow add of -1 is `subs #1` (same flags), subtracting the sign bit
/// (an enum's niche decode) is `eor`, `max(x, 1)` is `csinc` of the zero
/// register.
#[test]
fn zero_index_loop_tests_and_small_constants_need_no_register() {
    require_cc!();
    let ir = r#"
func @tri(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, s: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  t = iadd s, i
  one = iconst.i64 1
  j = iadd i, one
  jump block1(j, t)
block3:
  return s
}
func @cnt(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, s: i64):
  c = icmp eq n, i
  brif c, block3, block2
block2:
  k = iconst.i64 3
  m = imul i, k
  t = bxor s, m
  one = iconst.i64 1
  j = iadd i, one
  jump block1(j, t)
block3:
  return s
}
func @dec(i64) -> i64 export {
block0(a: i64):
  m = iconst.i64 -1
  v, o = sadd_overflow a, m
  e = uext.i64 o
  r = bxor v, e
  return r
}
func @niche(i64) -> i64 export {
block0(a: i64):
  k = iconst.i64 0x8000000000000000
  r = isub a, k
  return r
}
func @atleast1(i64) -> i64 export {
block0(a: i64):
  k = iconst.i64 1
  r = umax a, k
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
uint64_t tri(uint64_t);
uint64_t cnt(uint64_t);
uint64_t dec(uint64_t);
uint64_t niche(uint64_t);
uint64_t atleast1(uint64_t);
#define U(x) (unsigned long long)(x)
int main(void) {
  printf("tri %llu %llu %llu\n", U(tri(0)), U(tri(1)), U(tri(10)));
  printf("cnt %llx %llx %llx\n", U(cnt(0)), U(cnt(4)), U(cnt(6)));
  printf("dec %llx %llx %llx\n", U(dec(0)), U(dec(5)), U(dec(0x8000000000000000ull)));
  printf("niche %llx %llx %llx\n", U(niche(0)), U(niche(0x8000000000000002ull)), U(niche(~0ull)));
  printf("atleast1 %llx %llx %llx\n", U(atleast1(0)), U(atleast1(1)), U(atleast1(7)));
  return 0;
}
"#;
    let want = "tri 0 0 45\ncnt 0 c f\ndec ffffffffffffffff 4 7ffffffffffffffe\n\
                niche 8000000000000000 2 7fffffffffffffff\natleast1 1 1 7\n";
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("zeroidx", ir, c, opt), want, "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() && common::aarch64() {
        // The instructions of one function.
        let func = |name: &str| -> String {
            let (mach, elf) = (format!("<_{name}>:"), format!("<{name}>:"));
            let mut on = false;
            let mut out = String::new();
            for l in dis.lines() {
                if l.trim_end().ends_with(">:") {
                    on = l.contains(&mach) || l.contains(&elf);
                } else if on && l.contains('\t') {
                    out.push_str(l);
                    out.push('\n');
                }
            }
            out
        };
        for name in ["tri", "cnt"] {
            let f = func(name);
            // The test at the bottom of the loop compares; its copy at the
            // entry, against the zero index, does not.
            assert_eq!(f.matches("cmp\t").count(), 1, "{name}:\n{f}");
            assert_eq!(f.matches("cbz\t").count() + f.matches("cbnz\t").count(), 1, "{name}:\n{f}");
        }
        let f = func("dec");
        assert!(f.contains("subs\t") && !f.contains("adds\t") && !f.contains("#-0x1"), "dec:\n{f}");
        let f = func("niche");
        assert!(f.lines().any(|l| l.contains("eor\t") && l.contains("#0x8000000000000000")), "niche:\n{f}");
        assert!(!f.contains("#-0x8000000000000000"), "niche:\n{f}");
        let f = func("atleast1");
        assert!(f.lines().any(|l| l.contains("csinc\t") && l.contains("xzr")), "atleast1:\n{f}");
        assert!(!f.lines().any(|l| l.contains("mov\t") && l.contains("#0x1")), "atleast1:\n{f}");
    }
}

/// Bits read in place: through a right shift (`(a >> 62) & 1` is bit 62 of
/// `a`, unless the shift brings the bit in from above the type), masks as
/// `tst`, a shift shared by an addition and a subtraction, and bit tests
/// out of reach of `tbz` next to one in reach.
#[test]
fn bit_tests_masks_and_shared_shifts_compute_the_same_values() {
    require_cc!();
    let ir = r#"
func @bitv(i64) -> i64 export {
block0(a: i64):
  k = iconst.i64 62
  s = ushr a, k
  one = iconst.i64 1
  t = band s, one
  z = iconst.i64 0
  c = icmp ne t, z
  r = uext.i64 c
  return r
}
func @sbit(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, d: i64):
  k = iconst.i64 62
  s = sshr a, k
  four = iconst.i64 4
  t = band s, four
  z = iconst.i64 0
  c = icmp ne t, z
  brif c, block1, block2
block1:
  return b
block2:
  return d
}
func @sbit60(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, d: i64):
  k = iconst.i64 60
  s = sshr a, k
  four = iconst.i64 4
  t = band s, four
  z = iconst.i64 0
  c = icmp ne t, z
  brif c, block1, block2
block1:
  return b
block2:
  return d
}
func @tst(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, d: i64):
  m = iconst.i64 0xff0
  t = band a, m
  z = iconst.i64 0
  c = icmp eq t, z
  r = select c, b, d
  return r
}
func @tsttop(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, d: i64):
  m = iconst.i64 0x8000000000000000
  t = band a, m
  r = select t, b, d
  return r
}
func @tst32(i32, i64, i64) -> i64 export {
block0(a: i32, b: i64, d: i64):
  m = iconst.i32 0x30
  t = band a, m
  z = iconst.i32 0
  c = icmp ne t, z
  r = select c, b, d
  return r
}
func @shl3(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, d: i64):
  k = iconst.i64 3
  t = ishl a, k
  x = iadd b, t
  y = isub d, t
  r = bxor x, y
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
typedef unsigned long long u64;
u64 bitv(u64);
u64 sbit(u64, u64, u64);
u64 sbit60(u64, u64, u64);
u64 tst(u64, u64, u64);
u64 tsttop(u64, u64, u64);
u64 tst32(uint32_t, u64, u64);
u64 shl3(u64, u64, u64);
int main(void) {
  printf("bitv %llu %llu %llu\n", bitv(0x4000000000000000ull), bitv(0xbfffffffffffffffull), bitv(~0ull));
  printf("sbit %llu %llu %llu\n", sbit(~0ull, 1, 2), sbit(0x4000000000000000ull, 1, 2), sbit(0x8000000000000000ull, 1, 2));
  printf("sbit60 %llu %llu %llu\n", sbit60(0x4000000000000000ull, 1, 2), sbit60(0xbfffffffffffffffull, 1, 2), sbit60(0x7000000000000000ull, 1, 2));
  printf("tst %llu %llu\n", tst(0x100f, 1, 2), tst(0x10, 1, 2));
  printf("tsttop %llu %llu\n", tsttop(~0ull, 1, 2), tsttop(5, 1, 2));
  printf("tst32 %llu %llu %llu\n", tst32(0x10, 1, 2), tst32(0x40, 1, 2), tst32(0xffffffcfu, 1, 2));
  printf("shl3 %llx %llx\n", shl3(1, 10, 100), shl3(0x2000000000000001ull, 0, 0));
  return 0;
}
"#;
    // bitv: bit 62 of a. sbit: bit 2 of (a >> 62) arithmetic, the sign
    // bit copied there (-1 -> 1; 1 -> 2; -2 -> 1). sbit60: bit 62 of a.
    // shl3(1, 10, 100) = 18 ^ 92 = 0x4e; shl3(2^61 + 1, 0, 0): the shift
    // drops bit 61, 8 ^ -8 = -16.
    let want = "bitv 1 0 1\nsbit 1 2 1\nsbit60 1 2 1\ntst 1 2\ntsttop 1 2\ntst32 1 2 2\nshl3 4e fffffffffffffff0\n";
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("bittests", ir, c, opt), want, "{opt:?}");
    }

    // Bit 2 tested over ~48 KB (out of `tbz` reach), bit 3 next to its
    // target, bit 24 out of reach to a trap: only the far ones go long.
    let mut ir = String::from(
        "func @farnear(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  m4 = iconst.i64 4\n  t4 = band a, m4\n  z4 = iconst.i64 0\n  c4 = icmp ne t4, z4\n  brif c4, block5, block1\n\
         block1:\n  m8 = iconst.i64 8\n  t8 = band a, m8\n  z8 = iconst.i64 0\n  c8 = icmp ne t8, z8\n  brif c8, block2, block3\n\
         block2:\n  r2 = isub a, b\n  return r2\n\
         block3:\n  mt = iconst.i64 0x1000000\n  tt = band a, mt\n  zt = iconst.i64 0\n  ct = icmp ne tt, zt\n  brif ct, block6, block4\n\
         block4:\n  x0 = iadd a, b\n",
    );
    for k in 1..12_000 {
        ir += &format!("  x{k} = iadd x{}, a\n", k - 1);
    }
    ir += "  return x11999\nblock5:\n  r5 = iadd a, a\n  return r5\nblock6:\n  trap 1\n}\n";
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t farnear(int64_t, int64_t);
int main(void) {
  printf("%lld %lld %lld %lld\n", (long long)farnear(4, 1), (long long)farnear(8, 3), (long long)farnear(1, 2), (long long)farnear(3, 1));
  return 0;
}
"#;
    // 4: bit 2 -> 4 + 4. 8: bit 3 -> 8 - 3. 1, 2: 3 + 1 * 11999.
    // 3, 1: 4 + 3 * 11999.
    assert_eq!(common::run("farnear", &ir, c), "8 5 12002 36001\n");
}

/// Truncation can leave the whole input in the register. A shift by zero
/// (including a count equal to the width) can pass those bits on to a mask.
#[test]
fn narrow_logic_zero_extends_dirty_inputs() {
    require_cc!();
    use forge::OptLevel::{O0, O1, O2, O3};
    let mut ir = String::new();
    let mut c = String::from(
        "#include <stdint.h>
#include <assert.h>
int main(void) {
  uint64_t inputs[] = {0xfffff, 0x1234567887654321ULL, 0xffffffff00000000ULL, UINT64_MAX};
  for (unsigned i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
    uint64_t a = inputs[i];\n",
    );
    for bits in [8, 16, 32] {
        let shifted = format!("(uint{bits}_t)a >> 1");
        for (name, expr, want) in [
            ("mask", "band s, ones", "a"),
            ("swapped", "band ones, t", "a"),
            // Exhaust the bounded search for bits set in the register.
            ("nested", "band deep, ones", "a"),
            ("clear", "band s, zero", "0"),
            ("shift", "ushr x, zero", "a"),
            ("right", "ushr x, one", shifted.as_str()),
            ("or", "bor s, zero", "a"),
            ("xor", "bxor s, zero", "a"),
            ("set", "bor s, ones", "UINT64_MAX"),
            ("invert", "bxor s, ones", "~a"),
        ] {
            let f = format!("{name}{bits}");
            ir += &format!(
                "func @{f}(i64) -> i64 export {{
block0(a: i64):
  x = trunc.i{bits} a
  zero = iconst.i{bits} 0
  one = iconst.i{bits} 1
  ones = iconst.i{bits} -1
  width = iconst.i{bits} {bits}
  s = ushr x, zero
  t = ushr s, width
  s2 = ushr t, zero
  deep = ushr s2, zero
  w = {expr}
  u = uext.i64 w
  return u
}}
"
            );
            c += &format!("    uint64_t {f}(uint64_t);\n    assert({f}(a) == (uint{bits}_t)({want}));\n");
        }
    }
    c += "  }\n  return 0;\n}\n";
    for opt in [O0, O1, O2, O3] {
        assert_eq!(common::run_opt("narrow_logic", &ir, &c, opt), "", "{opt:?}");
    }
}
