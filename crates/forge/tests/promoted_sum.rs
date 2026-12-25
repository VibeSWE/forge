//! An accumulator stored through a pointer becomes a SIMD reduction only
//! after the loop's stores have moved to the nonempty exit.

mod common;

use forge::OptLevel;
use object::{Object, ObjectSection, SectionKind};

const SUM: &str = r#"
func @sum(i64, i64, i64, i32) export {
  noalias_args 0 2
block0(src: i64, n: i64, dst: i64, k: i32):
  store k, dst
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p = iadd src, i
  x = load.i8 p
  w = uext.i32 x
  old = load.i32 dst
  sum = iadd old, w
  store sum, dst
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;

#[test]
fn promoted_sum_emits_packed_byte_sums() {
    for triple in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
        let opts = forge::CompileOptions { triple: triple.into(), opt_level: OptLevel::O3, verify: true, threads: 1, ..Default::default() };
        let obj = common::compile_ir_with(SUM, &opts);
        let file = object::File::parse(&*obj).unwrap();
        let text = file.sections().find(|s| s.kind() == SectionKind::Text && s.size() != 0).unwrap().data().unwrap();
        if triple.starts_with("aarch64") {
            // UDOT.4S on Apple Silicon.
            assert!(text.as_chunks::<4>().0.iter().any(|&w| u32::from_le_bytes(w) & 0xffe0_fc00 == 0x6e80_9400), "{text:02x?}");
        } else {
            // PSADBW against zero on baseline SSE2.
            assert!(text.windows(2).any(|w| w == [0x0f, 0xf6]), "{text:02x?}");
        }
    }
}

const DRIVER: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
void sum(const uint8_t *, size_t, uint32_t *, uint32_t);
void signed_sum(const uint8_t *, size_t, uint32_t *, uint32_t);
void volatile_sum(const uint8_t *, size_t, uint32_t *, uint32_t);
void atomic_sum(const uint8_t *, size_t, uint32_t *, uint32_t);
void alias_sum(const uint8_t *, size_t, uint32_t *, uint32_t);
void early_sum(const uint8_t *, size_t, uint32_t *, uint32_t);
void float_sum(const float *, size_t, float *, float);

int main(void) {
  const size_t lengths[] = {0, 1, 7, 15, 16, 17, 31, 32, 63, 64, 127, 128, 129, 4095, 4096};
  uint8_t bytes[4097];
  float values[4096];
  const float terms[] = {0x1p25f, 1.f, -0x1p25f, -0.5f};
  for (size_t i = 0; i < 4096; ++i) {
    bytes[i + 1] = (uint8_t)(i * 73 + 129);
    values[i] = terms[i % 4];
  }
  for (size_t j = 0; j < sizeof lengths / sizeof *lengths; ++j) {
    size_t n = lengths[j];
    const uint8_t *p = n ? bytes + 1 : NULL;
    uint32_t seed = UINT32_MAX - 7, u = seed, s = seed, early = seed, got = 0;
    volatile float ordered = -0.f;
    float result;
    for (size_t i = 0; i < n; ++i) {
      u += p[i];
      s += (int8_t)p[i];
      ordered += values[i];
    }
    for (size_t i = 0; i < n; ++i) {
      early += p[i];
      if (p[i] == 255) break;
    }
    sum(p, n, &got, seed);
    if (got != u) return 1;
    got = 0;
    volatile_sum(p, n, &got, seed);
    if (got != u) return 2;
    got = 0;
    atomic_sum(p, n, &got, seed);
    if (got != u) return 3;
    got = 0;
    signed_sum(p, n, &got, seed);
    if (got != s) return 4;
    got = 0;
    early_sum(p, n, &got, seed);
    if (got != early) return 5;
    float_sum(values, n, &result, -0.f);
    float expected = ordered;
    if (memcmp(&expected, &result, sizeof result)) return 6;
  }
  // An overlapping destination changes the bytes later iterations read.
  uint32_t a[64], b[64];
  for (size_t off = 0; off < 64; ++off) {
    memcpy(a, bytes + 1, sizeof a);
    memcpy(b, a, sizeof b);
    a[off] = 123;
    for (size_t i = 0; i < sizeof a; ++i) a[off] += ((uint8_t *)a)[i];
    alias_sum((uint8_t *)b, sizeof b, &b[off], 123);
    if (memcmp(a, b, sizeof a)) return 7;
  }
  puts("ok");
  return 0;
}
"#;

#[test]
fn promoted_sum_matches_ordered_scalar_loops() {
    require_cc!();
    let signed = SUM.replace("@sum", "@signed_sum").replace("uext", "sext");
    let alias = SUM.replace("@sum", "@alias_sum").replace("noalias_args 0 2", "");
    let volatile = SUM.replace("@sum", "@volatile_sum").replace("load.i32 dst", "load.i32 volatile dst").replace("store sum", "store volatile sum");
    let atomic = SUM.replace("@sum", "@atomic_sum").replace("load.i32 dst", "atomic_load.i32 relaxed dst").replace("store sum", "atomic_store relaxed sum");
    let early = SUM.replace("@sum", "@early_sum").replace(
        "  one =",
        "  stop = iconst.i8 255\n  hit = icmp eq x, stop\n  brif hit, block3, block4\nblock4:\n  one =",
    );
    let float = SUM.replace("@sum", "@float_sum")
        .replace("i32", "f32")
        .replace("  p = iadd src, i\n  x = load.i8 p\n  w = uext.f32 x", "  sh = iconst.i64 2\n  off = ishl i, sh\n  p = iadd src, off\n  w = load.f32 p")
        .replace("iadd old", "fadd old");
    let ir = format!("{SUM}{signed}{alias}{volatile}{atomic}{early}{float}");
    for level in [OptLevel::O2, OptLevel::O3] {
        assert_eq!(common::run_opt("promoted_sum", &ir, DRIVER, level), "ok\n", "{level:?}");
    }
}
