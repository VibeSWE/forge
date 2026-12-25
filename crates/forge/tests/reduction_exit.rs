//! A narrow reduction is used directly on the nonempty path. The vector
//! loop can bypass the scalar tail, but both must run the same extension.

mod common;

use forge::OptLevel;
use object::{Object, ObjectSection, SectionKind};

const COUNT: &str = r#"
func @count(i64, i64, i32) -> i64 export {
block0(src: i64, n: i64, threshold: i32):
  zero = iconst.i64 0
  init = iconst.i32 0
  empty = icmp eq n, zero
  brif empty, block3(zero), block1(zero, init)
block1(i: i64, acc: i32):
  shift = iconst.i64 2
  offset = ishl i, shift
  p = iadd src, offset
  x = load.i32 p
  hit = icmp ugt x, threshold
  bit = uext.i32 hit
  sum = iadd acc, bit
  one = iconst.i64 1
  next = iadd i, one
  go = icmp ult next, n
  brif go, block1(next, sum), block2
block2:
  wide = uext.i64 sum
  jump block3(wide)
block3(result: i64):
  return result
}
"#;

#[test]
fn threshold_count_emits_packed_comparisons() {
    for triple in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
        let opts = forge::CompileOptions { triple: triple.into(), opt_level: OptLevel::O3, verify: true, threads: 1, ..Default::default() };
        let obj = common::compile_ir_with(COUNT, &opts);
        let file = object::File::parse(&*obj).unwrap();
        let text = file.sections().find(|s| s.kind() == SectionKind::Text && s.size() != 0).unwrap().data().unwrap();
        if triple.starts_with("aarch64") {
            // CMHI.4S
            assert!(text.as_chunks::<4>().0.iter().any(|&w| u32::from_le_bytes(w) & 0xffe0_fc00 == 0x6ea0_3400), "{text:02x?}");
        } else {
            // PCMPGTD after flipping the sign bits.
            assert!(text.windows(3).any(|w| w == [0x66, 0x0f, 0x66]), "{text:02x?}");
        }
    }
}

const DRIVER: &str = r#"
#include <stdint.h>
#include <stdio.h>
uint64_t count(const uint32_t *, size_t, uint32_t);
uint64_t sum_u(const uint32_t *, size_t, uint32_t);
uint64_t sum_s(const uint32_t *, size_t, uint32_t);
uint64_t previous(const uint32_t *, size_t, uint32_t);
uint64_t rotate(const uint32_t *, size_t, uint32_t);
uint64_t early(const uint32_t *, size_t, uint32_t);

int main(void) {
  const size_t lengths[] = {255, 256, 257, 4096};
  const uint32_t values[] = {0, 1, INT32_MIN, INT32_MAX, UINT32_MAX};
  uint32_t data[4096];
  for (size_t j = 0; j < sizeof values / sizeof *values; ++j) {
    uint32_t k = values[j];
    for (size_t i = 0; i < 4096; ++i)
      data[i] = i % 7 < 5 ? values[(i % 7 + j) % 5] : (uint32_t)i * 2654435761u;
    for (size_t t = 0; t < 66 + sizeof lengths / sizeof *lengths; ++t) {
      size_t n = t < 66 ? t : lengths[t - 66];
      const uint32_t *p = n ? data : NULL;
      uint32_t hits = 0, sum = n ? k : 0, prev = 0, rot = sum, prefix = sum;
      for (size_t i = 0; i < n; ++i) {
        hits += p[i] > k;
        prev = sum;
        sum += p[i];
        rot = ((rot << 1) | (rot >> 31)) + p[i];
      }
      for (size_t i = 0; i < n; ++i) {
        prefix += p[i];
        if (p[i] == 0) break;
      }
      if (count(p, n, k) != hits) return 1;
      if (sum_u(p, n, k) != sum) return 2;
      if (sum_s(p, n, k) != (uint64_t)(int64_t)(int32_t)sum) return 3;
      if (previous(p, n, k) != prev) return 4;
      if (rotate(p, n, k) != rot) return 5;
      if (early(p, n, k) != prefix) return 6;
    }
  }
  puts("ok");
  return 0;
}
"#;

#[test]
fn reduction_exits_match_wrapping_scalar_results() {
    require_cc!();
    let sum = COUNT.replace("@count", "@sum_u")
        .replace("block1(zero, init)", "block1(zero, threshold)")
        .replace("  hit = icmp ugt x, threshold\n  bit = uext.i32 hit\n  sum = iadd acc, bit", "  sum = iadd acc, x");
    let signed = sum.replace("@sum_u", "@sum_s").replace("uext.i64", "sext.i64");
    let previous = sum.replace("@sum_u", "@previous").replace("uext.i64 sum", "uext.i64 acc");
    let rotate = sum.replace("@sum_u", "@rotate").replace("sum = iadd acc, x",
        "step = iconst.i32 1\n  rotated = rotl acc, step\n  sum = iadd rotated, x");
    let early = sum.replace("@sum_u", "@early").replace("go = icmp ult next, n",
        "more = icmp ult next, n\n  nonzero = icmp ne x, init\n  go = band more, nonzero");
    let ir = format!("{COUNT}{sum}{signed}{previous}{rotate}{early}");
    for level in [OptLevel::O2, OptLevel::O3] {
        assert_eq!(common::run_opt("reduction_exit", &ir, DRIVER, level), "ok\n", "{level:?}");
    }
}
