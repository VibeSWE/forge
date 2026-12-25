//! Sums of absolute byte differences on AArch64: `uabd` everywhere, and a
//! second loop on `udot` only where the target has DotProd, at O3.

mod common;

use object::{Object, ObjectSection, SectionKind};

/// `a.iter().zip(b).fold(init, |s, (x, y)| s + x.abs_diff(*y) as u64)` as rustc lowers it.
const SAD: &str = r#"
func @kernel(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64, init: i64):
  zero = iconst.i64 0
  jump block1(zero, init)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  pa = iadd a, i
  pb = iadd b, i
  x = load.i8 notrap pa
  y = load.i8 notrap pb
  wx = uext.i32 x
  wy = uext.i32 y
  d = isub wx, wy
  z = iconst.i32 0
  below = icmp slt d, z
  neg = ineg.i32 d
  mag = select below, neg, d
  byte = trunc.i8 mag
  wide = uext.i64 byte
  sum = iadd acc, wide
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next, sum)
block3:
  return acc
}
"#;

/// How many `uabd.16b` and `udot.4s` the code of [`SAD`] has.
fn uabd_udot(triple: &str, opt_level: forge::OptLevel) -> (usize, usize) {
    let m = forge::ir::parse::parse_module(SAD).unwrap();
    let opts = forge::CompileOptions { triple: triple.into(), opt_level, verify: true, threads: 1, ..Default::default() };
    let obj = forge::compile_module(m, &opts).unwrap_or_else(|e| panic!("{triple}: {e}"));
    let file = object::File::parse(&*obj).unwrap();
    let text: Vec<u8> = file.sections().filter(|s| s.kind() == SectionKind::Text).flat_map(|s| s.data().unwrap().to_vec()).collect();
    let count = |op: u32| text.as_chunks::<4>().0.iter().filter(|&&w| u32::from_le_bytes(w) & 0xffe0_fc00 == op).count();
    (count(0x6e20_7400), count(0x6e80_9400))
}

#[test]
fn only_dot_product_targets_get_the_udot_loops() {
    use forge::OptLevel::{O2, O3};
    // Apple Silicon has DotProd; Linux and iOS devices start at Armv8.0.
    let (uabd, udot) = uabd_udot("aarch64-apple-darwin", O3);
    assert_eq!(udot, 5, "four parts, then one vector at a time");
    for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-ios"] {
        let (plain, none) = uabd_udot(triple, O3);
        assert_eq!(none, 0, "{triple}");
        assert!(plain > 0, "{triple}");
        assert_eq!(uabd, plain + udot, "{triple}: the ordinary loop, and nothing else");
    }
    // O2 does not interleave by four, and keeps the one vector loop.
    let (uabd, udot) = uabd_udot("aarch64-apple-darwin", O2);
    assert!(uabd > 0 && udot == 0, "{uabd} {udot}");
}

const DRIVER: &str = r#"
#include <stdio.h>
#include <string.h>
unsigned long long kernel(const unsigned char *a, const unsigned char *b, long long n, unsigned long long init);
static unsigned char a[70000], b[70000];
static const long long ns[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 143, 144, 191, 192, 255, 256, 1023, 4096, 65535, 65536, 65537, 69000};
static int check(void) {
  for (unsigned k = 0; k < sizeof ns / sizeof *ns; k++)
    for (int off = 0; off < 16; off++)
      for (int seed = 0; seed < 2; seed++) {
        unsigned long long init = seed ? ~0ull - 7 : 5, want = init;
        for (long long i = 0; i < ns[k]; i++) want += a[off + i] > b[i] ? a[off + i] - b[i] : b[i] - a[off + i];
        unsigned long long got = kernel(a + off, b, ns[k], init);
        if (got != want) { printf("n=%lld off=%d: %llu, not %llu\n", ns[k], off, got, want); return 1; }
      }
  return 0;
}
int main(void) {
  for (unsigned k = 0; k < sizeof a; k++) { a[k] = (unsigned char)(k * 71 + (k >> 8)); b[k] = (unsigned char)(255 - k * 19); }
  if (check()) return 0;
  // The largest sums: every difference is 255.
  memset(a, 255, sizeof a);
  memset(b, 0, sizeof b);
  if (check()) return 0;
  printf("ok\n");
  return 0;
}
"#;

#[test]
fn sums_match_a_scalar_loop_around_every_bound() {
    require_cc!();
    if !common::native() {
        return;
    }
    for level in [forge::OptLevel::O2, forge::OptLevel::O3] {
        let driver = common::build_driver(&format!("bounded_sad_{level:?}"), SAD, DRIVER, level, "c");
        assert_eq!(driver.run(&[]), "ok\n", "{level:?}");
    }
}
