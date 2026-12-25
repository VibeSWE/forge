//! Block layout of a decoder loop nested in another loop (the shape of
//! `str::split_whitespace` inside `str::split`): the same results with a
//! latch that carries values weighed twice by the fallthrough repairs and
//! with `FORGE_NO_LATCH_WEIGHT=1` (the test runs itself again in two child
//! processes, one with the variable removed and one with it set).

mod common;

use std::process::Command;

/// `words(p, n)`: splits the UTF-8 text `p[..n]` at whitespace (ASCII
/// space, `\t`..`\r`, U+0085, U+00A0, U+1680, U+2000..U+200A, U+3000)
/// and folds each word's end offset into a hash. The inner loop decodes
/// one character per turn and carries the position and the offset.
const IR: &str = r#"
func @words(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  jump block1(v2, v2)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v1
  brif v6, block2(v4, v4), block13(v5)
block2(v7: i64, v8: i64):
  v9 = icmp eq v7, v1
  brif v9, block12(v7, v8), block3
block3:
  v10 = iadd v0, v7
  v11 = load.i8 notrap v10
  v12 = iconst.i8 128
  v13 = icmp ult v11, v12
  brif v13, block4, block5
block4:
  v14 = uext.i32 v11
  v15 = iadd v7, v3
  jump block7(v14, v15)
block5:
  v16 = iconst.i8 31
  v17 = band v11, v16
  v18 = uext.i32 v17
  v19 = iconst.i32 6
  v20 = ishl v18, v19
  v21 = load.i8 notrap v10+1
  v22 = iconst.i8 63
  v23 = band v21, v22
  v24 = uext.i32 v23
  v25 = bor v20, v24
  v26 = iconst.i64 2
  v27 = iadd v7, v26
  v28 = iconst.i8 224
  v29 = icmp uge v11, v28
  brif v29, block6, block7(v25, v27)
block6:
  v30 = load.i8 notrap v10+2
  v31 = band v30, v22
  v32 = uext.i32 v31
  v33 = ishl v25, v19
  v34 = bor v33, v32
  v35 = iconst.i64 3
  v36 = iadd v7, v35
  jump block7(v34, v36)
block7(v37: i32, v38: i64):
  v39 = isub v38, v7
  v40 = iadd v8, v39
  v41 = iconst.i32 32
  v42 = icmp ule v37, v41
  brif v42, block8, block9
block8:
  v43 = uext.i64 v37
  v44 = iconst.i64 4294983168
  v45 = ushr v44, v43
  v46 = band v45, v3
  brif v46, block11(v38, v40), block9
block9:
  v47 = iconst.i32 132
  v48 = icmp ule v37, v47
  brif v48, block2(v38, v40), block10
block10:
  v49 = iconst.i32 8
  v50 = ushr v37, v49
  switch v50, block2(v38, v40) [0: block14, 22: block15, 32: block16, 48: block17]
block11(v54: i64, v55: i64):
  v56 = iconst.i64 31
  v57 = imul v5, v56
  v58 = iadd v57, v55
  jump block1(v54, v58)
block12(v59: i64, v60: i64):
  v61 = iconst.i64 31
  v62 = imul v5, v61
  v63 = iadd v62, v60
  jump block1(v59, v63)
block13(v64: i64):
  return v64
block14:
  v65 = iconst.i32 133
  v66 = icmp eq v37, v65
  v67 = iconst.i32 160
  v68 = icmp eq v37, v67
  v69 = bor v66, v68
  brif v69, block11(v38, v40), block2(v38, v40)
block15:
  v70 = iconst.i32 5760
  v71 = icmp eq v37, v70
  brif v71, block11(v38, v40), block2(v38, v40)
block16:
  v72 = iconst.i32 255
  v73 = band v37, v72
  v74 = iconst.i32 10
  v75 = icmp ule v73, v74
  brif v75, block11(v38, v40), block2(v38, v40)
block17:
  v76 = iconst.i32 12288
  v77 = icmp eq v37, v76
  brif v77, block11(v38, v40), block2(v38, v40)
}
"#;

const C: &str = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
int64_t words(const unsigned char *, int64_t);
static uint64_t model(const unsigned char *p, int64_t n) {
  int64_t pos = 0; uint64_t acc = 0;
  while (pos < n) {
    int64_t q = pos, off = pos;
    for (;;) {
      if (q == n) break;
      uint32_t c; int64_t q2;
      unsigned char b = p[q];
      if (b < 128) { c = b; q2 = q + 1; }
      else {
        c = ((uint32_t)(b & 31) << 6) | (p[q + 1] & 63); q2 = q + 2;
        if (b >= 224) { c = (c << 6) | (p[q + 2] & 63); q2 = q + 3; }
      }
      off += q2 - q; q = q2;
      if (c <= 32 && ((0x100003e00ull >> c) & 1)) break;
      if (c > 132) {
        uint32_t hi = c >> 8;
        if (hi == 0 && (c == 133 || c == 160)) break;
        if (hi == 22 && c == 5760) break;
        if (hi == 32 && (c & 255) <= 10) break;
        if (hi == 48 && c == 12288) break;
      }
    }
    acc = acc * 31u + (uint64_t)off; pos = q;
  }
  return acc;
}
int main(void) {
  static const char *texts[] = {
    "", " ", "a", "hello world", "  lead and trail  ", "tab\tnew\nline\r\vff\f",
    "0 \xc3\xa9l\xc3\xa9ment-0 0.00;1 \xc3\xa9l\xc3\xa9ment-1 0.14;",
    "nbsp\xc2\xa0nel\xc2\x85" "end", "\xe2\x82\xac \xe2\x82\xac\xe2\x82\xac x\xe2\x80\x83y\xe3\x80\x80z\xe1\x9a\x80w\xe2\x80\x8bv",
    "\xc3\xa9", "!!! ~~~ \x7f\x7f",
  };
  static unsigned char big[4096];
  int ok = 1; uint64_t sum = 0;
  for (unsigned i = 0; i < sizeof texts / sizeof *texts; i++) {
    int64_t n = (int64_t)strlen(texts[i]);
    int64_t got = words((const unsigned char *)texts[i], n);
    uint64_t want = model((const unsigned char *)texts[i], n);
    ok &= (uint64_t)got == want; sum = sum * 1000003u + (uint64_t)got;
  }
  int64_t n = 0;
  for (int i = 0; n + 32 < (int64_t)sizeof big; i++)
    n += snprintf((char *)big + n, sizeof big - n, "%d \xc3\xa9l\xc3\xa9ment-%d %d.%02d;", i, i % 97, i / 7, i % 100);
  int64_t got = words(big, n);
  ok &= (uint64_t)got == model(big, n); sum = sum * 1000003u + (uint64_t)got;
  printf("%llx %d\n", (unsigned long long)sum, ok);
  return 0;
}
"#;

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
}

/// The results and code of both opt levels, compiled in this process.
fn report() -> String {
    let mut report = String::new();
    for opt in [forge::OptLevel::O2, forge::OptLevel::O3] {
        let out = common::run_opt("latch_layout", IR, C, opt);
        assert!(out.ends_with(" 1\n"), "{opt:?}: {out}");
        let code = fnv(&common::compile_ir(IR, opt));
        report.push_str(&format!("{opt:?} {out}{opt:?} code {code:x}\n"));
    }
    report
}

/// Runs this test again in a fresh process with the weight on or off,
/// whatever `FORGE_NO_LATCH_WEIGHT` the parent has, and returns its report.
fn child_report(on: bool) -> String {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "same_results_with_and_without_the_latch_weight", "--nocapture", "--test-threads=1"])
        .env("FORGE_LATCH_WEIGHT_CHILD", if on { "on" } else { "off" });
    if on {
        cmd.env_remove("FORGE_NO_LATCH_WEIGHT");
    } else {
        cmd.env("FORGE_NO_LATCH_WEIGHT", "1");
    }
    let child = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(child.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&child.stderr));
    let report = stdout.split("<<").nth(1).and_then(|s| s.split(">>").next()).expect("child report");
    report.to_owned()
}

#[test]
fn same_results_with_and_without_the_latch_weight() {
    require_cc!();
    if let Ok(mode) = std::env::var("FORGE_LATCH_WEIGHT_CHILD") {
        assert!(matches!(mode.as_str(), "on" | "off"), "FORGE_LATCH_WEIGHT_CHILD={mode}");
        println!("<<{}>>", report());
        return;
    }
    let (on, off) = (child_report(true), child_report(false));
    let results = |r: &str| r.lines().filter(|l| !l.contains(" code ")).map(str::to_owned).collect::<Vec<_>>();
    // The code may be the same: the ext-TSP order scores this loop alike with
    // both weights. `layout.rs` tests what the weight does to a layout.
    assert_eq!(results(&on), results(&off));
}
