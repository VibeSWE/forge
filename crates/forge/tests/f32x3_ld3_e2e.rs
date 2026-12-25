//! Full-pipeline AArch64 `ld3.4s` selection for fully-used `[[f32; 3]]` maps,
//! plus native guard-page/tail execution.

mod common;

use forge_aarch64::abi::Platform;
use forge_aarch64::inst::{LoadOp, MInst};
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;
use forge_opt::{InlinePolicy, OptLevel, optimize_module_hooked_for_target};

const MAP3_SRC: &str = r#"
func @kernel(i64, i64, i64, i64) export {
block0(dst: i64, src: i64, n: i64, dummy: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  twelve = iconst.i64 12
  four = iconst.i64 4
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = imul i, twelve
  p = iadd src, off
  f0 = load.f32 notrap aligned p
  f1 = load.f32 notrap aligned p+4
  f2 = load.f32 notrap aligned p+8
  a = fmul f0, f1
  r = fadd a, f2
  doff = imul i, four
  q = iadd dst, doff
  store notrap aligned r, q
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
"#;

fn lower_optimized(src: &str, target: &str, platform: Platform, level: OptLevel) -> Vec<MInst> {
    let mut m = parse_module(src).unwrap();
    optimize_module_hooked_for_target(&mut m, level, None, target, InlinePolicy::Default);
    verify_module(&m).unwrap();
    let id = m.decls.func_by_name("kernel").unwrap();
    let f = m.body(id).unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    c.insts
}

fn ld3_count(insts: &[MInst]) -> usize {
    insts.iter().filter(|i| matches!(i, MInst::VecLdSt { word: 0x4c40_4800, .. })).count()
}

fn generic_shuffle_ops(insts: &[MInst]) -> usize {
    insts
        .iter()
        .filter(|i| {
            matches!(
                i,
                MInst::VecTbl2 { .. }
                    | MInst::VecExt { .. }
                    | MInst::VecInsElem { .. }
                    | MInst::VecRR { .. }
                    | MInst::VecRRR {
                        op: forge_aarch64::inst::VecOp3::Tbl
                            | forge_aarch64::inst::VecOp3::Zip1
                            | forge_aarch64::inst::VecOp3::Zip2
                            | forge_aarch64::inst::VecOp3::Uzp1
                            | forge_aarch64::inst::VecOp3::Uzp2
                            | forge_aarch64::inst::VecOp3::Trn1
                            | forge_aarch64::inst::VecOp3::Trn2,
                        ..
                    }
            )
        })
        .count()
}

#[test]
fn full_pipeline_selects_ld3_for_fully_used_f32x3_on_aarch64() {
    for (target, platform) in [
        ("aarch64-unknown-linux-gnu", Platform::Linux),
        ("aarch64-apple-darwin", Platform::Darwin),
        ("aarch64-pc-windows-msvc", Platform::Windows),
    ] {
        for level in [OptLevel::O2, OptLevel::O3] {
            let noalias = MAP3_SRC.replace("block0(", "  noalias_args 0 1\nblock0(");
            for src in [MAP3_SRC, &noalias] {
                let insts = lower_optimized(src, target, platform, level);
                assert!(ld3_count(&insts) >= 1, "{target} {level:?} expected ld3 parts:\n{insts:?}");
                assert_eq!(generic_shuffle_ops(&insts), 0, "{target} {level:?} kept generic shuffles:\n{insts:?}");
            }
        }
    }
}

#[test]
fn full_pipeline_combines_fully_used_f32x4_products_pairwise_on_aarch64() {
    // Four fields: the rows stay plain loads; uzp1/uzp2, two fmul and one
    // faddp per four records replace the eight-shuffle transpose, and no
    // LD4 is used for arithmetic at O2/O3.
    let map4 = MAP3_SRC.replace("iconst.i64 12", "iconst.i64 16").replace(
        "  r = fadd a, f2",
        "  f3 = load.f32 notrap aligned p+12\n  b = fmul f2, f3\n  r = fadd a, b",
    );
    for (target, platform) in [
        ("aarch64-unknown-linux-gnu", Platform::Linux),
        ("aarch64-apple-darwin", Platform::Darwin),
        ("aarch64-pc-windows-msvc", Platform::Windows),
    ] {
        for level in [OptLevel::O2, OptLevel::O3] {
            let insts = lower_optimized(&map4, target, platform, level);
            let op = |op| insts.iter().filter(|i| matches!(i, MInst::VecRRR { op: o, .. } if *o == op)).count();
            use forge_aarch64::inst::VecOp3::*;
            assert!(!insts.iter().any(|i| matches!(i, MInst::VecLdSt { .. })), "{target} {level:?}: {insts:?}");
            assert_eq!((op(Zip1), op(Zip2), op(Tbl)), (0, 0, 0), "{target} {level:?}: {insts:?}");
            assert!(op(Faddp) >= 1 && op(Uzp1) == 2 * op(Faddp) && op(Uzp2) == 2 * op(Faddp), "{target} {level:?}: {insts:?}");
        }
    }
}

#[test]
fn other_record_shapes_keep_their_shuffles() {
    let one = MAP3_SRC.replace("fmul f0, f1", "fmul f0, f0").replace("fadd a, f2", "fadd a, f0");
    let four = MAP3_SRC.replace("iconst.i64 12", "iconst.i64 16");
    let double = MAP3_SRC.replace("f32", "f64").replace("i64 12", "i64 24").replace("i64 4", "i64 8")
        .replace("p+8", "p+16").replace("p+4", "p+8");
    for src in [one, four, double] {
        let insts = lower_optimized(&src, "aarch64-apple-darwin", Platform::Darwin, OptLevel::O3);
        assert_eq!(ld3_count(&insts), 0, "{src}");
        assert!(insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::Q128, .. } | MInst::LoadPair { op: LoadOp::Q128, .. })), "{src}");
        assert!(generic_shuffle_ops(&insts) > 0, "{src}");
    }
}

const DRIVER: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

void kernel(float *dst, const float *src, long long n, long long dummy);
static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float recval(long long r, int f) { return (float)(((r * 37 + (long long)f * 11 + 1) % 97) - 48) * 0.5f; }
static void putf(unsigned char *p, long long r, int f, float v) { memcpy(p + 12 * r + 4 * f, &v, 4); }

int main(void) {
  long pg = sysconf(_SC_PAGESIZE);
  if (pg <= 0) return 2;
  size_t len = 4 * (size_t)pg;
  unsigned char *mem = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) return 3;
  if (mprotect(mem + 3 * (size_t)pg, (size_t)pg, PROT_NONE) != 0) return 4;
  for (long long n = 0; n <= 257; n++) {
    memset(mem, 0x5A, 3 * (size_t)pg);
    float *dst = (float *)(mem + 64 + 4 * (n % 4));
    unsigned char *src = mem + 3 * (size_t)pg - (size_t)12 * (size_t)n;
    for (long long r = 0; r < n; r++)
      for (int f = 0; f < 3; f++) putf(src, r, f, recval(r, f));
    memset((unsigned char *)dst + 4 * (size_t)n, 0xA5, 64);
    kernel(dst, (const float *)src, n, 0);
    for (long long r = 0; r < n; r++) {
      volatile float p = recval(r, 0) * recval(r, 1);
      volatile float want = p + recval(r, 2);
      float got;
      memcpy(&got, (unsigned char *)dst + 4 * (size_t)r, 4);
      if (fbits(got) != fbits(want)) return 5;
    }
    for (int k = 0; k < 64; k++) {
      unsigned char *c = (unsigned char *)dst + 4 * (size_t)n + k;
      if (*c != 0xA5 || ((unsigned char *)dst)[-1-k] != 0x5A) return 6;
    }
  }
  munmap(mem, len);
  // No noalias annotation: stores into future records must be observed
  // by the next scalar iterations, even when n covers a full vector part.
  for (int d = -1; d <= 12; d++) {
    float buf[80], ref[80];
    for (int i = 0; i < 80; i++) ref[i] = buf[i] = (float)(i + 1) / 128;
    for (int i = 0; i < 17; i++) {
      volatile float product = ref[4+3*i] * ref[5+3*i];
      ref[4+d+i] = product + ref[6+3*i];
    }
    kernel(buf + 4 + d, buf + 4, 17, 0);
    if (memcmp(buf, ref, sizeof buf)) return 7;
  }
  printf("ok\n");
  return 0;
}
"#;

#[test]
fn ld3_f32x3_map_runs_on_guard_pages_and_tails() {
    require_cc!();
    if !common::native() || !common::aarch64() || !cfg!(unix) {
        eprintln!("skipping native AArch64 ld3 execution");
        return;
    }
    let driver = common::build_driver("f32x3_ld3", MAP3_SRC, DRIVER, forge::OptLevel::O3, "c");
    assert_eq!(driver.run(&[]), "ok\n");
}
