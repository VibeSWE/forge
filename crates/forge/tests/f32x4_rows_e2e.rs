//! Full-pipeline AArch64 lowering of fully used four-field 32-bit records:
//! pairwise arithmetic on the row loads for common consumers, LD4.4S only
//! when optimizing for size, and native execution checked bit for bit
//! against scalar C on guard pages, tails, overlapping buffers and special
//! values.

mod common;

use forge_aarch64::abi::Platform;
use forge_aarch64::inst::{LoadOp, MInst, VecOp3};
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;
use forge_opt::{InlinePolicy, OptLevel, optimize_module_hooked_for_target};

/// `void name(T *dst, const T *src, i64 n, i64)`: `dst[i] = body(src[4i..4i+4])`.
fn map4(name: &str, ty: &str, body: &str) -> String {
    format!(
        r#"
func @{name}(i64, i64, i64, i64) export {{
block0(dst: i64, src: i64, n: i64, dummy: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  sixteen = iconst.i64 16
  four = iconst.i64 4
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = imul i, sixteen
  p = iadd src, off
  f0 = load.{ty} notrap aligned p
  f1 = load.{ty} notrap aligned p+4
  f2 = load.{ty} notrap aligned p+8
  f3 = load.{ty} notrap aligned p+12
{body}
  doff = imul i, four
  q = iadd dst, doff
  store notrap aligned r, q
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}}
"#
    )
}

const SPLIT: &str = r#"
func @split(i64, i64, i64, i64, i64, i64) export {
  noalias_args 0 1 2 3 4
block0(dx: i64, dy: i64, dz: i64, dw: i64, src: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  sixteen = iconst.i64 16
  four = iconst.i64 4
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = imul i, sixteen
  p = iadd src, off
  f0 = load.f32 notrap aligned p
  f1 = load.f32 notrap aligned p+4
  f2 = load.f32 notrap aligned p+8
  f3 = load.f32 notrap aligned p+12
  doff = imul i, four
  qx = iadd dx, doff
  qy = iadd dy, doff
  qz = iadd dz, doff
  qw = iadd dw, doff
  store notrap aligned f0, qx
  store notrap aligned f1, qy
  store notrap aligned f2, qz
  store notrap aligned f3, qw
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
"#;

const FMAP: &str = "  a = fmul f0, f1\n  b = fmul f2, f3\n  r = fadd a, b";
const FSUB: &str = "  a = fmul f0, f1\n  b = fmul f2, f3\n  r = fsub a, b";
const FSUM: &str = "  a = fadd f0, f1\n  b = fadd a, f2\n  r = fadd b, f3";
const FPAIRS: &str = "  a = fadd f0, f1\n  b = fadd f2, f3\n  r = fadd a, b";
const FPROD: &str = "  a = fmul f0, f1\n  b = fmul a, f2\n  r = fmul b, f3";
const UMAP: &str = "  a = imul f0, f1\n  b = imul f2, f3\n  r = iadd a, b";
const USUM: &str = "  a = iadd f0, f1\n  b = iadd a, f2\n  r = iadd b, f3";

fn kernels() -> String {
    [
        map4("fmap", "f32", FMAP),
        map4("fsub", "f32", FSUB),
        map4("fsum", "f32", FSUM),
        map4("fpairs", "f32", FPAIRS),
        map4("fprod", "f32", FPROD),
        map4("umap", "i32", UMAP),
        map4("usum", "i32", USUM),
        SPLIT.to_string(),
    ]
    .concat()
}

fn lower_optimized(src: &str, name: &str, target: &str, platform: Platform, level: OptLevel) -> Vec<MInst> {
    let mut m = parse_module(src).unwrap();
    optimize_module_hooked_for_target(&mut m, level, None, target, InlinePolicy::Default);
    verify_module(&m).unwrap();
    let id = m.decls.func_by_name(name).unwrap();
    let f = m.body(id).unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    c.insts
}

fn count(insts: &[MInst], op: VecOp3) -> usize {
    insts.iter().filter(|i| matches!(i, MInst::VecRRR { op: o, .. } if *o == op)).count()
}

fn ld4(insts: &[MInst]) -> usize {
    insts.iter().filter(|i| matches!(i, MInst::VecLdSt { word: 0x4c40_0800, .. })).count()
}

fn q_loads(insts: &[MInst]) -> usize {
    insts
        .iter()
        .map(|i| match i {
            MInst::Load { op: LoadOp::Q128, .. } => 1,
            MInst::LoadPair { op: LoadOp::Q128, .. } => 2,
            _ => 0,
        })
        .sum()
}

const TARGETS: [(&str, Platform); 3] = [
    ("aarch64-unknown-linux-gnu", Platform::Linux),
    ("aarch64-apple-darwin", Platform::Darwin),
    ("aarch64-pc-windows-msvc", Platform::Windows),
];

#[test]
fn full_pipeline_lowers_four_field_consumers_pairwise() {
    let src = kernels();
    for (target, platform) in TARGETS {
        for level in [OptLevel::O2, OptLevel::O3] {
            let what = |k: &str| format!("{k} {target} {level:?}");
            for k in ["fmap", "fsub", "fsum", "fpairs", "umap", "usum"] {
                let insts = lower_optimized(&src, k, target, platform, level);
                assert_eq!(ld4(&insts), 0, "{}: {insts:?}", what(k));
                assert_eq!(count(&insts, VecOp3::Zip1) + count(&insts, VecOp3::Zip2), 0, "{}: {insts:?}", what(k));
                // Each four-record group keeps its four row loads (a
                // vectorized scalar tail may add one more).
                let groups = q_loads(&insts) / 4;
                assert!(groups >= 1, "{}: {insts:?}", what(k));
                let (uzp, pairwise) = (count(&insts, VecOp3::Uzp1) + count(&insts, VecOp3::Uzp2), count(&insts, VecOp3::Faddp) + count(&insts, VecOp3::Addp));
                let want = match k {
                    "fmap" | "umap" => (4, 1),
                    "fsub" => (6, 0),
                    "fsum" => (6, 1),
                    "fpairs" | "usum" => (0, 3),
                    _ => unreachable!(),
                };
                assert_eq!((uzp, pairwise), (want.0 * groups, want.1 * groups), "{}: {insts:?}", what(k));
            }
            // A plain split and a product chain keep the generic shuffles:
            // no faster form exists, and LD4 is slower.
            for k in ["split", "fprod"] {
                let insts = lower_optimized(&src, k, target, platform, level);
                assert_eq!(ld4(&insts), 0, "{}: {insts:?}", what(k));
                assert!(count(&insts, VecOp3::Zip1) + count(&insts, VecOp3::Zip2) >= 8, "{}: {insts:?}", what(k));
            }
        }
    }
}

/// Size-optimized loops over groups of four records with the shuffles
/// already explicit (portable SIMD): the vectorizer leaves scalar loops
/// alone at -Os. `os_split` stores each field, `os_fmap` stores
/// `x * y + z * w`.
fn size_kernels() -> String {
    let lanes = |l: [u8; 4]| (0..16).map(|b| (4 * l[b / 4] + (b % 4) as u8).to_string()).collect::<Vec<_>>().join(", ");
    let mut fields = String::new();
    for k in 0..4 {
        fields.push_str(&format!("  l{k} = load.v128 notrap p+{}\n", 16 * k));
    }
    for (j, pick) in [[0, 4, 1, 5], [2, 6, 3, 7]].into_iter().enumerate() {
        fields.push_str(&format!("  lo{j} = shuffle l0, l1, [{}]\n  hi{j} = shuffle l2, l3, [{}]\n", lanes(pick), lanes(pick)));
    }
    for k in 0..4 {
        let pick = if k % 2 == 0 { [0, 1, 4, 5] } else { [2, 3, 6, 7] };
        fields.push_str(&format!("  o{k} = shuffle lo{}, hi{}, [{}]\n", k / 2, k / 2, lanes(pick)));
    }
    let func = |name: &str, params: &str, args: &str, body: &str| {
        format!(
            "func @{name}({params}i64, i64) export {{\n  opt_size s\nblock0({args}src: i64, n: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  c64 = iconst.i64 64\n  c16 = iconst.i64 16\n  jump block1(z)\nblock1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  off = imul i, c64\n  p = iadd src, off\n{fields}  doff = imul i, c16\n{body}  ni = iadd i, one\n  jump block1(ni)\nblock3:\n  return\n}}\n"
        )
    };
    let mut split = String::new();
    for (k, d) in ["dx", "dy", "dz", "dw"].into_iter().enumerate() {
        split.push_str(&format!("  q{k} = iadd {d}, doff\n  store notrap o{k}, q{k}\n"));
    }
    let fmap = "  a = vfmul.f32x4 o0, o1\n  b = vfmul.f32x4 o2, o3\n  r = vfadd.f32x4 a, b\n  q = iadd dst, doff\n  store notrap r, q\n";
    func("os_split", "i64, i64, i64, i64, ", "dx: i64, dy: i64, dz: i64, dw: i64, ", &split) + &func("os_fmap", "i64, ", "dst: i64, ", fmap)
}

#[test]
fn full_pipeline_selects_ld4_for_size_optimized_records() {
    let src = size_kernels();
    for (target, platform) in TARGETS {
        for name in ["os_split", "os_fmap"] {
            let insts = lower_optimized(&src, name, target, platform, OptLevel::O2);
            assert_eq!(ld4(&insts), 1, "{name} {target}: {insts:?}");
            assert_eq!(count(&insts, VecOp3::Zip1) + count(&insts, VecOp3::Zip2) + count(&insts, VecOp3::Uzp1), 0, "{name} {target}: {insts:?}");
            // Optimized for speed, the same loop keeps its loads.
            let fast = lower_optimized(&src.replace("  opt_size s\n", ""), name, target, platform, OptLevel::O2);
            assert_eq!(ld4(&fast), 0, "{name} {target}: {fast:?}");
        }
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

typedef void (*kernel_fn)(void *dst, const void *src, long long n, long long dummy);
void fmap(void *, const void *, long long, long long);
void fsub(void *, const void *, long long, long long);
void fsum(void *, const void *, long long, long long);
void fpairs(void *, const void *, long long, long long);
void fprod(void *, const void *, long long, long long);
void umap(void *, const void *, long long, long long);
void usum(void *, const void *, long long, long long);
void split(float *, float *, float *, float *, const float *, long long);
void os_split(float *, float *, float *, float *, const float *, long long);
void os_fmap(void *, const void *, long long);

static float fl(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* Scalar float operations with their operands in IR order. With two NaN
   operands the result depends on that order, and a C compiler may swap
   them (GCC does on AArch64), so there each one is a fixed instruction. */
#ifdef __aarch64__
static float mul(float a, float b) { float r; __asm__("fmul %s0, %s1, %s2" : "=w"(r) : "w"(a), "w"(b)); return r; }
static float add(float a, float b) { float r; __asm__("fadd %s0, %s1, %s2" : "=w"(r) : "w"(a), "w"(b)); return r; }
static float sub(float a, float b) { float r; __asm__("fsub %s0, %s1, %s2" : "=w"(r) : "w"(a), "w"(b)); return r; }
#else
static float mul(float a, float b) { volatile float r = a * b; return r; }
static float add(float a, float b) { volatile float r = a + b; return r; }
static float sub(float a, float b) { volatile float r = a - b; return r; }
#endif

/* Scalar references: one operation per step, no contraction. */
static uint32_t r_fmap(const uint32_t *s) { return bits(add(mul(fl(s[0]), fl(s[1])), mul(fl(s[2]), fl(s[3])))); }
static uint32_t r_fsub(const uint32_t *s) { return bits(sub(mul(fl(s[0]), fl(s[1])), mul(fl(s[2]), fl(s[3])))); }
static uint32_t r_fsum(const uint32_t *s) { return bits(add(add(add(fl(s[0]), fl(s[1])), fl(s[2])), fl(s[3]))); }
static uint32_t r_fpairs(const uint32_t *s) { return bits(add(add(fl(s[0]), fl(s[1])), add(fl(s[2]), fl(s[3])))); }
static uint32_t r_fprod(const uint32_t *s) { return bits(mul(mul(mul(fl(s[0]), fl(s[1])), fl(s[2])), fl(s[3]))); }
static uint32_t r_umap(const uint32_t *s) { return s[0] * s[1] + s[2] * s[3]; }
static uint32_t r_usum(const uint32_t *s) { return s[0] + s[1] + s[2] + s[3]; }

static const struct { const char *name; kernel_fn k; uint32_t (*ref)(const uint32_t *); int fp; } K[] = {
  {"fmap", fmap, r_fmap, 1}, {"fsub", fsub, r_fsub, 1}, {"fsum", fsum, r_fsum, 1}, {"fpairs", fpairs, r_fpairs, 1},
  {"fprod", fprod, r_fprod, 1}, {"umap", umap, r_umap, 0}, {"usum", usum, r_usum, 0},
};

/* Signed zeros, subnormals, extremes, infinities, quiet and signaling
   NaNs with distinct payloads and signs, and ordinary values. */
static const uint32_t SPECIAL[] = {
  0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
  0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7fc12345, 0xffd54321,
  0x7f800001, 0xff812345, 0x7fbfffff, 0x3f800000, 0xbf800000, 0x3fc00000, 0x40490fdb, 0x4b800000,
  0x33800000, 0x5f000000, 0x1f000000, 0x3effffff, 0x3f000001, 0x4f7fffff,
};

static uint64_t seed = 0x9e3779b97f4a7c15ull;
static uint32_t next(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (uint32_t)(seed >> 11); }
static uint32_t value(int fp) {
  uint32_t r = next();
  if (!fp) return (r & 3) ? next() : SPECIAL[next() % (sizeof SPECIAL / 4)] ^ (r & 4 ? 0xffffffffu : 0);
  switch (r % 4) {
    case 0: return SPECIAL[next() % (sizeof SPECIAL / 4)];
    case 1: return next();
    default: return bits((float)((int)(next() % 4001) - 2000) * 0.03125f);
  }
}

static unsigned char *mem;
static size_t pg;
static size_t data_len;

/* `n` records ending exactly at the guard page; results checked bit for bit. */
static int guard(int k, long long n) {
  memset(mem, 0x5A, data_len);
  uint32_t *src = (uint32_t *)(mem + data_len - (size_t)16 * (size_t)n);
  uint32_t *dst = (uint32_t *)(mem + 64 + 4 * (size_t)(n % 4));
  for (long long i = 0; i < 4 * n; i++) src[i] = value(K[k].fp);
  memset(dst + n, 0xA5, 64);
  K[k].k(dst, src, n, 0);
  for (long long r = 0; r < n; r++) {
    uint32_t want = K[k].ref(src + 4 * r);
    if (dst[r] != want) {
      printf("%s n=%lld r=%lld: got %08x want %08x (%08x %08x %08x %08x)\n", K[k].name, n, r, dst[r], want,
             src[4 * r], src[4 * r + 1], src[4 * r + 2], src[4 * r + 3]);
      return 1;
    }
  }
  for (int b = 0; b < 64; b++)
    if (((unsigned char *)(dst + n))[b] != 0xA5 || ((unsigned char *)dst)[-1 - b] != 0x5A) {
      printf("%s n=%lld: write outside dst\n", K[k].name, n);
      return 1;
    }
  return 0;
}

/* No noalias: overlapping stores must be seen by later records. */
static int overlap(int k, int n, int d) {
  uint32_t buf[300], ref[300];
  for (int i = 0; i < 300; i++) ref[i] = buf[i] = value(K[k].fp);
  for (int i = 0; i < n; i++) ref[8 + d + i] = K[k].ref(ref + 8 + 4 * i);
  K[k].k(buf + 8 + d, buf + 8, n, 0);
  if (memcmp(buf, ref, sizeof buf)) {
    printf("%s overlap n=%d d=%d\n", K[k].name, n, d);
    return 1;
  }
  return 0;
}

/* `split` for n records, or the LD4 loop `os_split` for n / 4 groups. */
static int split_guard(long long n, int ld4) {
  memset(mem, 0x5A, data_len);
  float *src = (float *)(mem + data_len - (size_t)16 * (size_t)n);
  float *out[4];
  for (int f = 0; f < 4; f++) {
    out[f] = (float *)(mem + 64 + (size_t)f * 4352 + 4 * (size_t)(n % 4));
    memset(out[f] + n, 0xA5, 64);
  }
  for (long long i = 0; i < 4 * n; i++) ((uint32_t *)src)[i] = value(1);
  if (ld4) os_split(out[0], out[1], out[2], out[3], src, n / 4);
  else split(out[0], out[1], out[2], out[3], src, n);
  for (long long r = 0; r < n; r++)
    for (int f = 0; f < 4; f++)
      if (memcmp(&out[f][r], &src[4 * r + f], 4)) {
        printf("split n=%lld r=%lld f=%d\n", n, r, f);
        return 1;
      }
  for (int f = 0; f < 4; f++)
    for (int b = 0; b < 64; b++)
      if (((unsigned char *)(out[f] + n))[b] != 0xA5 || ((unsigned char *)out[f])[-1 - b] != 0x5A) {
        printf("split n=%lld: write outside field %d\n", n, f);
        return 1;
      }
  return 0;
}

int main(void) {
  long p = sysconf(_SC_PAGESIZE);
  if (p <= 0) return 2;
  pg = (size_t)p;
  data_len = ((32768 + pg - 1) / pg) * pg;
  size_t len = data_len + pg;
  mem = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) return 3;
  if (mprotect(mem + data_len, pg, PROT_NONE) != 0) return 4;
  for (int k = 0; k < (int)(sizeof K / sizeof K[0]); k++) {
    for (long long n = 0; n <= 257; n++)
      for (int rep = 0; rep < 4; rep++)
        if (guard(k, n)) return 5;
    for (int n = 0; n <= 40; n++)
      for (int d = -8; d <= 13; d++)
        if (overlap(k, n, d)) return 6;
  }
  for (long long n = 0; n <= 257; n++)
    if (split_guard(n, 0) || (n % 4 == 0 && split_guard(n, 1))) return 7;
  /* The LD4 loop of `os_fmap`: exact 64-byte groups at the guard page. */
  for (long long g = 0; g <= 64; g++) {
    memset(mem, 0x5A, data_len);
    uint32_t *src = (uint32_t *)(mem + data_len - (size_t)64 * (size_t)g);
    uint32_t *dst = (uint32_t *)(mem + 64);
    for (long long i = 0; i < 16 * g; i++) src[i] = value(1);
    os_fmap(dst, src, g);
    for (long long r = 0; r < 4 * g; r++)
      if (dst[r] != r_fmap(src + 4 * r)) {
        printf("os_fmap g=%lld r=%lld: got %08x want %08x\n", g, r, dst[r], r_fmap(src + 4 * r));
        return 8;
      }
    if (((unsigned char *)(dst + 4 * g))[0] != 0x5A || ((unsigned char *)dst)[-1] != 0x5A) return 9;
  }
  munmap(mem, len);
  printf("ok\n");
  return 0;
}
"#;

#[test]
fn four_field_records_run_bit_exact_on_guard_pages_tails_and_overlaps() {
    require_cc!();
    if !common::native() || !common::aarch64() || !cfg!(unix) {
        eprintln!("skipping native AArch64 four-field execution");
        return;
    }
    for level in [forge::OptLevel::O2, forge::OptLevel::O3] {
        let driver = common::build_driver("f32x4_rows", &(kernels() + &size_kernels()), DRIVER, level, "c");
        assert_eq!(driver.run(&[]), "ok\n", "{level:?}");
    }
}
