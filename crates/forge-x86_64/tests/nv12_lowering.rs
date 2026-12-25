//! Assembly and execution checks for the NV12 -> UYVX AVX2 row kernel shape
//! from issue #1438: loads fold into `vpmovzxbd` memory operands, the
//! duplicated u16 widen+permute+shift chain becomes one `vpmovzxbd` plus
//! `vpshufb`, and the resulting row matches the scalar formula bit for bit.

mod common;

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, Triple};

const ROW_KERNEL: &str = r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
decl @__forge_x86_vpermd_256(v256, v256) -> v256 import
func @row(i64, i64, i64, i64) export target_features "avx2" {
block0(y: i64, uv: i64, out: i64, width_d2: i64):
  two = iconst.i64 2
  blocks = ushr width_d2, two
  zero = iconst.i64 0
  idx0 = vconst 0x0, 0x100000001
  idx1 = vconst 0x200000002, 0x300000003
  dup = vconcat idx0, idx1
  sh0 = vconst 0x800000008, 0x800000008
  sh8 = vconcat sh0, sh0
  jump block1(zero)
block1(i: i64):
  c = icmp ugt blocks, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  i1 = iadd i, one
  three = iconst.i64 3
  off = ishl i, three
  yp = iadd y, off
  yl = load.f64 notrap yp
  ys = splat.f64x2 yl
  l = call @__forge_x86_vpmovzxbd_256(ys)
  uvp = iadd uv, off
  uvl = load.f64 notrap uvp
  uvs = splat.f64x2 uvl
  z = vconst 0, 0
  w = shuffle uvs, z, [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]
  wc = vconcat w, w
  p = call @__forge_x86_vpermd_256(wc, dup)
  sh = vishl.i32x8 p, sh8
  r = vbor.i32x8 l, sh
  five = iconst.i64 5
  o32 = ishl i, five
  op = iadd out, o32
  store r, op
  jump block1(i1)
block3:
  return
}
"#;

/// A load feeding two splats cannot be folded into either widening; the
/// splat's duplicate (`vmovddup`) and both register-source `vpmovzxbd`s stay.
const MULTI_USE_LOAD: &str = r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
func @row(i64) -> v256 export target_features "avx2" {
block0(p: i64):
  yl = load.f64 notrap p
  ys = splat.f64x2 yl
  a = call @__forge_x86_vpmovzxbd_256(ys)
  b = call @__forge_x86_vpmovzxbd_256(ys)
  r = vbor.i32x8 a, b
  return r
}
"#;

fn compile(ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, f) = module.defined_funcs().next().expect("no function");
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, f, &mut Default::default())
        .unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// Disassembles raw x86-64 machine code via clang + a disassembler on PATH.
fn disasm(tag: &str, code: &[u8]) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let s = dir.join(format!("x64-nv12-{tag}.s"));
    let o = dir.join(format!("x64-nv12-{tag}.o"));
    let mut src = String::from(".text\n.globl fn_start\nfn_start:\n");
    for chunk in code.chunks(16) {
        let list = chunk.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
        writeln!(src, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &src).ok()?;
    let cc = Command::new("clang")
        .args(["--target=x86_64-unknown-linux-gnu", "-c", "-x", "assembler"])
        .arg(&s)
        .arg("-o")
        .arg(&o)
        .output()
        .ok()?;
    let _ = std::fs::remove_file(&s);
    if !cc.status.success() {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let od = Command::new("llvm-objdump")
        .args(["-d", "--x86-asm-syntax=intel", "--no-show-raw-insn"])
        .arg(&o)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .or_else(|| {
            Command::new("objdump")
                .args(["-d", "-M", "intel"])
                .arg(&o)
                .output()
                .ok()
                .filter(|out| out.status.success())
        })?;
    let _ = std::fs::remove_file(&o);
    Some(String::from_utf8_lossy(&od.stdout).to_ascii_lowercase())
}

fn inst_lines(dis: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = dis
        .lines()
        .map(str::trim)
        .filter(|l| l.contains(':') && !l.starts_with("disassembly") && !l.ends_with(":"))
        .collect();
    // Stop at the function's `ret`; anything after is padding the test
    // assembler laid down for alignment.
    if let Some(end) = lines.iter().position(|l| l.ends_with("ret")) {
        lines.truncate(end + 1);
    }
    lines
}

#[test]
fn nv12_row_folds_loads_and_duplicated_words_into_byte_shuffle() {
    let cf = compile(ROW_KERNEL);
    assert!(!cf.code.is_empty());
    let Some(dis) = disasm("row", &cf.code) else { return };
    let lines = inst_lines(&dis);
    let has = |needle: &str| lines.iter().any(|l| l.contains(needle));
    let widen: Vec<_> = lines.iter().filter(|l| l.contains("vpmovzxbd")).collect();
    assert_eq!(widen.len(), 2, "luma and UV both widen from bytes:\n{dis}");
    for line in &widen {
        assert!(line.contains("qword ptr [r") && !line.contains("rsp"), "folded widen source: {line}");
        assert!(line.contains("ymm"), "row widening must be 256-bit: {line}");
    }
    let shuffle_lines: Vec<_> = lines.iter().filter(|l| l.contains("vpshufb")).collect();
    assert_eq!(shuffle_lines.len(), 1, "byte shuffle missing or duplicated:\n{dis}");
    for line in &shuffle_lines {
        assert!(line.contains("ymm"), "byte shuffle must be 256-bit: {line}");
        assert!(!line.contains("rip") && !line.contains("ptr ["), "vpshufb still reads its mask from memory: {line}\n{dis}");
    }
    let mask_loads: Vec<_> = lines
        .iter()
        .filter(|l| (l.contains("vmovups") || l.contains("vmovdqu") || l.contains("vbroadcasti128")) && l.contains("ptr [rip"))
        .collect();
    assert_eq!(mask_loads.len(), 1, "mask must be materialized once in a register:\n{dis}");
    let mask_pos = lines.iter().position(|l| *l == *mask_loads[0]).unwrap();
    let shuffle_pos = lines.iter().position(|l| l.contains("vpshufb")).unwrap();
    assert!(mask_pos < shuffle_pos, "mask load is not hoisted before the shuffle:\n{dis}");
    assert!(!has("vpmovzxwd"), "u16 widen chain should be replaced:\n{dis}");
    assert!(!has("vpermd") && !has("vpslld"), "permute/shift chain should be replaced:\n{dis}");
    assert!(!has("vmovddup"), "redundant splat duplicate:\n{dis}");
    assert!(!has("vmovsd"), "separate 8-byte load was not folded:\n{dis}");
    assert!(!has("vinserti128"), "vconcat was not eliminated:\n{dis}");
    let insns = lines.iter().filter(|l| !l.contains("nop") && !l.contains("int3")).count();
    assert!(insns <= 21, "row kernel is {insns} instructions:\n{dis}");
}

#[test]
fn nv12_row_byte_shuffle_matches_scalar_output() {
    // Run only where an x86-64 host (native or Rosetta) can execute the code.
    let exec_arch: &[&str] = if cfg!(all(target_os = "macos", not(target_arch = "x86_64"))) {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) || cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        &[]
    } else {
        return;
    };
    let cf = compile(ROW_KERNEL);
    assert!(!cf.code.is_empty());
    let mut asm = String::from(".text\n");
    let sym = if cfg!(target_os = "macos") { "_row" } else { "row" };
    let bytes: Vec<_> = common::image(&cf).iter().map(|b| b.to_string()).collect();
    write!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}\n", bytes.join(",")).unwrap();
    let c = String::from(r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern void row(const uint8_t*, const uint8_t*, uint8_t*, uint64_t);
static int check(uint64_t width) {
  uint8_t *y = malloc(width * 2 + 1), *uv = malloc(width * 2 + 1), *out = malloc(width * 8 + 1);
  for (uint64_t i = 0; i < width * 2; i++) { y[i] = (uint8_t)(i * 37 + 11); uv[i] = (uint8_t)(i * 53 + 7); }
  memset(out, 0, width * 8);
  row(y, uv, out, width);
  for (uint64_t x = 0; x < width; x++) {
    uint32_t u = ((uint32_t)(uv[2 * x] | ((uint32_t)uv[2 * x + 1] << 8))) << 8;
    uint32_t a = (uint32_t)y[2 * x] | u;
    uint32_t b = (uint32_t)y[2 * x + 1] | u;
    for (int k = 0; k < 4; k++) {
      if (out[8 * x + k] != ((uint8_t*)&a)[k] || out[8 * x + 4 + k] != ((uint8_t*)&b)[k]) {
        printf("width %llu x %llu mismatch\n", (unsigned long long)width, (unsigned long long)x);
        free(y); free(uv); free(out); return 1;
      }
    }
  }
  free(y); free(uv); free(out); return 0;
}
int main(void) {
  uint64_t widths[] = {0, 4, 8, 12, 16, 20, 28, 32, 64, 256};
  for (int i = 0; i < 10; i++) if (check(widths[i])) return 1;
  puts("ok"); return 0;
}
"#);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, src, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-nv12-run.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&src, &c).unwrap();
    let built = Command::new("cc").args(exec_arch).arg("-w").arg(&s).arg(&src).arg("-o").arg(&exe).output();
    let built = built.unwrap_or_else(|e| panic!("failed to invoke cc for x86-64 nv12 test: {e}"));
    assert!(built.status.success(), "x86-64 nv12 test failed to compile:\n{}", String::from_utf8_lossy(&built.stderr));
    match Command::new(&exe).output() {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text == "ok\n", "{}\n{text}", out.status);
        }
        Err(e) if cfg!(target_os = "macos") || cfg!(not(target_arch = "x86_64")) => {
            // macOS arm64 without Rosetta cannot execute the x86-64 binary.
            eprintln!("x86-64 nv12 program could not execute here: {e}");
        }
        Err(e) => panic!("failed to run x86-64 nv12 test: {e}"),
    }
    for f in [s, src, exe] {
        let _ = std::fs::remove_file(f);
    }
}

#[test]
fn nv12_multi_use_load_is_not_folded() {
    let cf = compile(MULTI_USE_LOAD);
    let Some(dis) = disasm("multi", &cf.code) else { return };
    let lines = inst_lines(&dis);
    let widen: Vec<_> = lines.iter().filter(|l| l.contains("vpmovzxbd")).collect();
    assert_eq!(widen.len(), 2, "both widens stay register-source:\n{dis}");
    for line in widen {
        assert!(!line.contains("qword ptr ["), "multi-use load folded: {line}");
    }
    assert!(lines.iter().any(|l| l.contains("vmovddup")), "splat stays:\n{dis}");
}

#[test]
fn nv12_byte_shuffle_requires_duplicate_indices_and_shift_eight() {
    // Wrong permute indices (not the [0,0,1,1,2,2,3,3] duplicate) keep the
    // generic vpermd/vpmovzxwd sequence.
    let wrong_idx = ROW_KERNEL
        .replace("idx0 = vconst 0x0, 0x100000001", "idx0 = vconst 0x400000004, 0x500000005")
        .replace("idx1 = vconst 0x200000002, 0x300000003", "idx1 = vconst 0x600000006, 0x700000007");
    let cf = compile(&wrong_idx);
    if let Some(dis) = disasm("wrong-idx", &cf.code) {
        assert!(dis.contains("vpermd"), "generic vpermd should stay:\n{dis}");
        assert!(!dis.contains("vpshufb"), "near-miss vpermd triple must not byte-shuffle:\n{dis}");
    }
    // A shift other than 8 keeps the permute+shift sequence.
    let wrong_shift = ROW_KERNEL.replace("sh0 = vconst 0x800000008, 0x800000008", "sh0 = vconst 0x400000004, 0x400000004");
    let cf = compile(&wrong_shift);
    if let Some(dis) = disasm("wrong-shift", &cf.code) {
        assert!(dis.contains("vpermd") && dis.contains("vpslld"), "wrong shift must not byte-shuffle:\n{dis}");
        assert!(!dis.contains("vpshufb"), "wrong shift must not byte-shuffle:\n{dis}");
    }
}
