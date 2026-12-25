//! A rotation of vector lanes by whole bytes is one `pshufb` with its
//! control read from memory: BLAKE3's `rot16` and `rot8`.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CodegenContext, CompiledFunction, TargetIsa, Triple};
use forge_x86_64::X64Isa;

fn compile(ir: &str) -> CompiledFunction {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().expect("no defined function in IR");
    let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// Disassembles `code` in Intel syntax with `clang` and `objdump`, when both are there.
fn disasm(tag: &str, code: &[u8]) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let s = dir.join(format!("x64-rot-{tag}.s"));
    let o = dir.join(format!("x64-rot-{tag}.o"));
    let mut src = String::from(".text\n.globl fn_start\nfn_start:\n");
    for chunk in code.chunks(16) {
        let list = chunk.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
        writeln!(src, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &src).ok()?;
    let cc = Command::new("clang").args(["--target=x86_64-unknown-linux-gnu", "-c", "-x", "assembler"]).arg(&s).arg("-o").arg(&o).output().ok()?;
    let _ = std::fs::remove_file(&s);
    if !cc.status.success() {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let od = Command::new("objdump").args(["-d", "-M", "intel"]).arg(&o).output().ok()?;
    let _ = std::fs::remove_file(&o);
    od.status.success().then(|| String::from_utf8_lossy(&od.stdout).to_ascii_lowercase())
}

/// The instructions of `asm` that have `mnemonic`.
fn uses(asm: &str, mnemonic: &str) -> usize {
    asm.lines().filter(|l| l.split_whitespace().any(|w| w == mnemonic)).count()
}

/// The `pshufb` control that rotates every `lane`-byte lane left by
/// `left` bits: the bytes of lanes that held their own indices.
fn control(lane: usize, left: u32) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (k, bytes) in out.chunks_mut(lane).enumerate() {
        let mut x = 0u64;
        for i in 0..lane {
            x |= ((k * lane + i) as u64) << (8 * i);
        }
        let bits = 8 * lane as u32;
        let rotated = if left == 0 { x } else { (x << left | x >> (bits - left)) & (u64::MAX >> (64 - bits)) };
        bytes.copy_from_slice(&rotated.to_le_bytes()[..lane]);
    }
    out
}

fn holds(cf: &CompiledFunction, bytes: &[u8]) -> bool {
    cf.constants.iter().any(|c| c.bytes == bytes)
}

/// `ty` is `v128` or `v256`; `lanes` its shape of 32-bit lanes.
fn blake3_rotations(ty: &str, lanes: &str, features: &str) -> String {
    format!(
        "func @g({ty}, {ty}) -> {ty} export{features} {{
block0(a: {ty}, b: {ty}):
  k8 = iconst.i32 8
  k16 = iconst.i32 16
  k24 = iconst.i32 24
  s8 = splat.{lanes} k8
  s16 = splat.{lanes} k16
  s24 = splat.{lanes} k24
  d = vbxor.{lanes} a, b
  lo = vushr.{lanes} d, s16
  hi = vishl.{lanes} d, s16
  rot16 = vbor.{lanes} lo, hi
  c = viadd.{lanes} rot16, b
  lo8 = vushr.{lanes} c, s8
  hi8 = vishl.{lanes} c, s24
  rot8 = vbor.{lanes} lo8, hi8
  return rot8
}}
"
    )
}

#[test]
fn blake3_rot16_and_rot8_are_one_pshufb_each() {
    for (tag, ty, lanes, features, mnemonic, reg) in [
        ("sse", "v128", "i32x4", "", "pshufb", "xmm"),
        ("avx", "v128", "i32x4", " target_features \"avx\"", "vpshufb", "xmm"),
        ("avx2", "v128", "i32x4", " target_features \"avx2\"", "vpshufb", "xmm"),
        ("ymm", "v256", "i32x8", " target_features \"avx2\"", "vpshufb", "ymm"),
    ] {
        let cf = compile(&blake3_rotations(ty, lanes, features));
        // rot16 is a left rotation by 16, rot8 one by 24.
        for left in [16, 24] {
            let half = control(4, left);
            let pool = if ty == "v256" { [half, half].concat() } else { half.to_vec() };
            assert!(holds(&cf, &pool), "{tag}: no control for a rotation by {left}");
        }
        let Some(asm) = disasm(tag, &cf.code) else { continue };
        assert!(!asm.contains("<bad>"), "{tag}: invalid encoding:\n{asm}");
        let shuffles: Vec<&str> = asm.lines().filter(|l| l.split_whitespace().any(|w| w == mnemonic)).collect();
        assert_eq!(shuffles.len(), 2, "{tag}:\n{asm}");
        assert!(shuffles.iter().all(|l| l.contains(reg) && l.contains("rip")), "{tag}:\n{asm}");
        for shift in ["psrld", "pslld", "vpsrld", "vpslld", "por", "vpor"] {
            assert_eq!(uses(&asm, shift), 0, "{tag}: `{shift}` left:\n{asm}");
        }
    }
}

#[test]
fn every_whole_byte_rotation_has_its_control() {
    // (lanes, their bytes, the join, the left shift)
    for (lanes, lane, join, left) in [
        ("i16x8", 2, "vbor", 8),
        ("i32x4", 4, "vbxor", 8),
        ("i32x4", 4, "viadd", 16),
        ("i64x2", 8, "vbor", 8),
        ("i64x2", 8, "vbxor", 40),
        ("i64x2", 8, "viadd", 56),
    ] {
        let right = 8 * lane as u32 - left;
        let int = format!("i{}", 8 * lane);
        let ir = format!(
            "func @r(v128) -> v128 export {{
block0(x: v128):
  kl = iconst.{int} {left}
  kr = iconst.{int} {right}
  sl = splat.{lanes} kl
  sr = splat.{lanes} kr
  hi = vishl.{lanes} x, sl
  lo = vushr.{lanes} x, sr
  r = {join}.{lanes} hi, lo
  return r
}}
"
        );
        let cf = compile(&ir);
        assert!(holds(&cf, &control(lane, left)), "{lanes} {join} by {left}");
        if let Some(asm) = disasm(&format!("{lanes}-{join}-{left}"), &cf.code) {
            assert_eq!(uses(&asm, "pshufb"), 1, "{lanes} {join} by {left}:\n{asm}");
        }
    }
}

#[test]
fn other_shift_pairs_keep_their_shifts() {
    let rot = |left: u32, right: u32, more: &str, features: &str, ty: &str, lanes: &str| {
        format!(
            "func @r({ty}) -> {ty} export{features} {{
block0(x: {ty}):
  kl = iconst.i32 {left}
  kr = iconst.i32 {right}
  sl = splat.{lanes} kl
  sr = splat.{lanes} kr
  hi = vishl.{lanes} x, sl
  lo = vushr.{lanes} x, sr
  r0 = vbor.{lanes} hi, lo
{more}  return r0
}}
"
        )
    };
    for (tag, ir) in [
        // BLAKE3's rot12 and rot7 are no byte shuffles.
        ("rot12", rot(20, 12, "", "", "v128", "i32x4")),
        ("rot7", rot(25, 7, "", "", "v128", "i32x4")),
        // Not a rotation: the counts do not add up to the lane.
        ("gap", rot(8, 16, "", "", "v128", "i32x4")),
        // A shift with another use is computed anyway.
        ("shared", rot(8, 24, "  r1 = viadd.i32x4 r0, hi\n  r0 = vbxor.i32x4 r1, lo\n", "", "v128", "i32x4").replace("r0 = vbor", "rr = vbor").replace("viadd.i32x4 r0", "viadd.i32x4 rr")),
        // `vpshufb ymm` is AVX2.
        ("avx1", rot(8, 24, "", " target_features \"avx\"", "v256", "i32x8")),
    ] {
        let cf = compile(&ir);
        let Some(asm) = disasm(tag, &cf.code) else { continue };
        assert!(!asm.contains("<bad>"), "{tag}: invalid encoding:\n{asm}");
        assert_eq!(uses(&asm, "pshufb") + uses(&asm, "vpshufb"), 0, "{tag}:\n{asm}");
    }
}
