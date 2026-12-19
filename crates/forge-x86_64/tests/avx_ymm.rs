//! Tests for x86-64 Phase 2B: YMM register allocation (4-unit slots),
//! 32-byte unaligned spills, SysV & Win64 V256 ABI, `vzeroupper` placement,
//! VEX.128 re-encoding in AVX functions, and `+avx` feature gating.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, TargetIsa, Triple, UnwindInfo};
use forge_x86_64::X64Isa;

const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];

fn compile(triple: &str, ir: &str) -> Result<CompiledFunction, CodegenError> {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().expect("no defined function in IR");
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let mut ctx = CodegenContext::default();
    isa.compile_function(&m.decls, f, &mut ctx)
}

fn compile_named(triple: &str, ir: &str, name: &str) -> Result<CompiledFunction, CodegenError> {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).expect("function not found");
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let mut ctx = CodegenContext::default();
    isa.compile_function(&m.decls, f, &mut ctx)
}

/// Disassembles `code` as x86-64 Intel syntax using `clang` + `objdump` when available.
fn disasm_x86_64(tag: &str, code: &[u8]) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let s = dir.join(format!("x64-avx-{tag}.s"));
    let o = dir.join(format!("x64-avx-{tag}.o"));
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
    let od = Command::new("objdump").args(["-d", "-M", "intel"]).arg(&o).output().ok()?;
    let _ = std::fs::remove_file(&o);
    if !od.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&od.stdout).to_ascii_lowercase())
}

fn count_vzeroupper(code: &[u8]) -> usize {
    code.windows(3).filter(|w| *w == VZEROUPPER).count()
}

#[test]
fn feature_gating_rejects_v256_without_avx_and_accepts_with_avx() {
    let body_templates = [
        "func @p(v256) -> v256 export{feat} {\nblock0(v0: v256):\n  return v0\n}\n",
        "func @c(v128) -> v128 export{feat} {\nblock0(v0: v128):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
        "func @w(i32) -> i32 export{feat} {\nblock0(v0: i32):\n  v1 = splat.i32x8 v0\n  v2 = viadd.i32x8 v1, v1\n  v3 = extractlane.i32x8 v2, 7\n  return v3\n}\n",
        "func @m(i64) export{feat} {\nblock0(p: i64):\n  v0 = load.v256 p\n  store v0, p\n  return\n}\n",
    ];
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        for tmpl in body_templates {
            let no_avx = tmpl.replace("{feat}", "");
            let err = compile(triple, &no_avx).unwrap_err();
            assert!(matches!(err, CodegenError::Unsupported(_)), "{triple}: expected Unsupported, got {err:?}");

            for feat in [" target_features \"avx\"", " target_features \"avx2\""] {
                let with_avx = tmpl.replace("{feat}", feat);
                let cf = compile(triple, &with_avx).unwrap_or_else(|e| panic!("{triple}{feat}: unexpected error {e:?}"));
                assert!(!cf.code.is_empty());
            }
        }
    }
}

#[test]
fn spill_20_live_v256_across_call_sysv_and_win64() {
    // 20 live v256 values loaded before a call and accumulated after the call:
    // exceeds all 15/14 allocatable YMM registers AND forces spills across the call.
    let mut ir = String::from("decl @barrier() import\nfunc @spill20(i64, i64) export target_features \"avx2\" {\nblock0(src: i64, dst: i64):\n");
    for i in 0..20 {
        let off = i * 32;
        writeln!(ir, "  v{i} = load.v256 src+{off}").unwrap();
    }
    writeln!(ir, "  call @barrier()").unwrap();
    writeln!(ir, "  a0 = viadd.i32x8 v0, v1").unwrap();
    for i in 2..20 {
        let prev = i - 2;
        let cur = i - 1;
        writeln!(ir, "  a{cur} = viadd.i32x8 a{prev}, v{i}").unwrap();
    }
    writeln!(ir, "  store a18, dst\n  return\n}}").unwrap();

    for (tag, triple) in [("sysv-spill20", "x86_64-unknown-linux-gnu"), ("win64-spill20", "x86_64-pc-windows-msvc")] {
        let cf = compile(triple, &ir).unwrap_or_else(|e| panic!("{triple}: {e:?}"));
        assert!(!cf.code.is_empty());
        // Must emit vzeroupper before `call @barrier()` and before `return`.
        assert!(count_vzeroupper(&cf.code) >= 2, "{triple}: expected vzeroupper before call and ret");

        if triple.contains("windows") {
            // Win64 frame must have a valid UNWIND_INFO record and must NOT realign RSP.
            assert!(
                matches!(cf.unwind, UnwindInfo::WindowsX64 { ref record, .. } if !record.is_empty()),
                "Win64 spill function must emit WindowsX64 unwind info"
            );
        }

        if let Some(asm) = disasm_x86_64(tag, &cf.code) {
            assert!(!asm.contains("<bad>"), "{triple}: invalid instruction in disassembly:\n{asm}");
            // Must contain unaligned 32-byte stack spills (`vmovups` with `ymmword ptr [rbp` or `[rsp`).
            let has_ymm_stack_spill = asm.lines().any(|l| {
                (l.contains("vmovups") || l.contains("vmovdqu"))
                    && l.contains("ymmword ptr")
                    && (l.contains("[rbp") || l.contains("[rsp"))
            });
            assert!(has_ymm_stack_spill, "{triple}: expected unaligned 32B stack spill in:\n{asm}");
            // NEVER aligned `vmovaps` / `vmovdqa` to/from memory!
            let has_aligned_mem = asm
                .lines()
                .any(|l| (l.contains("vmovaps") || l.contains("vmovdqa")) && l.contains("ptr"));
            assert!(!has_aligned_mem, "{triple}: forbidden aligned vector memory access in:\n{asm}");
            if triple.contains("windows") {
                // Win64 frames cannot be realigned: no `and rsp, ...`.
                assert!(
                    !asm.lines().any(|l| l.contains("and") && l.contains("rsp")),
                    "Win64 frame must not realign rsp:\n{asm}"
                );
            }
        }
    }
}

#[test]
fn win64_xmm6_to_14_partial_save_and_v256_byref_abi() {
    // A Win64 AVX function with >6 live v256 values (uses xmm6..14 between calls,
    // which must be saved/restored 128-bit in prologue/epilogue AND spilled across
    // the call since upper 128 bits are volatile on Win64) and passes a v256 by ref.
    let ir = r#"
decl @consume_v256(v256) -> v256 import
func @win64_abi_test(v256, i64) -> v256 export target_features "avx2" {
block0(a: v256, p: i64):
  v0 = load.v256 p
  v1 = load.v256 p+32
  v2 = load.v256 p+64
  v3 = load.v256 p+96
  v4 = load.v256 p+128
  v5 = load.v256 p+160
  v6 = load.v256 p+192
  v7 = load.v256 p+224
  r = call @consume_v256(a)
  s0 = viadd.i32x8 v0, v1
  s1 = viadd.i32x8 v2, v3
  s2 = viadd.i32x8 v4, v5
  s3 = viadd.i32x8 v6, v7
  s4 = viadd.i32x8 s0, s1
  s5 = viadd.i32x8 s2, s3
  s6 = viadd.i32x8 s4, s5
  out = viadd.i32x8 s6, r
  return out
}
"#;
    let cf = compile("x86_64-pc-windows-msvc", ir).unwrap();
    // Returning v256 skips vzeroupper on ret, while calling @consume_v256 on Win64
    // passes v256 by pointer in rcx (not ymm), so it emits vzeroupper before the call.
    assert_eq!(count_vzeroupper(&cf.code), 1, "expected exactly 1 vzeroupper (before Win64 call, skipped on v256 ret)");

    if let UnwindInfo::WindowsX64 { ref record, .. } = cf.unwind {
        // Check for at least one UWOP_SAVE_XMM128 (op code 8) in the unwind record.
        let count = record[2] as usize;
        let mut i = 0;
        let mut saw_xmm_save = false;
        while i < count {
            let op = record[4 + 2 * i + 1] & 0x0f;
            let info = record[4 + 2 * i + 1] >> 4;
            match op {
                8 => {
                    assert!((6..=15).contains(&info), "unexpected saved xmm{info}");
                    saw_xmm_save = true;
                    i += 2;
                }
                9 => {
                    saw_xmm_save = true;
                    i += 3;
                }
                1 => i += if info == 0 { 2 } else { 3 },
                _ => i += 1,
            }
        }
        assert!(saw_xmm_save, "expected Win64 UWOP_SAVE_XMM128 for xmm6..15 in {record:02x?}");
    } else {
        panic!("expected WindowsX64 unwind info");
    }

    if let Some(asm) = disasm_x86_64("win64-byref", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid instruction:\n{asm}");
        // 48-byte temporary aligned via `and <reg>, -0x20` (32-byte alignment without realigning rsp).
        assert!(
            asm.lines().any(|l| l.contains("and") && (l.contains("-0x20") || l.contains("0xffffffffffffffe0"))),
            "expected `and reg, -32` for Win64 by-ref v256 temp:\n{asm}"
        );
        assert!(
            !asm.lines().any(|l| l.contains("and") && l.contains("rsp")),
            "Win64 frame must not realign rsp:\n{asm}"
        );
        assert!(
            !asm.lines().any(|l| (l.contains("vmovaps") || l.contains("vmovdqa")) && l.contains("ptr")),
            "forbidden aligned stack spill/load:\n{asm}"
        );
    }
}

#[test]
fn sysv_stack_v256_args_align_to_32_bytes() {
    // 10 v256 args on SysV: first 8 in ymm0..ymm7, last 2 on 32-byte aligned stack slots.
    let ir = r#"
decl @many(v256, v256, v256, v256, v256, v256, v256, v256, v256, v256) -> v256 import
func @caller(v256) -> v256 export target_features "avx" {
block0(v: v256):
  r = call @many(v, v, v, v, v, v, v, v, v, v)
  return r
}
"#;
    let cf = compile("x86_64-unknown-linux-gnu", ir).unwrap();
    // SysV call passes v256 in ymm0..ymm7 and function returns v256 in ymm0:
    // both skip vzeroupper!
    assert_eq!(count_vzeroupper(&cf.code), 0, "SysV v256 call and v256 return must skip vzeroupper");
    if let Some(asm) = disasm_x86_64("sysv-many-v256", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid instruction:\n{asm}");
        assert!(
            asm.lines().any(|l| l.contains("and") && l.contains("rsp") && (l.contains("-0x20") || l.contains("0xffffffffffffffe0"))),
            "SysV outgoing 32-byte stack args must realign rsp to 32:\n{asm}"
        );
    }
}

#[test]
fn vzeroupper_emission_and_skip_rules() {
    let sysv = "x86_64-unknown-linux-gnu";

    // 1. AVX function with L=1 ops returning non-V256 (i32) -> emits vzeroupper before ret.
    let ret_i32 = r#"
func @ret_i32(i64) -> i32 export target_features "avx" {
block0(p: i64):
  v = load.v256 p
  x = extractlane.i32x8 v, 5
  return x
}
"#;
    let cf = compile(sysv, ret_i32).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 1, "L=1 AVX function returning i32 must emit vzeroupper");

    // 2. AVX function with L=1 ops returning V256 -> SKIPS vzeroupper before ret.
    let ret_v256 = r#"
func @ret_v256(i64) -> v256 export target_features "avx" {
block0(p: i64):
  v = load.v256 p
  return v
}
"#;
    let cf = compile(sysv, ret_v256).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 0, "returning v256 in ymm0 must skip vzeroupper");

    // 3. AVX function with L=1 ops calling a scalar function AND a non-tail indirect function:
    //    (a) consecutive calls without an intervening YMM op emit only 2 vzerouppers (before
    //    `call @ext()` and before `ret`, skipping the redundant one before `call_indirect`);
    //    (b) an intervening YMM op dirties upper state again and emits all 3 vzerouppers.
    let calls = r#"
decl @ext() import
func @with_calls(i64, i64) export target_features "avx" {
  sig0 = ()
block0(p: i64, fp: i64):
  v = load.v256 p
  store v, p+32
  call @ext()
  call_indirect sig0, fp()
  store v, p+64
  return
}
"#;
    let cf = compile(sysv, calls).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 2, "consecutive scalar calls must not emit redundant vzeroupper");

    let calls_dirty = r#"
decl @ext() import
func @with_calls_dirty(i64, i64) export target_features "avx" {
  sig0 = ()
block0(p: i64, fp: i64):
  v = load.v256 p
  store v, p+32
  call @ext()
  store v, p+48
  call_indirect sig0, fp()
  store v, p+64
  return
}
"#;
    let cf = compile(sysv, calls_dirty).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 3, "expected vzeroupper before call, dirty call_indirect, and ret");

    // 3b. Tail call_indirect without V256 args -> emits vzeroupper before indirect jmp (no ret).
    let tail_ind = r#"
func @tail_ind(i64, i64) export target_features "avx" {
  sig0 = ()
block0(p: i64, fp: i64):
  v = load.v256 p
  store v, p+32
  call_indirect sig0, fp()
  return
}
"#;
    let cf = compile(sysv, tail_ind).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 1, "expected vzeroupper before indirect tail jmp");

    // 4. Tail call without V256 args in ymm -> emits vzeroupper before jmp.
    let tail_scalar = r#"
decl @tail_target(i32) -> i32 import
func @tail_scalar(i64) -> i32 export target_features "avx" {
block0(p: i64):
  v = load.v256 p
  x = extractlane.i32x8 v, 6
  r = call @tail_target(x)
  return r
}
"#;
    let cf = compile(sysv, tail_scalar).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 1, "tail call with scalar args after L=1 ops must emit vzeroupper");

    // 5. Tail call passing V256 in ymm (SysV) -> SKIPS vzeroupper!
    let tail_v256 = r#"
decl @tail_ymm(v256) -> i32 import
func @tail_ymm_caller(i64) -> i32 export target_features "avx" {
block0(p: i64):
  v = load.v256 p
  r = call @tail_ymm(v)
  return r
}
"#;
    let cf = compile(sysv, tail_v256).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 0, "SysV tail call passing v256 in ymm must skip vzeroupper");

    // 5b. Inline asm inside an L=1 AVX function -> NEVER emits vzeroupper for asm!.
    let inline_asm_v256 = r#"
decl @__forge_x86_asm_90() import
func @with_inline_asm(i64) -> v256 export target_features "avx" {
block0(p: i64):
  v = load.v256 p
  call @__forge_x86_asm_90()
  return v
}
"#;
    let cf = compile(sysv, inline_asm_v256).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 0, "inline asm! must never emit vzeroupper");

    // 6. Non-AVX function -> NEVER emits vzeroupper.
    let non_avx = r#"
decl @ext() import
func @plain_sse(i64) -> v128 export {
block0(p: i64):
  v = load.v128 p
  call @ext()
  return v
}
"#;
    let cf = compile(sysv, non_avx).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 0, "non-AVX function must never emit vzeroupper");

    // 7. AVX function using ONLY 128-bit / scalar ops (L=0 only) -> NO vzeroupper,
    //    AND all SSE instructions are VEX.128 re-encoded!
    let avx_128_only = r#"
func @avx_v128_only(v128, v128, f64, f64) -> v128 export target_features "avx" {
block0(a: v128, b: v128, x: f64, y: f64):
  s = viadd.i32x4 a, b
  f = fadd x, y
  t = insertlane.f64x2 s, f, 0
  return t
}
"#;
    let cf = compile(sysv, avx_128_only).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 0, "L=0-only AVX function must not emit vzeroupper");
    if let Some(asm) = disasm_x86_64("avx-v128-only", &cf.code) {
        assert!(asm.contains("vpaddd"), "expected VEX.128 vpaddd:\n{asm}");
        assert!(asm.contains("vaddsd"), "expected VEX.128 vaddsd:\n{asm}");
        assert!(asm.contains("vmovsd"), "expected VEX.128 vmovsd:\n{asm}");
    }
}

#[test]
fn vconcat_vconst_uses_32byte_literal_pool() {
    let ir = r#"
func @const256() -> v256 export target_features "avx" {
block0:
  lo = vconst 0x1111222233334444, 0x5555666677778888
  hi = vconst 0x9999aaaabbbbcccc, 0xddddeeeeffff0000
  v = vconcat lo, hi
  return v
}
"#;
    let cf = compile_named("x86_64-unknown-linux-gnu", ir, "const256").unwrap();
    assert_eq!(cf.align, 32, "32-byte literal pool requires 32-byte function alignment");
    let expected: [u8; 32] = [
        0x44, 0x44, 0x33, 0x33, 0x22, 0x22, 0x11, 0x11,
        0x88, 0x88, 0x77, 0x77, 0x66, 0x66, 0x55, 0x55,
        0xcc, 0xcc, 0xbb, 0xbb, 0xaa, 0xaa, 0x99, 0x99,
        0x00, 0x00, 0xff, 0xff, 0xee, 0xee, 0xdd, 0xdd,
    ];
    let pos = cf.code.windows(32).position(|w| w == expected).expect("32-byte literal not found in code");
    assert_eq!(pos % 32, 0, "32-byte literal at {pos} is not 32-byte aligned");
    // Returning v256 in ymm0 skips vzeroupper.
    assert_eq!(count_vzeroupper(&cf.code[..pos]), 0);
}

#[test]
fn v256_core_ops_compile_cleanly_under_avx_and_avx2() {
    let ir_tmpl = r#"
func @v256_ops(v256, v256, v128, i32, f32) -> i32 export target_features "{feat}" {
block0(a: v256, b: v256, lo128: v128, s: i32, sf: f32):
  c = vconcat lo128, lo128
  hi = vhalf.hi a
  lo = vhalf.lo b
  rebuilt = vconcat lo, hi
  sp_i = splat.i32x8 s
  sp_f = splat.f32x8 sf
  sum_i = viadd.i32x8 rebuilt, sp_i
  xor_v = vbxor.i32x8 sum_i, c
  and_v = vband.i32x8 xor_v, b
  fsum = vfadd.f32x8 sp_f, a
  mask = vicmp.i32x8 eq and_v, sum_i
  sel = vselect mask, sum_i, fsum
  bm = vbitmask.i32x8 mask
  red = vreduce_iadd.i32x8 sel
  lane = extractlane.i32x8 sel, 5
  ins = insertlane.i32x8 sel, lane, 6
  lane6 = extractlane.i32x8 ins, 6
  t0 = iadd bm, red
  t1 = iadd t0, lane6
  return t1
}
"#;
    for (tag, triple) in [("sysv", "x86_64-unknown-linux-gnu"), ("win64", "x86_64-pc-windows-msvc")] {
        for feat in ["avx", "avx2"] {
            let ir = ir_tmpl.replace("{feat}", feat);
            let cf = compile(triple, &ir).unwrap_or_else(|e| panic!("{triple} {feat}: {e:?}"));
            assert!(count_vzeroupper(&cf.code) >= 1, "{triple} {feat}: expected vzeroupper before scalar return");
            if let Some(asm) = disasm_x86_64(&format!("ops-{tag}-{feat}"), &cf.code) {
                assert!(!asm.contains("<bad>"), "{triple} {feat}: invalid instruction:\n{asm}");
            }
        }
    }
}

#[test]
fn sysv_avx_spills_live_v256_across_win64cc_call() {
    let linux_ir = r#"
decl @w() win64cc import
func @sysv_calls_win64(i64, i64) export target_features "avx" {
block0(src: i64, dst: i64):
  v0 = load.v256 src
  v1 = load.v256 src+32
  v2 = load.v256 src+64
  v3 = load.v256 src+96
  call @w()
  a0 = vfadd.f32x8 v0, v1
  a1 = vfadd.f32x8 v2, v3
  a2 = vfadd.f32x8 a0, a1
  store a2, dst
  return
}
"#;
    let win_sysv64_ir = r#"
decl @w() import
func @win_sysv64_calls_win64(i64, i64) sysv64 export target_features "avx" {
block0(src: i64, dst: i64):
  v0 = load.v256 src
  v1 = load.v256 src+32
  v2 = load.v256 src+64
  v3 = load.v256 src+96
  call @w()
  a0 = vfadd.f32x8 v0, v1
  a1 = vfadd.f32x8 v2, v3
  a2 = vfadd.f32x8 a0, a1
  store a2, dst
  return
}
"#;

    let cases = [
        ("linux-sysv-to-win64cc", "x86_64-unknown-linux-gnu", linux_ir),
        ("win-sysv64-to-win64", "x86_64-pc-windows-msvc", win_sysv64_ir),
    ];
    for (tag, triple, ir) in cases {
        let cf = compile(triple, ir).unwrap_or_else(|e| panic!("{tag} ({triple}): {e:?}"));
        // Must emit vzeroupper before `call @w()` and before `ret`.
        assert_eq!(count_vzeroupper(&cf.code), 2, "{tag}: expected vzeroupper before call and ret");

        // Verify vzeroupper immediately precedes the call: `call rel32`
        // (0xE8), or `call [rip + w@GOTPCREL]` (0xFF 0x15) on ELF.
        let call_vzero = cf
            .code
            .windows(5)
            .position(|w| w[..3] == VZEROUPPER && (w[3] == 0xE8 || w[3..] == [0xFF, 0x15]))
            .unwrap_or_else(|| panic!("{tag}: expected `vzeroupper; call` sequence in {:02x?}", cf.code));
        assert!(call_vzero > 0, "{tag}: expected spills before vzeroupper; call");

        if let Some(asm) = disasm_x86_64(tag, &cf.code) {
            assert!(!asm.contains("<bad>"), "{tag}: invalid instruction:\n{asm}");
            let lines: Vec<&str> = asm.lines().collect();
            let vzero_idx = lines
                .iter()
                .position(|l| l.contains("vzeroupper"))
                .unwrap_or_else(|| panic!("{tag}: expected vzeroupper in:\n{asm}"));
            let call_idx = lines[vzero_idx..]
                .iter()
                .position(|l| l.contains("\tcall") || l.contains(" call "))
                .map(|off| vzero_idx + off)
                .unwrap_or_else(|| panic!("{tag}: expected call after vzeroupper in:\n{asm}"));
            assert_eq!(call_idx, vzero_idx + 1, "{tag}: expected call immediately after vzeroupper in:\n{asm}");

            let is_stack_spill_store = |l: &&str| {
                if let Some(ops) = l.split("vmovups").nth(1)
                    && let Some((dst, src)) = ops.split_once(',')
                {
                    dst.contains("ymmword ptr")
                        && (dst.contains("[rbp") || dst.contains("[rsp"))
                        && src.contains("ymm")
                } else {
                    false
                }
            };
            let is_stack_spill_reload = |l: &&str| {
                if let Some(ops) = l.split("vmovups").nth(1)
                    && let Some((dst, src)) = ops.split_once(',')
                {
                    dst.contains("ymm")
                        && src.contains("ymmword ptr")
                        && (src.contains("[rbp") || src.contains("[rsp"))
                } else {
                    false
                }
            };

            let spills_before = lines[..vzero_idx].iter().filter(|l| is_stack_spill_store(l)).count();
            let reloads_after = lines[call_idx + 1..].iter().filter(|l| is_stack_spill_reload(l)).count();
            assert!(
                spills_before >= 4,
                "{tag}: expected all 4 live v256 values spilled before vzeroupper; call, found {spills_before}:\n{asm}"
            );
            assert!(
                reloads_after >= 4,
                "{tag}: expected all 4 live v256 values reloaded after call, found {reloads_after}:\n{asm}"
            );

            let contains_reg = |hay: &str, reg: &str| {
                let bytes = hay.as_bytes();
                hay.match_indices(reg).any(|(pos, _)| {
                    bytes.get(pos + reg.len()).is_none_or(|b| !b.is_ascii_alphanumeric())
                })
            };
            // Ensure no ymm6..ymm15 is read after the call before being written after the call.
            let mut defined_after_call = [false; 16];
            for &line in &lines[call_idx + 1..] {
                let Some(mnem_idx) = line.find("ymm") else { continue };
                let rest = &line[mnem_idx..];
                // In Intel syntax, the first operand is the destination unless it is a memory store.
                let mut parts = rest.split(',');
                let dst = parts.next().unwrap_or("");
                let srcs: Vec<&str> = parts.collect();
                for s in &srcs {
                    for (r, &defined) in defined_after_call.iter().enumerate().skip(6) {
                        let name = format!("ymm{r}");
                        if contains_reg(s, &name) && !defined {
                            panic!("{tag}: {name} read across win64cc call without reload in `{line}`:\n{asm}");
                        }
                    }
                }
                if !dst.contains("ptr") {
                    for (r, defined) in defined_after_call.iter_mut().enumerate() {
                        let name = format!("ymm{r}");
                        if contains_reg(dst, &name) {
                            *defined = true;
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn win64_tls_addr_does_not_emit_vzeroupper_before_teb_read() {
    const GS_TEB_TLS: [u8; 9] = [0x65, 0x48, 0x8b, 0x0c, 0x25, 0x58, 0x00, 0x00, 0x00];

    let ir = r#"
data @tl local tls align 32 zero 32
func @win64_tls_live_v256(i64) -> i32 export target_features "avx" {
block0(src: i64):
  v0 = load.v256 src
  v1 = load.v256 src+32
  p = tls_addr @tl
  s = vfadd.f32x8 v0, v1
  store s, p
  x = extractlane.i32x8 s, 7
  return x
}
"#;
    let cf = compile("x86_64-pc-windows-msvc", ir).unwrap();
    let teb_pos = cf
        .code
        .windows(GS_TEB_TLS.len())
        .position(|w| w == GS_TEB_TLS)
        .unwrap_or_else(|| panic!("expected Win64 `mov rcx, gs:[0x58]` TEB read in {:02x?}", cf.code));

    assert_eq!(
        count_vzeroupper(&cf.code[..teb_pos]),
        0,
        "Win64 TlsAddr must NOT emit vzeroupper before gs:[0x58] TEB read"
    );
    assert_eq!(
        count_vzeroupper(&cf.code[teb_pos..]),
        1,
        "expected exactly one vzeroupper after TEB read (before ret)"
    );
    assert_eq!(count_vzeroupper(&cf.code), 1);

    if let Some(asm) = disasm_x86_64("win64-tls-live-v256", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid instruction:\n{asm}");
        let lines: Vec<&str> = asm.lines().collect();
        let teb_idx = lines
            .iter()
            .position(|l| l.contains("gs:") && l.contains("0x58"))
            .unwrap_or_else(|| panic!("expected gs:[0x58] in disassembly:\n{asm}"));
        let vzero_before_teb = lines[..teb_idx].iter().filter(|l| l.contains("vzeroupper")).count();
        let vzero_after_teb = lines[teb_idx + 1..].iter().filter(|l| l.contains("vzeroupper")).count();
        assert_eq!(vzero_before_teb, 0, "unexpected vzeroupper before gs:[0x58]:\n{asm}");
        assert_eq!(vzero_after_teb, 1, "expected exactly 1 vzeroupper before ret:\n{asm}");
    }
}

#[test]
fn avx2_int_hotset_emits_single_vex_ymm_and_gates_on_avx2() {
    let ir = r#"
decl @__forge_x86_vpshufb_256(v256, v256) -> v256 import
decl @__forge_x86_vpmaddubsw_256(v256, v256) -> v256 import
decl @__forge_x86_vpermd_256(v256, v256) -> v256 import
decl @__forge_x86_vpermq_256_147(v256) -> v256 import
decl @__forge_x86_vperm2i128_256_33(v256, v256) -> v256 import
decl @__forge_x86_vpsllvd_256(v256, v256) -> v256 import
decl @__forge_x86_vpalignr_256_4(v256, v256) -> v256 import
decl @__forge_x86_vpblendd_256_90(v256, v256) -> v256 import
decl @__forge_x86_vpmovsxbd_256(v128) -> v256 import
decl @__forge_x86_vptestz_256(v256, v256) -> i32 import
decl @__forge_x86_vpaddusb_256(v256, v256) -> v256 import
decl @__forge_x86_vinserti128_256_1(v256, v128) -> v256 import
func @hotset(v256, v256, v128, i32) -> i32 export target_features "avx2" {
block0(a: v256, b: v256, x128: v128, s: i32):
  z128 = vconst 0, 0
  zero = vconcat z128, z128
  ones128 = vconst 0xffffffffffffffff, 0xffffffffffffffff
  ones = vconcat ones128, ones128
  sp = splat.i32x8 s
  add_v = viadd.i32x8 a, b
  not_a = vbxor.i32x8 a, ones
  andn_v = vband.i32x8 not_a, add_v
  shuf = call @__forge_x86_vpshufb_256(andn_v, b)
  madd = call @__forge_x86_vpmaddubsw_256(shuf, sp)
  permd = call @__forge_x86_vpermd_256(madd, b)
  permq = call @__forge_x86_vpermq_256_147(permd)
  p2 = call @__forge_x86_vperm2i128_256_33(permq, a)
  vshl = call @__forge_x86_vpsllvd_256(p2, sp)
  al = call @__forge_x86_vpalignr_256_4(vshl, b)
  bld = call @__forge_x86_vpblendd_256_90(al, a)
  ext = call @__forge_x86_vpmovsxbd_256(x128)
  sat = call @__forge_x86_vpaddusb_256(bld, ext)
  ins = call @__forge_x86_vinserti128_256_1(sat, x128)
  neg_ins = vineg.i8x32 ins
  lt0 = vicmp.i8x32 slt ins, zero
  abs_v = vselect lt0, neg_ins, ins
  min_v = vsmin.i8x32 abs_v, b
  eq_v = vicmp.i8x32 eq min_v, a
  blv = vselect eq_v, min_v, a
  bm = vbitmask.i8x32 eq_v
  pt = call @__forge_x86_vptestz_256(blv, min_v)
  out = iadd bm, pt
  return out
}
"#;
    for (tag, triple) in [("sysv-p2c", "x86_64-unknown-linux-gnu"), ("win64-p2c", "x86_64-pc-windows-msvc")] {
        let cf = compile(triple, ir).unwrap_or_else(|e| panic!("{triple}: {e:?}"));
        assert!(count_vzeroupper(&cf.code) >= 1, "{triple}: expected vzeroupper before scalar ret");
        if let Some(asm) = disasm_x86_64(tag, &cf.code) {
            assert!(!asm.contains("<bad>"), "{triple}: invalid encoding:\n{asm}");
            for mnem in [
                "vpbroadcastd",
                "vpaddd",
                "vpandn",
                "vpshufb",
                "vpmaddubsw",
                "vpermd",
                "vpermq",
                "vperm2i128",
                "vpsllvd",
                "vpalignr",
                "vpblendd",
                "vpmovsxbd",
                "vpaddusb",
                "vinserti128",
                "vpabsb",
                "vpminsb",
                "vpcmpeqb",
                "vpblendvb",
                "vpmovmskb",
                "vptest",
            ] {
                assert!(
                    asm.lines().any(|l| l.contains(mnem) && l.contains("ymm")),
                    "{triple}: expected single-VEX YMM `{mnem}` in:\n{asm}"
                );
            }
        }
    }

    // Strict AVX2 gating: an `+avx`-only function using generic v256 integer ops
    // must NEVER emit AVX2-only YMM instructions (`vpaddd ymm`, `vpcmpeqb ymm`,
    // `vpand ymm`, `vpmovmskb r32, ymm`, `vpbroadcastd ymm`).
    let avx1_only = r#"
func @avx1_int(v256, v256, i32) -> i32 export target_features "avx" {
block0(a: v256, b: v256, s: i32):
  sp = splat.i32x8 s
  sum = viadd.i32x8 a, b
  x = vbxor.i32x8 sum, sp
  m = vicmp.i8x32 eq x, b
  sel = vselect m, x, a
  bm = vbitmask.i8x32 m
  lane = extractlane.i32x8 sel, 5
  r = iadd bm, lane
  return r
}
"#;
    let cf = compile("x86_64-unknown-linux-gnu", avx1_only).unwrap();
    if let Some(asm) = disasm_x86_64("avx1-only-no-avx2", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid encoding:\n{asm}");
        for forbidden in ["vpaddd", "vpand", "vpor", "vpxor", "vpcmpeqb", "vpmovmskb", "vpbroadcast", "vextracti128", "vinserti128"] {
            assert!(
                !asm.lines().any(|l| l.contains(forbidden) && l.contains("ymm")),
                "AVX1-only function emitted AVX2 instruction `{forbidden}` on ymm:\n{asm}"
            );
        }
    }

    // And an AVX2-only backend intrinsic MUST fail cleanly with Unsupported under `+avx` only.
    let avx2_under_avx1 = r#"
decl @__forge_x86_vpshufb_256(v256, v256) -> v256 import
func @bad_avx1(v256, v256) -> v256 export target_features "avx" {
block0(a: v256, b: v256):
  r = call @__forge_x86_vpshufb_256(a, b)
  return r
}
"#;
    let err = compile("x86_64-unknown-linux-gnu", avx2_under_avx1).unwrap_err();
    assert!(matches!(err, CodegenError::Unsupported(_)), "expected Unsupported under +avx only, got {err:?}");
}

#[test]
fn fma3_strict_feature_gating_and_fneg_fusion() {
    let cases = [
        (
            "fma-ss",
            r#"
decl @__forge_x86_vfmadd_ss(f32, f32, f32) -> f32 import
func @f(f32, f32, f32) -> f32 export{feat} {
block0(a: f32, b: f32, c: f32):
  r = call @__forge_x86_vfmadd_ss(a, b, c)
  return r
}
"#,
            "vfmadd",
        ),
        (
            "fma-sd-fneg",
            r#"
decl @__forge_x86_vfmadd_sd(f64, f64, f64) -> f64 import
func @f(f64, f64, f64) -> f64 export{feat} {
block0(a: f64, b: f64, c: f64):
  nc = fneg.f64 c
  r = call @__forge_x86_vfmadd_sd(a, b, nc)
  return r
}
"#,
            "vfmsub",
        ),
        (
            "fma-ps-128-fnmadd",
            r#"
decl @__forge_x86_vfmadd_ps_128(v128, v128, v128) -> v128 import
func @f(v128, v128, v128) -> v128 export{feat} {
block0(a: v128, b: v128, c: v128):
  na = vfneg.f32x4 a
  r = call @__forge_x86_vfmadd_ps_128(na, b, c)
  return r
}
"#,
            "vfnmadd",
        ),
        (
            "fma-pd-256-fnmsub",
            r#"
decl @__forge_x86_vfmadd_pd_256(v256, v256, v256) -> v256 import
func @f(v256, v256, v256) -> v256 export{feat} {
block0(a: v256, b: v256, c: v256):
  na = vfneg.f64x4 a
  nc = vfneg.f64x4 c
  r = call @__forge_x86_vfmadd_pd_256(na, b, nc)
  return r
}
"#,
            "vfnmsub",
        ),
    ];

    for (tag, tmpl, want_mnem) in cases {
        for bad_feat in ["", " target_features \"avx\"", " target_features \"avx2\""] {
            let ir = tmpl.replace("{feat}", bad_feat);
            let err = compile("x86_64-unknown-linux-gnu", &ir).unwrap_err();
            assert!(
                matches!(err, CodegenError::Unsupported(_)),
                "{tag} with `{bad_feat}` must fail with Unsupported, got {err:?}"
            );
        }
        let ok_ir = tmpl.replace("{feat}", " target_features \"fma\"");
        let cf = compile("x86_64-unknown-linux-gnu", &ok_ir)
            .unwrap_or_else(|e| panic!("{tag} with +fma failed: {e:?}"));
        if let Some(asm) = disasm_x86_64(tag, &cf.code) {
            assert!(!asm.contains("<bad>"), "{tag}: invalid instruction:\n{asm}");
            assert!(asm.contains(want_mnem), "{tag}: expected `{want_mnem}` in:\n{asm}");
        }
    }
}

#[test]
fn fma3_preserves_live_inputs_across_result() {
    // All three inputs remain live after the FMA, forcing either a non-clobbering
    // 132/213/231 form or an explicit vmovaps copy before the FMA.
    let ir = r#"
decl @__forge_x86_vfmadd_ps_256(v256, v256, v256) -> v256 import
func @preserve(v256, v256, v256) -> v256 export target_features "fma" {
block0(a: v256, b: v256, c: v256):
  r = call @__forge_x86_vfmadd_ps_256(a, b, c)
  s1 = vfadd.f32x8 r, a
  s2 = vfadd.f32x8 s1, b
  s3 = vfadd.f32x8 s2, c
  return s3
}
"#;
    let cf = compile("x86_64-unknown-linux-gnu", ir).unwrap();
    if let Some(asm) = disasm_x86_64("fma3-preserve-live", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid instruction:\n{asm}");
        assert!(asm.contains("vfmadd"), "expected vfmadd in:\n{asm}");
        assert!(asm.contains("vmovaps"), "expected vmovaps copy when all 3 inputs stay live:\n{asm}");
    }
}

#[test]
fn avx1_only_float_ops_emit_zero_avx2_instructions() {
    let ir = r#"
decl @__forge_x86_unpcklpd_256(v256, v256) -> v256 import
decl @__forge_x86_unpckhpd_256(v256, v256) -> v256 import
decl @__forge_x86_blendps_256_85(v256, v256) -> v256 import
decl @__forge_x86_blendvps_256(v256, v256, v256) -> v256 import
decl @__forge_x86_vtestz_ps_256(v256, v256) -> i32 import
decl @__forge_x86_cvtps2pd_256(v128) -> v256 import
decl @__forge_x86_cvtpd2ps_256(v256) -> v128 import
decl @__forge_x86_maskload_ps_256(i64, v256) -> v256 import
decl @__forge_x86_maskstore_ps_256(i64, v256, v256) import

func @avx1_float_suite(v256, v256, v128, i64, f32) -> i32 export target_features "avx" {
block0(a: v256, b: v256, c128: v128, ptr: i64, s: f32):
  sp = splat.f32x8 s
  mn = vfmin.f32x8 a, b
  mx = vfmax.f32x8 mn, sp
  fl = vfloor.f32x8 mx
  cmp = vfcmp.f32x8 lt fl, b
  bl = call @__forge_x86_blendvps_256(a, b, cmp)
  ld = call @__forge_x86_maskload_ps_256(ptr, cmp)
  add = vfadd.f32x8 bl, ld
  sub = vfsub.f32x8 bl, ld
  as_ps = call @__forge_x86_blendps_256_85(add, sub)
  call @__forge_x86_maskstore_ps_256(ptr, cmp, as_ps)
  lo = call @__forge_x86_unpcklpd_256(a, b)
  hi = call @__forge_x86_unpckhpd_256(a, b)
  hd = vfadd.f64x4 lo, hi
  w = call @__forge_x86_cvtps2pd_256(c128)
  hd2 = vfadd.f64x4 hd, w
  n128 = call @__forge_x86_cvtpd2ps_256(hd2)
  nm = vbitmask.f32x4 n128
  m = vbitmask.f32x8 as_ps
  t = call @__forge_x86_vtestz_ps_256(as_ps, cmp)
  r0 = iadd.i32 m, t
  res = iadd.i32 r0, nm
  return res
}
"#;
    let cf = compile("x86_64-unknown-linux-gnu", ir).unwrap();
    if let Some(asm) = disasm_x86_64("avx1-float-suite", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid instruction:\n{asm}");
        for expected in [
            "vminps",
            "vmaxps",
            "vroundps",
            "vcmpltps",
            "vblendvps",
            "vmaskmovps",
            "vaddsubps",
            "vhaddpd",
            "vcvtps2pd",
            "vcvtpd2ps",
            "vmovmskps",
            "vtestps",
            "vinsertf128",
        ] {
            assert!(asm.contains(expected), "expected AVX1 `{expected}` in:\n{asm}");
        }
        // Must NOT emit AVX2-only integer 256-bit instructions or register-source vbroadcastss.
        for forbidden in ["vpand\tymm", "vpor\tymm", "vpxor\tymm", "vinserti128", "vbroadcastss\tymm"] {
            assert!(!asm.contains(forbidden), "forbidden AVX2 op `{forbidden}` in AVX1 function:\n{asm}");
        }
    }
}

#[test]
fn avx2_vicmp_folds_memory_operands_and_128bit_splat_uses_vpbroadcastb() {
    let ir = r#"
func @scan_eq(i64, i8) -> i32 export target_features "avx,avx2" {
block0(ptr: i64, needle: i8):
  splat128 = splat.i8x16 needle
  v128 = load.v128 notrap ptr
  eq128 = vicmp.i8x16 eq v128, splat128
  m128 = vbitmask.i8x16 eq128
  splat256 = splat.i8x32 needle
  v256 = load.v256 notrap ptr+16
  eq256 = vicmp.i8x32 eq v256, splat256
  m256 = vbitmask.i8x32 eq256
  res = bor m128, m256
  return res
}
"#;
    let f = compile("x86_64-unknown-linux-gnu", ir).expect("compile");
    if let Some(asm) = disasm_x86_64("vicmp_mem_fold", &f.code) {
        let norm = asm.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(norm.contains("vpbroadcastb xmm"), "expected 128-bit vpbroadcastb:\n{asm}");
        assert!(norm.contains("vpcmpeqb xmm") && norm.contains("xmmword ptr"), "expected folded 128-bit vpcmpeqb [mem]:\n{asm}");
        assert!(norm.contains("vpcmpeqb ymm") && norm.contains("ymmword ptr"), "expected folded 256-bit vpcmpeqb [mem]:\n{asm}");
        assert!(
            !norm.contains("vmovdqu") && !norm.contains("vmovups") && !norm.contains("vmovupd"),
            "expected no separate vector loads:\n{asm}",
        );
        assert!(!norm.contains("vpshufb"), "expected no pshufb splat under AVX2:\n{asm}");
    }
}

#[test]
fn avx2_vpermps_256_is_one_vpermps_with_the_index_in_vvvv() {
    // LLVM's `llvm.x86.avx2.permps(src, idx)` is `vpermps ymm1, ymm2(idx),
    // ymm3/m256(src)`: the index goes in VEX.vvvv, the source in ModRM.rm.
    let ir = |feature: &str| {
        format!(
            r#"
decl @__forge_x86_vpermps_256(v256, v256) -> v256 import
func @permps(v256, v256) -> v256 export target_features "{feature}" {{
block0(src: v256, idx: v256):
  r = call @__forge_x86_vpermps_256(src, idx)
  return r
}}
func @permps_mem(i64, i64, i64) export target_features "{feature}" {{
block0(src_p: i64, idx_p: i64, out: i64):
  src = load.v256 notrap src_p
  idx = load.v256 notrap idx_p
  r = call @__forge_x86_vpermps_256(src, idx)
  store notrap r, out
  return
}}
"#
        )
    };
    let avx2 = ir("avx2");

    // SysV: `src` arrives in ymm0, `idx` in ymm1. `vpermps ymm0, ymm1, ymm0`
    // (VEX.256.66.0F38.W0 16 /r, vvvv = ~1) and `ret`: no stack, no lanes.
    let cf = compile_named("x86_64-unknown-linux-gnu", &avx2, "permps").unwrap();
    assert_eq!(cf.code, [0xC4, 0xE2, 0x75, 0x16, 0xC0, 0xC3], "expected `vpermps ymm0, ymm1, ymm0; ret`");

    // Loaded operands: the register loaded from `[rsi]` (idx) is the
    // middle operand, the one from `[rdi]` (src) the last.
    let cf = compile_named("x86_64-unknown-linux-gnu", &avx2, "permps_mem").unwrap();
    if let Some(asm) = disasm_x86_64("vpermps-mem", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid encoding:\n{asm}");
        // `(mnemonic, operands)` of each instruction, in LLVM's or GNU's format.
        let insns: Vec<(&str, Vec<&str>)> = asm
            .lines()
            .filter_map(|l| {
                let m = l.split_whitespace().find(|w| w.starts_with('v') && w.chars().all(|c| c.is_ascii_alphanumeric()))?;
                let ops = l[l.find(m)? + m.len()..].split(',').map(str::trim).filter(|o| !o.is_empty()).collect();
                Some((m, ops))
            })
            .collect();
        for (m, ops) in &insns {
            assert!(!matches!(*m, "vmovss" | "vextractps" | "vinsertps"), "unexpected lane `{m}`:\n{asm}");
            assert!(!ops.iter().any(|o| o.contains("rsp")), "unexpected stack access:\n{asm}");
        }
        let loaded = |base: &str| {
            insns
                .iter()
                .find(|(m, ops)| *m == "vmovups" && ops.get(1).is_some_and(|o| o.contains(&format!("[{base}]"))))
                .map(|(_, ops)| ops[0])
                .unwrap_or_else(|| panic!("no load from [{base}]:\n{asm}"))
        };
        let (src, idx) = (loaded("rdi"), loaded("rsi"));
        let perms: Vec<&Vec<&str>> = insns.iter().filter(|(m, _)| *m == "vpermps").map(|(_, ops)| ops).collect();
        assert_eq!(perms.len(), 1, "expected one vpermps:\n{asm}");
        assert_eq!(perms[0][1..], [idx, src], "index must be in vvvv, source in r/m:\n{asm}");
    }

    // `vpermps` is AVX2: an `avx`-only function must not get it.
    let err = compile_named("x86_64-unknown-linux-gnu", &ir("avx"), "permps").unwrap_err();
    assert!(matches!(err, CodegenError::Unsupported(_)), "expected Unsupported, got {err:?}");
}

#[test]
fn avx2_v256_utof_varshift_vpmovzx_and_shufps_disassemble_cleanly() {
    let ir = r#"
func @dequant_v256(v128, v256, v256, v256) -> v256 export target_features "avx2" {
block0(bytes8: v128, shl: v256, shr: v256, sra: v256):
  z = vconst 0, 0
  lo = shuffle bytes8, z, [0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3, 16, 16, 16]
  hi = shuffle bytes8, z, [4, 16, 16, 16, 5, 16, 16, 16, 6, 16, 16, 16, 7, 16, 16, 16]
  w = vconcat lo, hi
  a = vishl.i32x8 w, shl
  b = vushr.i32x8 a, shr
  c = vsshr.i32x8 b, sra
  f = vutof.f32x8 c
  return f
}
func @deinterleave_v128(v128, v128) -> v128 export target_features "avx2" {
block0(a: v128, b: v128):
  r = shuffle a, b, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]
  return r
}
"#;
    let cf = compile_named("x86_64-unknown-linux-gnu", ir, "dequant_v256").unwrap();
    if let Some(asm) = disasm_x86_64("avx2-dequant-v256", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid encoding:\n{asm}");
        for want in ["vpmovzxbd", "vpsllvd", "vpsrlvd", "vpsravd", "vcvtdq2ps", "ymm"] {
            assert!(asm.contains(want), "expected `{want}` in disassembly:\n{asm}");
        }
    }

    let cf_shuf = compile_named("x86_64-unknown-linux-gnu", ir, "deinterleave_v128").unwrap();
    if let Some(asm) = disasm_x86_64("avx2-shufps-v128", &cf_shuf.code) {
        assert!(!asm.contains("<bad>"), "invalid encoding:\n{asm}");
        assert!(asm.contains("vshufps"), "expected `vshufps` in disassembly:\n{asm}");
    }
}

#[test]
fn vzeroupper_cfg_dirty_upper_dataflow_and_dual_entry_epilogue() {
    let sysv = "x86_64-unknown-linux-gnu";

    // (a) Calls executed before any YMM op emit ZERO `vzeroupper`; only the
    // return after the YMM op emits one.
    let pre_calls = r#"
decl @setup(i64) -> i64 import
func @calls_before_ymm(i64, i64) -> i64 export target_features "avx" {
block0(p: i64, x: i64):
  a = call @setup(x)
  b = call @setup(a)
  v = load.v256 p
  store v, p+32
  return b
}
"#;
    let cf = compile(sysv, pre_calls).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 1, "calls before any YMM op must emit 0 vzerouppers (only 1 before ret): {:02x?}", cf.code);

    // (b) Call after YMM emits 1 `vzeroupper`, and a second consecutive call
    // without intervening YMM op emits NO second `vzeroupper`; final return
    // after the clean call also emits NO `vzeroupper`!
    let consec = r#"
decl @c1(i64) -> i64 import
decl @c2(i64) -> i64 import
func @after_ymm_consec(i64, i64) -> i64 export target_features "avx" {
block0(p: i64, x: i64):
  v = load.v256 p
  store v, p+32
  a = call @c1(x)
  b = call @c2(a)
  return b
}
"#;
    let cf = compile(sysv, consec).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 1, "expected exactly 1 vzeroupper (before @c1 only, clean @c2 and clean ret): {:02x?}", cf.code);

    // (c) Loop backedge from a YMM op back to a pre-call block propagates
    // `dirty_upper = true` across the backedge so the call inside the loop
    // emits `vzeroupper`!
    let loop_backedge = r#"
decl @step(i64) -> i64 import
func @loop_dirty_backedge(i64, i64) -> i64 export target_features "avx" {
block0(p: i64, n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  k = icmp ult i, n
  brif k, block2, block3
block2:
  _r = call @step(i)
  v = load.v256 p
  store v, p+32
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return i
}
"#;
    let cf = compile(sysv, loop_backedge).unwrap();
    assert!(
        count_vzeroupper(&cf.code) >= 2,
        "loop backedge from YMM op must mark block1 dirty so both `@step` and `return` emit vzeroupper: {:02x?}",
        cf.code
    );

    // (d) Call returning `v256` sets `dirty_upper = true` after the call.
    let call_ret_v256 = r#"
decl @make_v256() -> v256 import
decl @bar() import
func @dirty_from_v256_ret(i64) export target_features "avx" {
block0(p: i64):
  v = call @make_v256()
  call @bar()
  return
}
"#;
    let cf = compile(sysv, call_ret_v256).unwrap();
    assert_eq!(
        count_vzeroupper(&cf.code),
        1,
        "v256-returning call dirties upper state before @bar (0 before @make_v256, 1 before @bar, 0 before clean ret): {:02x?}",
        cf.code
    );

    // (e) Dual-entry shared epilogue: one dirty return path and one clean
    // return path with enough callee-saved pushes to share the epilogue emit
    // only 1 `vzeroupper` (clean return skips `vzeroupper`).
    let dual_epilogue = r#"
decl @side(i64) -> i64 import
func @dual_epilogue(i64, i64, i64, i64, i64, i64) -> i64 export target_features "avx" {
block0(p: i64, c: i64, a: i64, b: i64, d: i64, e: i64):
  r = call @side(a)
  s0 = iadd r, b
  s1 = iadd s0, d
  s2 = iadd s1, e
  brif c, block1, block2
block1:
  v = load.v256 p
  store v, p+32
  return s2
block2:
  return s1
}
"#;
    let cf = compile(sysv, dual_epilogue).unwrap();
    assert_eq!(
        count_vzeroupper(&cf.code),
        1,
        "dual-entry shared epilogue must emit only 1 vzeroupper (dirty path only): {:02x?}",
        cf.code
    );
}
