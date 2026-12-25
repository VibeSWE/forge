//! Regression tests for x86-64 register coalescing, zero-extension propagation
//! through block parameters, and pure edge sinking (issue #1531: `str::chars()`
//! UTF-8 decoding loop).

mod common;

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
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(cf.relocs.is_empty());
    cf
}

/// Disassembles `code` in Intel syntax with `clang` and `objdump`, when both are available.
fn disasm(tag: &str, code: &[u8]) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let s = dir.join(format!("x64-chars-{tag}.s"));
    let o = dir.join(format!("x64-chars-{tag}.o"));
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
    od.status.success().then(|| String::from_utf8_lossy(&od.stdout).to_ascii_lowercase())
}

fn contains_bytes(code: &[u8], needle: &[u8]) -> bool {
    code.windows(needle.len()).any(|w| w == needle)
}

/// Runs a compiled `(ptr, len) -> u64` x86-64 function on byte slices (native
/// x86-64 Linux or Rosetta on macOS) and verifies exact return values.
fn run_bytes_cases(tag: &str, cf: &CompiledFunction, cases: &[(&[u8], u64)]) {
    let arch: &[&str] = if cfg!(target_os = "macos") {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[]
    } else {
        return;
    };
    let sym = if cfg!(target_os = "macos") { "_f0" } else { "f0" };
    let bytes: Vec<_> = common::image(cf).iter().map(|b| b.to_string()).collect();
    let asm = format!(".text\n.globl {sym}\n.p2align 4\n{sym}: .byte {}\n", bytes.join(","));
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\nuint64_t f0(const uint8_t *, uint64_t);\nint main(void) {\n int bad = 0;\n");
    for (i, (input, want)) in cases.iter().enumerate() {
        let arr: Vec<_> = input.iter().map(|b| b.to_string()).collect();
        if input.is_empty() {
            writeln!(c, " {{ uint8_t d0 = 0; uint64_t y = f0(&d0, 0); if (y != {want}ull) {{ bad = 1; printf(\"case {i}: got %llu want {want}\\n\", (unsigned long long)y); }} }}").unwrap();
        } else {
            writeln!(
                c,
                " {{ static const uint8_t d{i}[] = {{{}}}; uint64_t y = f0(d{i}, {}); if (y != {want}ull) {{ bad = 1; printf(\"case {i}: got %llu want {want}\\n\", (unsigned long long)y); }} }}",
                arr.join(","),
                input.len()
            )
            .unwrap();
        }
    }
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, src, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-chars-{tag}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&src, c).unwrap();
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&src).arg("-o").arg(&exe).output();
    if built.is_ok_and(|b| b.status.success())
        && let Ok(out) = Command::new(&exe).output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    }
    for f in [s, src, exe] {
        let _ = std::fs::remove_file(f);
    }
}

/// Runs a compiled `(u64, u64) -> u64` x86-64 function on integer pairs.
fn run_u64_cases(tag: &str, cf: &CompiledFunction, cases: &[(u64, u64, u64)]) {
    let arch: &[&str] = if cfg!(target_os = "macos") {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[]
    } else {
        return;
    };
    let sym = if cfg!(target_os = "macos") { "_f0" } else { "f0" };
    let bytes: Vec<_> = common::image(cf).iter().map(|b| b.to_string()).collect();
    let asm = format!(".text\n.globl {sym}\n.p2align 4\n{sym}: .byte {}\n", bytes.join(","));
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\nuint64_t f0(uint64_t, uint64_t);\nint main(void) {\n int bad = 0;\n");
    for (i, &(a, b, want)) in cases.iter().enumerate() {
        writeln!(
            c,
            " {{ uint64_t y = f0({a}ull, {b}ull); if (y != {want}ull) {{ bad = 1; printf(\"case {i}: got 0x%llx want 0x{want:x}\\n\", (unsigned long long)y); }} }}"
        )
        .unwrap();
    }
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, src, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-chars-{tag}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&src, c).unwrap();
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&src).arg("-o").arg(&exe).output();
    if built.is_ok_and(|b| b.status.success())
        && let Ok(out) = Command::new(&exe).output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    }
    for f in [s, src, exe] {
        let _ = std::fs::remove_file(f);
    }
}

/// Optimized Forge IR for `pub fn decode_sum(s: &str) -> usize { s.chars().fold(0, |a, c| a + c as usize) }`.
const DECODE_SUM_IR: &str = r#"
func @decode_sum(i64, i64) -> i64 export {
  noalias_args 0
block0(v0: i64, v1: i64):
  v2 = nonnull.i64 v0
  v3 = iadd v1, v2
  v4 = iconst.i64 0
  jump block1(v2, v4)
block1(v5: i64, v6: i64):
  v7 = nonnull.i64 v5
  v8 = icmp eq v3, v7
  brif v8, block11, block2
block2:
  v9 = iconst.i64 1
  v10 = load.i8 notrap aligned v5
  v11 = iconst.i8 128
  v12 = icmp ult v10, v11
  brif v12, block3, block4
block3:
  v13 = iadd v7, v9
  v14 = uext.i32 v10
  jump block10(v14, v13)
block4:
  v15 = iadd v7, v9
  v16 = nonnull.i64 v15
  v17 = icmp eq v3, v16
  jump block5
block5:
  v18 = iconst.i8 31
  v19 = band v10, v18
  v20 = uext.i32 v19
  v21 = iconst.i64 2
  v22 = iadd v7, v21
  v23 = load.i8 notrap aligned v5+1
  v24 = iconst.i32 6
  v25 = ishl v20, v24
  v26 = iconst.i8 63
  v27 = band v23, v26
  v28 = uext.i32 v27
  v29 = bor v25, v28
  v30 = iconst.i8 224
  v31 = icmp uge v10, v30
  brif v31, block6, block10(v29, v22)
block6:
  v32 = nonnull.i64 v22
  v33 = icmp eq v3, v32
  jump block7
block7:
  v34 = iconst.i64 3
  v35 = iadd v7, v34
  v36 = load.i8 notrap aligned v5+2
  v37 = ishl v28, v24
  v38 = band v26, v36
  v39 = uext.i32 v38
  v40 = bor v37, v39
  v41 = iconst.i32 12
  v42 = ishl v20, v41
  v43 = bor v40, v42
  v44 = iconst.i8 240
  v45 = icmp uge v10, v44
  brif v45, block8, block10(v43, v35)
block8:
  v46 = nonnull.i64 v35
  v47 = icmp eq v3, v46
  jump block9
block9:
  v48 = iconst.i64 4
  v49 = iadd v7, v48
  v50 = load.i8 notrap aligned v5+3
  v51 = iconst.i32 7
  v52 = band v20, v51
  v53 = iconst.i32 18
  v54 = ishl v52, v53
  v55 = ishl v40, v24
  v56 = bor v55, v54
  v57 = band v26, v50
  v58 = uext.i32 v57
  v59 = bor v56, v58
  jump block10(v59, v49)
block10(v60: i32, v61: i64):
  v62 = uext.i64 v60
  v63 = iadd v6, v62
  jump block1(v61, v63)
block11:
  return v6
}
"#;

#[test]
fn decode_sum_utf8_loop_avoids_ascii_copy_and_uses_inplace_pointer_adds() {
    let cf = compile(DECODE_SUM_IR);

    // The 1-byte ASCII fast path must step `rdi` in place with zero register
    // copies (`inc rdi` goes directly to `add rax, rcx` or `jmp` to it, with
    // no `mov r10, rcx; mov ecx, r10d` round-trip).
    let inc_to_add = contains_bytes(&cf.code, &[0x48, 0xff, 0xc7, 0x48, 0x01, 0xc8]);
    let inc_to_jmp = contains_bytes(&cf.code, &[0x48, 0xff, 0xc7, 0xeb]);
    assert!(
        inc_to_add || inc_to_jmp,
        "expected copy-free `inc rdi` on 1-byte ASCII path: {:02x?}",
        cf.code
    );
    assert!(
        contains_bytes(&cf.code, &[0x48, 0x01, 0xc8, 0x48, 0x39, 0xfe]),
        "expected copy-free `add rax, rcx; cmp rsi, rdi` at join: {:02x?}",
        cf.code
    );
    // Multi-byte pointer advances must update `rdi` in place (`add rdi, 2/3/4`)
    // instead of `lea r8, [rdi+k]; mov rdi, r8`.
    for imm in [2u8, 3u8, 4u8] {
        assert!(
            contains_bytes(&cf.code, &[0x48, 0x83, 0xc7, imm]),
            "expected in-place `add rdi, {imm}`: {:02x?}",
            cf.code
        );
    }

    if let Some(asm) = disasm("decode_sum", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid encoding:\n{asm}");
        assert!(
            !asm.lines().any(|l| l.split_whitespace().any(|w| w == "lea")),
            "unexpected `lea` in decode_sum (pointer advances should be in-place `add rdi, k`):\n{asm}"
        );
        // Check there is no register copy after `inc rdi` on the 1-byte path.
        let lines: Vec<&str> = asm.lines().collect();
        let inc_idx = lines
            .iter()
            .position(|l| l.contains("inc") && l.contains("rdi"))
            .unwrap_or_else(|| panic!("missing `inc rdi`:\n{asm}"));
        let next = lines[inc_idx + 1];
        assert!(
            (next.contains("add") && next.contains("rax")) || next.contains("jmp"),
            "expected `add rax, ...` or `jmp` immediately after `inc rdi` with no copy:\n{asm}"
        );
    }

    // Functional parity across 1-, 2-, 3-, and 4-byte UTF-8 sequences.
    let samples = [
        "",
        "Sing, goddess, the anger of Peleus' son Achilles, the accursed anger that brought countless sorrows upon the Achaeans.",
        "\u{03bc}\u{1fc6}\u{03bd}\u{03b9}\u{03bd} \u{1f04}\u{03b5}\u{03b9}\u{03b4}\u{03b5} \u{03b8}\u{03b5}\u{1f70} \u{03a0}\u{03b7}\u{03bb}\u{03b7}\u{03ca}\u{03ac}\u{03b4}\u{03b5}\u{03c9} \u{1f08}\u{03c7}\u{03b9}\u{03bb}\u{1fc6}\u{03bf}\u{03c2}",
        "\u{65e5}\u{672c}\u{8a9e}\u{20ac}\u{2122}",
        "\u{1f980}\u{1f525}\u{1f680}\u{2728}",
        "a\u{00e9}\u{03b1}\u{4e2d}\u{1f600}z",
    ];
    let cases: Vec<(&[u8], u64)> = samples
        .iter()
        .map(|s| (s.as_bytes(), s.chars().fold(0u64, |a, c| a + c as u64)))
        .collect();
    run_bytes_cases("decode_sum", &cf, &cases);
}

#[test]
fn param_zext_keeps_extension_when_any_incoming_edge_is_not_zero_extended() {
    // Soundness check: `v0` is a 64-bit entry parameter whose upper 32 bits may
    // be nonzero. Branch 1 passes `trunc.i32 v0` (NOT known zero-extended) and
    // branch 2 passes an `iconst.i32` (known zero-extended). The join's
    // `uext.i64` must still zero the upper 32 bits.
    let ir = r#"
func @mixed_zext(i64, i64) -> i64 export {
block0(x: i64, flag: i64):
  z = iconst.i64 0
  c = icmp ne flag, z
  brif c, block1, block2
block1:
  t = trunc.i32 x
  jump block3(t)
block2:
  k = iconst.i32 7
  jump block3(k)
block3(p: i32):
  r = uext.i64 p
  return r
}
"#;
    let cf = compile(ir);
    run_u64_cases(
        "mixed_zext",
        &cf,
        &[
            (0xdead_beef_0000_0042, 1, 0x42),
            (0xffff_ffff_8000_0001, 1, 0x8000_0001),
            (0xdead_beef_1234_5678, 0, 7),
        ],
    );
}

#[test]
fn param_zext_eliminates_join_uext_when_all_edges_are_zero_extended() {
    // Both incoming edges produce zero-extended 32-bit values (`bor.i32` and
    // `iconst.i32`), so `uext.i64` at the join needs no extra 32-bit move.
    let all_ir = r#"
func @all_zext(i64, i64) -> i64 export {
block0(x: i64, flag: i64):
  z = iconst.i64 0
  c = icmp ne flag, z
  brif c, block1, block2
block1:
  t = trunc.i32 x
  m = iconst.i32 1
  o = bor t, m
  jump block3(o)
block2:
  k = iconst.i32 7
  jump block3(k)
block3(p: i32):
  r = uext.i64 p
  s = iadd r, flag
  return s
}
"#;
    let mixed_ir = r#"
func @mixed_zext_cmp(i64, i64) -> i64 export {
block0(x: i64, flag: i64):
  z = iconst.i64 0
  c = icmp ne flag, z
  brif c, block1, block2
block1:
  t = trunc.i32 x
  jump block3(t)
block2:
  k = iconst.i32 7
  jump block3(k)
block3(p: i32):
  r = uext.i64 p
  s = iadd r, flag
  return s
}
"#;
    let cf = compile(all_ir);
    let cf_mixed = compile(mixed_ir);
    // In `all_zext`, block3's `uext.i64` is elided so the join folds straight
    // into `lea rax, [rdi + rsi]; ret` (`48 8d 04 37 c3`) with zero 32-bit
    // zero-extension move, whereas `mixed_zext_cmp` must emit a 32-bit `mov`
    // before the add/lea.
    assert!(
        contains_bytes(&cf.code, &[0xbf, 0x07, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x04, 0x37, 0xc3]),
        "expected `mov edi, 7; lea rax, [rdi + rsi]; ret` with no join zero-ext in all_zext: {:02x?}",
        cf.code
    );
    assert!(
        !contains_bytes(&cf_mixed.code, &[0xbf, 0x07, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x04, 0x37, 0xc3]),
        "expected join zero-ext before add/lea in mixed_zext_cmp: {:02x?}",
        cf_mixed.code
    );
    if let (Some(asm_all), Some(asm_mixed)) = (disasm("all_zext", &cf.code), disasm("mixed_zext_cmp", &cf_mixed.code)) {
        assert!(!asm_all.contains("<bad>"), "invalid encoding:\n{asm_all}");
        assert!(!asm_mixed.contains("<bad>"), "invalid encoding:\n{asm_mixed}");
        let prev_of_join_op = |asm: &str| -> String {
            let lines: Vec<&str> = asm.lines().filter(|l| l.contains('\t')).collect();
            let op_idx = lines
                .iter()
                .rposition(|l| l.split_whitespace().any(|w| w == "add" || w == "lea"))
                .unwrap_or_else(|| panic!("missing `add`/`lea`:\n{asm}"));
            lines[op_idx - 1].split_whitespace().collect::<Vec<_>>().join(" ")
        };
        let all_prev = prev_of_join_op(&asm_all);
        let mixed_prev = prev_of_join_op(&asm_mixed);
        assert!(
            !all_prev.contains("mov eax,"),
            "expected no 32-bit zero-extending `mov eax, ...` before join add/lea in all_zext:\n{asm_all}"
        );
        assert!(
            mixed_prev.contains("mov eax,"),
            "expected 32-bit zero-extending `mov eax, ...` before join add/lea in mixed_zext_cmp:\n{asm_mixed}"
        );
    }
    run_u64_cases(
        "all_zext",
        &cf,
        &[
            (0xdead_beef_0000_0042, 1, 0x44),
            (0xffff_ffff_8000_0000, 1, 0x8000_0002),
            (0xdead_beef_1234_5678, 0, 7),
        ],
    );
}

#[test]
fn value_switch_signed_table_load_does_not_mark_narrow_join_param_zext() {
    // Regression for `value_switches`: `table_op` selects `LoadOp::S8L`
    // (`movsx r32, byte`) for an `i16` lookup table when all entries fit in a
    // signed byte (0xFFFF = -1, 0xFF80 = -128). Bits 16..31 are set by `movsx`,
    // so the join block parameter `p: i16` must NOT be marked `param_zext`.
    let ir_i16 = r#"
func @vs_i16(i64, i64) -> i64 export {
block0(x: i64, unused: i64):
  switch x, block5 [0: block1, 1: block2, 2: block3, 3: block4]
block1:
  k0 = iconst.i16 65535
  jump block6(k0)
block2:
  k1 = iconst.i16 1
  jump block6(k1)
block3:
  k2 = iconst.i16 65408
  jump block6(k2)
block4:
  k3 = iconst.i16 2
  jump block6(k3)
block5:
  k4 = iconst.i16 0
  jump block6(k4)
block6(p: i16):
  r = uext.i64 p
  return r
}
"#;
    let cf_i16 = compile(ir_i16);
    // Lock the regression test to the signed byte table load (`LoadOp::S8L` -> `movsx r32, byte`).
    assert!(
        contains_bytes(&cf_i16.code, &[0x0f, 0xbe]),
        "expected signed-byte table load (`movsx`, 0f be) in vs_i16: {:02x?}",
        cf_i16.code
    );
    run_u64_cases(
        "vs_i16",
        &cf_i16,
        &[
            (0, 0, 0xffff),
            (1, 0, 1),
            (2, 0, 0xff80),
            (3, 0, 2),
            (4, 0, 0),
            (99, 0, 0),
        ],
    );

    // Same pattern with `i8` values that have the high bit set (`0xFF`, `0x80`),
    // plus transitive propagation through a second join block parameter.
    let ir_i8 = r#"
func @vs_i8(i64, i64) -> i64 export {
block0(x: i64, flag: i64):
  switch x, block5 [0: block1, 1: block2, 2: block3, 3: block4]
block1:
  k0 = iconst.i8 255
  jump block6(k0)
block2:
  k1 = iconst.i8 1
  jump block6(k1)
block3:
  k2 = iconst.i8 128
  jump block6(k2)
block4:
  k3 = iconst.i8 2
  jump block6(k3)
block5:
  k4 = iconst.i8 0
  jump block6(k4)
block6(p: i8):
  z = iconst.i64 0
  c = icmp ne flag, z
  brif c, block7(p), block8
block8:
  k5 = iconst.i8 7
  jump block7(k5)
block7(q: i8):
  r = uext.i64 q
  return r
}
"#;
    let cf_i8 = compile(ir_i8);
    run_u64_cases(
        "vs_i8",
        &cf_i8,
        &[
            (0, 1, 0xff),
            (1, 1, 1),
            (2, 1, 0x80),
            (3, 1, 2),
            (4, 1, 0),
            (0, 0, 7),
        ],
    );
}

#[test]
fn narrow_loop_phi_zext_soundness_and_propagation() {
    // Wrapping `i8` loop counter: `iadd.i8` is computed in 32-bit GPRs and does
    // NOT clear bits 8..31 on wraparound (255 + 1 = 256), so `param_zext` must
    // stay false and `uext.i64` must mask to 8 bits.
    let wrapping_i8_ir = r#"
func @wrap_i8(i64, i64) -> i64 export {
block0(n: i64, init: i64):
  z = iconst.i64 0
  t = trunc.i8 init
  b0 = iconst.i8 0
  jump block1(z, b0)
block1(i: i64, acc: i8):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  one64 = iconst.i64 1
  one8 = iconst.i8 1
  i1 = iadd i, one64
  acc1 = iadd acc, one8
  jump block1(i1, acc1)
block3:
  r = uext.i64 acc
  return r
}
"#;
    let cf_wrap_i8 = compile(wrapping_i8_ir);
    run_u64_cases("wrap_i8", &cf_wrap_i8, &[(0, 0, 0), (255, 0, 255), (256, 0, 0), (300, 0, 44)]);

    // Wrapping `i16` loop counter: `iadd.i16` does not clear bits 16..31.
    let wrapping_i16_ir = r#"
func @wrap_i16(i64, i64) -> i64 export {
block0(n: i64, unused: i64):
  z = iconst.i64 0
  b0 = iconst.i16 0
  jump block1(z, b0)
block1(i: i64, acc: i16):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  one64 = iconst.i64 1
  step16 = iconst.i16 16384
  i1 = iadd i, one64
  acc1 = iadd acc, step16
  jump block1(i1, acc1)
block3:
  r = uext.i64 acc
  return r
}
"#;
    let cf_wrap_i16 = compile(wrapping_i16_ir);
    run_u64_cases(
        "wrap_i16",
        &cf_wrap_i16,
        &[(0, 0, 0), (3, 0, 49152), (4, 0, 0), (5, 0, 16384)],
    );

    // Zero-extended `i8` loop phi fed only by `iconst.i8` and `load.i8`:
    // `param_zext` propagates through the loop phi so the exit `uext.i64`
    // emits no extra `movzx` after the loop.
    let zext_i8_loop_ir = r#"
func @last_byte_i8(i64, i64) -> i64 export {
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  b0 = iconst.i8 0
  jump block1(z, b0)
block1(i: i64, last: i8):
  c = icmp ult i, len
  brif c, block2, block3
block2:
  p = iadd ptr, i
  v = load.i8 notrap aligned p
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1, v)
block3:
  r = uext.i64 last
  return r
}
"#;
    let cf_zext_i8 = compile(zext_i8_loop_ir);
    // Only the single `movzx` for `load.i8` inside the loop, no second `movzx` at block3.
    let movzx_count = cf_zext_i8.code.windows(2).filter(|w| *w == [0x0f, 0xb6]).count();
    assert_eq!(movzx_count, 1, "expected only one `movzx` (for load.i8), got {movzx_count}: {:02x?}", cf_zext_i8.code);
    run_bytes_cases("last_byte_i8", &cf_zext_i8, &[(b"", 0), (b"\x01\x7f\xff", 0xff), (b"\x80", 0x80)]);
}
