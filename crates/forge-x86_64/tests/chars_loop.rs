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
    // (A test runs others in a process of its own, with the same tags.)
    let [s, o] = ["s", "o"].map(|e| dir.join(format!("x64-chars-{}-{tag}.{e}", std::process::id())));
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
    let [s, src, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-chars-{}-{tag}.{e}", std::process::id())));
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
    let [s, src, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-chars-{}-{tag}.{e}", std::process::id())));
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
fn count_disjunction_uses_carry_once_including_overlapping_tests() {
    let ir = r#"
func @count_or(i64, i64) -> i64 export {
block0(x: i64, n: i64):
  k = iconst.i64 12
  p = icmp ule x, k
  j = iconst.i64 5
  q = icmp uge x, j
  one = iconst.i8 1
  any = select p, one, q
  step = uext.i64 any
  r = iadd n, step
  return r
}
"#;
    let cf = compile(ir);
    let adc_zero = |w: &[u8]| w[0] & 0xfe == 0x48 && w[1] == 0x83 && w[2] & 0xf8 == 0xd0 && w[3] == 0;
    assert!(cf.code.windows(4).any(adc_zero), "expected adc r64, 0: {:02x?}", cf.code);
    run_u64_cases("count_or", &cf, &[(0, 7, 8), (5, 7, 8), (12, u64::MAX, 0), (13, 7, 8)]);

    let gap = compile(&ir.replace("i64 5", "i64 19"));
    run_u64_cases("count_gap", &gap, &[(12, 3, 4), (13, 3, 3), (18, 3, 3), (19, 3, 4)]);
    // No unsigned value can stand in for a true test against a zero limit.
    let empty = compile(&ir.replace("ule x", "ult x").replace("i64 12", "i64 0"));
    run_u64_cases("count_empty", &empty, &[(0, 7, 7), (4, 7, 7), (5, 7, 8)]);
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

/// A loop with two exits keeps its values in the registers they come back in,
/// whichever way its tests are written: no copies, and no jump over them, on
/// the way back.
#[test]
fn loop_with_two_exits_has_no_copies_on_its_back_edge() {
    let again = "block3(i1, zr1, zi1, tr1, ti1)";
    for (count, limit) in [
        ("slt i1, k\n  brif go, block4, block5".to_string(), format!("le s, lim\n  brif small, {again}, block5")),
        ("sge i1, k\n  brif go, block5, block4".to_string(), format!("gt s, lim\n  brif small, block5, {again}")),
    ] {
        let cf = compile(&format!(
            r#"
func @orbit(f64, f64, f64, i32) -> f64 export {{
block0(cr: f64, ci: f64, lim: f64, n: i32):
  z = fconst.f64 0
  c0 = iconst.i32 0
  jump block1(c0, z)
block1(y: i32, acc: f64):
  more = icmp slt y, n
  brif more, block2, block6
block2:
  jump block3(c0, z, z, z, z)
block3(i: i32, zr: f64, zi: f64, tr: f64, ti: f64):
  a = fadd zr, zr
  b = fmul a, zi
  zi1 = fadd b, ci
  d = fsub tr, ti
  zr1 = fadd d, cr
  tr1 = fmul zr1, zr1
  ti1 = fmul zi1, zi1
  one = iconst.i32 1
  i1 = iadd i, one
  s = fadd tr1, ti1
  k = iconst.i32 50
  go = icmp {count}
block4:
  small = fcmp {limit}
block5:
  acc1 = fadd acc, s
  y1 = iadd y, one
  jump block1(y1, acc1)
block6:
  return acc
}}
"#
        ));
        // `ucomisd xmm, xmm`, then `jae` or `jbe` back to the start of the loop.
        let closes = |w: &[u8]| w[..2] == [0x0f, 0x2e] && w[2] >= 0xc0 && matches!(w[3], 0x73 | 0x76) && w[4] >= 0x80;
        assert!(cf.code.windows(5).any(closes), "expected a copy-free back edge: {:02x?}", cf.code);
    }
}

/// Optimized Forge IR for `s.chars().rev().fold(7, |h, c| h * 31 + c as u64)`.
const DECODE_REV_IR: &str = r#"
func @decode_rev(i64, i64) -> i64 export {
  noalias_args 0
block0(v0: i64, v1: i64):
  v2 = nonnull.i64 v0
  v3 = iconst.i64 7
  v4 = iadd v1, v2
  jump block1(v3, v4)
block1(v5: i64, v6: i64):
  v7 = icmp eq v2, v6
  brif v7, block13, block2
block2:
  v8 = nonnull.i64 v6
  v9 = iconst.i64 -1
  v10 = load.i8 notrap aligned v6-1
  v11 = iconst.i8 128
  v12 = icmp ult v10, v11
  brif v12, block3, block4
block3:
  v13 = iadd v8, v9
  v14 = uext.i32 v10
  jump block12(v14, v13)
block4:
  v15 = iadd v8, v9
  v16 = icmp eq v2, v15
  jump block5
block5:
  v17 = iconst.i64 -2
  v18 = iadd v8, v17
  v19 = load.i8 notrap aligned v6-2
  v20 = iconst.i8 31
  v21 = band v19, v20
  v22 = uext.i32 v21
  v23 = iconst.i8 192
  v24 = icmp slt v19, v23
  brif v24, block6, block11(v22, v18)
block6:
  v25 = icmp eq v2, v18
  jump block7
block7:
  v26 = iconst.i64 -3
  v27 = iadd v8, v26
  v28 = load.i8 notrap aligned v6-3
  v29 = iconst.i8 15
  v30 = band v28, v29
  v31 = uext.i32 v30
  v32 = icmp sgt v23, v28
  brif v32, block8, block10(v31, v27)
block8:
  v33 = icmp eq v2, v27
  jump block9
block9:
  v34 = iconst.i64 -4
  v35 = iadd v8, v34
  v36 = load.i8 notrap aligned v6-4
  v37 = iconst.i8 7
  v38 = band v36, v37
  v39 = uext.i32 v38
  v40 = iconst.i32 6
  v41 = ishl v39, v40
  v42 = iconst.i8 63
  v43 = band v28, v42
  v44 = uext.i32 v43
  v45 = bor v41, v44
  jump block10(v45, v35)
block10(v46: i32, v47: i64):
  v48 = iconst.i32 6
  v49 = ishl v46, v48
  v50 = iconst.i8 63
  v51 = band v19, v50
  v52 = uext.i32 v51
  v53 = bor v49, v52
  jump block11(v53, v47)
block11(v54: i32, v55: i64):
  v56 = iconst.i32 6
  v57 = ishl v54, v56
  v58 = iconst.i8 63
  v59 = band v10, v58
  v60 = uext.i32 v59
  v61 = bor v57, v60
  jump block12(v61, v55)
block12(v62: i32, v63: i64):
  v64 = iconst.i64 31
  v65 = imul v5, v64
  v66 = uext.i64 v62
  v67 = iadd v65, v66
  jump block1(v67, v63)
block13:
  return v5
}
"#;

/// The 2- and 3-byte paths have one instruction to sink, the step of the
/// pointer, into an edge block with nothing else in it: it stays before the
/// test, whose branch then goes straight to the join.
#[test]
fn one_pointer_step_does_not_fill_an_empty_edge_block() {
    let cf = compile(DECODE_REV_IR);
    for step in [-2i8, -3, -4] {
        let step = step as u8;
        // `lea r64, [r64 + step]`, and no `add r64, step; jmp`.
        let lea = |w: &[u8]| w[0] & 0xf8 == 0x48 && w[1] == 0x8d && w[2] >> 6 == 1 && w[2] & 7 != 4 && w[3] == step;
        let add_jmp = |w: &[u8]| w[0] & 0xf8 == 0x48 && w[1] == 0x83 && w[2] & 0xf8 == 0xc0 && w[3] == step && matches!(w[4], 0xeb | 0xe9);
        assert!(cf.code.windows(4).any(lea), "expected `lea` of {step:#x} before the test: {:02x?}", cf.code);
        assert!(!cf.code.windows(5).any(add_jmp), "`add {step:#x}; jmp` in an edge block: {:02x?}", cf.code);
    }
    let samples = ["", "Sing, goddess", "\u{3bc}\u{1fc6}\u{3bd}\u{3b9}\u{3bd}", "\u{65e5}\u{672c}\u{20ac}", "\u{1f980}\u{1f525}", "a\u{e9}\u{3b1}\u{4e2d}\u{1f600}z"];
    let cases: Vec<(&[u8], u64)> = samples
        .iter()
        .map(|s| (s.as_bytes(), s.chars().rev().fold(7u64, |h, c| h.wrapping_mul(31).wrapping_add(c as u64))))
        .collect();
    run_bytes_cases("decode_rev", &cf, &cases);
}

/// `x << 5` computed above a branch runs below it when only one side reads
/// it, whichever side and however it reads it; a value both sides or the
/// branch itself read stays above, and so does a lone one that would fill an
/// empty block.
#[test]
fn a_value_one_side_reads_is_computed_past_the_branch() {
    let src = |above: &str, first: &str, second: &str, cond: &str| {
        format!(
            "func @f(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  five = iconst.i64 5
  a = ishl x, five
  {above}
  c = icmp ult {cond}, y
  brif c, block1, block2
block1:
  {first}
block2:
  {second}
block3(v: i64):
  w = bxor v, y
  return w
}}
"
        )
    };
    let uses = "r = imul a, y\n  s = bxor r, x\n  return s";
    let chain = "b = iadd a, y\n  r = imul b, y\n  s = bxor r, x\n  return s";
    let passes = "r = imul x, y\n  t = iadd a, r\n  jump block3(t)";
    let other = "m = isub y, x\n  jump block3(m)";
    for (above, first, second, cond, sunk) in [
        ("", uses, other, "x", true),
        ("", other, uses, "x", true),
        ("", chain, other, "x", true),
        ("", other, passes, "x", true),
        ("d = iadd a, y", "jump block3(d)", other, "x", true),
        ("d = iadd a, y", other, "jump block3(d)", "x", true),
        ("", "jump block3(a)", other, "x", false),
        ("", uses, "z = imul a, x\n  return z", "x", false),
        ("d = iadd a, y", uses, "jump block3(d)", "x", false),
        ("", uses, other, "a", false),
        ("", other, "jump block3(y)", "x", false),
    ] {
        let cf = compile(&src(above, first, second, cond));
        // `cmp r64, r64`, and `shl r64, 5` when `x << 5` is not dead.
        let cmp = cf.code.windows(2).position(|w| matches!(w, [0x48..=0x4f, 0x39 | 0x3b])).expect("cmp");
        let shl = cf.code.windows(4).position(|w| matches!(w, [0x48..=0x4f, 0xc1, 0xe0..=0xe7, 5]));
        assert_eq!(shl.is_some_and(|s| s > cmp), sunk, "{above} | {first} | {second} | {cond}: {:02x?}", cf.code);
    }
}

/// [`compile`], for blocks placed in `order` by the optimizer and for the
/// other settings of `edit`.
fn compile_placed(ir: &str, order: &[u32], edit: impl Fn(&mut forge_ir::Function)) -> CompiledFunction {
    compile_with(&mut CodegenContext::default(), ir, order, edit)
}

fn compile_with(cx: &mut CodegenContext, ir: &str, order: &[u32], edit: impl Fn(&mut forge_ir::Function)) -> CompiledFunction {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let mut f = m.defined_funcs().next().expect("no defined function in IR").1.clone();
    f.emit_order = order.iter().map(|&b| f.layout[b as usize]).collect();
    edit(&mut f);
    let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&m.decls, &f, cx).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// The one-byte case and the join go before the loop header.
const FORWARD_ORDER: &[u32] = &[0, 3, 10, 1, 2, 4, 5, 6, 7, 8, 9, 11];
const REVERSE_ORDER: &[u32] = &[0, 3, 12, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13];

const SAMPLES: [&str; 6] =
    ["", "Sing, goddess", "\u{3bc}\u{1fc6}\u{3bd}\u{3b9}\u{3bd}", "\u{65e5}\u{672c}\u{20ac}", "\u{1f980}\u{1f525}", "a\u{e9}\u{3b1}\u{4e2d}\u{1f600}z"];

/// Optimized Forge IR for `s.char_indices().fold(0, |h, (i, c)| h * 33 ^ (i * 5 + c as u64))`.
fn decode_indices_ir() -> String {
    DECODE_SUM_IR
        .replace("@decode_sum", "@decode_indices")
        .replace("jump block1(v2, v4)", "jump block1(v2, v4, v4)")
        .replace("block1(v5: i64, v6: i64):", "block1(v5: i64, v6: i64, v70: i64):")
        .replace(
            "  v63 = iadd v6, v62\n  jump block1(v61, v63)",
            "  v71 = isub v61, v7\n  v72 = iadd v70, v71\n  v73 = iconst.i64 33\n  v74 = imul v6, v73\n  v75 = iconst.i64 5\n  \
             v76 = imul v70, v75\n  v77 = iadd v76, v62\n  v78 = bxor v74, v77\n  jump block1(v61, v78, v72)",
        )
}

/// The same with the loop in another one (see [`nested`]), whose header is the
/// second block of the text.
const NESTED_ORDER: &[u32] = &[0, 1, 4, 11, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13];

/// `ir`, which leaves its loop from `block11` with `v6`, run again until the
/// result is not below the length.
fn nested(ir: &str, enter: &str) -> String {
    let again = enter.replacen("v4", "v80", 1);
    ir.replace(enter, &format!("jump block12(v4)\nblock12(v80: i64):\n  {again}"))
        .replace("block11:\n  return v6", "block11:\n  v81 = icmp ult v6, v1\n  brif v81, block12(v6), block13\nblock13:\n  return v6")
}

/// Where the join still reads the old pointer, the new one is the last thing
/// each longer path computes: its register is free by then, and no path needs
/// to exchange two registers.
#[test]
fn edge_blocks_compute_what_needs_a_new_register_last() {
    // `lea r64, [r64 + step]; jmp`.
    let last = |cf: &CompiledFunction, step: u8| {
        let step_and_jump =
            |w: &[u8]| w[0] & 0xf8 == 0x48 && w[1] == 0x8d && w[2] >> 6 == 1 && w[2] & 7 != 4 && w[3] == step && matches!(w[4], 0xeb | 0xe9);
        cf.code.windows(5).any(step_and_jump)
    };
    let cf = compile_placed(&decode_indices_ir(), FORWARD_ORDER, |_| ());
    for step in [2, 3, 4] {
        assert!(last(&cf, step), "expected `lea` of {step} before a jump: {:02x?}", cf.code);
    }
    let hash = |s: &str| s.char_indices().fold(0u64, |h, (i, c)| h.wrapping_mul(33) ^ (i as u64 * 5 + c as u64));
    let cases: Vec<(&[u8], u64)> = SAMPLES.iter().map(|s| (s.as_bytes(), hash(s))).collect();
    run_bytes_cases("decode_indices", &cf, &cases);
    // Without that, the pointer steps in place, before the rest:
    // `add r64, 2; shl r32, 6`.
    let cf = compile_placed(DECODE_SUM_IR, FORWARD_ORDER, |_| ());
    let first = |w: &[u8]| w[0] == 0x48 && w[1] == 0x83 && w[2] & 0xf8 == 0xc0 && w[3] == 2 && w[4] == 0xc1 && w[6] == 6;
    assert!(cf.code.windows(7).any(first), "expected `add` of 2 before a shift: {:02x?}", cf.code);
    // So it is in a loop in another one. The order stays for size.
    let in_loop = compile_placed(&nested(&decode_indices_ir(), "jump block1(v2, v4, v4)"), NESTED_ORDER, |_| ());
    assert!(last(&in_loop, 2), "expected `lea` of 2 before a jump: {:02x?}", in_loop.code);
    let small = compile_placed(&decode_indices_ir(), FORWARD_ORDER, |f| f.opt_size = forge_ir::OptSize::Size);
    assert!(!last(&small, 2), "unexpected `lea` of 2 before a jump: {:02x?}", small.code);
}

/// A value the edge passes on that another instruction of the edge reads too
/// stays before that instruction.
#[test]
fn edge_blocks_compute_what_they_read_first() {
    let cf = compile(
        r#"
func @edge_chain(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 5
  v4 = iadd v0, v3
  jump block1(v0, v2)
block1(v5: i64, v6: i64):
  v7 = iconst.i64 63
  v8 = band v5, v7
  v9 = iadd v6, v8
  v10 = isub v9, v5
  v11 = icmp ult v5, v1
  brif v11, block3(v10, v9), block2
block2:
  jump block3(v5, v1)
block3(v12: i64, v13: i64):
  v14 = iconst.i64 31
  v15 = imul v12, v14
  v16 = bxor v15, v13
  v17 = iadd v16, v6
  v18 = iconst.i64 1
  v19 = iadd v5, v18
  v20 = icmp ne v19, v4
  brif v20, block1(v19, v17), block4
block4:
  return v17
}
"#,
    );
    let want = |x0: u64, y: u64| {
        (0..5).map(|k| x0.wrapping_add(k)).fold(0u64, |h, x| {
            let sum = h.wrapping_add(x & 63);
            let (a, b) = if x < y { (sum.wrapping_sub(x), sum) } else { (x, y) };
            (a.wrapping_mul(31) ^ b).wrapping_add(h)
        })
    };
    let cases = [(5, 100), (100, 5), (0x1234_5678, 0x9abc_def0), (7, 7), (0, 1), (61, 64), (u64::MAX - 2, 9)].map(|(x, y)| (x, y, want(x, y)));
    run_u64_cases("edge_chain", &cf, &cases);
}

/// A value that takes the place of the one it is computed from needs no other
/// register: its order stays.
#[test]
fn edge_blocks_step_values_in_place_in_their_order() {
    let cf = compile(
        r#"
func @edge_steps(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v0)
block1(v3: i64, v4: i64):
  v5 = iconst.i64 100
  v6 = iadd v4, v5
  v7 = iconst.i64 101
  v8 = iadd v3, v7
  v9 = icmp ult v4, v1
  brif v9, block1(v8, v6), block2
block2:
  v10 = bxor v3, v4
  return v10
}
"#,
    );
    let step = |by: u8| cf.code.iter().position(|&b| b == by).unwrap_or_else(|| panic!("no step of {by}: {:02x?}", cf.code));
    assert!(step(100) < step(101), "{:02x?}", cf.code);
    let want = |x: u64, y: u64| {
        let steps = y.saturating_sub(x).div_ceil(100);
        (steps * 101) ^ (x + steps * 100)
    };
    run_u64_cases("edge_steps", &cf, &[(0, 0), (0, 1), (0, 250), (7, 1007), (9, 3)].map(|(x, y)| (x, y, want(x, y))));
}

/// The jump after `cmp r8, first`, the test for a character of more bytes.
fn jump_after_test(code: &[u8], first: u8) -> u8 {
    let test = |w: &[u8]| w[0] == 0x80 && w[1] & 0xf8 == 0xf8 && w[2] == first;
    code.windows(4).find(|w| test(w)).unwrap_or_else(|| panic!("no comparison with {first:#x}: {code:02x?}"))[3]
}

/// The test for four bytes follows the test for three: characters of two bytes
/// branch out of the way, instead of every longer one branching over them.
#[test]
fn tests_for_longer_characters_follow_each_other() {
    const JB: u8 = 0x72;
    const JAE: u8 = 0x73;
    let jumps = |cf: CompiledFunction| [0xe0, 0xf0].map(|first| jump_after_test(&cf.code, first));
    let tests = |edit: fn(&mut forge_ir::Function)| jumps(compile_placed(DECODE_SUM_IR, FORWARD_ORDER, edit));
    assert_eq!(tests(|_| ()), [JB, JAE]);
    // Blocks of the IR stay where the optimizer placed them.
    let blocks = DECODE_SUM_IR
        .replace("brif v31, block6, block10(v29, v22)", "brif v31, block6, block12")
        .replace("brif v45, block8, block10(v43, v35)", "brif v45, block8, block13")
        .replace("block11:\n", "block12:\n  jump block10(v29, v22)\nblock13:\n  jump block10(v43, v35)\nblock11:\n");
    assert_eq!(jumps(compile_placed(&blocks, &[0, 3, 10, 1, 2, 4, 5, 11, 6, 7, 12, 8, 9, 13], |_| ())), [JAE, JAE]);
    // So do the blocks of a loop in another one.
    assert_eq!(jumps(compile_placed(&nested(DECODE_SUM_IR, "jump block1(v2, v4)"), NESTED_ORDER, |_| ())), [JAE, JAE]);
    // Not for size, nor in a function that never ran, nor where a profile
    // says which way is likely.
    assert_eq!(tests(|f| f.opt_size = forge_ir::OptSize::Size), [JAE, JAE]);
    assert_eq!(tests(|f| f.pgo_entry_count = Some(0)), [JAE, JAE]);
    assert_eq!(
        tests(|f| {
            f.pgo_entry_count = Some(100);
            f.pgo_block_counts = vec![100; f.blocks.len()];
        }),
        [JAE, JAE]
    );
}

/// The loop over one-byte characters, closed by `test r8, r8; jns`: the
/// offsets of its first byte, of that test and of what follows.
fn short_loop(code: &[u8]) -> (usize, usize, usize) {
    let back = |at: usize| match code[at..at + 8] {
        [0x84, _, 0x79, to @ 0x80..=0xff, ..] => Some((at + 4, to as i8 as isize)),
        [0x84, _, 0x0f, 0x89, a, b, c, d @ 0x80..=0xff] => Some((at + 8, i32::from_le_bytes([a, b, c, d]) as isize)),
        _ => None,
    };
    let (test, (end, to)) = (0..code.len() - 7).find_map(|at| Some((at, back(at)?))).expect("no short loop");
    (end.wrapping_add_signed(to), test, end)
}

/// The lines that the turns through the longer paths of a decoder touch where its
/// loop over one-byte characters `header..end` starts `phase` bytes into one. A
/// turn goes from the place where the paths jump back to, to the last branch into
/// the end of its path, and from there to its jump back.
fn lines_per_turn(asm: &str, (header, end): (usize, usize), phase: usize) -> usize {
    let line = |at: usize| (at - header + phase) / 64;
    // What follows each branch of the loop, and its target.
    let branch = |line: &str| {
        let (at, rest) = line.split_once(':')?;
        let (bytes, op) = rest.trim_start().split_once('\t')?;
        let bytes = bytes.split_whitespace().count();
        let mut op = op.split_whitespace();
        let to = op.next().filter(|op| op.starts_with('j')).and(op.next())?;
        let to = usize::from_str_radix(to.trim_start_matches("0x"), 16).ok()?;
        Some((usize::from_str_radix(at.trim(), 16).ok()? + bytes, to))
    };
    let branches: Vec<(usize, usize)> = asm.lines().filter_map(branch).filter(|b| b.0 > header).collect();
    let backs: Vec<_> = branches.iter().filter(|b| b.0 >= end && (header..end).contains(&b.1)).collect();
    let join = backs.iter().map(|b| b.1).min().unwrap();
    let mut ends: Vec<(usize, usize)> = branches.iter().filter(|b| b.1 >= b.0 && b.1 >= end && b.1 < backs.last().unwrap().0).map(|b| (b.1, b.0)).collect();
    ends.sort();
    ends.dedup_by(|a, b| a.0 == b.0 && { b.1 = b.1.max(a.1); true });
    ends.iter().map(|&(to, from)| {
        let back = backs.iter().find(|b| b.0 > to).unwrap().0;
        line(from - 1) - line(join) + line(back - 1) - line(to) + 2
    }).sum()
}

/// The loop over one-byte characters is in one 64-byte line. No other place in it
/// lets the turns of longer characters touch fewer lines, but for a branch back
/// across 32 bytes.
#[test]
fn decode_loops_start_where_their_turns_touch_the_fewest_lines() {
    let sum = |s: &str| s.chars().fold(0u64, |a, c| a + c as u64);
    let reverse = |s: &str| s.chars().rev().fold(7u64, |h, c| h.wrapping_mul(31).wrapping_add(c as u64));
    let two_ways = two_ways_in();
    let from_nine = |s: &str| sum(s) + if s.len() < 9 { 0 } else { 9 };
    let mut moved = None;
    for (tag, ir, order, want, ops) in [
        ("placed_sum", &two_ways[..], TWO_WAYS_ORDER, &from_nine as &dyn Fn(&str) -> u64, 0),
        ("placed_reverse", DECODE_REV_IR, REVERSE_ORDER, &reverse, 6),
    ] {
        for count in 0..=ops {
            // `count` more operations on each character.
            let more: String = (0..count).map(|k| format!("  v{} = bxor v{}, v9\n", 101 + k, 100 + k)).collect();
            let ir = ir.replace("  v67 = iadd v65, v66\n  jump block1(v67,", &format!("  v100 = iadd v65, v66\n{more}  jump block1(v{},", 100 + count));
            let cf = compile_placed(&ir, order, |_| ());
            assert_eq!(cf.align, 64, "{tag}");
            let (header, test, end) = short_loop(&cf.code);
            assert_eq!(header / 64, (end - 1) / 64, "{tag}: the short loop crosses a line: {header}..{end}");
            if let Some(asm) = disasm(&format!("{tag}{count}"), &cf.code) {
                let cost = |phase: usize| {
                    let split = (phase + test - header) / 32 != (phase + end - header) / 32;
                    lines_per_turn(&asm, (header, end), phase) + usize::from(split)
                };
                let first = (0..=64 - (end - header)).min_by_key(|&phase| cost(phase)).unwrap();
                assert_eq!(header % 64, first, "{tag} {count}:\n{asm}");
                *moved.get_or_insert(0) += usize::from(first > 0);
            }
            if count % 2 == 0 {
                let want = |s: &str| if count == 0 { want(s) } else { s.chars().rev().fold(7u64, |h, c| (0..count).fold(h.wrapping_mul(31).wrapping_add(c as u64), |h, _| h ^ u64::MAX)) };
                let cases: Vec<(&[u8], u64)> = SAMPLES.iter().map(|s| (s.as_bytes(), want(s))).collect();
                run_bytes_cases(&format!("{tag}{count}"), &cf, &cases);
            }
        }
    }
    assert_ne!(moved, Some(0));
}

/// GNU objdump prints the two-byte `66 90` NOP as `xchg ax,ax`.
fn is_nop(line: &str) -> bool {
    line.contains("nop") || (line.contains("xchg") && line.contains("ax,ax"))
}

/// The short function ends behind a jump of a listing of [`disasm`]: their
/// first byte, the byte behind them and the bytes of padding before them.
fn ends_behind_jumps(asm: &str) -> Vec<(usize, usize, usize)> {
    let line = |line: &str| {
        let (at, rest) = line.split_once(':')?;
        let mut parts = rest.trim_start().splitn(2, '\t');
        let len = parts.next()?.split_whitespace().take_while(|b| b.len() == 2 && u8::from_str_radix(b, 16).is_ok()).count();
        Some((usize::from_str_radix(at.trim(), 16).ok()?, len, parts.next()?.trim().to_owned()))
    };
    let all: Vec<_> = asm.lines().filter_map(line).filter(|l| l.1 > 0).collect();
    let mut ends = Vec::new();
    for (k, jump) in all.iter().enumerate().filter(|(_, l)| l.2.starts_with("jmp") || l.2.starts_with("ret")) {
        let Some(from) = all[k + 1..].iter().position(|l| !is_nop(&l.2)).map(|n| k + 1 + n) else { continue };
        let code = &all[from..];
        if let Some(n) = code.iter().position(|l| l.2.starts_with('j') || l.2.starts_with("ret")) && code[n].2.starts_with("ret") {
            ends.push((code[0].0, code[n].0 + code[n].1, code[0].0 - jump.0 - jump.1));
        }
    }
    ends
}

/// The few instructions a decoder returns with are in one line: it is one
/// fetch behind the last, often mispredicted, branch of each short text.
#[test]
fn a_short_return_behind_a_loop_is_in_one_line() {
    let two_ways = two_ways_in();
    let mut moved = 0;
    for (tag, ir, order, ops) in [("return_sum", &two_ways[..], TWO_WAYS_ORDER, 0), ("return_reverse", DECODE_REV_IR, REVERSE_ORDER, 16)] {
        for count in 0..=ops {
            let more: String = (0..count).map(|k| format!("  v{} = bxor v{}, v9\n", 101 + k, 100 + k)).collect();
            let ir = ir.replace("  v67 = iadd v65, v66\n  jump block1(v67,", &format!("  v100 = iadd v65, v66\n{more}  jump block1(v{},", 100 + count));
            // Three more operations before the return.
            let (rest, value) = ir.split_once("  return ").map(|(a, b)| (a, b.split_once('\n').unwrap())).unwrap();
            let ir = format!("{rest}  v190 = bxor {0}, v1\n  v191 = isub v190, v0\n  v192 = iadd v191, v1\n  return v192\n{1}", value.0, value.1);
            let cf = compile_placed(&ir, order, |_| ());
            let Some(asm) = disasm(&format!("{tag}{count}"), &cf.code) else { return };
            let ends = ends_behind_jumps(&asm);
            assert!(!ends.is_empty(), "{tag} {count}:\n{asm}");
            for (start, end, padding) in ends.into_iter().filter(|e| cf.align == 64 && e.1 - e.0 <= 16) {
                assert_eq!(start / 64, (end - 1) / 64, "{tag} {count}: {start:x}..{end:x}\n{asm}");
                assert!(padding < end - start && (padding == 0 || start % 64 == 0), "{tag} {count}: {start:x}\n{asm}");
                moved += usize::from(padding > 0);
            }
        }
    }
    assert!(moved > 0);
}

/// [`DECODE_SUM_IR`] with a second way into its loop, which adds 9 for a text
/// of 9 bytes or more.
fn two_ways_in() -> String {
    DECODE_SUM_IR
        .replace("  jump block1(v2, v4)\n", "  v90 = iconst.i64 9\n  v91 = icmp ult v1, v90\n  brif v91, block1(v2, v4), block12\nblock12:\n  jump block1(v2, v90)\n")
}
const TWO_WAYS_ORDER: &[u32] = &[0, 1, 4, 11, 2, 3, 5, 6, 7, 8, 9, 10, 12];

/// Copies of the two tests of a decoder's loop, in front of it.
fn copied_tests(code: &[u8]) -> bool {
    let entry = &code[..short_loop(code).0];
    // `cmp r64, r64; je`, then `test r8, r8; js`.
    let end = |w: &[u8]| matches!(w, [0x48..=0x4f, 0x39 | 0x3b, 0xc0..=0xff, 0x74, _] | [0x48..=0x4f, 0x39 | 0x3b, 0xc0..=0xff, 0x0f, 0x84]);
    let kind = |w: &[u8]| matches!(w, [0x84, 0xc0..=0xff, 0x78] | [0x84, 0xc0..=0xff, 0x0f]);
    entry.windows(5).position(end).is_some_and(|at| entry[at..].windows(3).any(kind))
}

/// No-ops of two bytes or more.
fn padding(code: &[u8]) -> bool {
    code.windows(2).any(|w| w == [0x0f, 0x1f] || w == [0x66, 0x90])
}

/// The branches with a displacement of one byte in a listing of [`disasm`]:
/// the offset behind each and its target.
fn short_branches(asm: &str) -> Vec<(usize, usize)> {
    let branch = |line: &str| {
        let (at, rest) = line.split_once(':')?;
        let end = usize::from_str_radix(at.trim(), 16).ok()? + 2;
        let bytes: Vec<u8> = rest.trim_start().split('\t').next()?.split_whitespace().map_while(|b| u8::from_str_radix(b, 16).ok()).collect();
        matches!(bytes[..], [0x70..=0x7f | 0xeb, _]).then(|| (end, end.wrapping_add_signed(bytes[1] as i8 as isize)))
    };
    asm.lines().filter_map(branch).collect()
}

/// A decoder that only counts, for characters of up to three bytes: its exit
/// is close to its entry.
const COUNT_IR: &str = r#"
func @count(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iadd v0, v1
  jump block1(v0, v2)
block1(v5: i64, v6: i64):
  v8 = icmp eq v3, v5
  brif v8, block7, block2
block2:
  v9 = iconst.i64 1
  v10 = load.i8 notrap aligned v5
  v11 = iconst.i8 128
  v12 = icmp ult v10, v11
  brif v12, block3, block4
block3:
  v13 = iadd v5, v9
  jump block6(v13)
block4:
  v14 = iconst.i8 224
  v15 = icmp uge v10, v14
  brif v15, block5, block8
block5:
  v18 = iconst.i64 3
  v19 = iadd v5, v18
  jump block6(v19)
block8:
  v16 = iconst.i64 2
  v17 = iadd v5, v16
  jump block6(v17)
block6(v61: i64):
  v62 = uext.i64 v10
  v63 = iadd v6, v62
  jump block1(v61, v63)
block7:
  return v6
}
"#;
const COUNT_ORDER: &[u32] = &[0, 3, 7, 1, 2, 4, 5, 6, 8];

/// The way into a decoder runs copies of the two tests of its loop and falls
/// into it: the first character takes no branch more than the others. A loop
/// of up to two lines then starts a line, or behind as few bytes as keep the
/// branch at its end from crossing or reaching a multiple of 32, in no more
/// lines than that takes. No longer path starts in the last bytes of a line,
/// unless a short branch could not reach over the padding.
#[test]
fn short_texts_fall_into_decode_loops() {
    let whole = |s: &str| s.chars().map(|c| c as u64).collect::<Vec<_>>();
    let firsts = |s: &str| s.chars().map(|c| u64::from(c.to_string().as_bytes()[0])).collect::<Vec<_>>();
    // `add rdi, 2` and `movzx r32, byte [rdi + 3]`.
    let (two, four) = ([0x48, 0x83, 0xc7, 2], [0x0f, 0xb6, 0x4f, 3]);
    for (tag, ir, order, paths, values) in [
        ("falls_sum", DECODE_SUM_IR, FORWARD_ORDER, &[two, four][..], &whole as &dyn Fn(&str) -> Vec<u64>),
        ("falls_count", COUNT_IR, COUNT_ORDER, &[two], &firsts),
    ] {
        let samples: Vec<&str> = SAMPLES.into_iter().filter(|s| paths.len() == 2 || s.chars().all(|c| c.len_utf8() < 4)).collect();
        let (mut starts, mut padded) = ([const { Vec::new() }; 3], 0);
        for count in (0..14).chain((16..44).step_by(3)) {
            // `count` more operations on each character.
            let ops: String = (0..count).map(|k| format!("  v{} = {} v{}, v62\n", 101 + k, ["bxor", "iadd"][k % 2], 100 + k)).collect();
            let (sum, back) = ("  v63 = iadd v6, v62\n", "  jump block1(v61, v63)");
            let ir = ir.replace(&[sum, back].concat(), &format!("  v100 = iadd v6, v62\n{ops}  jump block1(v61, v{})", 100 + count));
            let cf = compile_placed(&ir, order, |_| ());
            assert!(copied_tests(&cf.code), "{tag} {count}: {:02x?}", cf.code);
            let (header, test, end) = short_loop(&cf.code);
            let (start, len) = (header % 64, end - header);
            let split = |start: usize| (start + test - header) / 32 != (start + len) / 32;
            if len > 128 {
                assert_eq!(start % 16, 0, "{tag} {count}: {header}..{end}");
                assert!(!padding(&cf.code[end..]), "{tag} {count}: {:02x?}", cf.code);
                starts[2].push(start);
                continue;
            }
            assert_eq!(cf.align, 64);
            if let Some(first) = (0..=len.next_multiple_of(64) - len).find(|&p| !split(p)) {
                assert_eq!(start, first, "{tag} {count}: {header}..{end}");
                starts[(len - 1) / 64].push(start);
            }
            for path in paths {
                let at = cf.code.windows(4).position(|w| w == path).expect("no longer path");
                let room = 64 - at % 64;
                let far = |&(end, to): &(usize, usize)| if to > end { end <= at && at <= to && to - end + room > 127 } else { to <= at && at < end && end - to + room > 128 };
                if room < 32 && let Some(asm) = disasm(&format!("{tag}{count}"), &cf.code) {
                    assert!(short_branches(&asm).iter().any(far), "{tag} {count}: a path starts at {at}:\n{asm}");
                }
                padded += usize::from(room == 64);
            }
            let hash = |s: &str| {
                values(s).into_iter().fold(0u64, |a, c| (0..count).fold(a.wrapping_add(c), |a, k| if k % 2 == 0 { a ^ c } else { a.wrapping_add(c) }))
            };
            let cases: Vec<(&[u8], u64)> = samples.iter().map(|s| (s.as_bytes(), hash(s))).collect();
            run_bytes_cases(&format!("{tag}{count}"), &cf, &cases);
        }
        assert!(starts[0].len() > 10 && starts.iter().all(|s| s.iter().any(|&s| s > 0)) && padded > 0, "{tag}: {starts:?} {padded}");
    }

    // Where a short way to the exit cannot reach over the padding of both
    // the loop and a path, that of the loop stays.
    let longer = COUNT_IR.replace("  v63 = iadd v6, v62\n", "  v100 = iadd v6, v62\n  v101 = bxor v100, v62\n  v63 = iadd v101, v62\n");
    for count in 0..6 {
        let steps: String = (0..count).map(|k| format!("  v{} = bxor v{}, v9\n", 201 + k, if k == 0 { 5 } else { 200 + k })).collect();
        let from = if count == 0 { 5 } else { 200 + count };
        let cf = compile_placed(&longer.replace("  v17 = iadd v5, v16\n", &format!("{steps}  v17 = iadd v{from}, v16\n")), COUNT_ORDER, |_| ());
        assert_eq!(short_loop(&cf.code).0, 64, "{count}: {:02x?}", cf.code);
    }

    // A loop that fills its lines has no room for that: it gets the place of
    // any other.
    let mut full = 0;
    for (count, first) in (10..20).flat_map(|count| [(count, "v62"), (count, "v9")]) {
        let ops: String = (0..count).map(|k| format!("  v{} = bxor v{}, v62\n", 101 + k, 100 + k)).collect();
        let ops = format!("  v100 = bxor v6, {first}\n{ops}  jump block1(v61, v{})", 100 + count);
        let cf = compile_placed(&DECODE_SUM_IR.replace("  v63 = iadd v6, v62\n  jump block1(v61, v63)", &ops), FORWARD_ORDER, |_| ());
        let (header, _, end) = short_loop(&cf.code);
        if end - header == 64 {
            assert_eq!(header % 16, 0, "{count}: {:02x?}", cf.code);
            full += 1;
        }
    }
    assert!(full > 0);

    // A loop with another one in it spends its time there.
    let inner = COUNT_IR.replace(
        "  v18 = iconst.i64 3\n",
        "  v18 = iconst.i64 3\n  jump block9(v6)\nblock9(v90: i64):\n  v91 = ushr v90, v9\n  v92 = icmp uge v91, v9\n  brif v92, block9(v91), block10\nblock10:\n",
    );
    assert!(!copied_tests(&compile_placed(&inner, &[0, 3, 9, 1, 2, 4, 5, 6, 7, 8, 10], |_| ()).code));

    // Paths that share their end stay in one line instead. The loop then has
    // no copy if it has more than three branches.
    assert!(copied_tests(&compile_placed(DECODE_REV_IR, REVERSE_ORDER, |_| ()).code));
    let exit = |ir: &str, back: &str, test: &str, out: u32, next: u32| {
        ir.replace(back, &format!("  v{next}0 = icmp eq {test}\n  brif v{next}0, block{out}, block{next}\nblock{next}:\n{back}"))
    };
    let three = exit(DECODE_REV_IR, "  jump block1(v67, v63)\n", "v66, v64", 13, 14);
    let four = exit(&three, "  jump block1(v67, v63)\n", "v67, v64", 13, 15);
    let forward = exit(&exit(DECODE_SUM_IR, "  jump block1(v61, v63)\n", "v62, v3", 11, 12), "  jump block1(v61, v63)\n", "v63, v3", 11, 13);
    for (ir, order, copied) in [
        (three, &[0, 3, 12, 13, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 14][..], true),
        (four, &[0, 3, 12, 13, 14, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 15], false),
        (forward, &[0, 3, 10, 11, 12, 1, 2, 4, 5, 6, 7, 8, 9, 13], true),
    ] {
        assert_eq!(copied_tests(&compile_placed(&ir, order, |_| ()).code), copied, "{ir}");
    }
    // The copy would be on one of two ways in only.
    assert!(!copied_tests(&compile_placed(&two_ways_in(), TWO_WAYS_ORDER, |_| ()).code));
    // Nor is there one for size, nor in a function that never ran.
    let edits: [fn(&mut forge_ir::Function); 2] = [|f| f.opt_size = forge_ir::OptSize::Size, |f| f.pgo_entry_count = Some(0)];
    for edit in edits {
        assert!(!copied_tests(&compile_placed(DECODE_SUM_IR, FORWARD_ORDER, edit).code));
    }
}

/// A decoder with two branches back, one of them for the ends of lines, whose
/// longer paths come first in the code.
const LINES_IR: &str = r#"
func @lines(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iadd v0, v1
  jump block1(v2, v0, v2)
block1(v6: i64, v8: i64, v9: i64):
  v10 = icmp eq v3, v8
  brif v10, block10, block2
block2:
  v11 = iconst.i64 1
  v13 = load.i8 notrap aligned v8
  v14 = iconst.i8 128
  v15 = icmp ult v13, v14
  brif v15, block3, block4
block3:
  v16 = iadd v8, v11
  v17 = uext.i64 v13
  jump block7(v17, v16)
block4:
  v20 = iconst.i8 224
  v21 = icmp uge v13, v20
  brif v21, block5, block6
block5:
  v22 = iconst.i64 3
  v23 = iadd v8, v22
  v24 = uext.i64 v13
  jump block7(v24, v23)
block6:
  v32 = iconst.i64 2
  v33 = iadd v8, v32
  v34 = uext.i64 v13
  jump block7(v34, v33)
block7(v61: i64, v62: i64):
  v60 = iadd v9, v11
  v63 = iconst.i64 10
  v64 = icmp eq v61, v63
  brif v64, block8, block9
block8:
  v65 = iconst.i64 1000
  v66 = iadd v6, v65
  jump block1(v66, v62, v60)
block9:
  v67 = bxor v6, v61
  jump block1(v67, v62, v60)
block10:
  v80 = bxor v6, v9
  return v80
}
"#;
const LINES_ORDER: &[u32] = &[0, 4, 5, 6, 9, 1, 2, 3, 7, 8, 10];

/// The loop over one-byte characters of [`LINES_IR`], closed by a compare with
/// ten: the offsets of its first byte, of that test and of what follows.
fn lines_loop(code: &[u8]) -> (usize, usize, usize) {
    let test = code.windows(6).position(|w| matches!(w, [0x48, 0x83, 0xf8..=0xff, 10, 0x75, 0x80..=0xff])).expect("no short loop");
    (test.wrapping_add(6).wrapping_add_signed(code[test + 5] as i8 as isize), test, test + 6)
}

/// A short loop behind a longer path starts a line too, as in
/// [`short_texts_fall_into_decode_loops`], if it has three branches or more.
/// The padding never runs.
#[test]
fn a_short_loop_behind_a_longer_path_starts_a_line() {
    let hash = |s: &str, count: u64| {
        let step = |a: u64, c: char| {
            let c = u64::from(c.to_string().as_bytes()[0]);
            if c == 10 { a.wrapping_add(1000) } else { (0..count).fold(a ^ c, |a, k| if k % 2 == 0 { a.wrapping_add(c) } else { a ^ c }) }
        };
        s.chars().fold(0, step) ^ s.chars().count() as u64
    };
    let texts = ["", "Sing, goddess\n", "\n\nab\n", "\u{3bc}\u{3bd}\n\u{65e5}\u{672c}a", "\u{20ac}\u{e9}\u{e9}z\n\n\u{20ac}"];
    let placed = |cf: &CompiledFunction| {
        let (header, test, end) = lines_loop(&cf.code);
        let first = (0..=64 - (end - header)).find(|p| (p + test - header) / 32 == (p + end - header) / 32).unwrap();
        assert_eq!((cf.align, header % 64), (64, first), "{header}..{end}: {:02x?}", cf.code);
        header
    };
    let mut starts = Vec::new();
    for count in 0..13 {
        let ops: String = (0..count).map(|k| format!("  v{} = {} v{}, v61\n", 101 + k, ["iadd", "bxor"][k % 2], 100 + k)).collect();
        let ir = LINES_IR.replace("  v67 = bxor v6, v61\n  jump block1(v67,", &format!("  v100 = bxor v6, v61\n{ops}  jump block1(v{},", 100 + count));
        let cf = compile_placed(&ir, LINES_ORDER, |_| ());
        let header = placed(&cf);
        starts.push(header % 64);
        // A jump comes before the loop, or before its padding.
        if let Some(asm) = disasm(&format!("lines{count}"), &cf.code) {
            let at = |l: &str| l.split_once(':').and_then(|(at, _)| usize::from_str_radix(at.trim(), 16).ok());
            fn mnem(l: &str) -> Option<&str> { l.split_once(':').and_then(|(_, r)| r.trim_start().split_once('\t')).map(|(_, m)| m.trim()).filter(|m| !m.is_empty()) }
            let before = asm.lines().rfind(|l| at(l).is_some_and(|at| at < header) && mnem(l).is_some_and(|m| !is_nop(m))).unwrap();
            assert!(before.contains("jmp"), "{count}: {before}\n{asm}");
        }
        let cases: Vec<(&[u8], u64)> = texts.iter().map(|s| (s.as_bytes(), hash(s, count as u64))).collect();
        run_bytes_cases(&format!("lines{count}"), &cf, &cases);
    }
    assert!(starts.contains(&0) && starts.iter().any(|&s| s > 0), "{starts:?}");

    // However many bytes the way in jumps over: that branch is a long one
    // where it has to reach over the padding too.
    let two_ways = LINES_IR.replace(
        "  jump block1(v2, v0, v2)\n",
        "  v90 = iconst.i64 9\n  v91 = icmp ult v1, v90\n  brif v91, block1(v2, v0, v2), block11\nblock11:\n  jump block1(v2, v0, v90)\n",
    );
    for (ir, order) in [(LINES_IR, LINES_ORDER), (&two_ways, &[0, 5, 6, 7, 10, 2, 3, 4, 8, 9, 11, 1])] {
        for count in (0..17).chain(19..40) {
            let steps: String = (0..count).map(|k| format!("  v{} = bxor v{}, v9\n", 201 + k, 200 + k)).collect();
            let steps = format!("  v200 = iadd v8, v22\n{steps}  v23 = iadd v{}, v9\n", 200 + count);
            placed(&compile_placed(&ir.replace("  v23 = iadd v8, v22\n", &steps), order, |_| ()));
        }
    }

    // More than a line: no padding behind the jump, and no room kept for it.
    let ops: String = (0..8).map(|k| format!("  v{} = iconst.i64 {}\n  v{} = iadd v{}, v{0}\n", 201 + k, 1000 + k, 101 + k, 100 + k)).collect();
    let wide = LINES_IR.replace("  v67 = bxor v6, v61\n  jump block1(v67,", &format!("  v100 = bxor v6, v61\n{ops}  jump block1(v108,"));
    let cf = compile_placed(&wide, LINES_ORDER, |_| ());
    let (header, _, end) = lines_loop(&cf.code);
    assert!(end - header > 64 && cf.code[header - 2] == 0xeb, "{header}..{end}");

    let call = format!("decl @g(i64) -> i64 import{}", LINES_IR.replace("v67 = bxor v6, v61", "v67 = call @g(v61)"));
    assert_eq!(compile_placed(&call, LINES_ORDER, |_| ()).align, 16);

    // Another loop in it, two branches, a single way back.
    let inner = LINES_IR.replace(
        "  v22 = iconst.i64 3\n",
        "  v22 = iconst.i64 3\n  jump block11(v9)\nblock11(v90: i64):\n  v91 = ushr v90, v11\n  v92 = icmp uge v91, v11\n  brif v92, block11(v91), block12\nblock12:\n",
    );
    let two = LINES_IR.replace("brif v64, block8, block9", "jump block9");
    let once = LINES_IR.replace("v66 = iadd v6, v65\n  jump block1(v66, v62, v60)", "v66 = iadd v60, v65\n  return v66").replace("brif v21, block5, block6", "jump block6");
    for (ir, order) in [
        (&inner[..], &[0, 4, 5, 6, 7, 8, 11, 1, 2, 3, 9, 10, 12][..]),
        (&two, LINES_ORDER),
        (&once, &[0, 4, 6, 9, 1, 2, 3, 7, 8, 10]),
    ] {
        assert!(compile_placed(ir, order, |_| ()).align < 64, "{ir}");
    }
    // The path before the loop runs on into it: no padding there. All of it
    // is one line.
    let cf = compile_placed(LINES_IR, &[0, 4, 5, 6, 8, 2, 3, 7, 9, 1, 10], |_| ());
    assert!(cf.align == 64 && !padding(&cf.code[64..]), "{:02x?}", cf.code);
    let falls = LINES_IR.replace("  v60 = iadd v9, v11\n", "").replace("v62, v60)", "v62, v62)");
    let cf = compile_placed(&falls, LINES_ORDER, |_| ());
    let (header, ..) = lines_loop(&cf.code);
    assert!(!padding(&cf.code[header..]), "{:02x?}", cf.code);
    let edits: [fn(&mut forge_ir::Function); 3] =
        [|f| f.opt_size = forge_ir::OptSize::Size, |f| f.pgo_entry_count = Some(0), |f| f.blocks.iter_mut().skip(1).for_each(|b| b.cold = true)];
    for edit in edits {
        assert!(compile_placed(LINES_IR, LINES_ORDER, edit).align < 64);
    }
}

/// The loops of a function change nothing in the next one that the same
/// context compiles.
#[test]
fn each_function_has_loops_of_its_own() {
    let decoders = [(DECODE_SUM_IR, FORWARD_ORDER), (COUNT_IR, COUNT_ORDER), (DECODE_REV_IR, REVERSE_ORDER), (LINES_IR, LINES_ORDER)];
    let edits: [fn(&mut forge_ir::Function); 3] = [|_| (), |f| f.opt_size = forge_ir::OptSize::Size, |f| f.pgo_entry_count = Some(0)];
    for (first, first_order) in decoders {
        for (ir, order) in decoders {
            for (edit, fast) in edits.into_iter().flat_map(|e| [(e, false), (e, true)]) {
                let (mut used, mut new) = (CodegenContext::default(), CodegenContext::default());
                compile_with(&mut used, first, first_order, |_| ());
                let [after, alone] = [&mut used, &mut new].map(|cx| {
                    cx.fast = fast;
                    compile_with(cx, ir, order, edit)
                });
                assert_eq!((after.align, after.code), (alone.align, alone.code), "{ir}\nafter {first}");
            }
        }
    }
}

/// The branches that keep room for the padding are the same ones where the
/// function is emitted again to check them.
#[test]
fn branches_over_the_padding_are_checked() {
    let tests = ["short_texts_fall_into_decode_loops", "a_short_loop_behind_a_longer_path_starts_a_line"];
    let out = Command::new(std::env::current_exe().unwrap()).args(tests).env("FORGE_RELAX_VERIFY", "1").output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text.contains("2 passed"), "{text}");
}

/// Optimized Forge IR for `s.chars().position(|c| c == 'é').map_or(-1, |n| n as i64)`.
const PLACE_IR: &str = r#"
func @place(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v3 = nonnull.i64 v0
  v4 = iadd v1, v3
  v5 = iconst.i64 0
  jump block1(v3, v5)
block1(v6: i64, v7: i64):
  v8 = nonnull.i64 v6
  v9 = icmp eq v4, v8
  brif v9, block12, block2
block2:
  v10 = iconst.i64 1
  v11 = iadd v8, v10
  v12 = load.i8 notrap aligned v6
  v13 = iconst.i8 128
  v14 = icmp ult v12, v13
  brif v14, block10(v11), block3
block3:
  v17 = iconst.i8 31
  v18 = band v12, v17
  v19 = uext.i32 v18
  v20 = iconst.i64 2
  v21 = iadd v8, v20
  v22 = load.i8 notrap aligned v6+1
  v23 = iconst.i32 6
  v24 = ishl v19, v23
  v25 = iconst.i8 63
  v26 = band v22, v25
  v27 = uext.i32 v26
  v28 = bor v24, v27
  v29 = iconst.i8 224
  v30 = icmp uge v12, v29
  brif v30, block5, block9(v28, v21)
block5:
  v33 = iconst.i64 3
  v34 = iadd v8, v33
  v35 = load.i8 notrap aligned v6+2
  v36 = ishl v27, v23
  v37 = band v25, v35
  v38 = uext.i32 v37
  v39 = bor v36, v38
  v40 = iconst.i32 12
  v41 = ishl v19, v40
  v42 = bor v39, v41
  v43 = iconst.i8 240
  v44 = icmp uge v12, v43
  brif v44, block7, block9(v42, v34)
block7:
  v47 = iconst.i64 4
  v48 = iadd v8, v47
  v49 = load.i8 notrap aligned v6+3
  v50 = iconst.i32 7
  v51 = band v19, v50
  v52 = iconst.i32 18
  v53 = ishl v51, v52
  v54 = ishl v39, v23
  v55 = bor v54, v53
  v56 = band v25, v49
  v57 = uext.i32 v56
  v58 = bor v55, v57
  jump block9(v58, v48)
block9(v59: i32, v60: i64):
  v61 = iconst.i32 233
  v62 = icmp eq v59, v61
  brif v62, block11, block10(v60)
block10(v63: i64):
  v64 = iadd v10, v7
  jump block1(v63, v64)
block11:
  return v7
block12:
  v65 = iconst.i64 -1
  return v65
}
"#;
/// The step of the count goes before the loop header.
const PLACE_ORDER: &[u32] = &[0, 7, 1, 2, 3, 4, 5, 6, 8, 9];

fn place(s: &str) -> u64 {
    s.chars().position(|c| c == 'é').map_or(u64::MAX, |n| n as u64)
}

const PLACES: [&str; 7] = ["", "Sing, goddess", "é", "abcé", "\u{3bc}\u{1fc6}\u{e9}", "\u{65e5}\u{672c}\u{20ac}x", "\u{1f980}\u{1f525}zé\u{1f525}"];

/// The step to the next character is computed before the test for a longer one,
/// which reads the other bytes: they are read from the new place, so the pointer
/// steps in one register. The turn of a one-byte character then has no copy, and
/// no jump but the branch that closes it.
#[test]
fn a_pointer_that_longer_characters_read_from_steps_in_place() {
    let cf = compile_placed(PLACE_IR, PLACE_ORDER, |_| ());
    let (header, _, end) = short_loop(&cf.code);
    let turn = &cf.code[header..end];
    // `movzx r32, byte [rdi]; inc rdi`.
    assert!(turn.windows(6).any(|w| w[..2] == [0x0f, 0xb6] && w[2] & 0xc7 == 7 && w[3..] == [0x48, 0xff, 0xc7]), "{turn:02x?}");
    assert!(!turn.windows(2).any(|w| w[0] & 0xf8 == 0x48 && matches!(w[1], 0x89 | 0x8b)), "a copy in the turn: {turn:02x?}");
    if let Some(asm) = disasm("place_turn", &cf.code) {
        let jumps = short_branches(&asm).iter().filter(|b| (header..end).contains(&(b.0 - 2)) && cf.code[b.0 - 2] == 0xeb).count();
        assert_eq!(jumps, 0, "{asm}");
    }
    // The second and the last byte: `movzx r32, byte [rdi]`, `[rdi + 2]`.
    assert!(cf.code[end..].windows(3).any(|w| w[..2] == [0x0f, 0xb6] && w[2] & 0xc7 == 7), "{:02x?}", cf.code);
    assert!(!cf.code[end..].windows(4).any(|w| w[..2] == [0x0f, 0xb6] && w[2] & 0xc7 == 0x47 && w[3] == 3), "{:02x?}", cf.code);
    let cases: Vec<(&[u8], u64)> = PLACES.iter().map(|s| (s.as_bytes(), place(s))).collect();
    run_bytes_cases("place", &cf, &cases);

    // Not where something else reads the old place: a use past the loop's own
    // blocks, or one that is no address.
    let kept = PLACE_IR.replace("  return v7\nblock12", "  v70 = isub v6, v0\n  v71 = imul v70, v70\n  v72 = iadd v71, v7\n  return v72\nblock12");
    let square = |s: &str| s.find('é').map_or(u64::MAX, |at| (at * at) as u64 + place(s));
    let mixed = PLACE_IR.replace("v28 = bor v24, v27", "v80 = trunc.i32 v6\n  v81 = bxor v80, v80\n  v82 = bor v24, v27\n  v28 = bor v82, v81");
    for (tag, ir, want) in [("place_kept", &kept, &square as &dyn Fn(&str) -> u64), ("place_mixed", &mixed, &place)] {
        let cf = compile_placed(ir, PLACE_ORDER, |_| ());
        let cases: Vec<(&[u8], u64)> = PLACES.iter().map(|s| (s.as_bytes(), want(s))).collect();
        run_bytes_cases(tag, &cf, &cases);
    }
}

/// The paths of the longer characters meet at a compare whose branch goes on with
/// the loop: each has a compare and a branch of its own, and no jump to it.
#[test]
fn paths_that_meet_at_a_test_do_it_themselves() {
    // `cmp r32, 233` and a branch.
    let tests = |cf: &CompiledFunction| {
        cf.code.windows(8).filter(|w| w[0] == 0x81 && w[1] & 0xf8 == 0xf8 && w[2..6] == [233, 0, 0, 0] && (w[6] & 0xf0 == 0x70 || w[6] == 0x0f)).count()
    };
    let cf = compile_placed(PLACE_IR, PLACE_ORDER, |_| ());
    assert_eq!(tests(&cf), 3, "{:02x?}", cf.code);
    // Not with more to do before the compare, nor where it leaves the loop
    // either way, nor for size.
    let more: String = (0..5).map(|k| format!("  v{} = bxor v{}, v23\n", 91 + k, 90 + k)).collect();
    let busy = PLACE_IR.replace("  v61 = iconst.i32 233\n  v62 = icmp eq v59, v61\n", &format!("  v61 = iconst.i32 233\n  v90 = iadd v59, v50x\n{more}  v62 = icmp eq v95, v61\n")).replace("v50x", "v23");
    let small = compile_placed(PLACE_IR, PLACE_ORDER, |f| f.opt_size = forge_ir::OptSize::Size);
    for cf in [compile_placed(&busy, PLACE_ORDER, |_| ()), small] {
        assert_eq!(tests(&cf), 1, "{:02x?}", cf.code);
    }
    // Nor in a loop that divides on its turns, there or in a loop of its own; a
    // division behind the loop is no part of it.
    let turn = "  v64 = iadd v10, v7\n  jump block1(v63, v64)";
    let end = "  return v7\n";
    assert_eq!((PLACE_IR.matches(turn).count(), PLACE_IR.matches(end).count()), (1, 1));
    let divides = PLACE_IR.replace(turn, "  v90 = udiv v7, v4\n  v91 = iadd v7, v90\n  v64 = iadd v10, v91\n  jump block1(v63, v64)");
    let behind = PLACE_IR.replace(end, "  v90 = udiv v7, v4\n  v91 = iadd v7, v90\n  return v91\n");
    let inner = |op: &str| {
        let own = format!("  v64 = iadd v10, v7\n  jump block13(v64)\nblock13(v90: i64):\n  v91 = {op}\n  v92 = icmp ne v91, v5\n  brif v92, block13(v91), block1(v63, v64)");
        PLACE_IR.replace(turn, &own)
    };
    let nested: &[u32] = &[0, 7, 8, 1, 2, 3, 4, 5, 6, 9, 10];
    for (ir, order, n) in [
        (&divides, PLACE_ORDER, 1),
        (&behind, PLACE_ORDER, 3),
        (&inner("udiv v90, v4"), nested, 1),
        (&inner("stof.f64 v90\n  v93 = stof.f64 v4\n  v94 = fdiv v91, v93").replace("icmp ne v91, v5", "fcmp gt v94, v91").replace("block13(v91)", "block13(v90)"), nested, 1),
        (&inner("band v90, v5"), nested, 3),
    ] {
        let cf = compile_placed(ir, order, |_| ());
        assert_eq!(tests(&cf), n, "{:02x?}", cf.code);
        run_bytes_cases("place_divides", &cf, &["", "abc", "a\u{e9}", "\u{4e2d}\u{1f600}\u{e9}"].map(|s| (s.as_bytes(), place(s))));
    }
    let decoded = |s: &str| {
        s.chars().position(|c| c.len_utf8() > 1 && (0..5).fold((c as u32).wrapping_add(6), |c, _| c ^ 6) == 233).map_or(u64::MAX, |n| n as u64)
    };
    let texts = ["", "abc", "a\u{e9}", "\u{ef}", "\u{e9}\u{ef}", "xy\u{4e2d}\u{1f600}\u{e9}\u{ea}"];
    run_bytes_cases("place_busy", &compile_placed(&busy, PLACE_ORDER, |_| ()), &texts.map(|s| (s.as_bytes(), decoded(s))));
}

/// A turn of five operations gets a `nop` as its sixth, no other turn does.
#[test]
fn a_turn_of_five_operations_is_filled() {
    for ops in 0..3 {
        // `ops` more operations on the count.
        let more: String = (0..ops).map(|k| format!("  v{} = bxor v{}, v4\n", 91 + k, 90 + k)).collect();
        let ir = PLACE_IR.replace("  v64 = iadd v10, v7\n  jump block1(v63, v64)", &format!("  v90 = iadd v10, v7\n{more}  jump block1(v63, v{})", 90 + ops));
        let cf = compile_placed(&ir, PLACE_ORDER, |_| ());
        let (header, ..) = short_loop(&cf.code);
        assert_eq!(cf.code[header] == 0x90, ops == 0, "{ops}: {:02x?}", cf.code);
    }
}
