//! Inline `asm!` (`X86_ASM_PREFIX` calls) runs in the function itself, operands in fixed registers.

mod common;

use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, RelocKind, RelocTarget, Triple};

fn compile(ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

fn has(code: &[u8], bytes: &[u8]) -> bool {
    code.windows(bytes.len()).any(|w| w == bytes)
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn no_args(desc: &str) -> CompiledFunction {
    let f = compile(&format!(
        "decl @__forge_x86_asm_{desc}() -> i64 import\nfunc @f() -> i64 export {{\nblock0:\n  v0 = call @__forge_x86_asm_{desc}()\n  return v0\n}}\n"
    ));
    assert!(f.relocs.is_empty(), "no call: {:?}", f.relocs);
    assert!(has(&f.code, &hex(desc.split('_').next().unwrap())));
    f
}

/// `mov rax, rsp`, `mov rax, rbp` and `lea rax, [rip]` in the function, which gets an rbp frame.
fn frame_readers() -> [CompiledFunction; 3] {
    let push_rbp_mov_rbp_rsp = [0x55, 0x48, 0x89, 0xE5];
    let sp = no_args("4889e0_oq0_t");
    let fp = no_args("4889e8_oq0_t");
    let pc = no_args("488d0500000000_oq0");
    for f in [&sp, &fp] {
        assert!(f.code.starts_with(&push_rbp_mov_rbp_rsp), "{:02x?}", f.code);
    }
    [sp, fp, pc]
}

/// `f(a, b) = asm(a) + a + b` where the code returns `a` and overwrites r12 (callee-saved), rcx, rdi and rsi.
fn clobbers() -> CompiledFunction {
    let desc = "4c89d049c7c4ffffffff48c7c1ffffffff48c7c7ffffffff48c7c6ffffffff_iq10_oq0_kg12_kg1_kg7_kg6";
    let f = compile(&format!(
        "decl @__forge_x86_asm_{desc}(i64) -> i64 import\nfunc @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = call @__forge_x86_asm_{desc}(v0)\n  v3 = iadd v2, v0\n  v4 = iadd v3, v1\n  return v4\n}}\n"
    ));
    assert!(f.relocs.is_empty());
    assert!(has(&f.code, &[0x41, 0x54]) && has(&f.code, &[0x41, 0x5C]), "r12 saved and restored: {:02x?}", f.code);
    f
}

#[test]
fn symbol_operands_become_relocations_of_the_code() {
    let desc = "488d0500000000833d0000000005_s_oq0_r3p0a0_r9p0am1";
    let f = compile(&format!(
        "data @k local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"\ndecl @__forge_x86_asm_{desc}(i64) -> i64 import\nfunc @f() -> i64 export {{\nblock0:\n  v0 = symbol_addr @k\n  v1 = call @__forge_x86_asm_{desc}(v0)\n  return v1\n}}\n"
    ));
    let at = f.code.windows(3).position(|w| w == [0x48, 0x8D, 0x05]).unwrap() as u32;
    assert_eq!(f.relocs.len(), 2, "the address itself is never materialized: {:?}", f.relocs);
    for (r, (off, addend)) in f.relocs.iter().zip([(3, 0), (9, -1)]) {
        assert_eq!((r.offset, r.kind, r.addend), (at + off, RelocKind::X86PcRel32, addend));
        assert!(matches!(r.target, RelocTarget::Data(_)));
    }
}

#[test]
fn malformed_descriptors_are_errors() {
    let module = forge_ir::parse::parse_module(
        "decl @__forge_x86_asm_90_iq4(i64) import\nfunc @f(i64) export {\nblock0(v0: i64):\n  call @__forge_x86_asm_90_iq4(v0)\n  return\n}\n",
    )
    .unwrap();
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    assert!(isa.compile_function(&module.decls, body, &mut Default::default()).is_err());
}

#[test]
fn win64_inline_asm_using_xmm5_switches_float_scratch_to_xmm15() {
    let compile_win64 = |ir: &str| {
        let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, body) = module.defined_funcs().next().unwrap();
        let isa = forge_x86_64::isa(Triple::parse("x86_64-pc-windows-msvc").unwrap());
        isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
    };
    let xorps_xmm5 = [0x0F, 0x57, 0xED];
    let xorps_xmm15 = [0x45, 0x0F, 0x57, 0xFF];
    // `movups [rbp - 0x10], xmm15` / `movups xmm15, [rbp - 0x10]`
    let save_xmm15 = [0x44, 0x0F, 0x11, 0x7D, 0xF0];
    let restore_xmm15 = [0x44, 0x0F, 0x10, 0x7D, 0xF0];
    // `addsd xmm5, xmm0` = f2 0f 58 e8; `fmin` exercises `frame.xscratch`.
    let with_xmm5 = compile_win64(
        "decl @__forge_x86_asm_f20f58e8_id5_id0_od5(f64, f64) -> f64 import\n\
         func @f(f64, f64) -> f64 export {\n\
         block0(a: f64, b: f64):\n\
           m = fmin a, b\n\
           r = call @__forge_x86_asm_f20f58e8_id5_id0_od5(m, b)\n\
           return r\n\
         }\n",
    );
    assert!(has(&with_xmm5.code, &xorps_xmm15), "expected xmm15 scratch: {:02x?}", with_xmm5.code);
    assert!(!has(&with_xmm5.code, &xorps_xmm5), "xmm5 scratch collides with asm operand: {:02x?}", with_xmm5.code);
    assert!(
        has(&with_xmm5.code, &save_xmm15) && has(&with_xmm5.code, &restore_xmm15),
        "Win64 must save and restore xmm15: {:02x?}",
        with_xmm5.code
    );

    // Without xmm5 in inline asm, Win64 keeps volatile xmm5 as float scratch.
    let without_xmm5 = compile_win64(
        "decl @__forge_x86_asm_90() import\n\
         func @f(f64, f64) -> f64 export {\n\
         block0(a: f64, b: f64):\n\
           call @__forge_x86_asm_90()\n\
           m = fmin a, b\n\
           return m\n\
         }\n",
    );
    assert!(has(&without_xmm5.code, &xorps_xmm5), "expected volatile xmm5 scratch: {:02x?}", without_xmm5.code);
    assert!(!has(&without_xmm5.code, &save_xmm15), "unexpected xmm15 save: {:02x?}", without_xmm5.code);

    // Win64 inline asm with explicit xmm15 input/output must save and restore xmm15.
    // `addsd xmm15, xmm0` = f2 44 0f 58 f8
    let with_xmm15 = compile_win64(
        "decl @__forge_x86_asm_f2440f58f8_id15_id0_od15(f64, f64) -> f64 import\n\
         func @f(f64, f64) -> f64 export {\n\
         block0(a: f64, b: f64):\n\
           r = call @__forge_x86_asm_f2440f58f8_id15_id0_od15(a, b)\n\
           return r\n\
         }\n",
    );
    assert!(has(&with_xmm15.code, &[0xF2, 0x44, 0x0F, 0x58, 0xF8]), "expected in-place asm: {:02x?}", with_xmm15.code);
    assert!(with_xmm15.relocs.is_empty(), "expected no out-of-line call: {:?}", with_xmm15.relocs);
    // Win64 saves xmm15 in prologue (`44 0f 11 7c/7d ...`) and restores it in epilogue (`44 0f 10 7c/7d ...`).
    assert!(
        has(&with_xmm15.code, &[0x44, 0x0F, 0x11, 0x7D]) || has(&with_xmm15.code, &[0x44, 0x0F, 0x11, 0x7C]),
        "Win64 must save xmm15: {:02x?}",
        with_xmm15.code
    );
    assert!(
        has(&with_xmm15.code, &[0x44, 0x0F, 0x10, 0x7D]) || has(&with_xmm15.code, &[0x44, 0x0F, 0x10, 0x7C]),
        "Win64 must restore xmm15: {:02x?}",
        with_xmm15.code
    );
}

#[test]
fn explicit_win64_off_windows_saves_xmm_and_handles_xmm5_scratch() {
    let compile_triple = |triple: &str, ir: &str| {
        let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, body) = module.defined_funcs().next().unwrap();
        let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
        isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
    };
    let xorps_xmm5 = [0x0F, 0x57, 0xED];
    let xorps_xmm15 = [0x45, 0x0F, 0x57, 0xFF];
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        // Explicit Win64 off Windows calling SysV must save/restore rsi, rdi,
        // and xmm6..15, and emit DWARF CFI (never overflowing compact unwind).
        let calls_sysv = compile_triple(
            triple,
            "decl @sysv_fn() import\n\
             decl @__forge_x86_asm_90_kg3_kg12_kg13_kg14_kg15_kg6_kg7() import\n\
             func @bridge() win64cc export {\n\
             block0:\n\
               call @__forge_x86_asm_90_kg3_kg12_kg13_kg14_kg15_kg6_kg7()\n\
               call @sysv_fn()\n\
               return\n\
             }\n",
        );
        // Must save & restore xmm15 (`44 0f 11 7c/7d ...` and `44 0f 10 7c/7d ...`).
        assert!(
            has(&calls_sysv.code, &[0x44, 0x0F, 0x11, 0x7D]) || has(&calls_sysv.code, &[0x44, 0x0F, 0x11, 0x7C]),
            "{triple}: explicit win64cc must save xmm15 off Windows: {:02x?}",
            calls_sysv.code
        );
        assert!(
            has(&calls_sysv.code, &[0x44, 0x0F, 0x10, 0x7D]) || has(&calls_sysv.code, &[0x44, 0x0F, 0x10, 0x7C]),
            "{triple}: explicit win64cc must restore xmm15 off Windows: {:02x?}",
            calls_sysv.code
        );
        // Must emit DwarfCfi covering all 7 saved GPRs (with 1-byte pushes for rbx/rsi/rdi) and xmm6..15.
        let forge_codegen::UnwindInfo::DwarfCfi(ref cfi) = calls_sysv.unwind else {
            panic!("{triple}: expected DwarfCfi, got {:?}", calls_sysv.unwind);
        };
        // Check 1-byte push CFI for rsi (DWARF 4 -> 0x41 0x84) and rdi (DWARF 5 -> 0x41 0x85).
        assert!(has(cfi, &[0x41, 0x84]), "{triple}: expected 1-byte push CFI for rsi: {cfi:02x?}");
        assert!(has(cfi, &[0x41, 0x85]), "{triple}: expected 1-byte push CFI for rdi: {cfi:02x?}");
        if triple.contains("linux") {
            // ELF emits xmm6 (DWARF 23 -> 0x97) through xmm15 (DWARF 32 -> 0xa0).
            assert!(cfi.contains(&(0x80 | 23)), "{triple}: expected xmm6 CFI: {cfi:02x?}");
            assert!(cfi.contains(&(0x80 | 32)), "{triple}: expected xmm15 CFI: {cfi:02x?}");
        } else {
            // Darwin libunwind rejects DWARF registers > 16 on x86-64.
            assert!(!cfi.contains(&(0x80 | 23)), "{triple}: unexpected xmm6 CFI on Darwin: {cfi:02x?}");
        }

        // Explicit Win64 off Windows with inline asm using xmm5 switches float scratch to xmm15.
        let with_xmm5 = compile_triple(
            triple,
            "decl @__forge_x86_asm_f20f58e8_id5_id0_od5(f64, f64) -> f64 import\n\
             func @f(f64, f64) -> f64 win64cc export {\n\
             block0(a: f64, b: f64):\n\
               m = fmin a, b\n\
               r = call @__forge_x86_asm_f20f58e8_id5_id0_od5(m, b)\n\
               return r\n\
             }\n",
        );
        assert!(has(&with_xmm5.code, &xorps_xmm15), "{triple}: expected xmm15 scratch: {:02x?}", with_xmm5.code);
        assert!(!has(&with_xmm5.code, &xorps_xmm5), "{triple}: xmm5 scratch collides with asm operand: {:02x?}", with_xmm5.code);
        assert!(
            has(&with_xmm5.code, &[0x44, 0x0F, 0x11, 0x7D]) || has(&with_xmm5.code, &[0x44, 0x0F, 0x11, 0x7C]),
            "{triple}: must save xmm15: {:02x?}",
            with_xmm5.code
        );
        assert!(
            has(&with_xmm5.code, &[0x44, 0x0F, 0x10, 0x7D]) || has(&with_xmm5.code, &[0x44, 0x0F, 0x10, 0x7C]),
            "{triple}: must restore xmm15: {:02x?}",
            with_xmm5.code
        );

        // Without xmm5 in inline asm, explicit Win64 off Windows keeps volatile xmm5 scratch
        // (safe because win64_reg_env reserves xmm5 from allocation).
        let without_xmm5 = compile_triple(
            triple,
            "decl @__forge_x86_asm_90() import\n\
             func @f(f64, f64) -> f64 win64cc export {\n\
             block0(a: f64, b: f64):\n\
               call @__forge_x86_asm_90()\n\
               m = fmin a, b\n\
               return m\n\
             }\n",
        );
        assert!(has(&without_xmm5.code, &xorps_xmm5), "{triple}: expected volatile xmm5 scratch: {:02x?}", without_xmm5.code);
        assert!(!has(&without_xmm5.code, &[0x44, 0x0F, 0x11, 0x7D]), "{triple}: unexpected xmm15 save: {:02x?}", without_xmm5.code);
    }
}

#[test]
fn r11_and_xmm15_operands_emit_in_place() {
    // `mov r11, rsp` = 49 89 e3 (reads function's own rsp into r11)
    let r11_sp = compile(
        "decl @__forge_x86_asm_4989e3_oq11_t() -> i64 import\n\
         func @f() -> i64 export {\n\
         block0:\n\
           v0 = call @__forge_x86_asm_4989e3_oq11_t()\n\
           return v0\n\
         }\n",
    );
    assert!(r11_sp.relocs.is_empty());
    assert!(has(&r11_sp.code, &[0x49, 0x89, 0xE3]), "{:02x?}", r11_sp.code);

    // `add r11, rdi; addsd xmm15, xmm0` = 49 01 fb f2 44 0f 58 f8
    let both = compile(
        "decl @__forge_x86_asm_4901fbf2440f58f8_iq11_iq7_id15_id0_oq11_od15(i64, i64, f64, f64) -> i64, f64 import\n\
         func @f(i64, i64, f64, f64) -> i64 export {\n\
         block0(a: i64, b: i64, x: f64, y: f64):\n\
           v0, v1 = call @__forge_x86_asm_4901fbf2440f58f8_iq11_iq7_id15_id0_oq11_od15(a, b, x, y)\n\
           v2 = bitcast.i64 v1\n\
           v3 = iadd v0, v2\n\
           return v3\n\
         }\n",
    );
    assert!(both.relocs.is_empty());
    assert!(has(&both.code, &[0x49, 0x01, 0xFB, 0xF2, 0x44, 0x0F, 0x58, 0xF8]), "{:02x?}", both.code);

    // Different input/output types on xmm15: f32 in (`is15`), v128 out (`ov15`).
    // `pshufd xmm15, xmm15, 0` = 66 45 0f 70 ff 00
    let diff_ty = compile(
        "decl @__forge_x86_asm_66450f70ff00_is15_ov15(f32) -> v128 import\n\
         func @f(f32) -> v128 export {\n\
         block0(x: f32):\n\
           v0 = call @__forge_x86_asm_66450f70ff00_is15_ov15(x)\n\
           return v0\n\
         }\n",
    );
    assert!(diff_ty.relocs.is_empty());
    assert!(has(&diff_ty.code, &[0x66, 0x45, 0x0F, 0x70, 0xFF, 0x00]), "{:02x?}", diff_ty.code);
}

#[test]
fn frame_registers_and_rip_are_the_functions_own() {
    let [sp, fp, pc] = frame_readers();
    let f = clobbers();
    let funcs = [&sp, &fp, &pc, &f];
    let mut asm = String::from(".text\n");
    for (i, f) in funcs.iter().enumerate() {
        let bytes: Vec<_> = common::image(f).iter().map(|b| b.to_string()).collect();
        asm += &format!(".globl f{i}\n.p2align 4\nf{i}: .byte {}\nf{i}_end:\n.globl f{i}_end\n", bytes.join(","));
    }
    // r12 holds a canary across f3; the frame pointer f1 reads links to the caller's.
    let c = r#"#include <stdint.h>
#include <stdio.h>
uint64_t f0(void), f1(void), f2(void), f3(uint64_t, uint64_t);
extern char f2_end[];
__attribute__((noinline)) int frames(void) {
    volatile char local = 0;
    uint64_t sp = f0(), fp = f1(), pc = f2();
    int bad = 0;
    if (!(sp < (uint64_t)&local && (uint64_t)&local - sp < 4096)) { printf("sp %llx local %p\n", (long long)sp, (void *)&local); bad = 1; }
    if (*(uint64_t *)fp != (uint64_t)__builtin_frame_address(0)) { printf("fp %llx\n", (long long)fp); bad = 1; }
    if (!(pc >= (uint64_t)f2 && pc < (uint64_t)f2_end)) { printf("pc %llx\n", (long long)pc); bad = 1; }
    return bad;
}
int main(void) {
    uint64_t r12, out;
    __asm__ volatile("mov $0x1234567, %%r12\n\tmov $5, %%edi\n\tmov $100, %%esi\n\tcall f3\n\tmov %%r12, %0" : "=r"(r12), "=a"(out) : : "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "memory");
    int bad = frames();
    if (out != 110 || r12 != 0x1234567) { printf("f3 %llu r12 %llx\n", (unsigned long long)out, (unsigned long long)r12); bad = 1; }
    if (!bad) puts("ok");
    return bad;
}
"#;
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        eprintln!("x86-64 Linux programs do not run here: only compiled");
        return;
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-inline-asm.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&o, c).unwrap();
    let built = Command::new("cc").args(["-O0", "-fno-omit-frame-pointer", "-w"]).arg(&s).arg(&o).arg("-o").arg(&exe).output().unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let out = Command::new(&exe).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}

/// `nop; .p2align 5; lea rax, [rip]`, as the assembler pads it for a start at a multiple of 32.
const LEA_AFTER_P2ALIGN_5: &str = "90662e0f1f840000000000662e0f1f840000000000662e0f1f84000000000090488d0500000000";

/// Offset of the first `needle` in `code`.
fn find(code: &[u8], needle: &[u8]) -> usize {
    code.windows(needle.len()).position(|w| w == needle).unwrap_or_else(|| panic!("{needle:02x?} not in {code:02x?}"))
}

#[test]
fn aligned_blocks_start_at_a_multiple_of_their_alignment() {
    // `k` unaligned NOPs before the block move its natural offset through every residue.
    for align in [2u32, 4, 8, 16, 32, 64] {
        for k in 0..align as usize + 3 {
            let before = "90".repeat(k.max(1));
            let desc = format!("cc{LEA_AFTER_P2ALIGN_5}_oq0_a{align}");
            let f = compile(&format!(
                "decl @__forge_x86_asm_{before}() import\ndecl @__forge_x86_asm_{desc}() -> i64 import\n\
                 func @f() -> i64 export {{\nblock0:\n  call @__forge_x86_asm_{before}()\n  v0 = call @__forge_x86_asm_{desc}()\n  return v0\n}}\n"
            ));
            let at = find(&f.code, &hex(&format!("cc{LEA_AFTER_P2ALIGN_5}")));
            assert!(at.is_multiple_of(align as usize) && f.align >= align, "align {align}, {k} NOPs: block at {at}, function align {}", f.align);
            // Before and after the block, only NOPs fill the room: the code runs through them.
            let ret = f.code.len() - 1;
            assert_eq!(f.code[ret], 0xc3);
            let room = &f.code[at + desc.split('_').next().unwrap().len() / 2..ret];
            assert!(room.len() < align as usize, "{:02x?}", f.code);
        }
    }
}

#[test]
fn unaligned_blocks_get_no_room() {
    let f = no_args("488d0500000000_oq0");
    assert_eq!(f.code.len(), 8, "{:02x?}", f.code);
    assert!(f.align <= 16);
}

#[test]
fn relocations_of_aligned_blocks_move_with_the_code() {
    // `nop; .align 16; lea rax, [rip + VALUE]; lea rcx, [rip + VALUE]`
    let code = "90662e0f1f8400000000000f1f440000488d0500000000488d0d00000000";
    for k in 1..20 {
        let before = "90".repeat(k);
        let desc = format!("{code}_s_oq0_kg1_r19p0a0_r26p0a8_a16");
        let f = compile(&format!(
            "data @k local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"\ndecl @__forge_x86_asm_{before}() import\ndecl @__forge_x86_asm_{desc}(i64) -> i64 import\n\
             func @f() -> i64 export {{\nblock0:\n  call @__forge_x86_asm_{before}()\n  v0 = symbol_addr @k\n  v1 = call @__forge_x86_asm_{desc}(v0)\n  return v1\n}}\n"
        ));
        let at = find(&f.code, &hex(code));
        assert_eq!(at % 16, 0);
        let got: Vec<_> = f.relocs.iter().map(|r| (r.offset as usize, r.kind, r.addend)).collect();
        assert_eq!(got, [(at + 19, RelocKind::X86PcRel32, 0), (at + 26, RelocKind::X86PcRel32, 8)]);
    }
}

#[test]
fn branches_across_aligned_blocks_reach_their_targets() {
    // A short forward branch over the block and a loop back across it: the
    // room before the block never changes any other offset.
    let desc = format!("{LEA_AFTER_P2ALIGN_5}_iq7_oq0_a32");
    let f = compile(&format!(
        "decl @__forge_x86_asm_{desc}(i64) -> i64 import\n\
         func @f(i64) -> i64 export {{\nblock0(n: i64):\n  z = iconst.i64 0\n  jump block1(n, z)\n\
         block1(i: i64, acc: i64):\n  c = icmp eq i, z\n  brif c, block3(acc), block2\n\
         block2:\n  a = call @__forge_x86_asm_{desc}(i)\n  s = iadd acc, a\n  one = iconst.i64 1\n  i2 = isub i, one\n  jump block1(i2, s)\n\
         block3(r: i64):\n  return r\n}}\n"
    ));
    assert_eq!(find(&f.code, &hex(LEA_AFTER_P2ALIGN_5)) % 32, 0);
    assert!(f.align >= 32);
}

/// SysV functions in `.byte` form, each aligned as its `CompiledFunction` asks, called by a C
/// `main` that prints `ok`. Linux x86-64 runs it; macOS runs it under Rosetta when present.
fn run_x86_64(name: &str, funcs: &[&CompiledFunction], c_main: &str) {
    let apple = cfg!(target_vendor = "apple");
    let runs = cfg!(all(target_os = "linux", target_arch = "x86_64"))
        || (apple && Command::new("arch").args(["-x86_64", "/usr/bin/true"]).status().is_ok_and(|s| s.success()));
    if !runs {
        eprintln!("x86-64 programs do not run here: only compiled");
        return;
    }
    let p = if apple { "_" } else { "" };
    let mut asm = String::from(".text\n");
    for (i, f) in funcs.iter().enumerate() {
        assert!(f.relocs.is_empty() && f.align.is_power_of_two());
        let bytes: Vec<_> = common::image(f).iter().map(|b| b.to_string()).collect();
        asm += &format!(".globl {p}f{i}\n.p2align {}\n{p}f{i}: .byte {}\n", f.align.trailing_zeros(), bytes.join(","));
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, c, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("{name}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&c, c_main).unwrap();
    let mut cc = Command::new("cc");
    if apple {
        cc.args(["-arch", "x86_64"]);
    }
    let built = cc.args(["-O1", "-w"]).arg(&s).arg(&c).arg("-o").arg(&exe).output().unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let out = if apple { Command::new("arch").arg("-x86_64").arg(&exe).output() } else { Command::new(&exe).output() }.unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    for f in [s, c, exe] {
        let _ = std::fs::remove_file(f);
    }
    assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
}

#[test]
fn aligned_blocks_run_at_aligned_addresses() {
    // f0(n): an outer loop around `nop; .p2align 5; lea rax, [rip]`, summing (address & 31) - 7 per round.
    let lea32 = format!("{LEA_AFTER_P2ALIGN_5}_oq0_a32");
    let f0 = compile(&format!(
        "decl @__forge_x86_asm_{lea32}() -> i64 import\n\
         func @f(i64) -> i64 export {{\nblock0(n: i64):\n  z = iconst.i64 0\n  jump block1(n, z)\n\
         block1(i: i64, acc: i64):\n  c = icmp eq i, z\n  brif c, block3(acc), block2\n\
         block2:\n  a = call @__forge_x86_asm_{lea32}()\n  m = iconst.i64 31\n  b = band a, m\n  s = iadd acc, b\n  one = iconst.i64 1\n  i2 = isub i, one\n  jump block1(i2, s)\n\
         block3(r: i64):\n  return r\n}}\n"
    ));
    // f1(n) = 3 n: a loop inside the block after `.p2align 4`, then a jump over `.balign 16, 0xcc`
    // to `lea rdx, [rip]`, whose address must be a multiple of 16: `rax += (rdx - 7) & 15`.
    let looped = "4889f931c0662e0f1f840000000000904883c00348ffc975f7eb05cccccccccc488d15000000004883ea074883e20f4801d0_iq7_oq0_kg1_kg2_a16";
    let f1 = compile(&format!(
        "decl @__forge_x86_asm_{looped}(i64) -> i64 import\nfunc @f(i64) -> i64 export {{\nblock0(n: i64):\n  one = iconst.i64 1\n  m = iadd n, one\n  k = isub m, one\n  v = call @__forge_x86_asm_{looped}(k)\n  return v\n}}\n"
    ));
    // f2 / f3: `nop; .p2align 6, , 63` pads, `nop; .p2align 6, , 8` does not: `lea rax, [rip]`
    // ends at 64 k + 7 and 64 k + 8.
    let pad63 = "90662e0f1f840000000000662e0f1f840000000000662e0f1f840000000000662e0f1f840000000000662e0f1f840000000000662e0f1f8400000000000f1f00488d0500000000_oq0_a64";
    let f2 = compile(&format!("decl @__forge_x86_asm_{pad63}() -> i64 import\nfunc @f(i64) -> i64 export {{\nblock0(n: i64):\n  v = call @__forge_x86_asm_{pad63}()\n  r = iadd v, n\n  return r\n}}\n"));
    let skip8 = "90488d0500000000_oq0_a64";
    let f3 = compile(&format!("decl @__forge_x86_asm_{skip8}() -> i64 import\nfunc @f(i64) -> i64 export {{\nblock0(n: i64):\n  v = call @__forge_x86_asm_{skip8}()\n  r = iadd v, n\n  return r\n}}\n"));
    // f4(n): `mov rax, rsp; .p2align 3; lea r11, [rip]; sub rax, rsp` returns 0 in rax and 8 k + 7 in r11.
    let frame = "4889e00f1f4400004c8d1d000000004829e0_oq0_oq11_a8";
    let f4 = compile(&format!(
        "decl @__forge_x86_asm_{frame}() -> i64, i64 import\nfunc @f(i64) -> i64 export {{\nblock0(n: i64):\n  a, b = call @__forge_x86_asm_{frame}()\n  m = iconst.i64 7\n  c = band b, m\n  s = iadd a, c\n  r = iadd s, n\n  return r\n}}\n"
    ));
    // f5(n) = sum of 2 i + ((rdx - 7) & 15) over an outer loop: `movq xmm15, rdi; .p2align 4;
    // paddq xmm15, xmm15; movq rax, xmm15; lea rdx, [rip]`, xmm15 an operand-free clobber. The
    // `lea` is 10 bytes after the aligned `paddq`: 10 per round.
    let x15 = "664c0f6eff662e0f1f8400000000009066450fd4ff664c0f7ef8488d15000000004883ea074883e20f4801d0_iq7_oq0_kg2_kx15_a16";
    let f5 = compile(&format!(
        "decl @__forge_x86_asm_{x15}(i64) -> i64 import\n\
         func @f(i64) -> i64 export {{\nblock0(n: i64):\n  z = iconst.i64 0\n  jump block1(n, z)\n\
         block1(i: i64, acc: i64):\n  c = icmp eq i, z\n  brif c, block3(acc), block2\n\
         block2:\n  a = call @__forge_x86_asm_{x15}(i)\n  s = iadd acc, a\n  one = iconst.i64 1\n  i2 = isub i, one\n  jump block1(i2, s)\n\
         block3(r: i64):\n  return r\n}}\n"
    ));
    for (f, align) in [(&f0, 32), (&f1, 16), (&f2, 64), (&f3, 64), (&f4, 8), (&f5, 16)] {
        assert!(f.align >= align, "{} < {align}", f.align);
    }
    let c = r#"#include <stdint.h>
#include <stdio.h>
uint64_t f0(uint64_t), f1(uint64_t), f2(uint64_t), f3(uint64_t), f4(uint64_t), f5(uint64_t);
int main(void) {
    int bad = 0;
    uint64_t r;
    if ((r = f0(5)) != 35) { printf("f0 %llu\n", (unsigned long long)r); bad = 1; }
    if ((r = f1(14)) != 42) { printf("f1 %llu\n", (unsigned long long)r); bad = 1; }
    if ((r = f2(0)) % 64 != 7) { printf("f2 %llx\n", (unsigned long long)r); bad = 1; }
    if ((r = f3(0)) % 64 != 8) { printf("f3 %llx\n", (unsigned long long)r); bad = 1; }
    if ((r = f4(100)) != 107) { printf("f4 %llu\n", (unsigned long long)r); bad = 1; }
    if ((r = f5(4)) != 20 + 4 * 10) { printf("f5 %llu\n", (unsigned long long)r); bad = 1; }
    if (!bad) puts("ok");
    return bad;
}
"#;
    run_x86_64("x64-inline-asm-aligned", &[&f0, &f1, &f2, &f3, &f4, &f5], c);
}
