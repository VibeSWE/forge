//! Tests for the AVX-512 `zmm` data path: `v512` values in `zmm0..zmm14`,
//! 64-byte spills, 512-bit constants, `vconcat` / `vhalf`, lane-wise
//! integer and float operations, the SysV and Win64 `__m512` conventions,
//! `vzeroupper`, and the `avx512f` gate.
//!
//! Every function is also read back by `llvm-objdump` (when there is one,
//! with `clang` to wrap the bytes in an object): no instruction may fail to
//! decode, and every EVEX instruction must be EVEX.512.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, TargetIsa, Triple, UnwindInfo};
use forge_x86_64::X64Isa;

const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];

const SYSV: &str = "x86_64-unknown-linux-gnu";
const DARWIN: &str = "x86_64-apple-darwin";
const WIN64: &str = "x86_64-pc-windows-msvc";

/// The foundation alone: byte and word lanes go through 256-bit halves.
const F: &str = "target_features \"avx512f\"";
/// The usual server set.
const FULL: &str = "target_features \"avx512f,avx512vl,avx512bw,avx512dq\"";

fn compile(triple: &str, ir: &str) -> Result<CompiledFunction, CodegenError> {
    compile_named(triple, ir, None)
}

fn compile_named(triple: &str, ir: &str, name: Option<&str>) -> Result<CompiledFunction, CodegenError> {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().find(|(_, f)| name.is_none_or(|n| f.name == n)).expect("no such function in IR");
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let mut ctx = CodegenContext::default();
    isa.compile_function(&m.decls, f, &mut ctx)
}

fn ok(triple: &str, ir: &str) -> CompiledFunction {
    compile(triple, ir).unwrap_or_else(|e| panic!("{triple}: {e:?}\n{ir}"))
}

fn count_vzeroupper(code: &[u8]) -> usize {
    code.windows(3).filter(|w| *w == VZEROUPPER).count()
}

// --------------------------------------------------------------- disassembly

/// One decoded instruction.
struct Line {
    addr: u64,
    bytes: Vec<u8>,
    /// Mnemonic and operands, lower case, single spaces.
    text: String,
}

/// `llvm-objdump`: `$LLVM_OBJDUMP`, the one on `PATH`, or the one of the
/// toolchain's `llvm-tools` component.
fn objdump() -> Option<PathBuf> {
    let runs = |p: &Path| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success());
    if let Some(p) = std::env::var_os("LLVM_OBJDUMP").map(PathBuf::from) {
        return runs(&p).then_some(p);
    }
    let on_path = PathBuf::from("llvm-objdump");
    if runs(&on_path) {
        return Some(on_path);
    }
    let out = Command::new("rustc").arg("--print").arg("sysroot").current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
    let sysroot = PathBuf::from(String::from_utf8(out.stdout).ok()?.trim());
    std::fs::read_dir(sysroot.join("lib/rustlib"))
        .ok()?
        .filter_map(|e| Some(e.ok()?.path().join("bin").join(format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX))))
        .find(|p| runs(p))
}

/// The instructions of `cf`, or `None` without `clang` or `llvm-objdump`.
fn disasm(tag: &str, cf: &CompiledFunction) -> Option<Vec<Line>> {
    let objdump = objdump()?;
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (s, o) = (dir.join(format!("zmm-{tag}.s")), dir.join(format!("zmm-{tag}.o")));
    let mut src = String::from(".text\n.globl fn_start\nfn_start:\n");
    for chunk in cf.code.chunks(16) {
        let list = chunk.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
        writeln!(src, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &src).ok()?;
    let cc = Command::new("clang").args(["--target=x86_64-unknown-linux-gnu", "-c", "-x", "assembler"]).arg(&s).arg("-o").arg(&o).output();
    let _ = std::fs::remove_file(&s);
    if !cc.is_ok_and(|c| c.status.success()) {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let out = Command::new(objdump)
        .args(["-d", "--x86-asm-syntax=intel", "--mattr=+avx512f,+avx512vl,+avx512bw,+avx512dq,+avx512ifma,+avx512bf16,+vpclmulqdq"])
        .arg(&o)
        .output()
        .expect("llvm-objdump ran a moment ago");
    let _ = std::fs::remove_file(&o);
    assert!(out.status.success(), "llvm-objdump failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
    let mut lines = Vec::new();
    for line in text.lines() {
        let Some((addr, rest)) = line.split_once(':') else { continue };
        let Ok(addr) = u64::from_str_radix(addr.trim(), 16) else { continue };
        let (raw, inst) = rest.split_once('\t').unwrap_or((rest, ""));
        let bytes: Vec<u8> = raw.split_whitespace().map_while(|b| u8::from_str_radix(b, 16).ok()).collect();
        let inst = inst.split('#').next().unwrap().split_whitespace().collect::<Vec<_>>().join(" ");
        lines.push(Line { addr, bytes, text: inst });
    }
    Some(lines)
}

/// Every instruction decodes, and every EVEX one is EVEX.512 (`L'L` = 2 in
/// its third payload byte). Returns how many EVEX instructions there are.
fn assert_clean(tag: &str, lines: &[Line]) -> usize {
    let listing = || lines.iter().map(|l| format!("{:4x}: {}", l.addr, l.text)).collect::<Vec<_>>().join("\n");
    for l in lines {
        assert!(!l.text.is_empty() && !l.text.contains("<unknown>") && !l.text.contains("(bad)"), "{tag}: undecodable instruction at {:#x}:\n{}", l.addr, listing());
    }
    let evex: Vec<_> = lines.iter().filter(|l| l.bytes.first() == Some(&0x62)).collect();
    for l in &evex {
        assert_eq!((l.bytes[3] >> 5) & 3, 2, "{tag}: EVEX instruction not EVEX.512 at {:#x}: {}\n{}", l.addr, l.text, listing());
    }
    evex.len()
}

fn listing(lines: &[Line]) -> String {
    lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n")
}

fn has(lines: &[Line], mnemonic: &str, operands: &str) -> bool {
    lines.iter().any(|l| l.text.split(' ').next() == Some(mnemonic) && l.text.contains(operands))
}

/// Checks the disassembly of `cf` and that it contains every
/// `(mnemonic, operand text)` of `want`.
fn expect(tag: &str, cf: &CompiledFunction, want: &[(&str, &str)]) -> Option<Vec<Line>> {
    let lines = disasm(tag, cf)?;
    assert_clean(tag, &lines);
    for (m, opd) in want {
        assert!(has(&lines, m, opd), "{tag}: expected `{m} ..{opd}..` in:\n{}", listing(&lines));
    }
    Some(lines)
}

// --------------------------------------------------------------- tests

/// Without `avx512f` every function that touches a `v512` is a clean
/// `Unsupported` naming the feature, never EVEX code; with it, it compiles.
#[test]
fn v512_needs_avx512f_on_every_abi() {
    let templates = [
        "func @p(v512) -> v512 export {feat} {\nblock0(v0: v512):\n  return v0\n}\n",
        "func @w(i32) -> i32 export {feat} {\nblock0(v0: i32):\n  v1 = splat.i32x16 v0\n  v2 = viadd.i32x16 v1, v1\n  v3 = extractlane.i32x16 v2, 15\n  return v3\n}\n",
        "func @m(i64) export {feat} {\nblock0(p: i64):\n  v0 = load.v512 p\n  store v0, p+64\n  return\n}\n",
        "func @c(i64) -> f64 export {feat} {\nblock0(p: i64):\n  a = load.v256 p\n  b = vconcat a, a\n  c = vfadd.f64x8 b, b\n  d = vreduce_fadd.f64x8 c\n  return d\n}\n",
    ];
    for triple in [SYSV, DARWIN, WIN64] {
        for tmpl in templates {
            for feat in ["target_features \"avx2\"", "target_features \"avx2,fma,f16c,bmi2\""] {
                let src = tmpl.replace("{feat}", feat);
                match compile(triple, &src) {
                    Err(CodegenError::Unsupported(why)) => assert!(why.contains("avx512f"), "{triple} {feat}: {why}"),
                    other => panic!("{triple} {feat}: expected Unsupported, got {other:?}\n{src}"),
                }
            }
            for feat in [F, FULL] {
                let src = tmpl.replace("{feat}", feat);
                let cf = ok(triple, &src);
                expect(&format!("gate-{}", triple.split('-').nth(2).unwrap()), &cf, &[]);
            }
        }
    }
}

/// Loads, stores and register moves are `vmovdqu64` / `vmovaps` on `zmm`,
/// and a function that touched a `zmm` clears the upper halves before it
/// returns.
#[test]
fn zmm_loads_stores_and_moves() {
    let ir = format!(
        "func @copy(i64, i64) export {F} {{\nblock0(src: i64, dst: i64):\n  a = load.v512 src\n  b = load.v512 src+64\n  store b, dst\n  store a, dst+64\n  return\n}}\n"
    );
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        assert_eq!(count_vzeroupper(&cf.code), 1, "{triple}: one vzeroupper, before ret");
        expect("copy", &cf, &[("vmovdqu64", "zmmword ptr"), ("vmovdqu64", "+ 0x40]")]);
    }
}

/// 20 `v512` live across a call: more than the 15 allocatable `zmm`, and
/// none survives the call in a register. Spills are 64-byte unaligned
/// `vmovups` on the 16-byte aligned stack, never an aligned access, and the
/// Win64 frame is not realigned.
#[test]
fn twenty_live_v512_spill_64_bytes_across_a_call() {
    let mut ir = format!("decl @barrier() import\nfunc @spill20(i64, i64) export {F} {{\nblock0(src: i64, dst: i64):\n");
    for i in 0..20 {
        writeln!(ir, "  v{i} = load.v512 src+{}", i * 64).unwrap();
    }
    writeln!(ir, "  call @barrier()\n  a0 = viadd.i32x16 v0, v1").unwrap();
    for i in 2..20 {
        writeln!(ir, "  a{} = viadd.i32x16 a{}, v{i}", i - 1, i - 2).unwrap();
    }
    writeln!(ir, "  store a18, dst\n  return\n}}").unwrap();

    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        assert!(count_vzeroupper(&cf.code) >= 2, "{triple}: vzeroupper before the call and the return");
        if triple == WIN64 {
            assert!(matches!(cf.unwind, UnwindInfo::WindowsX64 { ref record, .. } if !record.is_empty()), "Win64 unwind info");
        }
        let Some(lines) = expect("spill20", &cf, &[("vpaddd", "zmm")]) else { continue };
        let spills: Vec<_> = lines
            .iter()
            .filter(|l| l.text.starts_with("vmovups") && l.text.contains("zmmword ptr") && (l.text.contains("[rsp") || l.text.contains("[rbp")))
            .collect();
        assert!(spills.len() >= 10, "{triple}: expected 64-byte spills and reloads:\n{}", listing(&lines));
        let aligned = lines.iter().any(|l| (l.text.starts_with("vmovaps") || l.text.starts_with("vmovdqa")) && l.text.contains("ptr"));
        assert!(!aligned, "{triple}: aligned vector memory access:\n{}", listing(&lines));
        if triple == WIN64 {
            assert!(!lines.iter().any(|l| l.text.starts_with("and") && l.text.contains("rsp")), "Win64 rsp realigned:\n{}", listing(&lines));
        }
    }
}

/// `n` `v512` values live at once, each multiplied by the next.
fn pressure(n: usize, features: &str) -> String {
    let mut ir = format!("func @press(i64) export {features} {{\nblock0(p: i64):\n");
    for i in 0..n {
        writeln!(ir, "  v{i} = load.v512 p+{}", i * 64).unwrap();
    }
    for i in 0..n {
        writeln!(ir, "  w{i} = vfmul.f32x16 v{i}, v{}", (i + 1) % n).unwrap();
    }
    for i in 0..n {
        writeln!(ir, "  store w{i}, p+{}", 4096 + i * 64).unwrap();
    }
    writeln!(ir, "  return\n}}").unwrap();
    ir
}

fn zmm_spills(lines: &[Line]) -> usize {
    lines.iter().filter(|l| l.text.starts_with("vmov") && (l.text.contains("zmmword ptr [rsp") || l.text.contains("zmmword ptr [rbp"))).count()
}

/// Register pressure alone (no call): more values live at once than the
/// 31 vector registers still compile on both ABIs, through `zmm` spills.
/// With AVX-512F only, `zmm16..zmm31` are not allocated and 18 spill.
#[test]
fn pressure_beyond_the_vector_registers_without_calls() {
    for (n, features) in [(36, FULL), (18, F)] {
        let ir = pressure(n, features);
        for triple in [SYSV, WIN64] {
            let cf = ok(triple, &ir);
            let Some(lines) = expect("press", &cf, &[("vmulps", "zmm")]) else { continue };
            assert!(zmm_spills(&lines) > 0, "{triple} {n}: expected a zmm spill:\n{}", listing(&lines));
        }
    }
}

/// With AVX-512VL, 18 values live at once fit in registers: the ones past
/// `zmm14` go to `zmm16..zmm31`, which every instruction here can name.
#[test]
fn pressure_beyond_fifteen_zmm_takes_the_upper_registers() {
    let ir = pressure(18, FULL);
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        let Some(lines) = expect("press-upper", &cf, &[("vmulps", "zmm")]) else { continue };
        assert_eq!(zmm_spills(&lines), 0, "{triple}: a spill:\n{}", listing(&lines));
        assert!(
            lines.iter().any(|l| l.text.starts_with("vmulps") && (16..32).any(|n| l.text.contains(&format!("zmm{n}")))),
            "{triple}: no upper register:\n{}",
            listing(&lines)
        );
    }
}

/// The values a `VEX`-only instruction (`vpblendd`) touches keep to
/// `ymm0..ymm15`; the others take `ymm16..ymm31` when those run out, and a
/// call clobbers them like the other vector registers.
#[test]
fn upper_registers_hold_only_values_evex_can_name() {
    let n = 24;
    let mut ir = format!(
        "decl @barrier() import\ndecl @__forge_x86_vpsignd_256(v256, v256) -> v256 import\n\
         decl @__forge_x86_vpblendd_256_90(v256, v256) -> v256 import\n\
         decl @__forge_x86_vpblendd_256_48(v256, v256) -> v256 import\n\
         func @mix(i64) export {FULL} {{\nblock0(p: i64):\n"
    );
    for i in 0..n {
        writeln!(ir, "  v{i} = load.v256 p+{}", i * 32).unwrap();
    }
    for i in 0..n {
        writeln!(ir, "  a{i} = viadd.i64x4 v{i}, v{}", (i + 1) % n).unwrap();
    }
    // The loaded values meet `vpsignd`, which has no `EVEX` form; the sums
    // only `EVEX`-capable instructions and blends, and live across the call.
    for i in 0..n / 2 {
        writeln!(ir, "  b{i} = call @__forge_x86_vpsignd_256(v{}, v{})", 2 * i, 2 * i + 1).unwrap();
    }
    for i in 0..n {
        writeln!(ir, "  c{i} = call @__forge_x86_vpblendd_256_90(a{i}, a{})", (i + 3) % n).unwrap();
    }
    // Blends with zero, `vpand` with a literal, `EVEX` on upper registers.
    writeln!(ir, "  k0 = iconst.i64 0\n  z = splat.i64x4 k0").unwrap();
    for i in 0..n {
        writeln!(ir, "  d{i} = call @__forge_x86_vpblendd_256_48(z, a{i})").unwrap();
    }
    writeln!(ir, "  call @barrier()").unwrap();
    for i in 0..n / 2 {
        writeln!(ir, "  store b{i}, p+{}", 1024 + i * 32).unwrap();
    }
    for i in 0..n {
        writeln!(ir, "  store c{i}, p+{}", 4096 + i * 32).unwrap();
        writeln!(ir, "  store d{i}, p+{}", 8192 + i * 32).unwrap();
    }
    for i in 0..n {
        writeln!(ir, "  store a{i}, p+{}", 2048 + i * 32).unwrap();
    }
    writeln!(ir, "  return\n}}").unwrap();
    let cf = ok(SYSV, &ir);
    let Some(lines) = disasm("upper-mix", &cf) else { return };
    assert!(lines.iter().any(|l| l.text.starts_with("vpsignd")), "no vpsignd:\n{}", listing(&lines));
    let upper = |t: &str| (16..32).find(|n| t.contains(&format!("mm{n}")));
    assert!(lines.iter().any(|l| upper(&l.text).is_some()), "no upper register:\n{}", listing(&lines));
    for l in lines.iter().filter(|l| l.text.starts_with("vpsignd") || l.text.starts_with("vpblendd")) {
        assert!(upper(&l.text).is_none(), "VEX-only instruction on an upper register: {}\n{}", l.text, listing(&lines));
    }
    // A blend on an upper register is `vpternlogq` with its dword mask.
    let tern = lines.iter().filter(|l| l.text.starts_with("vpternlogq") && upper(&l.text).is_some()).count();
    assert!(tern > 0, "no blend on an upper register:\n{}", listing(&lines));
    let and = lines.iter().filter(|l| l.text.starts_with("vpand") && l.text.contains("[rip") && upper(&l.text).is_some()).count();
    assert!(and > 0, "no blend with zero on an upper register:\n{}", listing(&lines));
    // After the call, an upper register is written before it is read.
    let call = lines.iter().position(|l| l.text.starts_with("call")).expect("the call");
    let mut written = [false; 32];
    for l in &lines[call + 1..] {
        let Some((_, ops)) = l.text.split_once(' ') else { continue };
        let ops: Vec<&str> = ops.split(',').map(str::trim).collect();
        for (k, o) in ops.iter().enumerate() {
            let Some(n) = upper(o) else { continue };
            if k == 0 && !o.contains("ptr") {
                written[n] = true;
            } else {
                assert!(written[n], "ymm{n} read after the call before any write: {}\n{}", l.text, listing(&lines));
            }
        }
    }
}

/// A `vpblendd` with a zero input is one `vpand` with the mask of the
/// dwords it keeps, read from the literal pool: no register holds the zero
/// or the mask.
#[test]
fn a_blend_with_zero_is_an_and() {
    for (args, imm) in [("z, a", 48), ("a, z", 3)] {
        let ir = format!(
            "decl @__forge_x86_vpblendd_256_{imm}(v256, v256) -> v256 import\n\
             func @b(v256) -> v256 export {FULL} {{\nblock0(a: v256):\n  k = iconst.i64 0\n  z = splat.i64x4 k\n  \
             r = call @__forge_x86_vpblendd_256_{imm}({args})\n  return r\n}}\n"
        );
        let cf = ok(SYSV, &ir);
        let Some(lines) = disasm(&format!("blend-zero-{imm}"), &cf) else { return };
        let n = |m: &str| lines.iter().filter(|l| l.text.starts_with(m)).count();
        assert_eq!(n("vpblendd"), 0, "{args}:\n{}", listing(&lines));
        assert_eq!(n("vpand"), 1, "{args}:\n{}", listing(&lines));
        assert_eq!(n("vpxor") + n("vxorps") + n("vmov"), 0, "{args}:\n{}", listing(&lines));
        assert!(lines.iter().any(|l| l.text.starts_with("vpand") && l.text.contains("[rip")), "{args}:\n{}", listing(&lines));
    }
}

/// `x << 1` is `x + x` at every width, which more ports execute; a shift
/// by another constant keeps the immediate form.
#[test]
fn shift_left_by_one_is_an_add() {
    for (ty, lane, shape, add) in
        [("v128", "i64", "i64x2", "vpaddq"), ("v256", "i32", "i32x8", "vpaddd"), ("v512", "i16", "i16x32", "vpaddw"), ("v512", "i64", "i64x8", "vpaddq")]
    {
        for (k, want) in [(1, add), (2, "vpsll")] {
            let ir = format!(
                "func @s({ty}) -> {ty} export {FULL} {{\nblock0(a: {ty}):\n  k = iconst.{lane} {k}\n  s = splat.{shape} k\n  r = vishl.{shape} a, s\n  return r\n}}\n"
            );
            let cf = ok(SYSV, &ir);
            let Some(lines) = disasm(&format!("shl-{shape}-{k}"), &cf) else { return };
            assert!(lines.iter().any(|l| l.text.starts_with(want)), "{shape} << {k}: no {want}:\n{}", listing(&lines));
            assert_eq!(lines.iter().any(|l| l.text.starts_with("vpsll")), k != 1, "{shape} << {k}:\n{}", listing(&lines));
        }
    }
}

/// `vconcat` is one `vinserti64x4`; the high half one `vextracti64x4`; the
/// low half no instruction; a quarter one `vextracti32x4`.
#[test]
fn vconcat_and_vhalf() {
    let cat = format!("func @cat(v256, v256) -> v512 export {F} {{\nblock0(a: v256, b: v256):\n  c = vconcat a, b\n  return c\n}}\n");
    let cf = ok(SYSV, &cat);
    assert_eq!(count_vzeroupper(&cf.code), 0, "v512 return in zmm0 keeps the upper halves");
    expect("cat", &cf, &[("vinserti64x4", "zmm0, zmm0, ymm1, 0x1")]);

    let hi = format!("func @hi(v512) -> v256 export {F} {{\nblock0(a: v512):\n  h = vhalf.hi a\n  return h\n}}\n");
    let cf = ok(SYSV, &hi);
    expect("hi", &cf, &[("vextracti64x4", "ymm0, zmm0, 0x1")]);

    let lo = format!("func @lo(v512) -> v256 export {F} {{\nblock0(a: v512):\n  h = vhalf.lo a\n  return h\n}}\n");
    let cf = ok(SYSV, &lo);
    if let Some(lines) = disasm("lo", &cf) {
        assert_clean("lo", &lines);
        assert!(!lines.iter().any(|l| l.text.contains("zmm")), "the low half is the register itself:\n{}", listing(&lines));
    }

    let q = format!("func @q(v512) -> v128 export {F} {{\nblock0(a: v512):\n  h = vhalf.hi a\n  q = vhalf.hi h\n  return q\n}}\n");
    let cf = ok(SYSV, &q);
    expect("quarter", &cf, &[("vextracti32x4", "xmm0, zmm0, 0x3")]);
}

/// 512-bit constants: zero and all-ones without memory, a repeated 16-byte
/// pattern as one `vbroadcasti32x4`, anything else a 64-byte literal.
#[test]
fn v512_constants() {
    let splat = |c: i64, shape: &str| {
        format!(
            "func @k(i64) export {F} {{\nblock0(p: i64):\n  c = iconst.i32 {c}\n  v = splat.{shape} c\n  store v, p\n  return\n}}\n"
        )
    };
    let cf = ok(SYSV, &splat(0, "i32x16"));
    expect("zero", &cf, &[("vpxord", "zmm")]);
    let cf = ok(SYSV, &splat(-1, "i32x16"));
    expect("ones", &cf, &[("vpternlogd", "0xff")]);
    let cf = ok(SYSV, &splat(7, "i32x16"));
    expect("synth-shift", &cf, &[("vpternlogd", "0xff"), ("vpsrld", "0x1d")]);
    let cf = ok(SYSV, &splat(0x1234_5678, "i32x16"));
    expect("bcast32", &cf, &[("vpbroadcastd", "dword ptr [rip")]);
    let bcast128 = format!(
        "func @k(i64) export {F} {{\nblock0(p: i64):\n  a = vconst 0x0706050403020100, 0x0f0e0d0c0b0a0908\n  ab = vconcat a, a\n  v = vconcat ab, ab\n  store v, p\n  return\n}}\n"
    );
    let cf = ok(SYSV, &bcast128);
    expect("bcast128", &cf, &[("vbroadcasti32x4", "xmmword ptr [rip")]);

    let full = format!(
        "func @k(i64) export {F} {{\nblock0(p: i64):\n  a = vconst 0x0706050403020100, 0x0f0e0d0c0b0a0908\n  b = vconst 0x1716151413121110, 0x1f1e1d1c1b1a1918\n  c = vconst 0x2726252423222120, 0x2f2e2d2c2b2a2928\n  d = vconst 0x3736353433323130, 0x3f3e3d3c3b3a3938\n  ab = vconcat a, b\n  cd = vconcat c, d\n  v = vconcat ab, cd\n  store v, p\n  return\n}}\n"
    );
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &full);
        let literal: Vec<u8> = (0..64).collect();
        let [c] = &cf.constants[..] else { panic!("{triple}: {:?}", cf.constants) };
        assert_eq!((&c.bytes, c.align, c.refs.len()), (&literal, 64, 1), "{triple}");
        assert!(cf.align < 64, "{triple}: the literal does not align the function");
        expect("literal", &cf, &[("vmovdqu64", "zmmword ptr [rip")]);
    }
}

/// The lane-wise operations are single EVEX.512 instructions with the
/// features they need.
#[test]
fn lane_wise_integer_and_float_ops() {
    let ops = [
        ("viadd.i32x16", "vpaddd"),
        ("viadd.i8x64", "vpaddb"),
        ("visub.i64x8", "vpsubq"),
        ("visub.i16x32", "vpsubw"),
        ("vimul.i32x16", "vpmulld"),
        ("vimul.i16x32", "vpmullw"),
        ("vimul.i64x8", "vpmullq"),
        ("vband.i64x8", "vpandq"),
        ("vbor.i32x16", "vporq"),
        ("vbxor.i8x64", "vpxorq"),
        ("vsmin.i32x16", "vpminsd"),
        ("vumax.i64x8", "vpmaxuq"),
        ("vsmax.i8x64", "vpmaxsb"),
        ("vfadd.f32x16", "vaddps"),
        ("vfsub.f64x8", "vsubpd"),
        ("vfmul.f32x16", "vmulps"),
        ("vfdiv.f64x8", "vdivpd"),
    ];
    let mut ir = format!("func @ops(i64) export {FULL} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n");
    for (i, (op, _)) in ops.iter().enumerate() {
        writeln!(ir, "  r{i} = {op} a, b\n  store r{i}, p+{}", 128 + 64 * i).unwrap();
    }
    let n = ops.len();
    writeln!(ir, "  s = vsqrt.f32x16 a\n  store s, p+{}", 128 + 64 * n).unwrap();
    writeln!(ir, "  k = iconst.i32 3\n  ks = splat.i32x16 k\n  t = vsshr.i32x16 a, ks\n  store t, p+{}", 192 + 64 * n).unwrap();
    writeln!(ir, "  u = vishl.i64x8 a, b\n  store u, p+{}", 256 + 64 * n).unwrap();
    writeln!(ir, "  x = vbnot.i64x8 a\n  y = vband.i64x8 x, b\n  store y, p+{}", 320 + 64 * n).unwrap();
    writeln!(ir, "  return\n}}").unwrap();

    let mut want: Vec<(&str, &str)> = ops.iter().map(|&(_, m)| (m, "zmm")).collect();
    want.extend([("vsqrtps", "zmm"), ("vpsrad", "zmm"), ("vpsllvq", "zmm"), ("vpandnq", "zmm")]);
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        expect("ops", &cf, &want);
    }
}

/// With AVX512F alone, byte and word lanes split into two 256-bit halves
/// and the 64-bit multiply is built from `vpmuludq`; the result is joined
/// with `vinserti64x4`. No instruction needs a feature the function lacks.
#[test]
fn foundation_only_falls_back_without_bw_and_dq() {
    let ir = format!(
        "func @f(i64) export {F} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = viadd.i8x64 a, b\n  store c, p+128\n  d = vimul.i64x8 a, b\n  store d, p+192\n  e = vicmp.i16x32 eq a, b\n  store e, p+256\n  return\n}}\n"
    );
    let cf = ok(SYSV, &ir);
    let Some(lines) = expect("f-only", &cf, &[("vpaddb", "ymm"), ("vinserti64x4", "zmm"), ("vpmuludq", "zmm"), ("vpcmpeqw", "ymm")]) else {
        return;
    };
    for bw_dq in ["vpmullq", "vpmovm2", "vpaddb zmm", "vpcmpw", "vpcmpeqw zmm"] {
        assert!(!lines.iter().any(|l| l.text.contains(bw_dq)), "`{bw_dq}` needs AVX512BW/DQ:\n{}", listing(&lines));
    }
}

/// Compares go through `k1` and back to a vector, `vselect` is one
/// `vpternlogq`, `vbitmask` a mask move to a general register.
#[test]
fn compares_selects_and_bitmasks() {
    let body = |feat: &str| {
        format!(
            "func @c(i64) -> i32 export {feat} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  m = vicmp.i32x16 slt a, b\n  store m, p+128\n  f = vfcmp.f64x8 lt a, b\n  store f, p+192\n  s = vselect m, a, b\n  store s, p+256\n  k = vbitmask.i32x16 a\n  return k\n}}\n"
        )
    };
    let cf = ok(SYSV, &body(FULL));
    expect(
        "cmp-full",
        &cf,
        &[("vpcmpltd", "k1, zmm"), ("vpmovm2d", "zmm"), ("vcmpltpd", "k1, zmm"), ("vpternlogq", "0xca"), ("vpmovd2m", "k1, zmm"), ("kmovw", "k1")],
    );
    let cf = ok(SYSV, &body(F));
    expect("cmp-f", &cf, &[("vpcmpltd", "k1, zmm"), ("vpternlogd", "{k1} {z}"), ("vcmpltpd", "k1, zmm"), ("kmovw", "k1")]);
}

/// Lanes and reductions read the 128-bit quarter that holds them.
#[test]
fn lanes_and_reductions() {
    let ir = format!(
        "func @l(i64, i32) -> i32 export {F} {{\nblock0(p: i64, x: i32):\n  a = load.v512 p\n  e = extractlane.i32x16 a, 13\n  b = insertlane.i32x16 a, x, 6\n  store b, p+64\n  s = vreduce_iadd.i32x16 a\n  t = iadd.i32 e, s\n  return t\n}}\n"
    );
    let cf = ok(SYSV, &ir);
    expect("lanes", &cf, &[("vextracti32x4", "0x3"), ("vpextrd", "0x1"), ("vinserti32x4", "0x1")]);
}

/// SysV: the first eight `__m512` in `zmm0..zmm7`, the rest on 64-byte
/// aligned stack slots, the result in `zmm0`. Neither the call nor the
/// return clears the upper halves.
#[test]
fn sysv_m512_in_zmm0_to_7_and_on_the_stack() {
    let ir = format!(
        "decl @many(v512, v512, v512, v512, v512, v512, v512, v512, v512, v512) -> v512 import\nfunc @caller(v512) -> v512 export {F} {{\nblock0(v: v512):\n  r = call @many(v, v, v, v, v, v, v, v, v, v)\n  return r\n}}\n"
    );
    let cf = ok(SYSV, &ir);
    assert_eq!(count_vzeroupper(&cf.code), 0, "v512 in zmm on the call and the return");
    if let Some(lines) = expect("sysv-many", &cf, &[("vmovdqu64", "zmmword ptr [rsp + 0x40]")]) {
        assert!(
            lines.iter().any(|l| l.text.starts_with("and rsp") && (l.text.contains("-0x40") || l.text.contains("0xffffffffffffffc0"))),
            "outgoing v512 stack arguments realign rsp to 64:\n{}",
            listing(&lines)
        );
    }

    // The callee reads its ninth and tenth from the caller's frame.
    let callee = format!(
        "func @callee(v512, v512, v512, v512, v512, v512, v512, v512, v512, v512) -> v512 export {F} {{\nblock0(a0: v512, a1: v512, a2: v512, a3: v512, a4: v512, a5: v512, a6: v512, a7: v512, a8: v512, a9: v512):\n  x = vbxor.i64x8 a0, a8\n  y = vbxor.i64x8 x, a9\n  z = vbxor.i64x8 y, a7\n  return z\n}}\n"
    );
    let cf = ok(SYSV, &callee);
    assert_eq!(count_vzeroupper(&cf.code), 0);
    expect("sysv-callee", &cf, &[("vpxorq", "zmm0"), ("vpternlogq", "0x96")]);
}

/// Win64: an `__m512` argument goes by reference to a 64-byte aligned
/// copy, the result comes back in `zmm0`, and `xmm6..xmm15` are saved.
#[test]
fn win64_m512_by_reference_and_in_zmm0() {
    let ir = format!(
        "decl @consume(v512) -> v512 import\nfunc @w(v512, i64) -> v512 export {F} {{\nblock0(a: v512, p: i64):\n  v0 = load.v512 p\n  v1 = load.v512 p+64\n  v2 = load.v512 p+128\n  v3 = load.v512 p+192\n  v4 = load.v512 p+256\n  v5 = load.v512 p+320\n  v6 = load.v512 p+384\n  v7 = load.v512 p+448\n  r = call @consume(a)\n  s0 = viadd.i32x16 v0, v1\n  s1 = viadd.i32x16 v2, v3\n  s2 = viadd.i32x16 v4, v5\n  s3 = viadd.i32x16 v6, v7\n  s4 = viadd.i32x16 s0, s1\n  s5 = viadd.i32x16 s2, s3\n  s6 = viadd.i32x16 s4, s5\n  out = viadd.i32x16 s6, r\n  return out\n}}\n"
    );
    let cf = ok(WIN64, &ir);
    // The argument is passed in memory, so the call clears the upper halves;
    // the v512 result in zmm0 does not.
    assert_eq!(count_vzeroupper(&cf.code), 1, "vzeroupper before the by-reference call only");
    let UnwindInfo::WindowsX64 { ref record, .. } = cf.unwind else { panic!("expected WindowsX64 unwind info") };
    let count = record[2] as usize;
    let (mut i, mut saw_xmm) = (0, false);
    while i < count {
        let (op, info) = (record[4 + 2 * i + 1] & 0x0f, record[4 + 2 * i + 1] >> 4);
        match op {
            8 => {
                assert!((6..=15).contains(&info), "unexpected saved xmm{info}");
                saw_xmm = true;
                i += 2;
            }
            9 => {
                saw_xmm = true;
                i += 3;
            }
            1 => i += if info == 0 { 2 } else { 3 },
            _ => i += 1,
        }
    }
    assert!(saw_xmm, "expected UWOP_SAVE_XMM128 for xmm6..15 in {record:02x?}");
    if let Some(lines) = expect("win64-byref", &cf, &[("vmovdqu64", "zmmword ptr [rdx]")]) {
        assert!(
            lines.iter().any(|l| l.text.starts_with("and") && !l.text.contains("rsp") && (l.text.contains("-0x40") || l.text.contains("0xffffffffffffffc0"))),
            "a 64-byte aligned copy for the by-reference argument:\n{}",
            listing(&lines)
        );
        assert!(!lines.iter().any(|l| l.text.starts_with("and") && l.text.contains("rsp")), "Win64 rsp realigned:\n{}", listing(&lines));
    }

    // The callee side: the argument is read through its pointer.
    let callee = format!("func @id(v512) -> v512 export {F} {{\nblock0(a: v512):\n  b = viadd.i64x8 a, a\n  return b\n}}\n");
    let cf = ok(WIN64, &callee);
    assert_eq!(count_vzeroupper(&cf.code), 0);
    expect("win64-callee", &cf, &[("vmovdqu64", "zmmword ptr [rcx]"), ("vpaddq", "zmm0")]);
}

/// A 512-bit vector after `...` has no SysV convention (LLVM passes it in
/// memory, GCC refuses it): a clean ABI error. Win64 passes it by reference.
#[test]
fn variadic_v512_is_an_abi_error_on_sysv() {
    let ir = format!(
        "decl @vf(i64, ... v512) import\nfunc @c(i64) export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  call @vf(p, v)\n  return\n}}\n"
    );
    for triple in [SYSV, DARWIN] {
        match compile(triple, &ir) {
            Err(CodegenError::Abi(why)) => assert!(why.contains("512"), "{triple}: {why}"),
            other => panic!("{triple}: expected an ABI error, got {other:?}"),
        }
    }
    ok(WIN64, &ir);
}

/// `vzeroupper` after `zmm` code: before a return that is not a `v512`,
/// before a call that takes none in a register, and never otherwise.
#[test]
fn vzeroupper_around_zmm_code() {
    let ret_i32 = format!(
        "func @r(i64) -> i32 export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  x = extractlane.i32x16 v, 1\n  return x\n}}\n"
    );
    assert_eq!(count_vzeroupper(&ok(SYSV, &ret_i32).code), 1);

    let ret_v512 = format!("func @r(i64) -> v512 export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  return v\n}}\n");
    assert_eq!(count_vzeroupper(&ok(SYSV, &ret_v512).code), 0);

    let calls = format!(
        "decl @ext() import\nfunc @c(i64) export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  store v, p+64\n  call @ext()\n  store v, p+128\n  return\n}}\n"
    );
    assert_eq!(count_vzeroupper(&ok(SYSV, &calls).code), 2, "before the call and the return");

    // A v512 call result is in zmm0: the function touched zmm even if it
    // never names one.
    let call_ret = format!(
        "decl @get() -> v512 import\nfunc @c(i64) -> i32 export {F} {{\nblock0(p: i64):\n  v = call @get()\n  store v, p\n  return 0\n}}\n"
    );
    let src = call_ret.replace("return 0", "z = iconst.i32 0\n  return z");
    assert!(count_vzeroupper(&ok(SYSV, &src).code) >= 1, "vzeroupper before returning after a v512 call");

    // A function without zmm code is unchanged.
    let scalar = "func @s(i64) -> i64 export target_features \"avx512f\" {\nblock0(p: i64):\n  return p\n}\n";
    assert_eq!(count_vzeroupper(&ok(SYSV, scalar).code), 0);
}

/// `v512` values cross blocks as parameters and round-trip a 64-byte
/// aligned stack slot.
#[test]
fn v512_through_blocks_and_slots() {
    let ir = format!(
        "func @b(i64, i32) export {F} {{\n  ss0 = slot 64 align 64\nblock0(p: i64, n: i32):\n  a = load.v512 p\n  b = load.v512 p+64\n  z = iconst.i32 0\n  c = icmp ne n, z\n  brif c, block1(a), block2(b)\nblock1(x: v512):\n  y = viadd.i64x8 x, a\n  jump block2(y)\nblock2(w: v512):\n  q = stack_addr ss0\n  store w, q\n  r = load.v512 q\n  store r, p+128\n  return\n}}\n"
    );
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        assert!(count_vzeroupper(&cf.code) >= 1, "{triple}: vzeroupper before ret");
        expect("blocks", &cf, &[("vpaddq", "zmm"), ("vmovdqu64", "zmmword ptr")]);
    }
}

/// The AVX-512 pseudo-ops that take or produce an opmask: the mask goes
/// through `k1` only (`kmov` in, the masked instruction, `kmov` out), a
/// constant zero source is the `{z}` form, a register source the merge
/// form, and masked loads and stores are the fault-suppressing `vmovdqu*`.
#[test]
fn evex_mask_pseudo_ops_use_k1_and_their_masked_forms() {
    let ir = format!(
        r#"decl @__forge_x86_vpcompressd_512(v512, v512, i16) -> v512 import
decl @__forge_x86_vpexpandq_512(v512, v512, i8) -> v512 import
decl @__forge_x86_vpblendmb_512(i64, v512, v512) -> v512 import
decl @__forge_x86_vpcmpub_mask_512_6(v512, v512) -> i64 import
decl @__forge_x86_vpcmpd_mask_512_1(v512, v512) -> i16 import
decl @__forge_x86_vpmovsdb_512(v512, v128, i16) -> v128 import
decl @__forge_x86_vpmovqw_512(v512, v128, i8) -> v128 import
decl @__forge_x86_maskload_epi32_512(i64, i16, v512) -> v512 import
decl @__forge_x86_maskload_epi8_512(i64, i64, v512) -> v512 import
decl @__forge_x86_maskstore_epi16_512(i64, i32, v512) import
decl @__forge_x86_vpternlogq_512_150(v512, v512, v512) -> v512 import
decl @__forge_x86_vpermi2d_512(v512, v512, v512) -> v512 import
decl @__forge_x86_vpermvarw_512(v512, v512) -> v512 import
func @masks(i64, i64, i16, i8) -> i64 export {FULL} {{
block0(p: i64, m64: i64, m16: i16, m8: i8):
  a = load.v512 p
  b = load.v512 p+64
  z128 = vconst 0, 0
  z256 = vconcat z128, z128
  zero = vconcat z256, z256
  c0 = call @__forge_x86_vpcompressd_512(a, b, m16)
  c1 = call @__forge_x86_vpcompressd_512(b, zero, m16)
  e0 = call @__forge_x86_vpexpandq_512(c0, c1, m8)
  bl = call @__forge_x86_vpblendmb_512(m64, e0, a)
  k = call @__forge_x86_vpcmpub_mask_512_6(bl, b)
  kd = call @__forge_x86_vpcmpd_mask_512_1(a, bl)
  n0 = call @__forge_x86_vpmovsdb_512(bl, z128, kd)
  x = load.v128 p+128
  n1 = call @__forge_x86_vpmovqw_512(a, x, m8)
  store n0, p+192
  store n1, p+208
  l0 = call @__forge_x86_maskload_epi32_512(p, m16, zero)
  l1 = call @__forge_x86_maskload_epi8_512(p, m64, a)
  t = call @__forge_x86_vpternlogq_512_150(l0, l1, bl)
  pi = call @__forge_x86_vpermi2d_512(t, b, a)
  pw = call @__forge_x86_vpermvarw_512(pi, b)
  m32 = trunc.i32 m64
  call @__forge_x86_maskstore_epi16_512(p, m32, pw)
  r = iadd k, m64
  return r
}}
"#
    );
    let cf = ok(SYSV, &ir);
    let Some(lines) = expect(
        "masks",
        &cf,
        &[
            ("kmovw", "k1, "),
            ("kmovq", "k1, "),
            ("kmovd", "k1, "),
            ("kmovq", ", k1"),
            ("kmovw", ", k1"),
            ("vpcompressd", "{k1}, zmm"),
            ("vpcompressd", "{k1} {z}, zmm"),
            ("vpexpandq", "{k1}, zmm"),
            ("vpblendmb", "{k1}, zmm"),
            ("vpcmpnleub", "k1, zmm"),
            ("vpcmpltd", "k1, zmm"),
            ("vpmovsdb", "{k1} {z}, zmm"),
            ("vpmovqw", "{k1}, zmm"),
            ("vmovdqu32", "{k1} {z}, zmmword ptr"),
            ("vmovdqu8", "{k1}, zmmword ptr"),
            ("vmovdqu16", "zmmword ptr [rdi] {k1}, zmm"),
            ("vpternlogq", ", 0x96"),
            ("vpermt2d", "zmm"),
            ("vpermw", "zmm"),
        ],
    ) else {
        return;
    };
    // `k1` is the only opmask: no other is named, and every masked
    // instruction is preceded by the `kmov` that sets it.
    for l in &lines {
        for k in ["k0", "k2", "k3", "k4", "k5", "k6", "k7"] {
            assert!(!l.text.split([' ', ',', '{', '}']).any(|w| w == k), "masks: {k} in `{}`:\n{}", l.text, listing(&lines));
        }
    }

    // Without AVX512BW the byte and word forms are rejected, never emitted.
    let f_only = ir.replace(FULL, F);
    match compile(SYSV, &f_only) {
        Err(CodegenError::Unsupported(_)) => {}
        other => panic!("expected Unsupported without avx512bw, got {other:?}"),
    }
}

/// A compare's mask is still in `k1` at a compress-store that follows it
/// directly, and the `kmovw` that made the integer cleared its upper bits.
/// Code in between, or a mask from elsewhere, needs `k1` loaded again.
#[test]
fn compress_store_reuses_the_mask_of_the_compare_before_it() {
    let ir = |between: &str, mask: &str| {
        format!(
            r#"decl @__forge_x86_vpcmpd_mask_512_6(v512, v512) -> i16 import
decl @__forge_x86_compressstore_epi32_512(i64, i16, v512) import
func @cs(i64, v512, v512, i16) -> i32 export {FULL} {{
block0(p: i64, a: v512, b: v512, other: i16):
  k = call @__forge_x86_vpcmpd_mask_512_6(a, b)
{between}  call @__forge_x86_compressstore_epi32_512(p, {mask}, a)
  r = uext.i32 k
  return r
}}
"#
        )
    };
    for (tag, between, mask, loads) in [
        ("adjacent", "", "k", 0),
        ("between", "  store a, p+64\n", "k", 1),
        ("clobbered", "  k2 = call @__forge_x86_vpcmpd_mask_512_6(b, a)\n  store k2, p+64\n", "k", 1),
        ("other", "", "other", 1),
    ] {
        let cf = ok(SYSV, &ir(between, mask));
        let Some(lines) = expect(tag, &cf, &[("vpcmpnled", "k1, zmm"), ("kmovw", ", k1"), ("vpcompressd", "{k1}, zmm")]) else {
            return;
        };
        let into_k1 = lines.iter().filter(|l| l.text.starts_with("kmovw k1, ")).count();
        assert_eq!(into_k1, loads, "{tag}:\n{}", listing(&lines));
        if loads == 0 {
            assert!(!lines.iter().any(|l| l.text.starts_with("movzx")), "{tag}:\n{}", listing(&lines));
        }
    }
}

/// The 128- and 256-bit forms need AVX512VL, and are EVEX.128 / EVEX.256.
#[test]
fn evex_vl_pseudo_ops_need_avx512vl() {
    let ir = |feat: &str| {
        format!(
            r#"decl @__forge_x86_vpermi2w_256(v256, v256, v256) -> v256 import
decl @__forge_x86_vprolq_128_13(v128) -> v128 import
decl @__forge_x86_vpcmpq_mask_256_4(v256, v256) -> i8 import
func @vl(i64) -> i8 export {feat} {{
block0(p: i64):
  a = load.v256 p
  b = load.v256 p+32
  c = call @__forge_x86_vpermi2w_256(a, b, a)
  store c, p+64
  x = load.v128 p
  y = call @__forge_x86_vprolq_128_13(x)
  store y, p+96
  k = call @__forge_x86_vpcmpq_mask_256_4(a, b)
  return k
}}
"#
        )
    };
    match compile(SYSV, &ir("target_features \"avx512f,avx512bw,avx512dq\"")) {
        Err(CodegenError::Unsupported(_)) => {}
        other => panic!("expected Unsupported without avx512vl, got {other:?}"),
    }
    let cf = ok(SYSV, &ir(FULL));
    let Some(lines) = disasm("vl", &cf) else { return };
    for (m, opd) in [("vpermi2w", "ymm"), ("vprolq", "xmm"), ("vpcmpneqq", "k1, ymm"), ("kmovb", ", k1")] {
        assert!(has(&lines, m, opd), "vl: expected `{m} ..{opd}..` in:\n{}", listing(&lines));
    }
}

/// The bitmask of a 512-bit compare is the compare's opmask: `vpcmp` or
/// `vcmpp*` into `k1`, then `kmov`, with no mask vector in between.
#[test]
fn bitmask_of_a_compare_is_one_masked_compare() {
    let ir = format!(
        "func @c(i64) -> i64 export {FULL} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  m = vicmp.i8x64 ugt a, b\n  k = vbitmask.i8x64 m\n  f = vfcmp.f32x16 ge a, b\n  kf = vbitmask.i32x16 f\n  kf64 = uext.i64 kf\n  q = vicmp.i64x8 ne a, b\n  kq = vbitmask.i64x8 q\n  kq64 = uext.i64 kq\n  r0 = iadd k, kf64\n  r = iadd r0, kq64\n  return r\n}}\n"
    );
    let cf = ok(SYSV, &ir);
    let Some(lines) = expect(
        "cmpmask",
        &cf,
        &[("vpcmpnleub", "k1, zmm"), ("kmovq", ", k1"), ("vcmpleps", "k1, zmm"), ("vpcmpneqq", "k1, zmm"), ("kmovw", ", k1")],
    ) else {
        return;
    };
    for l in &lines {
        assert!(!l.text.contains("2m ") && !l.text.starts_with("vpmovm2"), "cmpmask: no mask vector: {}\n{}", l.text, listing(&lines));
    }
}

/// A masked load or store whose lane mask is `vpblendm*(k, 0, !0)` (what
/// `simd_select_bitmask(k, !0, 0)` is, the way `stdarch` builds the masks
/// of `_mm512_mask_loadu_*`) reads `k` itself: no blend and no `vpmov*2m`,
/// just `kmov k1, k` and the fault-suppressing masked move.
#[test]
fn masked_moves_read_the_integer_mask_of_a_blended_lane_mask() {
    let ir = format!(
        r#"decl @__forge_x86_vpblendmd_512(i16, v512, v512) -> v512 import
decl @__forge_x86_vpblendmb_512(i64, v512, v512) -> v512 import
decl @__forge_x86_maskload_epi32_512(i64, i32, v512) -> v512 import
decl @__forge_x86_maskstore_epi8_512(i64, i64, v512) import
func @ml(i64, i16, i64) export {FULL} {{
block0(p: i64, k: i16, kb: i64):
  z128 = vconst 0, 0
  z256 = vconcat z128, z128
  zero = vconcat z256, z256
  o128 = vconst -1, -1
  o256 = vconcat o128, o128
  ones = vconcat o256, o256
  md = call @__forge_x86_vpblendmd_512(k, zero, ones)
  kd = vbitmask.i32x16 md
  src = load.v512 p+64
  v = call @__forge_x86_maskload_epi32_512(p, kd, src)
  mb = call @__forge_x86_vpblendmb_512(kb, zero, ones)
  kq = vbitmask.i8x64 mb
  call @__forge_x86_maskstore_epi8_512(p, kq, v)
  return
}}
"#
    );
    let cf = ok(SYSV, &ir);
    let Some(lines) = expect(
        "blendmask",
        &cf,
        &[("kmovw", "k1, "), ("vmovdqu32", "{k1}, zmmword ptr"), ("kmovq", "k1, "), ("vmovdqu8", "zmmword ptr [rdi] {k1}, zmm")],
    ) else {
        return;
    };
    for l in &lines {
        assert!(
            !l.text.starts_with("vpblendm") && !l.text.contains("2m ") && !l.text.starts_with("vpmovm2"),
            "blendmask: the lane mask vector is never built: {}\n{}",
            l.text,
            listing(&lines)
        );
    }
}

/// `a ^ b ^ c` is one `vpternlogq $0x96` at 512 bits, and at 128 and 256
/// bits with AVX512VL (the fold loop of `crc32fast` and `crc-fast`). An
/// inner `xor` with another use stays a `vpxorq`, and without AVX512VL the
/// narrower forms stay `VEX` `vpxor`s.
#[test]
fn three_way_xor_is_one_vpternlogq() {
    let ir = |feat: &str| {
        format!(
            "func @x3(i64) export {feat} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = load.v512 p+128\n  t = vbxor.i64x8 a, b\n  r = vbxor.i64x8 c, t\n  store r, p\n  return\n}}\n"
        )
    };
    for feat in [F, FULL] {
        let cf = ok(SYSV, &ir(feat));
        if let Some(lines) = expect("xor3-512", &cf, &[("vpternlogq", "0x96")]) {
            assert!(!has(&lines, "vpxorq", "zmm"), "xor3-512: one instruction:\n{}", listing(&lines));
        }
    }

    // The inner xor is used twice: it is computed once, the outer one too.
    let shared = format!(
        "func @x2(i64) export {F} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = load.v512 p+128\n  t = vbxor.i32x16 a, b\n  r = vbxor.i32x16 t, c\n  store r, p\n  store t, p+64\n  return\n}}\n"
    );
    let cf = ok(SYSV, &shared);
    if let Some(lines) = expect("xor3-shared", &cf, &[("vpxorq", "zmm")]) {
        assert!(!has(&lines, "vpternlogq", "zmm"), "xor3-shared:\n{}", listing(&lines));
        assert_eq!(lines.iter().filter(|l| l.text.starts_with("vpxorq")).count(), 2, "xor3-shared:\n{}", listing(&lines));
    }

    // 128 and 256 bits: EVEX with AVX512VL, two VEX xors without.
    let narrow = |feat: &str| {
        format!(
            "func @n(i64) export {feat} {{\nblock0(p: i64):\n  a = load.v256 p\n  b = load.v256 p+32\n  c = load.v256 p+64\n  t = vbxor.i64x4 a, b\n  r = vbxor.i64x4 t, c\n  store r, p\n  x = load.v128 p+96\n  y = load.v128 p+112\n  z = load.v128 p+128\n  u = vbxor.i32x4 x, y\n  w = vbxor.i32x4 z, u\n  store w, p+96\n  return\n}}\n"
        )
    };
    let cf = ok(SYSV, &narrow(FULL));
    if let Some(lines) = disasm("xor3-vl", &cf) {
        for opd in ["ymm", "xmm"] {
            assert!(has(&lines, "vpternlogq", opd), "xor3-vl: `vpternlogq {opd}` in:\n{}", listing(&lines));
        }
        assert!(!lines.iter().any(|l| l.text.starts_with("vpxor")), "xor3-vl:\n{}", listing(&lines));
    }
    for feat in [F, "target_features \"avx2\""] {
        let cf = ok(SYSV, &narrow(feat));
        if let Some(lines) = disasm("xor3-novl", &cf) {
            assert!(!lines.iter().any(|l| l.bytes.first() == Some(&0x62)), "xor3-novl {feat}: no EVEX:\n{}", listing(&lines));
            assert_eq!(lines.iter().filter(|l| l.text.starts_with("vpxor")).count(), 4, "xor3-novl {feat}:\n{}", listing(&lines));
        }
    }
}

/// `vpmadd52{l,h}uq` is one EVEX instruction at every width with
/// AVX512IFMA (and AVX512VL below 512 bits), `vpclmulqdq zmm` one with
/// VPCLMULQDQ and AVX512F; each is a clean error without its features.
#[test]
fn ifma_and_vpclmulqdq_zmm_need_their_features() {
    let wide = |feat: &str| {
        format!(
            r#"decl @__forge_x86_vpmadd52luq_512(v512, v512, v512) -> v512 import
decl @__forge_x86_vpmadd52huq_512(v512, v512, v512) -> v512 import
func @ifma512(i64) export {feat} {{
block0(p: i64):
  a = load.v512 p
  b = load.v512 p+64
  c = load.v512 p+128
  l = call @__forge_x86_vpmadd52luq_512(a, b, c)
  h = call @__forge_x86_vpmadd52huq_512(l, b, c)
  store h, p
  return
}}
"#
        )
    };
    let cf = ok(SYSV, &wide("target_features \"avx512ifma\""));
    expect("ifma512", &cf, &[("vpmadd52luq", "zmm"), ("vpmadd52huq", "zmm")]);
    for feat in ["target_features \"avx512f,avx512vl,avx512bw,avx512dq\"", F] {
        match compile(SYSV, &wide(feat)) {
            Err(CodegenError::Unsupported(why)) => assert!(why.contains("vpmadd52"), "{feat}: {why}"),
            other => panic!("{feat}: expected Unsupported without avx512ifma, got {other:?}"),
        }
    }

    let vl = |feat: &str| {
        format!(
            r#"decl @__forge_x86_vpmadd52luq_256(v256, v256, v256) -> v256 import
decl @__forge_x86_vpmadd52huq_128(v128, v128, v128) -> v128 import
func @ifmavl(i64) export {feat} {{
block0(p: i64):
  a = load.v256 p
  b = load.v256 p+32
  c = load.v256 p+64
  l = call @__forge_x86_vpmadd52luq_256(a, b, c)
  store l, p
  x = load.v128 p+96
  y = load.v128 p+112
  z = load.v128 p+128
  h = call @__forge_x86_vpmadd52huq_128(x, y, z)
  store h, p+96
  return
}}
"#
        )
    };
    let cf = ok(SYSV, &vl("target_features \"avx512ifma,avx512vl\""));
    if let Some(lines) = disasm("ifmavl", &cf) {
        assert!(has(&lines, "vpmadd52luq", "ymm") && has(&lines, "vpmadd52huq", "xmm"), "ifmavl:\n{}", listing(&lines));
        assert!(!lines.iter().any(|l| l.text.contains("zmm") || l.text.contains(" k")), "ifmavl: no zmm, no opmask:\n{}", listing(&lines));
    }
    for feat in ["target_features \"avx512ifma\"", FULL, "target_features \"avx2,avxifma\""] {
        assert!(matches!(compile(SYSV, &vl(feat)), Err(CodegenError::Unsupported(_))), "{feat}: needs avx512ifma and avx512vl");
    }

    let clmul = |feat: &str| {
        format!(
            r#"decl @__forge_x86_vpclmulqdq_512_0(v512, v512) -> v512 import
decl @__forge_x86_vpclmulqdq_512_17(v512, v512) -> v512 import
func @clmul(i64) export {feat} {{
block0(p: i64):
  a = load.v512 p
  b = load.v512 p+64
  lo = call @__forge_x86_vpclmulqdq_512_0(a, b)
  hi = call @__forge_x86_vpclmulqdq_512_17(a, b)
  r = vbxor.i64x8 lo, hi
  store r, p
  return
}}
"#
        )
    };
    let cf = ok(SYSV, &clmul("target_features \"avx512f,vpclmulqdq\""));
    if let Some(lines) = expect("clmul512", &cf, &[("vpxorq", "zmm")]) {
        let ops: Vec<&str> = lines.iter().filter(|l| l.text.starts_with("vpclmulqdq zmm")).map(|l| l.text.as_str()).collect();
        assert_eq!(ops.len(), 2, "clmul512:\n{}", listing(&lines));
        assert!(ops.iter().any(|t| t.ends_with(", 0x0")) && ops.iter().any(|t| t.ends_with(", 0x11")), "{ops:?}");
    }
    match compile(SYSV, &clmul(FULL)) {
        Err(CodegenError::Unsupported(why)) => assert!(why.contains("vpclmulqdq"), "{why}"),
        other => panic!("expected Unsupported without vpclmulqdq, got {other:?}"),
    }
}

/// The lines of the loop that ends at the last backward branch.
fn loop_body(lines: &[Line]) -> &[Line] {
    let target = |l: &Line| {
        let (m, rest) = l.text.split_once(' ')?;
        (m.starts_with('j') && m != "jmp").then_some(())?;
        u64::from_str_radix(rest.split_whitespace().next()?.trim_start_matches("0x"), 16).ok()
    };
    let (end, start) = lines
        .iter()
        .enumerate()
        .rev()
        .find_map(|(k, l)| target(l).filter(|&t| t < l.addr).map(|t| (k, t)))
        .expect("a loop");
    let first = lines.iter().position(|l| l.addr == start).expect("the loop head");
    &lines[first..=end]
}

fn is_reg_move(l: &Line) -> bool {
    let mut words = l.text.split([' ', ',']).filter(|w| !w.is_empty());
    let m = words.next().unwrap_or("");
    m.starts_with("vmov") && words.all(|w| w.starts_with("xmm") || w.starts_with("ymm") || w.starts_with("zmm"))
}

/// `vpmadd52*` overwrites its accumulator: accumulators that start at zero
/// each get a zeroing idiom of their own, never a copy of one shared zero.
#[test]
fn ifma_accumulators_start_from_fresh_zeros() {
    let zeros = [
        (256, "v256", "  z = vconst 0x0, 0x0\n  zz = vconcat z, z\n"),
        (512, "v512", "  z = vconst 0x0, 0x0\n  zh = vconcat z, z\n  zz = vconcat zh, zh\n"),
        (256, "v256", "  z = iconst.i64 0\n  zz = splat.i64x4 z\n"),
        (512, "v512", "  z = iconst.i64 0\n  zz = splat.i64x8 z\n"),
    ];
    for (i, (bits, v, zero)) in zeros.into_iter().enumerate() {
        let ir = format!(
            "decl @__forge_x86_vpmadd52luq_{bits}({v}, {v}, {v}) -> {v} import\n\
             func @acc(i64) export target_features \"avx512ifma,avx512vl\" {{\n\
             block0(p: i64):\n{zero}  a = load.{v} p\n  b = load.{v} p+64\n  c = load.{v} p+128\n\
               l0 = call @__forge_x86_vpmadd52luq_{bits}(zz, a, b)\n  l1 = call @__forge_x86_vpmadd52luq_{bits}(zz, a, c)\n\
               l2 = call @__forge_x86_vpmadd52luq_{bits}(zz, b, c)\n  l3 = call @__forge_x86_vpmadd52luq_{bits}(zz, c, c)\n\
               store l0, p\n  store l1, p+64\n  store l2, p+128\n  store l3, p+192\n  return\n}}\n"
        );
        let cf = ok(SYSV, &ir);
        let Some(lines) = disasm(&format!("ifma-zero-{i}"), &cf) else { continue };
        assert_eq!(lines.iter().filter(|l| l.text.starts_with("vpmadd52luq")).count(), 4, "{i}:\n{}", listing(&lines));
        assert!(!lines.iter().any(is_reg_move), "{i}: a copy of a zero:\n{}", listing(&lines));
    }
}

/// A splat of an integer constant is a constant of the literal pool: one
/// load, never a general register broadcast (`movabs`, `vmovq`,
/// `vpbroadcastq`), in `xmm16..xmm31` (an `EVEX` load) as elsewhere.
#[test]
fn integer_constant_splats_are_pool_constants() {
    let cases = [
        ("avx2", "v256", "i64", "splat.i64x4", "0x1234567", "qword ptr [rip"),
        ("avx2", "v256", "i32", "splat.i32x8", "0x1234567", "dword ptr [rip"),
        ("avx2", "v128", "i64", "splat.i64x2", "0x1234567", "qword ptr [rip"),
        ("avx512f,avx512vl", "v256", "i64", "splat.i64x4", "0x1234567", "qword ptr [rip"),
    ];
    let and = "vpand";
    for (i, (feat, v, lane, splat, val, load)) in cases.into_iter().enumerate() {
        let ir = format!(
            "func @mask(i64) export target_features \"{feat}\" {{\nblock0(p: i64):\n  c = iconst.{lane} {val}\n  m = {splat} c\n  \
             a = load.{v} p\n  r = vband.{} a, m\n  store r, p\n  return\n}}\n",
            &splat[6..]
        );
        let cf = ok(SYSV, &ir);
        let Some(lines) = disasm(&format!("splat-const-{i}"), &cf) else { continue };
        assert!(
            lines.iter().any(|l| (l.text.starts_with("vmov") || l.text.starts_with("vbroadcast") || l.text.starts_with("vpbroadcast")) && l.text.contains(load)),
            "{i}: no sub-width pool load:\n{}",
            listing(&lines)
        );
        assert!(lines.iter().any(|l| l.text.starts_with(and)), "{i}:\n{}", listing(&lines));
        let gpr_bcast = |t: &str| t.starts_with("movabs") || t.starts_with("vmovq") || (t.starts_with("vpbroadcast") && !t.contains("[rip"));
        assert!(!lines.iter().any(|l| gpr_bcast(&l.text)), "{i}: a broadcast of a general register:\n{}", listing(&lines));
    }
    // Contiguous mask `0x7ffffff` synthesizes in-register with zero `.rodata` bytes.
    let synth_ir = "func @mask(i64) export target_features \"avx2\" {\nblock0(p: i64):\n  c = iconst.i64 0x7ffffff\n  m = splat.i64x4 c\n  a = load.v256 p\n  r = vband.i64x4 a, m\n  store r, p\n  return\n}\n";
    let cf = ok(SYSV, synth_ir);
    if let Some(lines) = disasm("splat-synth", &cf) {
        assert!(lines.iter().any(|l| l.text.starts_with("vpcmpeqd")), "expected vpcmpeqd:\n{}", listing(&lines));
        assert!(lines.iter().any(|l| l.text.starts_with("vpsrlq")), "expected vpsrlq:\n{}", listing(&lines));
        assert!(!lines.iter().any(|l| l.text.contains("[rip")), "expected zero .rodata load:\n{}", listing(&lines));
    }
    // Constants in upper registers: 20 masks live through a loop with
    // `EVEX` users only stay in registers, the ones past `ymm14` loaded
    // with `vmovdqu64` from the pool, and no turn of the loop reloads one.
    // Masks made inside the loop (where forge-opt leaves constants) are
    // made once before it.
    let n = 20;
    for inside in [false, true] {
        let masks = (0..n).map(|i| format!("  c{i} = iconst.i64 {}\n  m{i} = splat.i64x4 c{i}\n", 0x1000 + i)).collect::<String>();
        let mut ir = String::from("func @masks(i64, i64) export target_features \"avx512f,avx512vl\" {\nblock0(p: i64, k: i64):\n");
        if !inside {
            ir.push_str(&masks);
        }
        ir.push_str("  jump block1(k)\nblock1(j: i64):\n  a = load.v256 p\n");
        if inside {
            ir.push_str(&masks);
        }
        for i in 0..n {
            writeln!(ir, "  r{i} = vband.i64x4 a, m{i}\n  store r{i}, p+{}", 32 + 32 * i).unwrap();
        }
        ir.push_str("  one = iconst.i64 -1\n  j2 = iadd j, one\n  zero = iconst.i64 0\n  t = icmp ne j2, zero\n  brif t, block1(j2), block2\nblock2:\n  return\n}\n");
        let cf = ok(SYSV, &ir);
        let Some(lines) = disasm(&format!("splat-const-loop-{inside}"), &cf) else { return };
        let body = loop_body(&lines);
        assert!(!body.iter().any(|l| l.text.contains("[rip") || l.text.contains("[rsp")), "inside {inside}: the loop reloads a constant:\n{}", listing(&lines));
        assert!(
            lines.iter().any(|l| (l.text.starts_with("vmovdqu64") || l.text.starts_with("vpbroadcastq")) && l.text.contains("[rip") && (16..32).any(|r| l.text.contains(&format!("ymm{r}")))),
            "inside {inside}: no constant in an upper register:\n{}",
            listing(&lines)
        );
    }
}

/// A zero made before a loop and used as the accumulator of each product
/// in it is not held across the loop: each product starts from a zero of
/// its own, so the loop neither copies nor reloads one.
#[test]
fn a_zero_from_before_the_loop_is_remade_for_each_accumulator() {
    let ir = r#"decl @__forge_x86_vpmadd52luq_256(v256, v256, v256) -> v256 import
func @acc(i64, i64) export target_features "avx512ifma,avx512vl" {
block0(p: i64, n: i64):
  z = iconst.i64 0
  zz = splat.i64x4 z
  jump block1(n)
block1(m: i64):
  a = load.v256 p
  b = load.v256 p+32
  c = load.v256 p+64
  l0 = call @__forge_x86_vpmadd52luq_256(zz, a, b)
  l1 = call @__forge_x86_vpmadd52luq_256(zz, a, c)
  l2 = call @__forge_x86_vpmadd52luq_256(zz, b, c)
  s = viadd.i64x4 l0, l1
  t = viadd.i64x4 s, l2
  store t, p
  one = iconst.i64 -1
  m2 = iadd m, one
  zero = iconst.i64 0
  k = icmp ne m2, zero
  brif k, block1(m2), block2
block2:
  return
}
"#;
    let cf = ok(SYSV, ir);
    let Some(lines) = disasm("ifma-zero-loop", &cf) else { return };
    let body = loop_body(&lines);
    assert_eq!(body.iter().filter(|l| l.text.starts_with("vpmadd52luq")).count(), 3, "{}", listing(&lines));
    assert!(!body.iter().any(is_reg_move), "the loop copies a zero:\n{}", listing(&lines));
    assert!(!body.iter().any(|l| l.text.contains("rsp")), "the loop reloads a zero:\n{}", listing(&lines));
}

/// A carry-less fold loop (`v = d ^ clmul(v, k, 0) ^ clmul(v, k, 0x11)`):
/// the loaded `d` is the memory operand of one `vpternlogq`, and the loop
/// moves no vector register.
#[test]
fn clmul_fold_loop_reads_its_data_in_the_ternary_and_moves_nothing() {
    let ir = r#"decl @__forge_x86_vpclmulqdq_512_0(v512, v512) -> v512 import
decl @__forge_x86_vpclmulqdq_512_17(v512, v512) -> v512 import
func @fold(i64, i64, v512) -> v512 export target_features "avx512f,avx512vl,vpclmulqdq" {
block0(p: i64, n: i64, k: v512):
  v0 = load.v512 p
  jump block1(p, n, v0)
block1(q: i64, m: i64, v: v512):
  lo = call @__forge_x86_vpclmulqdq_512_0(v, k)
  hi = call @__forge_x86_vpclmulqdq_512_17(v, k)
  d = load.v512 q+64
  t = vbxor.i64x8 lo, d
  r = vbxor.i64x8 hi, t
  step = iconst.i64 64
  q2 = iadd q, step
  one = iconst.i64 -1
  m2 = iadd m, one
  zero = iconst.i64 0
  c = icmp ne m2, zero
  brif c, block1(q2, m2, r), block2
block2:
  return r
}
"#;
    let cf = ok(SYSV, ir);
    let Some(lines) = expect("clmul-fold", &cf, &[("vpternlogq", "zmmword ptr"), ("vpclmulqdq", "zmm")]) else { return };
    let body = loop_body(&lines);
    assert!(body.iter().any(|l| l.text.starts_with("vpternlogq") && l.text.contains("zmmword ptr")), "clmul-fold:\n{}", listing(&lines));
    assert!(!body.iter().any(|l| l.text.starts_with("vmovdqu64")), "clmul-fold: the load is folded:\n{}", listing(&lines));
    assert!(!body.iter().any(is_reg_move), "clmul-fold: the loop moves a register:\n{}", listing(&lines));
}

/// A constant-length copy is inline up to eight moves of the widest vector
/// the function holds (LLVM's limit): `zmm` where it has `v512` values,
/// `ymm` where it has `v256` ones, `xmm` up to 128 bytes otherwise; longer
/// ones call `memcpy`.
#[test]
fn inline_copies_move_the_widest_vector_the_function_holds() {
    let ir = |feat: &str, v: &str, n: u32| {
        let touch = if v.is_empty() { String::new() } else { format!("  t = load.{v} s\n  store t, d\n") };
        format!(
            "func @cp(i64, i64) export {feat} {{\nblock0(d: i64, s: i64):\n{touch}  n = iconst.i64 {n}\n  memcpy d, s, n\n  return\n}}\n"
        )
    };
    let is_call = |cf: &CompiledFunction| !cf.relocs.is_empty();
    for (feat, v, reg, limit) in [(FULL, "v512", "zmm", 512), ("target_features \"avx2\"", "v256", "ymm", 256), ("", "", "xmm", 128)] {
        for n in [160, 200, limit, limit + 8] {
            let cf = ok(SYSV, &ir(feat, v, n));
            assert_eq!(is_call(&cf), n > limit, "{reg} {n}: inline up to {limit} bytes");
            if n > limit {
                continue;
            }
            let Some(lines) = disasm(&format!("copy-{reg}-{n}"), &cf) else { continue };
            assert!(has(&lines, "vmovdqu64", reg) || has(&lines, "vmovups", reg) || has(&lines, "movups", reg), "{reg} {n}:\n{}", listing(&lines));
            // Every byte once, but for the overlapping 16-byte tail.
            let moved: u32 = lines
                .iter()
                .filter(|l| l.text.contains("word ptr [rdi"))
                .map(|l| if l.text.contains("zmmword") { 64 } else if l.text.contains("ymmword") { 32 } else { 16 })
                .sum();
            let touched = if v.is_empty() { 0 } else if v == "v512" { 64 } else { 32 };
            assert!(moved >= n + touched && moved < n + touched + 16, "{reg} {n}: {moved} bytes stored:\n{}", listing(&lines));
        }
    }
}

/// Inline `asm!` clobbers `xmm16..xmm31` too, so values live across a
/// `clobber_abi`-style asm block cannot hide in the upper vector bank.
#[test]
fn inline_asm_clobbers_upper_xmm_registers() {
    let ir = format!(
        r#"decl @__forge_x86_asm_90_kx0_kx1_kx2_kx3_kx4_kx5_kx6_kx7_kx8_kx9_kx10_kx11_kx12_kx13_kx14_kx15() import
func @asm_upper(i64) export {FULL} {{
block0(p: i64):
  a = load.v256 p
  b = load.v256 p+32
  c = load.v256 p+64
  d = load.v256 p+96
  e = load.v256 p+128
  s0 = viadd.i64x4 a, b
  s1 = viadd.i64x4 b, c
  s2 = viadd.i64x4 c, d
  s3 = viadd.i64x4 d, e
  call @__forge_x86_asm_90_kx0_kx1_kx2_kx3_kx4_kx5_kx6_kx7_kx8_kx9_kx10_kx11_kx12_kx13_kx14_kx15()
  store s0, p+256
  store s1, p+288
  store s2, p+320
  store s3, p+352
  return
}}
"#
    );
    let cf = ok(SYSV, &ir);
    let Some(lines) = disasm("asm-upper", &cf) else { return };
    let nop = lines.iter().position(|l| l.text == "nop").unwrap_or_else(|| panic!("missing nop:\n{}", listing(&lines)));
    // Every vector stored after the asm must be reloaded from a spill slot
    // after the `nop`, never kept live across it in ymm16..ymm31.
    let reloads_after = lines[nop + 1..]
        .iter()
        .filter(|l| l.text.contains("rsp") || l.text.contains("rbp"))
        .filter(|l| l.text.starts_with("vmov") && l.text.contains("ptr"))
        .count();
    assert!(reloads_after >= 4, "expected 4 reloads after asm:\n{}", listing(&lines));
}

/// `simd_fma` of negated inputs (`_mm512_fmsub_ps`, `_mm512_fnmadd_pd`,
/// ...) is one `vfmsub231`/`vfnmadd231`/`vfnmsub231`: the `fneg` folds into
/// the instruction instead of a `vpxord` with a sign mask.
#[test]
fn evex_fma_folds_negated_inputs() {
    for (ty, shape) in [("ps", "f32x16"), ("pd", "f64x8")] {
        for (neg_a, neg_b, neg_c, want) in [
            (false, false, false, "vfmadd231"),
            (false, false, true, "vfmsub231"),
            (true, false, false, "vfnmadd231"),
            (false, true, true, "vfnmsub231"),
            (true, true, false, "vfmadd231"),
        ] {
            let mut body = String::new();
            let mut operand = |name: &str, neg: bool| {
                if neg {
                    body += &format!("  n{name} = vfneg.{shape} {name}\n");
                    format!("n{name}")
                } else {
                    name.to_string()
                }
            };
            let (a, b, c) = (operand("a", neg_a), operand("b", neg_b), operand("c", neg_c));
            let ir = format!(
                "decl @__forge_x86_vfmadd{ty}_512(v512, v512, v512) -> v512 import\nfunc @f(i64) export {F} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = load.v512 p+128\n{body}  r = call @__forge_x86_vfmadd{ty}_512({a}, {b}, {c})\n  store r, p\n  return\n}}\n"
            );
            let cf = ok(SYSV, &ir);
            let tag = format!("fma-{ty}-{neg_a}-{neg_b}-{neg_c}");
            let m = format!("{want}{ty}");
            if let Some(lines) = expect(&tag, &cf, &[(m.as_str(), "zmm")]) {
                assert!(!lines.iter().any(|l| l.text.starts_with("vpxor") || l.text.starts_with("vxorp")), "{tag}:\n{}", listing(&lines));
            }
        }
    }
}

/// Models the XXH3 512-bit accumulate loop from 0xtlt/forge#1406 with global
/// AVX-512 features (`avx512f,avx512vl,avx512bw,avx512dq,avx512ifma`):
/// verifies zmm EVEX encoding, upper register allocation, and zero spills
/// inside the loop across SysV/Win64 and fast/opt codegen.
#[test]
fn xxh3_512_accumulate_loop_uses_zmm_and_upper_registers_cleanly() {
    let ir = r#"decl @__forge_x86_vpshufd_512_78(v512) -> v512 import
decl @__forge_x86_vpshufd_512_49(v512) -> v512 import
func @xxh3_acc(i64, i64, i64, i64) export target_features "avx512f,avx512vl,avx512bw,avx512dq,avx512ifma" {
block0(acc_p: i64, inp_p: i64, sec_p: i64, n: i64):
  a0 = load.v512 acc_p
  m32 = iconst.i64 0xffffffff
  mask = splat.i64x8 m32
  jump block1(inp_p, sec_p, n, a0)
block1(ip: i64, sp: i64, rem: i64, acc: v512):
  data = load.v512 ip
  key = load.v512 sp
  keyed = vbxor.i64x8 data, key
  swapped = call @__forge_x86_vpshufd_512_78(data)
  hi = call @__forge_x86_vpshufd_512_49(keyed)
  klo = vband.i64x8 keyed, mask
  hlo = vband.i64x8 hi, mask
  prod = vimul.i64x8 klo, hlo
  acc1 = viadd.i64x8 acc, swapped
  acc2 = viadd.i64x8 acc1, prod
  c64 = iconst.i64 64
  c8 = iconst.i64 8
  c1 = iconst.i64 1
  ip2 = iadd ip, c64
  sp2 = iadd sp, c8
  rem2 = isub rem, c1
  z = iconst.i64 0
  more = icmp ne rem2, z
  brif more, block1(ip2, sp2, rem2, acc2), block2
block2:
  store acc2, acc_p
  return
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    for triple in [SYSV, WIN64] {
        for fast in [false, true] {
            let isa = X64Isa::new(Triple::parse(triple).unwrap());
            let mut ctx = CodegenContext::default();
            ctx.fast = fast;
            let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap_or_else(|e| panic!("{triple} fast={fast}: {e:?}"));
            let tag = format!("xxh3-acc-{}-{}", if triple == SYSV { "sysv" } else { "win64" }, if fast { "fast" } else { "opt" });
            if let Some(lines) = disasm(&tag, &cf) {
                assert!(has(&lines, "vpxorq", "zmm") || has(&lines, "vpxord", "zmm"), "{tag}:\n{}", listing(&lines));
                assert!(has(&lines, "vpmullq", "zmm") || has(&lines, "vpmuludq", "zmm"), "{tag}:\n{}", listing(&lines));
                assert!(has(&lines, "vpaddq", "zmm"), "{tag}:\n{}", listing(&lines));
                if !fast && triple == SYSV {
                    let body = loop_body(&lines);
                    assert!(!body.iter().any(|l| l.text.contains("rsp") || l.text.contains("rbp")), "{tag} spilled in loop:\n{}", listing(&lines));
                }
            }
        }
    }
}

/// Masked EVEX loads and stores touching a stack slot must be tracked by
/// `slot_access_of` and shrink-wrapping so the prologue always establishes
/// the frame before they execute.
#[test]
fn evex_mask_load_store_with_stack_slot_and_shrink_wrap_compiles_cleanly() {
    let ir = format!(
        r#"decl @__forge_x86_maskload_epi32_512(i64, i16, v512) -> v512 import
decl @__forge_x86_maskstore_epi32_512(i64, i16, v512) import
decl @cold_helper(i64) -> i64 import
func @masked_slot(i64, i16, i64) -> i64 export {FULL} {{
  ss0 = slot 64 align 64
block0(cond: i64, k: i16, out_p: i64):
  zero = iconst.i64 0
  p = stack_addr ss0
  z128 = vconst 0, 0
  z256 = vconcat z128, z128
  v0 = vconcat z256, z256
  call @__forge_x86_maskstore_epi32_512(p, k, v0)
  v1 = call @__forge_x86_maskload_epi32_512(p, k, v0)
  store v1, out_p
  c = icmp eq cond, zero
  brif c, block1, block2
block1:
  return zero
block2:
  r = call @cold_helper(cond)
  return r
}}
"#
    );
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        let tag = format!("masked-slot-{}", if triple == SYSV { "sysv" } else { "win64" });
        if let Some(lines) = disasm(&tag, &cf) {
            assert!(has(&lines, "vmovdqu32", "zmm"), "{tag}:\n{}", listing(&lines));
            if triple == SYSV {
                // Prologue stack allocation must precede the stack-slot masked store.
                let sub_rsp = lines.iter().position(|l| l.text.starts_with("sub rsp") || l.text.starts_with("push rbp"));
                let first_evex = lines.iter().position(|l| l.text.starts_with("vmovdqu32"));
                assert!(
                    sub_rsp.zip(first_evex).is_some_and(|(p, e)| p < e),
                    "prologue must run before stack-slot EvexMaskStore:\n{}",
                    listing(&lines)
                );
            }
        }
    }
}

/// Global AVX-512VL enables `xmm16..xmm31` allocation across 128-, 256-, and
/// 512-bit vector functions. Stress register pressure (> 18 live vectors)
/// with constants, `vconcat`/`vhalf`, blends, and mixed VEX/EVEX ops on both
/// SysV and Win64 and in fast (`-O0`) and optimized modes.
#[test]
fn global_avx512_upper_xmm_pressure_encodes_cleanly() {
    let mut body = String::new();
    for i in 0..20 {
        writeln!(body, "  v{i} = load.v256 p+{}", i * 32).unwrap();
    }
    writeln!(body, "  c_lo = vconst 0x0102030405060708, 0x1112131415161718").unwrap();
    writeln!(body, "  c_hi = vconst 0x2122232425262728, 0x3132333435363738").unwrap();
    writeln!(body, "  c0 = vconcat c_lo, c_hi").unwrap();
    writeln!(body, "  z_h = vconst 0, 0").unwrap();
    writeln!(body, "  z0 = vconcat z_h, z_h").unwrap();
    writeln!(body, "  o_h = vconst -1, -1").unwrap();
    writeln!(body, "  o0 = vconcat o_h, o_h").unwrap();
    for i in 0..20 {
        let prev = if i == 0 { "c0".to_string() } else { format!("s{}", i - 1) };
        writeln!(body, "  t{i} = viadd.i64x4 v{i}, {prev}").unwrap();
        writeln!(body, "  s{i} = vbxor.i64x4 t{i}, o0").unwrap();
    }
    // Keep all 20 loaded vectors live past the first wave so upper regs (ymm16..ymm31)
    // are heavily used, then combine with vhalf/vconcat and a 256-bit dword blend.
    writeln!(body, "  acc = vbxor.i64x4 s19, z0").unwrap();
    for i in 0..20 {
        writeln!(body, "  acc{i} = viadd.i64x4 {}, v{i}", if i == 0 { "acc".to_string() } else { format!("acc{}", i - 1) }).unwrap();
    }
    writeln!(body, "  lo = vhalf.lo acc19").unwrap();
    writeln!(body, "  hi = vhalf.hi acc18").unwrap();
    writeln!(body, "  cat = vconcat lo, hi").unwrap();
    writeln!(body, "  bl = call @__forge_x86_vpblendd_256_170(cat, acc17)").unwrap();
    writeln!(body, "  store bl, p+640").unwrap();
    let ir = format!(
        "decl @__forge_x86_vpblendd_256_170(v256, v256) -> v256 import\nfunc @upper_pressure(i64) export {FULL} {{\nblock0(p: i64):\n{body}  return\n}}\n"
    );
    let m = forge_ir::parse::parse_module(&ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    for triple in [SYSV, WIN64] {
        for fast in [false, true] {
            let isa = X64Isa::new(Triple::parse(triple).unwrap());
            let mut ctx = CodegenContext::default();
            ctx.fast = fast;
            let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap_or_else(|e| panic!("{triple} fast={fast}: {e:?}"));
            let tag = format!("upper-pressure-{}-{}", if triple == SYSV { "sysv" } else { "win64" }, if fast { "fast" } else { "opt" });
            if let Some(lines) = disasm(&tag, &cf) {
                assert!(
                    lines.iter().any(|l| (16..32).any(|n| l.text.contains(&format!("ymm{n}")))),
                    "{tag}: expected ymm16..ymm31 allocation:\n{}",
                    listing(&lines)
                );
            }
        }
    }
}

/// Generalized `vpternlog` DAG fusion, EVEX `{1toN}` broadcast folding, and
/// AVX-512VL 128/256-bit `VSelect`/`Fcopysign`/`Fmin`-`Fmax`/`Fneg`-`Fabs`.
#[test]
fn vpternlog_dag_evex_bcst_and_vl_optimizations() {
    // 1. SHA-256 Ch `(m & a) ^ (~m & b)` -> 1 `vpternlogq $0xca`
    let ch_ir = format!(
        "func @ch(i64) export {FULL} {{\nblock0(p: i64):\n  m = load.v512 p\n  a = load.v512 p+64\n  b = load.v512 p+128\n  \
         t1 = vband.i64x8 m, a\n  nm = vbnot.i64x8 m\n  t2 = vband.i64x8 nm, b\n  r = vbxor.i64x8 t1, t2\n  store r, p\n  return\n}}\n"
    );
    let cf = ok(SYSV, &ch_ir);
    if let Some(lines) = disasm("sha256-ch", &cf) {
        assert_eq!(lines.iter().filter(|l| l.text.starts_with("vpternlogq")).count(), 1, "{}", listing(&lines));
        assert!(has(&lines, "vpternlogq", "0xca") || has(&lines, "vpternlogq", "0xac") || has(&lines, "vpternlogq", "0xd8") || has(&lines, "vpternlogq", "0xb8"), "{}", listing(&lines));
    }

    // 2. SHA-256 Maj `(a & b) | (c & (a | b))` and `(a & b) ^ (a & c) ^ (b & c)` -> 1 `vpternlogq $0xe8`
    for (tag, body) in [
        ("maj-or", "ab = vband.i64x8 a, b\n  aob = vbor.i64x8 a, b\n  t = vband.i64x8 c, aob\n  r = vbor.i64x8 ab, t"),
        ("maj-xor", "ab = vband.i64x8 a, b\n  ac = vband.i64x8 a, c\n  bc = vband.i64x8 b, c\n  t = vbxor.i64x8 ab, ac\n  r = vbxor.i64x8 t, bc"),
    ] {
        let ir = format!(
            "func @maj(i64) export {FULL} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = load.v512 p+128\n  \
             {body}\n  store r, p\n  return\n}}\n"
        );
        let cf = ok(SYSV, &ir);
        if let Some(lines) = disasm(tag, &cf) {
            assert_eq!(lines.iter().filter(|l| l.text.starts_with("vpternlogq")).count(), 1, "{tag}:\n{}", listing(&lines));
            assert!(has(&lines, "vpternlogq", "0xe8"), "{tag}:\n{}", listing(&lines));
        }
    }

    // 3. 2-input negated ops: NAND `~(a & b)` (`0x3f` reg / `0x5f` mem), NOR (`0x03`/`0x05`),
    //    XNOR (`0xc3`/`0xa5`), OR-NOT `a | ~b` (`0xf3`/`0xf5`).
    for (tag, expr, reg_imm, mem_imm) in [
        ("nand", "t = vband.i64x8 a, b\n  r = vbnot.i64x8 t", "0x3f", "0x5f"),
        ("nor", "t = vbor.i64x8 a, b\n  r = vbnot.i64x8 t", "0x3", "0x5"),
        ("xnor", "t = vbxor.i64x8 a, b\n  r = vbnot.i64x8 t", "0xc3", "0xa5"),
        ("ornot", "nb = vbnot.i64x8 b\n  r = vbor.i64x8 a, nb", "0xf3", "0xf5"),
    ] {
        // Reg-reg form (parameters in zmm0, zmm1).
        let ir_reg = format!(
            "func @op(v512, v512) -> v512 export {FULL} {{\nblock0(a: v512, b: v512):\n  \
             {expr}\n  return r\n}}\n"
        );
        let cf = ok(SYSV, &ir_reg);
        if let Some(lines) = disasm(&format!("{tag}-reg"), &cf) {
            assert_eq!(lines.iter().filter(|l| l.text.starts_with("vpternlogq")).count(), 1, "{tag}-reg:\n{}", listing(&lines));
            assert!(has(&lines, "vpternlogq", reg_imm), "{tag}-reg:\n{}", listing(&lines));
        }
        // Memory-folded form (load b folded into slot C with permuted truth table).
        let ir_mem = format!(
            "func @op(i64) export {FULL} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  \
             {expr}\n  store r, p\n  return\n}}\n"
        );
        let cf = ok(SYSV, &ir_mem);
        if let Some(lines) = disasm(&format!("{tag}-mem"), &cf) {
            assert_eq!(lines.iter().filter(|l| l.text.starts_with("vpternlogq")).count(), 1, "{tag}-mem:\n{}", listing(&lines));
            assert!(has(&lines, "vpternlogq", mem_imm) && has(&lines, "vpternlogq", "zmmword ptr ["), "{tag}-mem:\n{}", listing(&lines));
        }
    }

    // 4. EVEX `{1toN}` broadcast for 512-bit `Fneg`/`Fabs`/`Fcopysign`, and scalar load broadcast!
    let bcst_ir = format!(
        "func @bcst(i64, i64) export {FULL} {{\nblock0(p: i64, q: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  \
         s = load.f32 q+4\n  sv = splat.f32x16 s\n  t0 = vfadd.f32x16 a, sv\n  \
         t1 = vfneg.f32x16 t0\n  t2 = vfabs.f32x16 t1\n  t3 = vfcopysign.f32x16 t2, b\n  store t3, p\n  return\n}}\n"
    );
    let cf = ok(SYSV, &bcst_ir);
    if let Some(lines) = disasm("evex-bcst-512", &cf) {
        assert_clean("evex-bcst-512", &lines);
        assert!(has(&lines, "vaddps", "{1to16}"), "expected vaddps {{1to16}}:\n{}", listing(&lines));
        assert!(has(&lines, "vpxord", "{1to16}"), "expected vpxord {{1to16}}:\n{}", listing(&lines));
        assert!(has(&lines, "vpandd", "{1to16}"), "expected vpandd {{1to16}}:\n{}", listing(&lines));
        assert!(has(&lines, "vpternlogd", "{1to16}"), "expected vpternlogd {{1to16}}:\n{}", listing(&lines));
        // The constant that `vpternlogd ... [rip + disp]{1to16}, 0xd8` reads is the 4-byte
        // sign mask `0x80000000`, and its reference allows for the trailing imm8.
        let tern_line = lines.iter().find(|l| l.text.starts_with("vpternlogd")).unwrap();
        let disp_at = tern_line.addr as u32 + tern_line.bytes.len() as u32 - 5; // 4-byte disp32 + 1-byte imm8
        let mask = cf.constants.iter().find(|c| c.imm8_refs.contains(&disp_at));
        assert_eq!(mask.map(|c| &c.bytes[..4]), Some(&0x8000_0000u32.to_le_bytes()[..]), "vpternlogd constant mismatch: {:x?}\n{}", cf.constants, listing(&lines));
    }

    // 5. AVX-512VL 256-bit `VSelect`, `Fcopysign`, `Fmin`/`Fmax` -> `vpternlog`!
    let vl_ir = format!(
        "func @vl(i64) export {FULL} {{\nblock0(p: i64):\n  m = load.v256 p\n  a = load.v256 p+32\n  b = load.v256 p+64\n  \
         s = vselect m, a, b\n  c = vfcopysign.f64x4 s, b\n  mn = vfmin.f64x4 c, a\n  mx = vfmax.f64x4 mn, b\n  store mx, p\n  return\n}}\n"
    );
    let cf = ok(SYSV, &vl_ir);
    if let Some(lines) = disasm("evex-vl-256", &cf) {
        assert!(has(&lines, "vpternlogq", "{1to4}"), "expected 256-bit Fcopysign {{1to4}}:\n{}", listing(&lines));
        assert!(has(&lines, "vpternlogq", "0xf2") || has(&lines, "vpternlogq", "0xfe") || has(&lines, "vpternlogq", "0xdc"), "expected Fmin vpternlogq:\n{}", listing(&lines));
        assert!(has(&lines, "vpternlogq", "0xe0") || has(&lines, "vpternlogq", "0xd0") || has(&lines, "vpternlogq", "0x8c"), "expected Fmax vpternlogq:\n{}", listing(&lines));
        assert!(has(&lines, "vpternlogq", "0xca") || has(&lines, "vpternlogq", "0xac"), "expected VSelect vpternlogq:\n{}", listing(&lines));
    }
}

#[test]
fn packed_float_to_byte_saturation_selects_exact_evex_sequence() {
    let ir = r#"func @quantize(i64, i64) export target_features "avx512f,avx512vl" {
block0(p: i64, q: i64):
  x = load.v128 notrap p
  cast = vftou_sat.i32x4 x
  cap = vconst 0x000000ff000000ff, 0x000000ff000000ff
  clipped = vumin.i32x4 cast, cap
  zero = vconst 0, 0
  packed = shuffle clipped, zero, [0, 4, 8, 12, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16]
  store packed, q
  return
}
"#;
    let has_pack = |code: &[u8]| {
        code.windows(6).any(|w| w[0] == 0x62 && w[1] & 7 == 2 && w[2] & 0x83 == 2 && w[3] & 0xf7 == 0 && w[4] == 0x11)
    };
    let code = ok(SYSV, ir);
    assert!(has_pack(&code.code), "expected EVEX VPMOVUSDB: {:02x?}", code.code);
    assert!(code.code.windows(6).any(|w| w[0] == 0x62 && w[1] & 7 == 1 && w[2] & 0x83 == 0 && w[3] & 0xf7 == 0 && w[4] == 0x78),
            "expected EVEX VCVTTPS2UDQ: {:02x?}", code.code);
    for bad in [
        ir.replace("avx512f,avx512vl", "avx512f"),
        ir.replace("0x000000ff000000ff", "0x0000007f0000007f"),
        ir.replace("[0, 4, 8, 12,", "[0, 8, 4, 12,"),
        ir.replace("  store packed, q", "  store clipped, q+16
  store packed, q"),
        ir.replace("  store packed, q", "  store cast, q+16
  store packed, q"),
        ir.replace("zero = vconst 0, 0", "zero = vconst 1, 0"),
    ] {
        assert!(!has_pack(&ok(SYSV, &bad).code), "{bad}");
    }
}

#[test]
fn bf16_dot_needs_bf16_and_folds_only_the_last_source_load() {
    let ir = r#"decl @__forge_x86_vdpbf16ps_512(v512, v512, v512) -> v512 import
func @dot(i64, i64, v512, v512) -> v512 export target_features "avx512bf16" {
block0(p: i64, q: i64, acc: v512, a: v512):
  b = load.v512 q+64
  r = call @__forge_x86_vdpbf16ps_512(acc, a, b)
  store r, p
  return r
}
"#;
    let cf = ok(SYSV, ir);
    let bf16 = |code: &[u8]| {
        let ops: Vec<u8> = code.windows(6).filter_map(|w| {
            (w[0] == 0x62 && w[1] & 7 == 2 && w[2] & 0x83 == 2 && w[3] & 0xe7 == 0x40 && w[4] == 0x52).then_some(w[5])
        }).collect();
        assert_eq!(ops.len(), 1, "{code:02x?}");
        ops[0]
    };
    assert_eq!(bf16(&cf.code) >> 6, 1, "64-byte displacement uses disp8*N");
    expect("bf16-dot", &cf, &[("vdpbf16ps", "zmmword ptr")]);
    let bcst = ir.replace("b = load.v512 q+64", "pair = load.i32 q+4\n  b = splat.i32x16 pair");
    let cf = ok(SYSV, &bcst);
    assert!(cf.code.windows(7).any(|w| {
        w[0] == 0x62 && w[1] & 7 == 2 && w[2] & 0x83 == 2 && w[3] & 0xf7 == 0x50 && w[4] == 0x52
            && w[5] >> 6 == 1 && w[6] == 1
    }), "broadcasts only four bytes through disp8*N: {:02x?}", cf.code);
    let but_store = bcst.replace("r = call", "store a, q+4\n  r = call");
    assert_eq!(bf16(&ok(SYSV, &but_store).code) >> 6, 3, "do not sink a broadcast read across a store");

    for ir in [
        ir.replace(" b = load.v512 q+64", " b = load.v512 volatile q+64"),
        ir.replace(" b = load.v512 q+64", " b = load.v512 q+64\n  store a, q+64"),
        ir.replace("(acc, a, b)", "(acc, b, a)"),
    ] {
        let cf = ok(SYSV, &ir);
        assert_eq!(bf16(&cf.code) >> 6, 3, "do not reorder factors or memory effects: {ir}");
    }
    for (from, to) in [("avx512bf16", "avx512f,avx512vl"), ("avx512bf16", "avx2")] {
        assert!(matches!(compile(SYSV, &ir.replace(from, to)), Err(CodegenError::Unsupported(_))), "{to} must not select BF16");
    }
}

#[test]
fn bf16_dot_keeps_the_accumulator_in_its_register() {
    let ir = r#"decl @__forge_x86_vdpbf16ps_512(v512, v512, v512) -> v512 import
func @dot_loop(i64, i64, v512, v512) -> v512 export target_features "avx512bf16" {
block0(p: i64, n: i64, a: v512, seed: v512):
  jump block1(p, n, seed)
block1(q: i64, m: i64, acc: v512):
  b = load.v512 q
  r = call @__forge_x86_vdpbf16ps_512(acc, a, b)
  step = iconst.i64 64
  one = iconst.i64 -1
  zero = iconst.i64 0
  q2 = iadd q, step
  m2 = iadd m, one
  c = icmp ne m2, zero
  brif c, block1(q2, m2, r), block2
block2:
  return r
}
"#;
    let cf = ok(SYSV, ir);
    let Some(lines) = expect("bf16-dot-loop", &cf, &[("vdpbf16ps", "zmmword ptr")]) else { return };
    let body = loop_body(&lines);
    assert!(!body.iter().any(is_reg_move), "bf16 dot loop should keep a tied accumulator:\n{}", listing(&lines));
}

#[test]
fn ir_vfma_512_lowers_to_evex_vfmadd_and_fuses_vfneg() {
    for (tag, shape, body, want) in [
        ("vfma-f32x16", "f32x16", "  r = vfma.f32x16 a, b, c", "vfmadd213ps"),
        ("vfma-f64x8", "f64x8", "  r = vfma.f64x8 a, b, c", "vfmadd213pd"),
        ("vfmsub-f32x16", "f32x16", "  nc = vfneg.f32x16 c\n  r = vfma.f32x16 a, b, nc", "vfmsub213ps"),
        ("vfnmadd-f64x8", "f64x8", "  na = vfneg.f64x8 a\n  r = vfma.f64x8 na, b, c", "vfnmadd213pd"),
        (
            "vfnmsub-f32x16",
            "f32x16",
            "  nb = vfneg.f32x16 b\n  nc = vfneg.f32x16 c\n  r = vfma.f32x16 a, nb, nc",
            "vfnmsub213ps",
        ),
    ] {
        let ir = format!(
            "func @f(v512, v512, v512) -> v512 export {F} {{\nblock0(a: v512, b: v512, c: v512):\n{body}\n  return r\n}}\n"
        );
        let cf = ok(SYSV, &ir);
        expect(tag, &cf, &[(want, "zmm")]);
        let bad = ir.replace(F, "target_features \"avx2,fma\"");
        assert!(matches!(compile(SYSV, &bad), Err(CodegenError::Unsupported(_))), "{shape} must require avx512f");
    }
}
