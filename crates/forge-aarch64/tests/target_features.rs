//! Tests for per-function AArch64 `target_features` plumbing (`lse`, `crc`,
//! `dotprod`, `fp16`), negative feature overrides (`-lse`, `-crc`, `-dotprod`),
//! mixed-feature modules, explicit ISA override precedence, and cache key
//! soundness.

use std::collections::HashSet;
use std::fmt::Write as _;

use forge_aarch64::{Aarch64Features, Aarch64Isa};
use forge_codegen::{CodegenContext, TargetIsa, Triple};
use forge_ir::body_cache::module_digest;
use forge_ir::parse::parse_module;

const LINUX: &str = "aarch64-unknown-linux-gnu";
const DARWIN: &str = "aarch64-apple-darwin";
const IOS_DEV: &str = "aarch64-apple-ios";
const WIN64: &str = "aarch64-pc-windows-msvc";

fn compile_with(isa: &Aarch64Isa, ir: &str, name: &str) -> Vec<u32> {
    let m = parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let id = m.decls.func_by_name(name).unwrap_or_else(|| panic!("missing @{name}"));
    let f = m.body(id).unwrap();
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

fn compile(triple: &str, ir: &str) -> Vec<u32> {
    let m = parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = Aarch64Isa::new(Triple::parse(triple).unwrap());
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

/// ARMv8.1 LSE atomic RMW (`ldadd*`, `ldclr*`, `ldeor*`, `ldset*`, `ldsmax*`,
/// `ldsmin*`, `ldumax*`, `ldumin*`, `swp*`): bits [29:24] = 0b111000, bit 21 = 1,
/// bits [11:10] = 0b00.
fn is_lse_rmw(w: u32) -> bool {
    (w & 0x3f20_0c00) == 0x3820_0000
}

/// ARMv8.1 LSE `cas*` (`cas`, `casa`, `casl`, `casal` of any size):
/// bits [29:23] = 0b0010001, bit 21 = 1, bits [14:10] = 0b11111.
fn is_lse_cas(w: u32) -> bool {
    (w & 0x3fa0_7c00) == 0x08a0_7c00
}

/// Any ARMv8.1 LSE atomic instruction.
fn is_any_lse(w: u32) -> bool {
    is_lse_rmw(w) || is_lse_cas(w)
}

/// ARMv8.0 LL/SC load-exclusive (`ldxr*` / `ldaxr*`).
fn is_ldxr(w: u32) -> bool {
    (w & 0x3fff_7c00) == 0x085f_7c00
}

/// ARMv8.0 LL/SC store-exclusive (`stxr*` / `stlxr*`).
fn is_stxr(w: u32) -> bool {
    (w & 0x3fe0_7c00) == 0x0800_7c00
}

/// Any hardware CRC32 / CRC32C instruction (`crc32{b,h,w,x}`, `crc32c{b,h,w,x}`).
fn is_crc32(w: u32) -> bool {
    (w & 0x7fe0_e000) == 0x1ac0_4000
}

/// ARMv8.2 DotProd `udot` / `sdot` (`vD.4s, vN.16b, vM.16b`).
fn is_dotprod(w: u32) -> bool {
    (w & 0xdfe0_fc00) == 0x4e80_9400
}

/// `uaddlp` / `saddlp` (16B/8H/4S/2D).
fn is_addlp(w: u32) -> bool {
    (w & 0xdf3f_fc00) == 0x4e20_2800
}

/// `uadalp` / `sadalp` (16B/8H/4S/2D).
fn is_adalp(w: u32) -> bool {
    (w & 0xdf3f_fc00) == 0x4e20_6800
}

fn atomic_add_ir(name: &str, feat: &str, order: &str) -> String {
    let tf = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
    format!(
        "func @{name}(i64, i64) -> i64 export{tf} {{\n\
         block0(p: i64, v: i64):\n\
           r = atomic_rmw.i64 add {order} p, v\n\
           return r\n\
         }}\n"
    )
}

fn atomic_cas_ir(name: &str, feat: &str, order: &str) -> String {
    let tf = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
    format!(
        "func @{name}(i64, i64, i64) -> i64 export{tf} {{\n\
         block0(p: i64, exp: i64, new: i64):\n\
           r = atomic_cas.i64 {order} p, exp, new\n\
           return r\n\
         }}\n"
    )
}

fn atomic_nand_ir(name: &str, feat: &str, order: &str) -> String {
    let tf = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
    format!(
        "func @{name}(i64, i64) -> i64 export{tf} {{\n\
         block0(p: i64, v: i64):\n\
           r = atomic_rmw.i64 nand {order} p, v\n\
           return r\n\
         }}\n"
    )
}

fn crc_byte_ir(name: &str, feat: &str, poly: u32) -> String {
    let tf = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
    let mut ir = format!(
        "func @{name}(i32, i8) -> i32 export{tf} {{\n\
         block0(v0: i32, v43: i8):\n\
           v1 = iconst.i32 1\n\
           v2 = iconst.i32 {poly}\n\
           v44 = uext.i32 v43\n\
           v45 = bxor v0, v44\n"
    );
    let mut state = 45;
    for i in 0..8 {
        let s = 3 + i * 5;
        writeln!(ir, "  v{s} = ushr v{state}, v1").unwrap();
        writeln!(ir, "  v{} = band v{state}, v1", s + 1).unwrap();
        writeln!(ir, "  v{} = ineg.i32 v{}", s + 2, s + 1).unwrap();
        writeln!(ir, "  v{} = band v2, v{}", s + 3, s + 2).unwrap();
        writeln!(ir, "  v{} = bxor v{s}, v{}", s + 4, s + 3).unwrap();
        state = s + 4;
    }
    writeln!(ir, "  return v{state}\n}}").unwrap();
    ir
}

fn dotprod_ir(name: &str, feat: &str, signed: bool) -> String {
    let tf = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
    let mut body = String::new();
    let (mut w, mut t) = (8u32, "t".to_string());
    for l in 0..2 {
        let shape = format!("i{}x{}", 2 * w, 128 / (2 * w));
        let splat = |x: u64| (0..64 / (2 * w)).fold(0u64, |a, k| a | (x << (k * 2 * w)));
        body += &format!("  by{l} = vconst {0:#x}, {0:#x}\n", splat(w as u64));
        if signed {
            body += &format!(
                "  up{l} = vishl.{shape} {t}, by{l}\n  even{l} = vsshr.{shape} up{l}, by{l}\n  odd{l} = vsshr.{shape} {t}, by{l}\n"
            );
        } else {
            body += &format!(
                "  low{l} = vconst {0:#x}, {0:#x}\n  even{l} = vband.{shape} {t}, low{l}\n  odd{l} = vushr.{shape} {t}, by{l}\n",
                splat((1 << w) - 1)
            );
        }
        body += &format!("  sum{l} = viadd.{shape} even{l}, odd{l}\n");
        (w, t) = (2 * w, format!("sum{l}"));
    }
    body += &format!("  r = viadd.i32x4 acc, {t}\n  return r\n");
    format!("func @{name}(v128, v128) -> v128 export{tf} {{\nblock0(acc: v128, t: v128):\n{body}}}\n")
}

#[test]
fn linux_baseline_emits_no_lse_crc_or_dotprod() {
    for triple in [LINUX, IOS_DEV, WIN64] {
        // Atomic RMW and CAS use ARMv8.0 LL/SC only.
        for ir in [
            atomic_add_ir("f", "", "seqcst"),
            atomic_cas_ir("f", "", "seqcst"),
            atomic_nand_ir("f", "", "acqrel"),
        ] {
            let w = compile(triple, &ir);
            assert!(w.iter().any(|&x| is_ldxr(x)), "{triple}: expected ldxr/ldaxr: {w:08x?}");
            assert!(w.iter().any(|&x| is_stxr(x)), "{triple}: expected stxr/stlxr: {w:08x?}");
            assert!(!w.iter().any(|&x| is_any_lse(x)), "{triple}: illegal LSE on baseline: {w:08x?}");
        }

        // CRC32 byte loop stays scalar.
        for poly in [0xedb8_8320u32, 0x82f6_3b78] {
            let w = compile(triple, &crc_byte_ir("f", "", poly));
            assert!(!w.iter().any(|&x| is_crc32(x)), "{triple}: illegal crc32 on baseline: {w:08x?}");
        }

        // DotProd widening byte sum uses uaddlp/uadalp, never udot/sdot.
        for signed in [false, true] {
            let w = compile(triple, &dotprod_ir("f", "", signed));
            assert!(!w.iter().any(|&x| is_dotprod(x)), "{triple}: illegal dotprod on baseline: {w:08x?}");
            assert!(w.iter().any(|&x| is_addlp(x)), "{triple}: expected addlp fallback: {w:08x?}");
            assert!(w.iter().any(|&x| is_adalp(x)), "{triple}: expected adalp fallback: {w:08x?}");
        }
    }
}

#[test]
fn linux_lse_feature_emits_lse_with_exact_memory_ordering() {
    let cases = [
        ("relaxed", false, false),
        ("acquire", true, false),
        ("release", false, true),
        ("acqrel", true, true),
        ("seqcst", true, true),
    ];
    for feat in ["lse", "+lse", "lse128", "v8.1a", "v8.4a"] {
        for (order, want_acq, want_rel) in cases {
            let w = compile(LINUX, &atomic_add_ir("f", feat, order));
            let lse: Vec<u32> = w.iter().copied().filter(|&x| is_lse_rmw(x)).collect();
            assert_eq!(lse.len(), 1, "{feat} {order}: expected 1 LSE RMW: {w:08x?}");
            assert!(!w.iter().any(|&x| is_ldxr(x) || is_stxr(x)), "{feat} {order}: unexpected LL/SC: {w:08x?}");
            let a_bit = ((lse[0] >> 23) & 1) != 0;
            let r_bit = ((lse[0] >> 22) & 1) != 0;
            assert_eq!((a_bit, r_bit), (want_acq, want_rel), "{feat} {order}: LSE A/R mismatch in {:08x}", lse[0]);

            let wc = compile(LINUX, &atomic_cas_ir("f", feat, order));
            let cas: Vec<u32> = wc.iter().copied().filter(|&x| is_lse_cas(x)).collect();
            assert_eq!(cas.len(), 1, "{feat} {order}: expected 1 LSE CAS: {wc:08x?}");
            assert!(!wc.iter().any(|&x| is_ldxr(x) || is_stxr(x)), "{feat} {order}: unexpected LL/SC: {wc:08x?}");
            let l_bit = ((cas[0] >> 22) & 1) != 0;
            let o0_bit = ((cas[0] >> 15) & 1) != 0;
            assert_eq!((l_bit, o0_bit), (want_acq, want_rel), "{feat} {order}: CAS L/o0 mismatch in {:08x}", cas[0]);
        }

        // Atomic NAND with LSE also uses CAS loop instead of LL/SC.
        let wn = compile(LINUX, &atomic_nand_ir("f", feat, "seqcst"));
        assert!(wn.iter().any(|&x| is_lse_cas(x)), "{feat}: expected CAS in LSE nand: {wn:08x?}");
        assert!(!wn.iter().any(|&x| is_ldxr(x) || is_stxr(x)), "{feat}: unexpected LL/SC in LSE nand: {wn:08x?}");
    }

    // `lse` alone must NOT turn on `crc` or `dotprod`.
    assert!(!compile(LINUX, &crc_byte_ir("f", "lse", 0xedb8_8320)).iter().any(|&x| is_crc32(x)));
    assert!(!compile(LINUX, &dotprod_ir("f", "lse", false)).iter().any(|&x| is_dotprod(x)));
}

#[test]
fn linux_crc_feature_emits_hardware_crc32() {
    for feat in ["crc", "+crc", "v8.1a", "v8.4a"] {
        for poly in [0xedb8_8320u32, 0x82f6_3b78] {
            let w = compile(LINUX, &crc_byte_ir("f", feat, poly));
            assert_eq!(w.iter().filter(|&&x| is_crc32(x)).count(), 1, "{feat} poly={poly:#x}: {w:08x?}");
            assert_eq!(w.len(), 2, "{feat}: expected single crc32b + ret: {w:08x?}");
        }
    }

    // `crc` alone must NOT turn on `lse` or `dotprod`.
    assert!(!compile(LINUX, &atomic_add_ir("f", "crc", "seqcst")).iter().any(|&x| is_any_lse(x)));
    assert!(!compile(LINUX, &dotprod_ir("f", "crc", false)).iter().any(|&x| is_dotprod(x)));
}

#[test]
fn linux_dotprod_feature_emits_udot_and_sdot() {
    for feat in ["dotprod", "+dotprod", "v8.4a", "v9a"] {
        for signed in [false, true] {
            let w = compile(LINUX, &dotprod_ir("f", feat, signed));
            let dots: Vec<u32> = w.iter().copied().filter(|&x| is_dotprod(x)).collect();
            assert_eq!(dots.len(), 1, "{feat} signed={signed}: expected 1 dotprod: {w:08x?}");
            let is_unsigned_bit = ((dots[0] >> 29) & 1) != 0;
            assert_eq!(is_unsigned_bit, !signed, "{feat} signed={signed}: wrong U bit in {:08x}", dots[0]);
        }
    }

    // `dotprod` alone must NOT turn on `lse` or `crc`; `v8.1a` must NOT turn on `dotprod`.
    assert!(!compile(LINUX, &atomic_add_ir("f", "dotprod", "seqcst")).iter().any(|&x| is_any_lse(x)));
    assert!(!compile(LINUX, &crc_byte_ir("f", "dotprod", 0xedb8_8320)).iter().any(|&x| is_crc32(x)));
    assert!(!compile(LINUX, &dotprod_ir("f", "v8.1a", false)).iter().any(|&x| is_dotprod(x)));
}

#[test]
fn apple_silicon_respects_negative_features() {
    // Baseline Apple Silicon has LSE, CRC, and DotProd enabled.
    assert!(compile(DARWIN, &atomic_add_ir("f", "", "seqcst")).iter().any(|&x| is_lse_rmw(x)));
    assert!(compile(DARWIN, &crc_byte_ir("f", "", 0xedb8_8320)).iter().any(|&x| is_crc32(x)));
    assert!(compile(DARWIN, &dotprod_ir("f", "", false)).iter().any(|&x| is_dotprod(x)));

    // `-lse` disables LSE without disabling CRC or DotProd.
    let w_no_lse = compile(DARWIN, &atomic_add_ir("f", "-lse", "seqcst"));
    assert!(!w_no_lse.iter().any(|&x| is_any_lse(x)), "Darwin -lse emitted LSE: {w_no_lse:08x?}");
    assert!(w_no_lse.iter().any(|&x| is_ldxr(x)) && w_no_lse.iter().any(|&x| is_stxr(x)));
    assert!(compile(DARWIN, &crc_byte_ir("f", "-lse", 0xedb8_8320)).iter().any(|&x| is_crc32(x)));
    assert!(compile(DARWIN, &dotprod_ir("f", "-lse", false)).iter().any(|&x| is_dotprod(x)));

    // `-crc` disables CRC32 without disabling LSE or DotProd.
    let w_no_crc = compile(DARWIN, &crc_byte_ir("f", "-crc", 0xedb8_8320));
    assert!(!w_no_crc.iter().any(|&x| is_crc32(x)), "Darwin -crc emitted crc32: {w_no_crc:08x?}");
    assert!(compile(DARWIN, &atomic_add_ir("f", "-crc", "seqcst")).iter().any(|&x| is_lse_rmw(x)));

    // `-dotprod` disables udot/sdot without disabling LSE or CRC32.
    let w_no_dot = compile(DARWIN, &dotprod_ir("f", "-dotprod", true));
    assert!(!w_no_dot.iter().any(|&x| is_dotprod(x)), "Darwin -dotprod emitted sdot: {w_no_dot:08x?}");
    assert!(w_no_dot.iter().any(|&x| is_addlp(x)) && w_no_dot.iter().any(|&x| is_adalp(x)));

    // Negative features always win over contradictory positive/tier features (fail-safe).
    for contradictory in ["lse,-lse", "+lse,-lse", "v8.4a,-lse,-crc,-dotprod"] {
        let w = compile(DARWIN, &atomic_add_ir("f", contradictory, "seqcst"));
        assert!(!w.iter().any(|&x| is_any_lse(x)), "{contradictory}: {w:08x?}");
    }
    assert!(!compile(LINUX, &crc_byte_ir("f", "v8.4a,-crc", 0xedb8_8320)).iter().any(|&x| is_crc32(x)));
    assert!(!compile(LINUX, &dotprod_ir("f", "v8.4a,-dotprod", false)).iter().any(|&x| is_dotprod(x)));
}

#[test]
fn mixed_module_compiles_each_function_independently_with_shared_context() {
    let ir = format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n",
        atomic_add_ir("atom_base", "", "seqcst"),
        atomic_add_ir("atom_lse", "lse", "seqcst"),
        crc_byte_ir("crc_base", "", 0xedb8_8320),
        crc_byte_ir("crc_hw", "crc", 0xedb8_8320),
        dotprod_ir("dot_base", "", false),
        dotprod_ir("dot_hw", "dotprod", false),
    );
    let m = parse_module(&ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap();
    let isa = Aarch64Isa::new(Triple::parse(LINUX).unwrap());
    // Reuse one CodegenContext across all functions in alternating order
    // (feature-enabled first, then baseline) to verify zero scratch leakage.
    let mut ctx = CodegenContext::default();
    let mut compile_fn = |name: &str| -> Vec<u32> {
        let id = m.decls.func_by_name(name).unwrap();
        let f = m.body(id).unwrap();
        let code = isa.compile_function(&m.decls, f, &mut ctx).unwrap().code;
        code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
    };

    let w_atom_lse = compile_fn("atom_lse");
    let w_atom_base = compile_fn("atom_base");
    assert!(w_atom_lse.iter().any(|&x| is_lse_rmw(x)) && !w_atom_lse.iter().any(|&x| is_ldxr(x)));
    assert!(!w_atom_base.iter().any(|&x| is_any_lse(x)) && w_atom_base.iter().any(|&x| is_ldxr(x)));

    let w_crc_hw = compile_fn("crc_hw");
    let w_crc_base = compile_fn("crc_base");
    assert_eq!(w_crc_hw.iter().filter(|&&x| is_crc32(x)).count(), 1);
    assert_eq!(w_crc_base.iter().filter(|&&x| is_crc32(x)).count(), 0);

    let w_dot_hw = compile_fn("dot_hw");
    let w_dot_base = compile_fn("dot_base");
    assert_eq!(w_dot_hw.iter().filter(|&&x| is_dotprod(x)).count(), 1);
    assert_eq!(w_dot_base.iter().filter(|&&x| is_dotprod(x)).count(), 0);
}

#[test]
fn explicit_overrides_take_precedence_over_target_features_and_defaults() {
    let linux_force_no_lse = Aarch64Isa::new(Triple::parse(LINUX).unwrap()).with_lse(false);
    let w = compile_with(&linux_force_no_lse, &atomic_add_ir("f", "lse", "seqcst"), "f");
    assert!(!w.iter().any(|&x| is_any_lse(x)), "with_lse(false) must override +lse: {w:08x?}");

    let darwin_force_lse = Aarch64Isa::new(Triple::parse(DARWIN).unwrap()).with_lse(true);
    let w = compile_with(&darwin_force_lse, &atomic_add_ir("f", "-lse", "seqcst"), "f");
    assert!(w.iter().any(|&x| is_lse_rmw(x)), "with_lse(true) must override -lse: {w:08x?}");

    let linux_force_no_crc = Aarch64Isa::new(Triple::parse(LINUX).unwrap()).with_crc(false);
    let w = compile_with(&linux_force_no_crc, &crc_byte_ir("f", "crc", 0xedb8_8320), "f");
    assert!(!w.iter().any(|&x| is_crc32(x)), "with_crc(false) must override +crc: {w:08x?}");

    let linux_force_crc = Aarch64Isa::new(Triple::parse(LINUX).unwrap()).with_crc(true);
    let w = compile_with(&linux_force_crc, &crc_byte_ir("f", "", 0xedb8_8320), "f");
    assert!(w.iter().any(|&x| is_crc32(x)), "with_crc(true) must override baseline: {w:08x?}");

    let linux_force_no_dot = Aarch64Isa::new(Triple::parse(LINUX).unwrap()).with_dotprod(false);
    let w = compile_with(&linux_force_no_dot, &dotprod_ir("f", "dotprod", false), "f");
    assert!(!w.iter().any(|&x| is_dotprod(x)), "with_dotprod(false) must override +dotprod: {w:08x?}");

    let darwin_force_dot = Aarch64Isa::new(Triple::parse(DARWIN).unwrap()).with_dotprod(true);
    let w = compile_with(&darwin_force_dot, &dotprod_ir("f", "-dotprod", false), "f");
    assert!(w.iter().any(|&x| is_dotprod(x)), "with_dotprod(true) must override -dotprod: {w:08x?}");
}

#[test]
fn cache_keys_distinguish_overrides_and_per_function_features() {
    // Every (apple_silicon, lse_override, crc_override, dotprod_override, fp16_override)
    // state on a fixed triple must produce a distinct `cache_features()` u64!
    for triple in [LINUX, DARWIN] {
        let mut seen = HashSet::new();
        for lse in [None, Some(false), Some(true)] {
            for crc in [None, Some(false), Some(true)] {
                for dot in [None, Some(false), Some(true)] {
                    for fp16 in [None, Some(false), Some(true)] {
                        let mut isa = Aarch64Isa::new(Triple::parse(triple).unwrap());
                        if let Some(b) = lse { isa = isa.with_lse(b); }
                        if let Some(b) = crc { isa = isa.with_crc(b); }
                        if let Some(b) = dot { isa = isa.with_dotprod(b); }
                        if let Some(b) = fp16 { isa = isa.with_fp16(b); }
                        let key = isa.cache_features().expect("aarch64 cache_features");
                        assert!(
                            seen.insert(key),
                            "{triple}: cache_features collision at lse={lse:?} crc={crc:?} dot={dot:?} fp16={fp16:?}"
                        );
                    }
                }
            }
        }
        assert_eq!(seen.len(), 81);
    }

    // Per-function `target_features` change `module_digest` so cached codegen
    // never collides between baseline and `+lse`/`+crc`/`+dotprod` functions.
    let m_base = parse_module(&atomic_add_ir("f", "", "seqcst")).unwrap();
    let m_lse = parse_module(&atomic_add_ir("f", "lse", "seqcst")).unwrap();
    let m_crc = parse_module(&atomic_add_ir("f", "crc", "seqcst")).unwrap();
    let m_dot = parse_module(&atomic_add_ir("f", "dotprod", "seqcst")).unwrap();
    let isa = Aarch64Isa::new(Triple::parse(LINUX).unwrap());
    let ctx = (isa.name(), &isa.triple().text, isa.cache_features().unwrap());
    let digests: HashSet<[u8; 32]> = [&m_base, &m_lse, &m_crc, &m_dot]
        .into_iter()
        .map(|m| module_digest(m, ctx).unwrap())
        .collect();
    assert_eq!(digests.len(), 4, "module_digest must distinguish per-function target_features");
}

#[test]
fn feature_resolution_unit_matrix() {
    let base_v80 = Aarch64Features::baseline(false);
    assert_eq!(base_v80, Aarch64Features { lse: false, crc: false, dotprod: false, fp16: false });

    let base_apple = Aarch64Features::baseline(true);
    assert_eq!(base_apple, Aarch64Features { lse: true, crc: true, dotprod: true, fp16: true });

    assert_eq!(
        Aarch64Features::from_names(base_v80, ["v8.1a"]),
        Aarch64Features { lse: true, crc: true, dotprod: false, fp16: false }
    );
    assert_eq!(
        Aarch64Features::from_names(base_v80, ["v8.4a"]),
        Aarch64Features { lse: true, crc: true, dotprod: true, fp16: false }
    );
    assert_eq!(
        Aarch64Features::from_names(base_v80, ["fhm"]),
        Aarch64Features { lse: false, crc: false, dotprod: false, fp16: true }
    );
    assert_eq!(
        Aarch64Features::from_names(base_apple, ["-lse", "-crc", "-dotprod", "-fp16"]),
        Aarch64Features { lse: false, crc: false, dotprod: false, fp16: false }
    );
}
