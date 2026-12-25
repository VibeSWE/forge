//! Issue #1571: x86-64 code reads its constants (floating-point and vector
//! literals, the tables of switches that only select a constant) from
//! read-only data. A constant after the code of its function is part of the
//! function for everything that reads symbol sizes and unwind tables:
//! binary rewriters such as BOLT disassemble it.

mod common;

use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget, SectionKind, elf, macho, pe};

/// One function per way to read a constant, and values that no other bytes
/// of the objects hold.
const IR: &str = r#"
decl @opaque(f64) -> f64 import
func @poly(f64) -> f64 export {
block0(x: f64):
  a = fconst.f64 0x3fd999999999999a
  b = fconst.f64 0x3ff3333333333333
  c = fconst.f64 0x4008cccccccccccd
  t = fmul x, a
  u = fadd t, b
  v = fmul u, x
  w = fadd v, c
  return w
}
func @single(f32) -> f32 export {
block0(x: f32):
  a = fconst.f32 0x3fb9999a
  b = fconst.f32 0x40533333
  t = fmul x, a
  u = fadd t, b
  return u
}
func @shared(f64) -> f64 export {
block0(x: f64):
  a = fconst.f64 0x3fd999999999999a
  t = fadd x, a
  r = call @opaque(t)
  s = fmul r, a
  return s
}
func @negated(f64) -> f64 export {
block0(x: f64):
  y = fneg.f64 x
  return y
}
func @neg_zero() -> f64 export {
block0:
  z = fconst.f64 0x8000000000000000
  return z
}
func @nan64() -> f64 export {
block0:
  n = fconst.f64 0xfff8000000abcdef
  return n
}
func @nan32() -> f32 export {
block0:
  n = fconst.f32 0x7fc54321
  return n
}
func @lanes128(i64, i64) export {
block0(p: i64, r: i64):
  x = load.v128 p
  k = vconst 0x9e3779b185ebca87, 0xc2b2ae3d27d4eb4f
  y = vbxor.i64x2 x, k
  store y, r
  return
}
func @lanes256(i64, i64) export target_features "avx2" {
block0(p: i64, r: i64):
  x = load.v256 p
  lo = vconst 0x165667b19e3779f9, 0x85ebca77c2b2ae63
  hi = vconst 0x27d4eb2f165667c5, 0x7ff8000000000001
  k = vconcat lo, hi
  y = vbxor.i64x4 x, k
  store y, r
  return
}
func @lanes512(i64, i64) export target_features "avx512f,avx512bw,avx512dq,avx512vl" {
block0(p: i64, r: i64):
  x = load.v512 p
  a = vconst 0x243f6a8885a308d3, 0x13198a2e03707344
  b = vconst 0xa4093822299f31d0, 0x082efa98ec4e6c89
  c = vconst 0x452821e638d01377, 0xbe5466cf34e90c6c
  d = vconst 0xc0ac29b7c97c50dd, 0x8000000000000000
  lo = vconcat a, b
  hi = vconcat c, d
  k = vconcat lo, hi
  y = vbxor.i64x8 x, k
  store y, r
  return
}
func @table(i64) -> i64 export {
block0(x: i64):
  switch x, block9 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7, 7: block8]
block1:
  k1 = iconst.i64 0x5be0cd19137e2179
  return k1
block2:
  k2 = iconst.i64 0x1f83d9abfb41bd6b
  return k2
block3:
  k3 = iconst.i64 0x510e527fade682d1
  return k3
block4:
  k4 = iconst.i64 0x3c6ef372fe94f82b
  return k4
block5:
  k5 = iconst.i64 0x6a09e667f3bcc908
  return k5
block6:
  k6 = iconst.i64 0x428a2f98d728ae22
  return k6
block7:
  k7 = iconst.i64 0x7137449123ef65cd
  return k7
block8:
  k8 = iconst.i64 0x59f111f1b605d019
  return k8
block9:
  k9 = iconst.i64 77
  return k9
}
func @rarely(f64) -> f64 export cold {
block0(x: f64):
  a = fconst.f64 0x3fb1eb851eb851ec
  t = fmul x, a
  return t
}
"#;

/// The constants that have to be found in the read-only data of the object.
fn constants() -> Vec<Vec<u8>> {
    let words = |w: &[u64]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let mut all: Vec<Vec<u8>> = [0x3fd999999999999au64, 0x3ff3333333333333, 0x4008cccccccccccd, 0x3fb1eb851eb851ec].iter().map(|&w| words(&[w])).collect();
    all.extend([0x3fb9999au32, 0x40533333].map(|w| w.to_le_bytes().to_vec()));
    all.push(words(&[0x9e3779b185ebca87, 0xc2b2ae3d27d4eb4f]));
    all.push(words(&[0x165667b19e3779f9, 0x85ebca77c2b2ae63, 0x27d4eb2f165667c5, 0x7ff8000000000001]));
    all.push(words(&[
        0x243f6a8885a308d3, 0x13198a2e03707344, 0xa4093822299f31d0, 0x082efa98ec4e6c89,
        0x452821e638d01377, 0xbe5466cf34e90c6c, 0xc0ac29b7c97c50dd, 0x8000000000000000,
    ]));
    all
}

/// The table of `@table`, with elements of 8 bytes.
fn table() -> Vec<u8> {
    [
        0x5be0cd19137e2179u64, 0x1f83d9abfb41bd6b, 0x510e527fade682d1, 0x3c6ef372fe94f82b,
        0x6a09e667f3bcc908, 0x428a2f98d728ae22, 0x7137449123ef65cd, 0x59f111f1b605d019,
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect()
}

const OPT_LEVELS: [forge::OptLevel; 3] = [forge::OptLevel::O0, forge::OptLevel::O2, forge::OptLevel::O3];

fn objects(triple: &str, mut check: impl FnMut(&object::File, &str)) {
    for opt_level in OPT_LEVELS {
        for (function_sections, static_reloc, relocatable_jump_tables) in [(true, false, false), (true, true, true), (false, false, false)] {
            let opts = forge::CompileOptions {
                triple: triple.to_string(),
                opt_level,
                verify: true,
                threads: 1,
                function_sections,
                static_reloc,
                relocatable_jump_tables,
                ..Default::default()
            };
            let what = format!("{triple} {opt_level:?} function_sections={function_sections} static={static_reloc}");
            let bytes = common::compile_ir_with(IR, &opts);
            let obj = object::File::parse(&*bytes).unwrap();
            check_placement(&obj, &what);
            check(&obj, &what);
        }
    }
}

fn is_code(sec: &object::Section) -> bool {
    // `object` only knows the name of the main code section of Mach-O.
    sec.kind() == SectionKind::Text || sec.name().is_ok_and(|n| n.starts_with("__text"))
}

/// Where the constants are, and that the code reaches them only through
/// relocations.
fn check_placement(obj: &object::File, what: &str) {
    let mut all: Vec<(Vec<u8>, usize)> = constants().into_iter().map(|c| (c.clone(), c.len())).collect();
    all.push((table(), 8));
    for (c, align) in all {
        let mut found = false;
        for sec in obj.sections() {
            for (at, _) in sec.data().unwrap().windows(c.len()).enumerate().filter(|w| w.1 == c) {
                assert!(!is_code(&sec), "{what}: {c:02x?} is in the code");
                // Aligned for instructions such as `mulpd` and `movaps`.
                found |= sec.kind() == SectionKind::ReadOnlyData && sec.align() >= align as u64 && at.is_multiple_of(align);
            }
        }
        assert!(found, "{what}: {c:02x?} is not in read-only data");
    }
    let mut to_data = 0;
    for sec in obj.sections().filter(is_code) {
        for (at, r) in sec.relocations() {
            let RelocationTarget::Symbol(s) = r.target() else { panic!("{what}: {r:?}") };
            let target = obj.symbol_by_index(s).unwrap();
            let Some(index) = target.section_index() else { continue };
            if obj.section_by_index(index).unwrap().kind() != SectionKind::ReadOnlyData {
                continue;
            }
            to_data += 1;
            let pc_relative = match r.flags() {
                RelocationFlags::Elf { r_type } => r_type == elf::R_X86_64_PC32,
                RelocationFlags::MachO { r_type, r_pcrel, r_length } => r_type == macho::X86_64_RELOC_SIGNED && r_pcrel && r_length == 2,
                RelocationFlags::Coff { typ } => typ == pe::IMAGE_REL_AMD64_REL32,
                _ => false,
            };
            assert!(pc_relative, "{what}: {:?}+{at:#x}: {r:?}", sec.name());
        }
    }
    // Two in `poly` at least, one in most of the others.
    assert!(to_data >= 10, "{what}: {to_data} references");
}

/// The symbol and the unwind entry of a function cover its instructions and
/// nothing after them.
#[test]
fn elf_functions_and_unwind_entries_end_with_the_code() {
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl"] {
        objects(triple, |obj, what| {
            let frames = fde_ranges(obj);
            let mut functions = 0;
            for sym in obj.symbols().filter(|s| s.kind() == object::SymbolKind::Text && s.is_definition()) {
                functions += 1;
                let name = sym.name().unwrap();
                let sec = obj.section_by_index(sym.section_index().unwrap()).unwrap();
                let code = &sec.data().unwrap()[sym.address() as usize..][..sym.size() as usize];
                assert_last_instruction(code, &format!("{what}: {name}"));
                let frame = frames.iter().find(|f| (f.0, f.1) == (sec.index(), sym.address()));
                assert_eq!(frame.map(|f| f.2), Some(sym.size()), "{what}: {name}: pc range of the FDE");
            }
            assert_eq!(functions, 12, "{what}");
            assert_eq!(frames.len(), functions, "{what}");
            for sec in obj.sections().filter(|s| s.name().is_ok_and(|n| n.starts_with(".rodata.cst"))) {
                let object::SectionFlags::Elf { sh_flags } = sec.flags() else { panic!() };
                assert_eq!(sh_flags, u64::from(elf::SHF_ALLOC | elf::SHF_MERGE), "{what}");
            }
        });
    }
}

/// `(section, start, length)` of the code of every FDE.
fn fde_ranges(obj: &object::File) -> Vec<(object::SectionIndex, u64, u64)> {
    let eh = obj.section_by_name(".eh_frame").unwrap();
    let data = eh.data().unwrap();
    let word = |at: usize| u32::from_le_bytes(data[at..][..4].try_into().unwrap());
    let mut ranges = Vec::new();
    let mut at = 0;
    while at + 8 <= data.len() && word(at) != 0 {
        // A CIE has the identifier 0; an FDE the distance to its CIE.
        if word(at + 4) != 0 {
            let (_, r) = eh.relocations().find(|r| r.0 == at as u64 + 8).unwrap();
            let RelocationTarget::Symbol(s) = r.target() else { panic!("{r:?}") };
            let s = obj.symbol_by_index(s).unwrap();
            ranges.push((s.section_index().unwrap(), s.address().wrapping_add_signed(r.addend()), u64::from(word(at + 12))));
        }
        at += 4 + word(at) as usize;
    }
    ranges
}

/// Every function of [`IR`] ends in a return (the last block is one).
fn assert_last_instruction(code: &[u8], what: &str) {
    assert_eq!(code.last(), Some(&0xC3), "{what}: {code:02x?}");
}

#[test]
fn macho_functions_hold_only_code() {
    objects("x86_64-apple-darwin", |obj, what| {
        let mut starts: Vec<(object::SectionIndex, u64, String)> = obj
            .symbols()
            .filter(|s| s.is_definition() && s.is_global() && is_code(&obj.section_by_index(s.section_index().unwrap()).unwrap()))
            .map(|s| (s.section_index().unwrap(), s.address(), s.name().unwrap().to_string()))
            .collect();
        assert_eq!(starts.len(), 12, "{what}");
        starts.sort_by_key(|s| (s.0.0, s.1));
        for (i, (index, start, name)) in starts.iter().enumerate() {
            let sec = obj.section_by_index(*index).unwrap();
            let end = match starts.get(i + 1) {
                Some(next) if next.0 == *index => next.1,
                _ => sec.address() + sec.size(),
            };
            let mut code = &sec.data().unwrap()[(start - sec.address()) as usize..(end - sec.address()) as usize];
            // Padding before the next function.
            while let [rest @ .., 0xCC] = code {
                code = rest;
            }
            assert_last_instruction(code, &format!("{what}: {name}"));
        }
    });
}

#[test]
fn windows_unwind_entries_end_with_the_code() {
    let test = "windows_unwind_entries_end_with_the_code";
    if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() != Ok("1") {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test])
            .env("FORGE_EXPERIMENTAL_WINDOWS", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    for triple in ["x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu"] {
        objects(triple, |obj, what| {
            let mut entries = 0;
            for pdata in obj.sections().filter(|s| s.name() == Ok(".pdata")) {
                let data = pdata.data().unwrap();
                for at in (0..data.len() as u64).step_by(12) {
                    let target = |at: u64| {
                        let (_, r) = pdata.relocations().find(|r| r.0 == at).unwrap();
                        let RelocationTarget::Symbol(s) = r.target() else { panic!("{r:?}") };
                        let s = obj.symbol_by_index(s).unwrap();
                        let addend = u32::from_le_bytes(data[at as usize..][..4].try_into().unwrap());
                        (s.section_index().unwrap(), s.address() + u64::from(addend))
                    };
                    let ((sec, begin), (_, end)) = (target(at), target(at + 4));
                    let code = &obj.section_by_index(sec).unwrap().data().unwrap()[begin as usize..end as usize];
                    assert_last_instruction(code, &format!("{what}: .pdata+{at:#x}"));
                    entries += 1;
                }
            }
            // `shared` calls, so it has a frame; leaf functions need no entry.
            assert!(entries >= 1, "{what}");
        });
    }
}

/// The values the code computes from its constants, bit by bit, after a
/// link that merges the constants of two objects.
#[test]
fn constants_reach_the_code_after_the_link() {
    if !common::test_triple().starts_with("x86_64") || !common::have_cc() {
        return;
    }
    let driver = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
double poly(double), shared(double), negated(double), neg_zero(void), nan64(void), rarely(double);
double poly_2(double), rarely_2(double);
float single(float), nan32(void);
void lanes128(const void *, void *), lanes256(const void *, void *), lanes512(const void *, void *);
uint64_t table(uint64_t);
__attribute__((noinline)) double opaque(double x) { return x + 1.0; }
static uint64_t d(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }
static uint32_t f(float x) { uint32_t b; memcpy(&b, &x, 4); return b; }
static int bad;
#define EQ(a, b) do { if ((a) != (b)) { printf("line %d: %llx, expected %llx\n", __LINE__, (unsigned long long)(a), (unsigned long long)(b)); bad = 1; } } while (0)
static const uint64_t k128[] = {0x9e3779b185ebca87, 0xc2b2ae3d27d4eb4f};
static const uint64_t k256[] = {0x165667b19e3779f9, 0x85ebca77c2b2ae63, 0x27d4eb2f165667c5, 0x7ff8000000000001};
static const uint64_t k512[] = {0x243f6a8885a308d3, 0x13198a2e03707344, 0xa4093822299f31d0, 0x082efa98ec4e6c89,
                                0x452821e638d01377, 0xbe5466cf34e90c6c, 0xc0ac29b7c97c50dd, 0x8000000000000000};
static const uint64_t ks[] = {0x5be0cd19137e2179, 0x1f83d9abfb41bd6b, 0x510e527fade682d1, 0x3c6ef372fe94f82b,
                              0x6a09e667f3bcc908, 0x428a2f98d728ae22, 0x7137449123ef65cd, 0x59f111f1b605d019};
static void lanes(void (*kernel)(const void *, void *), const uint64_t *k, int n) {
    uint64_t x[8], r[8];
    for (int i = 0; i < 8; i++) x[i] = 0x0123456789abcdef * (i + 1);
    kernel(x, r);
    for (int i = 0; i < n; i++) EQ(r[i], x[i] ^ k[i]);
}
int main(void) {
    volatile double xs[] = {0.0, -0.0, 2.5, -1e300, 1e-310};
    for (int i = 0; i < 5; i++) {
        double x = xs[i];
        volatile double t = x * 0.4;
        t = t + 1.2;
        t = t * x;
        t = t + 3.1;
        EQ(d(poly(x)), d(t));
        EQ(d(poly_2(x)), d(t));
        t = x + 0.4;
        t = t + 1.0;
        t = t * 0.4;
        EQ(d(shared(x)), d(t));
        EQ(d(negated(x)), d(x) ^ 0x8000000000000000);
        t = x * 0.07;
        EQ(d(rarely(x)), d(t));
        EQ(d(rarely_2(x)), d(t));
    }
    volatile float s = 2.25f * 1.45f;
    s = s + 3.3f;
    EQ(f(single(2.25f)), f(s));
    EQ(d(neg_zero()), 0x8000000000000000);
    EQ(d(nan64()), 0xfff8000000abcdef);
    EQ(f(nan32()), 0x7fc54321);
    lanes(lanes128, k128, 2);
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) lanes(lanes256, k256, 4);
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl"))
        lanes(lanes512, k512, 8);
    for (uint64_t i = 0; i < 12; i++) EQ(table(i), i < 8 ? ks[i] : 77);
    puts(bad ? "wrong" : "ok");
    return 0;
}
"#;
    // A second object with two of the functions, and so their constants.
    let body = |name: &str| {
        let start = IR.find(&format!("func @{name}(")).unwrap();
        let end = start + IR[start..].find("\n}\n").unwrap() + 3;
        IR[start..end].replace(&format!("@{name}("), &format!("@{name}_2("))
    };
    let second = body("poly") + &body("rarely");
    for opt_level in OPT_LEVELS {
        let opts = forge::CompileOptions { opt_level, verify: true, threads: 1, ..common::options() };
        let objects = [IR, &second].map(|ir| common::compile_ir_with(ir, &opts)).to_vec();
        assert_eq!(common::link_objects("constants", objects, driver, "c").run(&[]), "ok\n", "{opt_level:?}");
    }
}
