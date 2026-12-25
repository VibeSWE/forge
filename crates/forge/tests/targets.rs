//! Target selection: every supported triple produces its own object format,
//! and anything else is refused with an error (never compiled with another
//! platform's conventions). These tests only write objects, so they run on
//! any host.

const IR: &str = r#"
decl @ext(i64) -> i64 import
data @tl local tls align 8 = "\07\00\00\00\00\00\00\00"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = tls_addr @tl
  v2 = load.i64 v1
  v3 = call @ext(v2)
  v4 = iadd v3, v0
  return v4
}
"#;

fn compile(triple: &str) -> Result<Vec<u8>, forge::Error> {
    let m = forge::ir::parse::parse_module(IR).unwrap();
    let opts = forge::CompileOptions { triple: triple.to_string(), verify: true, threads: 1, ..Default::default() };
    forge::compile_module(m, &opts)
}

#[test]
fn darwin_writes_macho() {
    for t in ["aarch64-apple-darwin", "arm64-apple-macosx11.0.0"] {
        let obj = compile(t).unwrap();
        assert_eq!(&obj[..4], [0xcf, 0xfa, 0xed, 0xfe], "{t}");
    }
}

#[test]
fn deferred_optimization_uses_target_architecture() {
    let module = forge::ir::parse::parse_module(IR).unwrap();
    let darwin = [("x86_64-apple-darwin", true), ("aarch64-apple-darwin", false)];
    let windows = [("x86_64-pc-windows-msvc", true), ("x86_64-pc-windows-gnu", true)];
    let windows_enabled = std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() == Ok("1");
    let windows = windows.into_iter().filter(|_| windows_enabled);
    for (triple, x86_64) in darwin.into_iter().chain(windows) {
        let opts = forge::CompileOptions { triple: triple.to_owned(), opt_level: forge::OptLevel::O2, verify: true, ..Default::default() };
        let mut check = |optimized: &forge::ir::Module| {
            assert_eq!(optimized.decls.x86_64, x86_64, "{triple}");
            assert_eq!(
                optimized.decls.aarch64,
                triple.starts_with("aarch64-") || triple.starts_with("arm64-"),
                "{triple}"
            );
            assert_eq!(optimized.decls.msvc_eh, triple.ends_with("-windows-msvc"), "{triple}");
            let f = optimized.body(optimized.decls.func_by_name("f").unwrap()).unwrap();
            assert!(f.pre_opt, "{triple}");
        };
        forge::compile_module_deferred(module.clone(), &opts, &mut check, "__forge_deferred_test").unwrap();
    }
}

#[test]
fn linux_writes_elf() {
    for t in ["aarch64-unknown-linux-gnu", "aarch64-unknown-linux-musl"] {
        let obj = compile(t).unwrap();
        assert_eq!(&obj[..4], b"\x7fELF", "{t}");
        // ELFCLASS64, little endian, ET_REL, EM_AARCH64.
        assert_eq!((obj[4], obj[5], obj[16], obj[18]), (2, 1, 1, 183), "{t}");
    }
}

#[test]
fn x86_64_linux_writes_elf() {
    for t in ["x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl"] {
        let obj = compile(t).unwrap();
        assert_eq!(&obj[..4], b"\x7fELF", "{t}");
        // ELFCLASS64, little endian, ET_REL, EM_X86_64.
        assert_eq!((obj[4], obj[5], obj[16], obj[18]), (2, 1, 1, 62), "{t}");
        // The thread-local is reached through `__tls_get_addr` (general dynamic).
        let find = |n: &[u8]| obj.windows(n.len()).any(|w| w == n);
        assert!(find(b"__tls_get_addr\0") && find(b".eh_frame\0") && !find(b"_ext\0"), "{t}");
    }
}

#[test]
fn wasm32_writes_wasm_object() {
    let ir32 = r#"
ptr32
decl @ext(i32) -> i32 import
data @tl local tls align 4 = "\07\00\00\00"
func @f(i32) -> i32 export {
block0(v0: i32):
  v1 = tls_addr @tl
  v2 = load.i32 v1
  v3 = call @ext(v2)
  v4 = iadd v3, v0
  return v4
}
"#;
    for t in ["wasm32-unknown-unknown", "wasm32-wasip1", "wasm32-wasip2"] {
        let m = forge::ir::parse::parse_module(ir32).unwrap();
        let opts = forge::CompileOptions { triple: t.to_string(), verify: true, threads: 1, ..Default::default() };
        let obj = forge::compile_module(m, &opts).unwrap();
        assert_eq!(&obj[..8], b"\0asm\x01\x00\x00\x00", "{t}");
        let find = |n: &[u8]| obj.windows(n.len()).any(|w| w == n);
        assert!(find(b"linking") && find(b"reloc.CODE") && find(b"target_features"), "{t}");
    }
}

/// Drop glues alike but for the wasm-bindgen import each calls
/// (`js_sys::Map::clear`, `js_sys::Set::clear`): the shape of #1183.
fn drop_glues_calling_bindgen_imports() -> String {
    let mut ir = String::from("ptr32\n");
    for k in 0..2 {
        ir += &format!("decl @clear{k}(i32) import nounwind wasmimport \"__wbindgen_placeholder__\" \"__wbg_clear_{k}\"\n");
    }
    for k in 0..2 {
        ir += &format!("func @drop{k}(i32) local dropglue noinline {{\nblock0(p: i32):\n  v0 = load.i32 p\n");
        for j in 1..10 {
            ir += &format!("  t{j} = imul v{}, v{}\n  v{j} = iadd t{j}, v0\n", j - 1, j - 1);
        }
        ir += &format!("  call @clear{k}(v9)\n  return\n}}\n");
    }
    ir + "func @driver(i32) export {\nblock0(p: i32):\n  call @drop0(p)\n  call @drop1(p)\n  return\n}\n"
}

/// The relocations of a WebAssembly object's code that put a function in
/// the table (`R_WASM_TABLE_INDEX_*`): one per function address taken.
fn wasm_code_table_index_relocs(module: &[u8]) -> usize {
    let (_, relocs) = wasm_custom_sections(module).into_iter().find(|(name, _)| name == "reloc.CODE").unwrap();
    let mut p = 0;
    let _section = uleb(&relocs, &mut p);
    let count = uleb(&relocs, &mut p);
    let mut table = 0;
    for _ in 0..count {
        let kind = relocs[p];
        p += 1;
        let _offset = uleb(&relocs, &mut p);
        let _symbol = uleb(&relocs, &mut p);
        // `R_WASM_MEMORY_ADDR_*`, `R_WASM_FUNCTION_OFFSET_*` and
        // `R_WASM_SECTION_OFFSET_I32` carry a signed LEB128 addend.
        if matches!(kind, 3..=5 | 8 | 9 | 11 | 14..=17 | 21..=23 | 25) {
            while relocs[p] & 0x80 != 0 {
                p += 1;
            }
            p += 1;
        }
        table += usize::from(matches!(kind, 1 | 2 | 12 | 18 | 19 | 24));
    }
    assert_eq!(p, relocs.len());
    table
}

/// On wasm32 a shared body never calls an import through the table: an
/// import's type may change after the link (wasm-bindgen gives a `JsValue`
/// parameter the type `externref`, and fixes only direct calls), and the
/// `call_indirect` would then trap. The drop glues keep their direct calls.
#[test]
fn wasm32_merged_functions_keep_imports_out_of_the_table() {
    let ir = drop_glues_calling_bindgen_imports();
    for t in ["wasm32-unknown-unknown", "wasm32-wasip1", "wasm32-wasip2"] {
        for inline_policy in [forge::InlinePolicy::Default, forge::InlinePolicy::Size, forge::InlinePolicy::MinSize] {
            let m = forge::ir::parse::parse_module(&ir).unwrap();
            let opts = forge::CompileOptions {
                triple: t.to_string(),
                opt_level: forge::OptLevel::O2,
                inline_policy,
                verify: true,
                threads: 1,
                ..Default::default()
            };
            let obj = forge::compile_module(m, &opts).unwrap();
            let find = |n: &[u8]| obj.windows(n.len()).any(|w| w == n);
            assert!(find(b"__wbg_clear_0") && find(b"__wbg_clear_1"), "{t} {inline_policy:?}");
            assert_eq!(wasm_code_table_index_relocs(&obj), 0, "{t} {inline_policy:?}");
            assert!(!find(b"forge.shared."), "{t} {inline_policy:?}");
        }
    }
}

fn uleb(b: &[u8], p: &mut usize) -> usize {
    let (mut x, mut shift) = (0usize, 0);
    loop {
        let byte = b[*p];
        *p += 1;
        x |= ((byte & 0x7f) as usize) << shift;
        if byte & 0x80 == 0 {
            return x;
        }
        shift += 7;
    }
}

/// The custom sections of a WebAssembly module: name and payload, in order.
fn wasm_custom_sections(module: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut p = 8;
    while p < module.len() {
        let id = module[p];
        p += 1;
        let len = uleb(module, &mut p);
        let payload = &module[p..p + len];
        p += len;
        if id == 0 {
            let mut q = 0;
            let name_len = uleb(payload, &mut q);
            let name = String::from_utf8(payload[q..q + name_len].to_vec()).unwrap();
            out.push((name, payload[q + name_len..].to_vec()));
        }
    }
    out
}

/// wit-bindgen describes the world a crate implements in a
/// `component-type:*` custom section: a `#[link_section]` static of bytes,
/// without a relocation. `wasm-component-ld` reads it from the module
/// `wasm-ld` linked to make the component of a `wasm32-wasip2` link, so the
/// object must carry the bytes as they are, under the same name.
#[test]
fn wasm32_wasip2_objects_keep_component_type_custom_sections() {
    const WORLD: &str = "component-type:wit-bindgen:0.41.0:example:host@0.1.0:greeter:encoded world";
    const OTHER: &str = "component-type:wit-bindgen:0.41.0:example:host@0.1.0:logger:encoded world";
    // An encoded world is a component itself: its header, NULs, bytes
    // above 0x7f and a length that is not a multiple of four.
    let world: &[u8] = b"\0asm\x0d\0\x01\0\0\x19\x16wit-component-encoding\x04\0\x07\xff\x80\x7f";
    let (first, second): (&[u8], &[u8]) = (b"\0asm\x0d\0\x01\0\x07", b"\x01\0\0\xfe\"");
    let bytes = |b: &[u8]| b.iter().map(|byte| format!("\\{byte:02x}")).collect::<String>();
    let ir = format!(
        "ptr32\n\
         data @__WIT_BINDGEN_COMPONENT_TYPE export rodata align 1 = \"{}\" section \"{WORLD}\"\n\
         data @logger_a local rodata align 4 = \"{}\" section \"{OTHER}\"\n\
         data @logger_b local rodata align 4 = \"{}\" used section \"{OTHER}\"\n\
         func @run() -> i32 export {{\nblock0:\n  v0 = iconst.i32 0\n  return v0\n}}\n",
        bytes(world),
        bytes(first),
        bytes(second),
    );
    let object = |triple: &str, opt_level: forge::OptLevel| {
        let m = forge::ir::parse::parse_module(&ir).unwrap();
        let opts = forge::CompileOptions { triple: triple.to_string(), opt_level, verify: true, threads: 1, ..Default::default() };
        forge::compile_module(m, &opts).unwrap()
    };
    for opt_level in [forge::OptLevel::O0, forge::OptLevel::O3] {
        let obj = object("wasm32-wasip2", opt_level);
        // A relocatable core module: the linker makes the component.
        assert_eq!(&obj[..8], b"\0asm\x01\x00\x00\x00", "{opt_level:?}");
        let customs = wasm_custom_sections(&obj);
        let names: Vec<&str> = customs.iter().map(|(name, _)| name.as_str()).collect();
        let payload = |name: &str| {
            let mut found = customs.iter().filter(|(n, _)| n == name);
            let (_, payload) = found.next().unwrap_or_else(|| panic!("{opt_level:?}: no `{name}` in {names:?}"));
            assert!(found.next().is_none(), "{opt_level:?}: `{name}` twice in {names:?}");
            payload.as_slice()
        };
        assert_eq!(payload(WORLD), world, "{opt_level:?}");
        // Statics of one section follow each other without padding.
        assert_eq!(payload(OTHER), [first, second].concat(), "{opt_level:?}");
        // Ahead of the linking metadata, and with no relocation section of
        // their own (`reloc.CODE` and `reloc.DATA` are the only kinds).
        let at = |name: &str| names.iter().position(|n| *n == name).unwrap_or_else(|| panic!("{opt_level:?}: no `{name}` in {names:?}"));
        assert!(at(WORLD) < at("linking") && at(OTHER) < at("linking"), "{opt_level:?}: {names:?}");
        assert!(names.iter().all(|n| !n.starts_with("reloc.") || matches!(*n, "reloc.CODE" | "reloc.DATA")), "{opt_level:?}: {names:?}");
        // WASI 0.1 and 0.2 share the object format.
        assert_eq!(obj, object("wasm32-wasip1", opt_level), "{opt_level:?}");
    }
}

#[test]
fn unsupported_targets_are_refused() {
    for t in ["aarch64-unknown-none", "aarch64-unknown-freebsd", "aarch64-unknown-uefi", "riscv64gc-unknown-linux-gnu", "powerpc64-unknown-linux-gnu"] {
        let err = match forge::lookup_isa(t) {
            Ok(_) => panic!("{t} was accepted"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("unsupported") || err.contains("not supported"), "{t}: {err}");
        assert!(compile(t).is_err(), "{t}");
    }
}

#[test]
fn windows_is_opt_in() {
    if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").is_ok() {
        return;
    }
    for triple in ["aarch64-pc-windows-msvc", "x86_64-pc-windows-gnu", "x86_64-pc-windows-msvc"] {
        let err = compile(triple).unwrap_err().to_string();
        assert!(err.contains("experimental") && err.contains("FORGE_EXPERIMENTAL_WINDOWS"), "{triple}: {err}");
    }
}

#[test]
fn x86_64_windows_msvc_writes_coff() {
    let test = "x86_64_windows_msvc_writes_coff";
    if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() != Ok("1") {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test])
            .env("FORGE_EXPERIMENTAL_WINDOWS", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let ir = r#"
decl @touch(ptr) import
data @tl local tls align 8 = "\07\00\00\00\00\00\00\00"
func @big(i64) -> i64 export {
  ss0 = slot 8192 align 16
block0(x: i64):
  p = stack_addr ss0
  call @touch(p)
  tp = tls_addr @tl
  tv = load.i64 tp
  r = iadd tv, x
  return r
}
"#;
    let m = forge::ir::parse::parse_module(ir).unwrap();
    let opts = forge::CompileOptions { triple: "x86_64-pc-windows-msvc".to_string(), verify: true, threads: 1, ..Default::default() };
    let obj = forge::compile_module(m, &opts).unwrap();
    // COFF machine type IMAGE_FILE_MACHINE_AMD64 (0x8664, little-endian).
    assert_eq!(&obj[..2], &0x8664u16.to_le_bytes());
    let find = |n: &[u8]| obj.windows(n.len()).any(|w| w == n);
    assert!(find(b".pdata") && find(b".xdata") && find(b".tls$"));
    assert!(find(b"_tls_index") && find(b"__chkstk"));
    assert!(!find(b"___chkstk_ms"));
}

/// MSVC C++ EH: the same panicking call in normal code and in a cleanup,
/// each unwinding to a pad that jumps to the outer cleanup (`unwrap`
/// failures in icu_normalizer's `normalize`). Tail merging must not give
/// the two one block: the cleanup funclet would continue in the parent's
/// code, which the funclet split refuses.
#[test]
fn x86_64_windows_msvc_cleanup_keeps_its_own_panics() {
    let test = "x86_64_windows_msvc_cleanup_keeps_its_own_panics";
    if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() != Ok("1") {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test])
            .env("FORGE_EXPERIMENTAL_WINDOWS", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let ir = r#"
unwind
decl @fail(ptr) import cold noreturn
decl @_Unwind_Resume(ptr) import cold
decl @note(i64) import nounwind
decl @opaque(i64) -> i64 import
data @msg local rodata align 1 = "where"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = call @opaque(v0)
  invoke block1(v2), unwind block5
block1(v3: i64):
  brif v1, block2, block3
block2: cold
  m0 = symbol_addr @msg
  call @fail(m0)
  invoke block4, unwind block6
block3:
  return v3
block4: cold
  trap 1
block5: cold
  v4 = landingpad
  jump block7(v4)
block6: cold
  v5 = landingpad
  jump block9(v5)
block7(v6: i64): cold
  call @note(v0)
  brif v1, block8, block9(v6)
block8: cold
  m1 = symbol_addr @msg
  call @fail(m1)
  invoke block10, unwind block11
block9(v7: i64): cold
  call @note(v1)
  call @_Unwind_Resume(v7)
  trap 1
block10: cold
  trap 1
block11: cold
  v8 = landingpad
  jump block9(v8)
}
"#;
    for opt_level in [forge::OptLevel::O1, forge::OptLevel::O2, forge::OptLevel::O3] {
        let m = forge::ir::parse::parse_module(ir).unwrap();
        let opts = forge::CompileOptions { triple: "x86_64-pc-windows-msvc".to_string(), opt_level, verify: true, threads: 1, ..Default::default() };
        let obj = forge::compile_module(m, &opts).unwrap_or_else(|e| panic!("{opt_level:?}: {e}"));
        assert_eq!(&obj[..2], &0x8664u16.to_le_bytes());
    }
}

/// The entries of each `.pdata` section of a COFF object, as `(code
/// section, begin, end)` from their ADDR32NB relocations (ARM64 entries
/// are given 4 bytes).
fn pdata_sections(bytes: &[u8]) -> Vec<Vec<(object::SectionIndex, u64, u64)>> {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    let obj = object::File::parse(bytes).unwrap();
    let size = if obj.architecture() == object::Architecture::X86_64 { 12 } else { 8 };
    obj.sections()
        .filter(|s| s.name() == Ok(".pdata"))
        .map(|pdata| {
            let data = pdata.data().unwrap();
            let target = |at: u64| {
                let (_, r) = pdata.relocations().find(|&(o, _)| o == at).unwrap_or_else(|| panic!("no relocation at {at:#x}"));
                let object::RelocationTarget::Symbol(s) = r.target() else { panic!("{at:#x}") };
                let s = obj.symbol_by_index(s).unwrap();
                let addend = u32::from_le_bytes(data[at as usize..][..4].try_into().unwrap());
                (s.section_index().unwrap(), s.address() + u64::from(addend))
            };
            (0..data.len() as u64)
                .step_by(size)
                .map(|at| {
                    let (sec, begin) = target(at);
                    let end = if size == 12 { target(at + 4) } else { (sec, begin + 4) };
                    assert_eq!(end.0, sec, ".pdata at {at:#x}: begin and end in different sections");
                    (sec, begin, end.1)
                })
                .collect()
        })
        .collect()
}

/// Issue #1350: `#[cold]` and noreturn functions go to `.text$z`. When
/// functions share code sections (`-Zfunction-sections=no`, or an
/// unoptimized crate past the COFF section budget), link.exe rejects a
/// `.pdata` whose entries are not sorted by address (LNK1223), so each
/// code section needs a `.pdata` of its own, in the order of its code.
#[test]
fn windows_pdata_is_sorted_per_code_section() {
    let test = "windows_pdata_is_sorted_per_code_section";
    if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() != Ok("1") {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test])
            .env("FORGE_EXPERIMENTAL_WINDOWS", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    // (Each returns another sum: identical functions would share one entry.)
    let calls = |name: &str, attrs: &str| {
        format!("func @{name}(i64) -> i64 export {attrs} {{\nblock0(v0: i64):\n  v1 = call @opaque(v0)\n  k = iconst.i64 {}\n  v2 = iadd v1, k\n  return v2\n}}\n", name.bytes().map(u32::from).sum::<u32>())
    };
    // A function with MSVC EH funclets: further `.pdata` ranges.
    let funclets = r#"
func @eh(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = call @opaque(v0)
  invoke block1(v2), unwind block2
block1(v3: i64):
  return v3
block2: cold
  v4 = landingpad
  call @note(v1)
  call @_Unwind_Resume(v4)
  trap 1
}
"#;
    for (triple, eh) in [("x86_64-pc-windows-msvc", funclets), ("aarch64-pc-windows-msvc", "")] {
        let ir = [
            "unwind\ndecl @fail(ptr) import cold noreturn\ndecl @_Unwind_Resume(ptr) import cold\n",
            "decl @note(i64) import nounwind\ndecl @opaque(i64) -> i64 import\ndata @msg local rodata align 1 = \"where\"\n",
            &calls("hot_a", ""),
            &calls("cold_b", "cold"),
            "func @dies() export noreturn {\nblock0:\n  m0 = symbol_addr @msg\n  call @fail(m0)\n  trap 1\n}\n",
            &calls("hot_c", ""),
            eh,
            &calls("cold_d", "cold"),
            &calls("hot_e", ""),
        ]
        .concat();
        for function_sections in [false, true] {
            for opt_level in [forge::OptLevel::O0, forge::OptLevel::O2] {
                let what = format!("{triple} {opt_level:?} function_sections={function_sections}");
                let m = forge::ir::parse::parse_module(&ir).unwrap();
                let opts = forge::CompileOptions { triple: triple.to_string(), opt_level, verify: true, threads: 1, function_sections, ..Default::default() };
                let obj = forge::compile_module(m, &opts).unwrap_or_else(|e| panic!("{what}: {e}"));
                let sections = pdata_sections(&obj);
                for entries in &sections {
                    assert!(entries.iter().all(|e| e.0 == entries[0].0), "{what}: one .pdata names two code sections: {entries:?}");
                    assert!(entries.iter().all(|e| e.1 < e.2), "{what}: {entries:?}");
                    assert!(entries.windows(2).all(|w| w[0].2 <= w[1].1), "{what}: unsorted or overlapping .pdata: {entries:?}");
                }
                if !function_sections {
                    // One for `.text`, one for `.text$z`.
                    assert_eq!(sections.len(), 2, "{what}: {sections:?}");
                }
                let total: usize = sections.iter().map(Vec::len).sum();
                assert!(total >= 5, "{what}: {sections:?}");
            }
        }
    }
}

/// MSVC C++ EH: the same panicking call in a catch handler and in a
/// cleanup of a call in that handler, each unwinding to a pad that jumps
/// to the outer cleanup (std's `Packet::drop`: `catch_unwind` around the
/// drop of a thread's result, with an `unreachable!` of the inlined drop
/// of an `io::Error` in both). Landing pads reach both blocks, but they
/// run in different funclets: tail merging must not give them one block,
/// or the outlined cleanup branches into the handler's code.
#[test]
fn x86_64_windows_msvc_handler_and_its_cleanup_keep_their_own_panics() {
    let test = "x86_64_windows_msvc_handler_and_its_cleanup_keep_their_own_panics";
    if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() != Ok("1") {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test])
            .env("FORGE_EXPERIMENTAL_WINDOWS", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let ir = r#"
unwind
decl @fail(ptr) import cold noreturn
decl @_Unwind_Resume(ptr) import cold
decl @note(i64) import nounwind
decl @opaque(i64) -> i64 import
data @msg local rodata align 1 = "where"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = call @opaque(v0)
  invoke block1(v2), catch block2
block1(v3: i64):
  return v3
block2: cold
  v4 = landingpad
  call @note(v1)
  brif v1, block3, block4
block3: cold
  m0 = symbol_addr @msg
  call @fail(m0)
  invoke block5, unwind block6
block4: cold
  v5 = call @opaque(v1)
  invoke block12(v5), unwind block7
block5: cold
  trap 1
block6: cold
  v6 = landingpad
  jump block10(v6)
block7: cold
  v7 = landingpad
  call @note(v0)
  brif v0, block8, block10(v7)
block8: cold
  m1 = symbol_addr @msg
  call @fail(m1)
  invoke block9, unwind block11
block9: cold
  trap 1
block10(v8: i64): cold
  call @note(v1)
  call @_Unwind_Resume(v8)
  trap 1
block11: cold
  v9 = landingpad
  jump block10(v9)
block12(v10: i64): cold
  return v10
}
"#;
    for opt_level in [forge::OptLevel::O1, forge::OptLevel::O2, forge::OptLevel::O3] {
        let m = forge::ir::parse::parse_module(ir).unwrap();
        let opts = forge::CompileOptions { triple: "x86_64-pc-windows-msvc".to_string(), opt_level, verify: true, threads: 1, ..Default::default() };
        let obj = forge::compile_module(m, &opts).unwrap_or_else(|e| panic!("{opt_level:?}: {e}"));
        assert_eq!(&obj[..2], &0x8664u16.to_le_bytes());
    }
}

#[test]
fn aarch64_relaxed_atomic_stores_keep_their_access_width() {
    use std::fmt::Write;
    let mut source = String::from("func @clear(i64) export {\nblock0(p: i64):\n  zero = iconst.i64 0\n");
    for i in 0..8 {
        writeln!(source, "  k{i} = iconst.i64 {}\n  p{i} = iadd p, k{i}\n  atomic_store relaxed zero, p{i}", i * 8).unwrap();
    }
    source.push_str("  return\n}\n");
    let m = forge::ir::parse::parse_module(&source).unwrap();
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let isa = forge::lookup_isa(triple).unwrap();
        let (funcs, _) = forge::compile_functions(&*isa, &m, 1).unwrap();
        // Eight 64-bit STR XZR instructions. A vector store to two atomic
        // locations does not guarantee a single-copy update to each word.
        let stores = funcs[0].1.code.as_chunks::<4>().0.iter().filter(|w| {
            u32::from_le_bytes(**w) & 0xffc0_001f == 0xf900_001f
        }).count();
        assert_eq!(stores, 8, "{triple}");
    }
}

#[test]
fn machine_code_cache_respects_aarch64_lse() {
    use std::fmt::Write as _;
    use std::path::PathBuf;

    // Exercise two separate compiler processes sharing a store. A warm
    // build for the baseline CPU must not reuse Armv8.1 atomic instructions.
    let test = "machine_code_cache_respects_aarch64_lse";
    let Some(path) = std::env::var_os("TEST_LSE_BODY_CACHE") else {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("lse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for lse in ["1", "0"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test]).env("TEST_LSE_BODY_CACHE", dir.join("cache"))
                .env("FORGE_AARCH64_LSE", lse).status().unwrap();
            assert!(status.success(), "LSE={lse}");
        }
        std::fs::remove_dir_all(dir).unwrap();
        return;
    };
    let mut ir = String::from("func @add(i64, i64) -> i64 export {\nblock0(p: i64, x: i64):\n");
    for i in 0..32 {
        writeln!(ir, "  v{i} = atomic_rmw.i64 add relaxed p, x").unwrap();
    }
    ir.push_str("  return v31\n}\n");
    for i in 1..512 {
        writeln!(ir, "func @f{i}() export {{\nblock0:\n  return\n}}").unwrap();
    }
    let mut m = forge::ir::parse::parse_module(&ir).unwrap();
    m.decls.whole_program = true;
    let isa = forge::lookup_isa("aarch64-unknown-linux-gnu").unwrap();
    let build = || forge::compile_functions(&*isa, &m, 1).unwrap().0.remove(0).1.code;
    let cold = build();
    let warm = forge::ir::body_cache::with_body_cache(Some(path.into()), build);
    assert!(cold == warm, "cached atomic code differs from a clean build");
}

/// Every SIMD op the vectorizers may emit on wasm32
/// (`forge_opt::vectorize::wasm_simd_ok`) lowers to SIMD128.
#[test]
fn wasm32_vectorizer_ops_all_lower() {
    use forge::ir::{BinaryOp, FloatCC, InstData, IntCC, UnaryOp, Value, VecShape};
    let z = Value::INVALID;
    let mut cases: Vec<(InstData, String, &str)> = Vec::new();
    for &shape in VecShape::ALL {
        let lane = shape.lane_ty();
        for &op in BinaryOp::ALL {
            cases.push((InstData::VBinary { op, shape, args: [z, z] }, format!("v{}.{shape} a, b", op.name()), "v128"));
            cases.push((InstData::VReduce { op, shape, arg: z }, format!("vreduce_{}.{shape} a", op.name()), lane.name()));
        }
        for &op in UnaryOp::ALL {
            cases.push((InstData::VUnary { op, shape, arg: z }, format!("v{}.{shape} a", op.name()), "v128"));
        }
        for &cc in IntCC::ALL {
            cases.push((InstData::VIcmp { cc, shape, args: [z, z] }, format!("vicmp.{shape} {} a, b", cc.name()), "v128"));
        }
        for &cc in FloatCC::ALL {
            cases.push((InstData::VFcmp { cc, shape, args: [z, z] }, format!("vfcmp.{shape} {} a, b", cc.name()), "v128"));
        }
    }
    let mut allowed = 0;
    for (d, inst, ret) in cases {
        if !forge_opt::vectorize::wasm_simd_ok(&d) {
            continue;
        }
        let ir = format!("ptr32\nfunc @f(v128, v128) -> {ret} export {{\nblock0(a: v128, b: v128):\n  r = {inst}\n  return r\n}}\n");
        let m = forge::ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{inst}: {e}"));
        // Not IR at all (`vband.f32x4`): never emitted.
        if forge::ir::verify::verify_module(&m).is_err() {
            continue;
        }
        allowed += 1;
        let opts = forge::CompileOptions { triple: "wasm32-wasip1".to_string(), verify: true, threads: 1, ..Default::default() };
        if let Err(e) = forge::compile_module(m, &opts) {
            panic!("{inst} is allowed on wasm32 but does not lower: {e}");
        }
    }
    assert!(allowed > 50, "{allowed}");
    // What the review found missing from the SIMD128 lowering stays out.
    let no = [
        InstData::VBinary { op: BinaryOp::Ushr, shape: VecShape::I32x4, args: [z, z] },
        InstData::VBinary { op: BinaryOp::Imul, shape: VecShape::I8x16, args: [z, z] },
        InstData::VBinary { op: BinaryOp::Smax, shape: VecShape::I64x2, args: [z, z] },
        InstData::VBinary { op: BinaryOp::Fcopysign, shape: VecShape::F64x2, args: [z, z] },
        InstData::VReduce { op: BinaryOp::Smax, shape: VecShape::I32x4, arg: z },
        InstData::VIcmp { cc: IntCC::Ult, shape: VecShape::I64x2, args: [z, z] },
        InstData::VFcmp { cc: FloatCC::Uno, shape: VecShape::F64x2, args: [z, z] },
        InstData::VUnary { op: UnaryOp::Round, shape: VecShape::F32x4, arg: z },
        InstData::VUnary { op: UnaryOp::SToF, shape: VecShape::F64x2, arg: z },
        InstData::VUnary { op: UnaryOp::FToSSat, shape: VecShape::I64x2, arg: z },
    ];
    for d in no {
        assert!(!forge_opt::vectorize::wasm_simd_ok(&d), "{d:?}");
    }
}

/// Whole-program wasm32 rebuilds through `FunctionCache` (`.early`, `.bodies`,
/// `.codegen`) must preserve `Function::ptr_32` across every cache layer.
#[test]
fn wasm32_whole_program_body_cache_rebuild_keeps_ptr_32() {
    use std::fmt::Write as _;
    use std::path::PathBuf;

    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("wasm32-body-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cache = dir.join("wb_main.bodies");

    let build_module = |main_bias: i64| {
        let mut ir = String::from("ptr32\n");
        for (name, pre_opt) in [("work_early", false), ("work_preopt", true)] {
            writeln!(ir, "func @{name}(i32, i32) -> i32 export {{").unwrap();
            if pre_opt {
                ir.push_str("  pre_opt 0\n");
            }
            ir.push_str("block0(p: i32, x: i32):\n");
            ir.push_str("  v0 = load.i32 p\n");
            ir.push_str("  a0 = iadd v0, x\n");
            // Keep >= 32 live instructions through early and late optimization.
            for i in 1..=20 {
                let off = i * 4;
                writeln!(ir, "  o{i} = iconst.i32 {off}").unwrap();
                writeln!(ir, "  q{i} = iadd p, o{i}").unwrap();
                writeln!(ir, "  l{i} = load.i32 q{i}").unwrap();
                writeln!(ir, "  a{i} = bxor a{}, l{i}", i - 1).unwrap();
                writeln!(ir, "  store a{i}, q{i}").unwrap();
            }
            ir.push_str("  return a20\n}\n");
        }
        writeln!(
            ir,
            "func @main(i32, i32) -> i32 export {{\n\
             block0(p: i32, x: i32):\n\
               k = iconst.i32 {main_bias}\n\
               y = iadd x, k\n\
               r1 = call @work_early(p, y)\n\
               r2 = call @work_preopt(p, r1)\n\
               return r2\n\
             }}"
        )
        .unwrap();
        for i in 0..509 {
            writeln!(ir, "func @f{i}() export {{\nblock0:\n  return\n}}").unwrap();
        }
        let mut m = forge::ir::parse::parse_module(&ir).unwrap();
        m.decls.whole_program = true;
        m
    };

    let opts = forge::CompileOptions {
        triple: "wasm32-unknown-unknown".to_string(),
        opt_level: forge::OptLevel::O3,
        verify: true,
        threads: 1,
        ..Default::default()
    };

    // Cold build: populates `.early`, `.bodies`, and `.codegen`.
    let cold = forge::ir::body_cache::with_body_cache(Some(cache.clone()), || {
        forge::compile_module(build_module(1), &opts).unwrap()
    });
    assert!(cold.starts_with(b"\0asm"));
    assert!(cache.with_extension("early").is_file(), "expected .early snapshot");
    assert!(cache.with_extension("bodies").is_file(), "expected .bodies snapshot");
    assert!(cache.with_extension("codegen").is_file(), "expected .codegen snapshot");

    // Warm rebuild after editing `main`: hits `.early`, `.bodies`, and `.codegen`.
    let warm = forge::ir::body_cache::with_body_cache(Some(cache.clone()), || {
        forge::compile_module(build_module(2), &opts).unwrap()
    });
    assert!(warm.starts_with(b"\0asm"));

    // Drop `.codegen` so functions restored from `.bodies` must go through
    // `forge_wasm::lower::compile_function` (requiring `func.ptr_32 == true`).
    std::fs::remove_file(cache.with_extension("codegen")).unwrap();
    let from_bodies = forge::ir::body_cache::with_body_cache(Some(cache.clone()), || {
        forge::compile_module(build_module(1), &opts).unwrap()
    });
    assert_eq!(from_bodies, cold, "object rebuilt from .bodies cache must match cold build");

    // Drop `.codegen` and `.bodies` so functions restored from `.early` run
    // the late pipeline and wasm32 lowering with `func.ptr_32 == true`.
    std::fs::remove_file(cache.with_extension("codegen")).unwrap();
    std::fs::remove_file(cache.with_extension("bodies")).unwrap();
    let from_early = forge::ir::body_cache::with_body_cache(Some(cache.clone()), || {
        forge::compile_module(build_module(1), &opts).unwrap()
    });
    assert_eq!(from_early, cold, "object rebuilt from .early cache must match cold build");

    std::fs::remove_dir_all(dir).unwrap();
}

/// A whole program of `n` functions (`@w0` .. `@w<n-1>`), each with a
/// table naming the next one and the next table, calling two others, after
/// `@added` and its table when `added`: then every function and data ID of
/// the rest is one higher.
fn shifted_ids_program(n: usize, added: bool, ptr32: bool) -> forge::ir::Module {
    use std::fmt::Write as _;
    let mut ir = String::from(if ptr32 { "ptr32\n" } else { "" });
    let body = |ir: &mut String, name: &str, table: &str, seed: usize, callees: &[String]| {
        writeln!(ir, "func @{name}(i64, i64) -> i64 export noinline {{\nblock0(x: i64, y: i64):").unwrap();
        writeln!(ir, "  t = symbol_addr @{table}\n  v = load.i64 t+16\n  a0 = iadd x, v").unwrap();
        for i in 1..=36 {
            let op = ["iadd", "imul", "bxor", "isub"][(i + seed) % 4];
            writeln!(ir, "  k{i} = iconst.i64 {}\n  a{i} = {op} a{}, k{i}", (seed * 31 + i * 7) % 1000 + 3, i - 1).unwrap();
        }
        writeln!(ir, "  c = icmp ult a36, y\n  brif c, block1, block2\nblock1:").unwrap();
        let mut last = "a36".to_string();
        for (j, g) in callees.iter().enumerate() {
            writeln!(ir, "  r{j} = call @{g}({last}, y)").unwrap();
            last = format!("r{j}");
        }
        writeln!(ir, "  return {last}\nblock2:\n  return a36\n}}").unwrap();
    };
    let table = |ir: &mut String, name: &str, func: &str, next: &str, seed: usize| {
        let value: String = (seed as u64 * 0x9e37_79b9).to_le_bytes().iter().map(|b| format!("\\{b:02x}")).collect();
        writeln!(ir, "data @{name} local rodata align 8 = \"{}{value}\" reloc 0 @{func} reloc 8 @{next}", "\\00".repeat(16)).unwrap();
    };
    if added {
        table(&mut ir, "added_tab", "w0", "tab0", 999);
        body(&mut ir, "added", "added_tab", 999, &["w0".into()]);
    }
    for k in 0..n {
        let next = (k + 1) % n;
        table(&mut ir, &format!("tab{k}"), &format!("w{next}"), &format!("tab{next}"), k);
        let callees: Vec<String> = [2 * k + 1, 2 * k + 2].into_iter().filter(|&g| g < n).map(|g| format!("w{g}")).collect();
        body(&mut ir, &format!("w{k}"), &format!("tab{k}"), k, &callees);
    }
    let mut m = forge::ir::parse::parse_module(&ir).unwrap();
    m.decls.whole_program = true;
    m
}

/// Adding a function ahead of a whole program's others moves every
/// function and data ID, which used to change the key of every cached
/// function. The keys name symbols by position now: the rebuild restores
/// all but the new function in each phase (`early`, `bodies`, `codegen`),
/// and its object is the one a build without the cache makes, on each
/// target.
#[test]
fn whole_program_body_cache_survives_an_added_function() {
    use forge::ir::body_cache::{BodyCacheOptions, with_body_cache_opts};
    use std::path::PathBuf;

    const N: usize = 600;
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("shifted-ids-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "wasm32-unknown-unknown"] {
        let ptr32 = triple.starts_with("wasm32");
        let opts = forge::CompileOptions { triple: triple.to_string(), opt_level: forge::OptLevel::O3, verify: true, ..Default::default() };
        let cache = dir.join(format!("{triple}.bodies"));
        let build = |added: bool, cache: Option<PathBuf>| {
            with_body_cache_opts(cache, BodyCacheOptions::default(), || forge::compile_module(shifted_ids_program(N, added, ptr32), &opts).unwrap())
        };
        let (_, cold) = build(false, Some(cache.clone()));
        for phase in [cold.early, cold.bodies, cold.codegen] {
            assert_eq!(phase.hits, 0, "{triple}: {cold:?}");
            assert!(phase.misses >= N, "{triple}: {cold:?}");
        }
        let (warm, stats) = build(true, Some(cache.clone()));
        let (fresh, none) = build(true, None);
        assert!(!none.any_activity());
        assert!(warm == fresh, "{triple}: the cached rebuild differs from a clean build");
        for (phase, s) in [("early", stats.early), ("bodies", stats.bodies), ("codegen", stats.codegen)] {
            assert!(s.total() > N && s.hits * 100 >= s.total() * 99, "{triple} {phase}: {} hits of {}", s.hits, s.total());
        }
        println!("{triple}: early {}/{} bodies {}/{} codegen {}/{}", stats.early.hits, stats.early.total(), stats.bodies.hits, stats.bodies.total(), stats.codegen.hits, stats.codegen.total());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn opt_size_x86_64_objects_emit_align_1_and_aarch64_stays_4() {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

    let test = "opt_size_x86_64_objects_emit_align_1_and_aarch64_stays_4";
    if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() != Ok("1") {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test])
            .env("FORGE_EXPERIMENTAL_WINDOWS", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    let oz_only = r#"
func @f_a(i64) -> i64 export {
  opt_size z
block0(x: i64):
  v = iconst.i64 1
  r = iadd x, v
  return r
}
func @f_b(i64) -> i64 export {
  opt_size z
block0(x: i64):
  v = iconst.i64 2
  r = iadd x, v
  return r
}
"#;
    let oz_with_align16 = format!(
        "{oz_only}\nfunc @f_aligned(i64) -> i64 export align 16 {{\n  opt_size z\nblock0(x: i64):\n  return x\n}}\n"
    );

    let compile_ir = |triple: &str, ir: &str| {
        let m = forge::ir::parse::parse_module(ir).unwrap();
        let opts = forge::CompileOptions {
            triple: triple.to_string(),
            opt_level: forge::OptLevel::O2,
            verify: true,
            threads: 1,
            ..Default::default()
        };
        forge::compile_module(m, &opts).unwrap()
    };

    // x86-64 ELF: -Oz functions get sh_addralign = 1, explicit align 16 stays 16.
    let elf_bytes = compile_ir("x86_64-unknown-linux-gnu", &oz_with_align16);
    let elf_obj = object::File::parse(&*elf_bytes).unwrap();
    assert_eq!(elf_obj.section_by_name(".text.f_a").unwrap().align(), 1);
    assert_eq!(elf_obj.section_by_name(".text.f_b").unwrap().align(), 1);
    assert_eq!(elf_obj.section_by_name(".text.f_aligned").unwrap().align(), 16);

    // x86-64 Mach-O: -Oz-only __text has align = 1 and packs consecutive functions tightly.
    let macho_bytes = compile_ir("x86_64-apple-darwin", oz_only);
    let macho_obj = object::File::parse(&*macho_bytes).unwrap();
    assert_eq!(macho_obj.section_by_name("__text").unwrap().align(), 1);

    // x86-64 COFF: -Oz COMDAT .text gets IMAGE_SCN_ALIGN_1BYTES (align = 1), explicit align 16 stays 16.
    let coff_bytes = compile_ir("x86_64-pc-windows-msvc", &oz_with_align16);
    let coff_obj = object::File::parse(&*coff_bytes).unwrap();
    let coff_align = |name: &str| {
        let sym = coff_obj.symbol_by_name(name).unwrap();
        coff_obj.section_by_index(sym.section_index().unwrap()).unwrap().align()
    };
    assert_eq!(coff_align("f_a"), 1);
    assert_eq!(coff_align("f_b"), 1);
    assert_eq!(coff_align("f_aligned"), 16);

    // AArch64 ELF and Mach-O: -Oz functions remain 4-byte aligned.
    let arm_elf_bytes = compile_ir("aarch64-unknown-linux-gnu", oz_only);
    let arm_elf = object::File::parse(&*arm_elf_bytes).unwrap();
    assert_eq!(arm_elf.section_by_name(".text.f_a").unwrap().align(), 4);

    let arm_macho_bytes = compile_ir("aarch64-apple-darwin", oz_only);
    let arm_macho = object::File::parse(&*arm_macho_bytes).unwrap();
    assert_eq!(arm_macho.section_by_name("__text").unwrap().align(), 4);
}
