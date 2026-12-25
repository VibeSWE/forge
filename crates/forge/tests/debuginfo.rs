//! Debug info (DWARF line tables) through code generation and the object
//! writers, for every native target. These tests only compile, so they run
//! on any host; `tests/run_debuginfo.sh` checks the result with
//! `dwarfdump --verify`, panic backtraces and lldb.
//!
//! * a line-table row starts where the source location (file, line,
//!   column) of the code changes, not only at calls and blocks;
//! * debug info does not change the code;
//! * the optimizer keeps the location of what it inlines;
//! * the object's `.debug_line` is a DWARF 4 line program with one sequence
//!   per function: the function's own line, then its code from a
//!   `prologue_end` row on.

use forge::ir::unpack_loc;
use object::{Object, ObjectSection};

const TRIPLES: [&str; 4] = ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-unknown-linux-gnu"];

/// Lines 11 to 15 of `lib.rs` (file 0) in `work`, lines 4 and 5 of
/// `other.rs` (file 1) in `leaf`.
const WORK: [(u32, u32, u32); 5] = [(0, 11, 5), (0, 12, 9), (0, 13, 5), (0, 14, 9), (0, 15, 5)];
const LEAF: [(u32, u32, u32); 2] = [(1, 4, 5), (1, 5, 9)];

fn module(debug: bool) -> forge::ir::Module {
    let loc = |(file, line, col): (u32, u32, u32)| if debug { format!("  loc {file} {line} {col}\n") } else { String::new() };
    let header = if debug {
        "debug \"forge\" \"unit\" \"/src\"\ndfile \"lib.rs\"\ndfile \"other.rs\"\ndfunc @work \"m::work\" 0 10\ndfunc @leaf \"m::leaf\" 1 3\n"
    } else {
        ""
    };
    let text = format!(
        "{header}decl @ext(i64) -> i64 import\n\n\
         func @leaf(i64, i64) -> i64 local {{\nblock0(v0: i64, v1: i64):\n{}  v2 = load.i64 v0\n  v3 = imul v2, v1\n{}  store v3, v0+16\n  return v3\n}}\n\n\
         func @work(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n\
         {}  v2 = load.i64 v0\n\
         {}  v3 = imul v2, v1\n  store v3, v0+8\n\
         {}  v4 = call @ext(v3)\n\
         {}  v5 = call @leaf(v0, v4)\n\
         {}  v6 = iadd v5, v2\n  return v6\n}}\n",
        loc(LEAF[0]),
        loc(LEAF[1]),
        loc(WORK[0]),
        loc(WORK[1]),
        loc(WORK[2]),
        loc(WORK[3]),
        loc(WORK[4]),
    );
    forge::ir::parse::parse_module(&text).unwrap()
}

fn compile(m: &forge::ir::Module, triple: &str) -> Vec<(String, forge::CompiledFunction)> {
    let isa = forge::lookup_isa(triple).unwrap();
    let (funcs, _) = forge::compile_functions(&*isa, m, 1).unwrap();
    funcs.into_iter().map(|(id, f)| (m.decls.func(id).name.clone(), f)).collect()
}

/// The locations of a function's rows, in address order.
fn locations(f: &forge::CompiledFunction) -> Vec<(u32, u32, u32)> {
    assert!(f.lines.is_sorted_by_key(|l| l.0), "rows in address order: {:?}", f.lines);
    assert!(f.lines.iter().all(|l| (l.0 as usize) < f.code.len()), "rows inside the code: {:?}", f.lines);
    f.lines.iter().map(|l| unpack_loc(l.1)).collect()
}

/// `want` in order (other rows may be between them).
fn in_order(rows: &[(u32, u32, u32)], want: &[(u32, u32, u32)]) -> bool {
    let mut rows = rows.iter();
    want.iter().all(|w| rows.any(|r| r == w))
}

#[test]
fn a_row_starts_where_the_source_location_changes() {
    let m = module(true);
    for triple in TRIPLES {
        let funcs = compile(&m, triple);
        let rows = |name: &str| locations(&funcs.iter().find(|f| f.0 == name).unwrap().1);
        // Straight-line code of three lines, then two calls, then the
        // code after the last call: each has its row.
        assert!(in_order(&rows("work"), &WORK), "{triple}: {:?}", rows("work"));
        assert!(in_order(&rows("leaf"), &LEAF), "{triple}: {:?}", rows("leaf"));
        // No row repeats the one before it.
        for name in ["work", "leaf"] {
            assert!(rows(name).windows(2).all(|w| w[0] != w[1]), "{triple} {name}: {:?}", rows(name));
        }
    }
}

#[test]
fn debug_info_does_not_change_the_code() {
    let (with, without) = (module(true), module(false));
    for triple in TRIPLES {
        let (a, b) = (compile(&with, triple), compile(&without, triple));
        assert_eq!(a.len(), b.len());
        for ((name, fa), (_, fb)) in a.iter().zip(&b) {
            assert_eq!(fa.code, fb.code, "{triple} {name}");
            assert!(!fa.lines.is_empty() && fb.lines.is_empty(), "{triple} {name}");
        }
    }
}

#[test]
fn inlined_code_keeps_its_source_location() {
    let mut m = module(true);
    forge::optimize_module(&mut m, forge::OptLevel::O2);
    let work = m.decls.func_by_name("work").unwrap();
    let body = m.body(work).unwrap();
    assert!(
        !body.layout_insts().any(|(_, i)| matches!(body.inst(i), forge::ir::InstData::Call { callee, .. } if m.decls.func(*callee).name == "leaf")),
        "leaf is inlined"
    );
    for triple in TRIPLES {
        let funcs = compile(&m, triple);
        let rows = locations(&funcs.iter().find(|f| f.0 == "work").unwrap().1);
        // The body of `leaf` between the caller's lines 13 and 15.
        assert!(in_order(&rows, &[WORK[0], WORK[2], LEAF[0], LEAF[1], WORK[4]]), "{triple}: {rows:?}");
    }
}

// ---- the object's line program

#[derive(Debug, Clone, PartialEq)]
struct Row {
    /// From the start of the sequence.
    offset: u64,
    file: u64,
    line: i64,
    column: u64,
    prologue_end: bool,
    end_sequence: bool,
}

struct Cursor<'a>(&'a [u8]);

impl Cursor<'_> {
    fn u8(&mut self) -> u8 {
        let b = self.0[0];
        self.0 = &self.0[1..];
        b
    }
    fn uint(&mut self, n: usize) -> u64 {
        let mut b = [0; 8];
        b[..n].copy_from_slice(&self.0[..n]);
        self.0 = &self.0[n..];
        u64::from_le_bytes(b)
    }
    fn leb(&mut self, signed: bool) -> i64 {
        let (mut v, mut shift) = (0i64, 0);
        loop {
            let b = self.u8();
            v |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                return if signed && b & 0x40 != 0 { v | -1 << shift } else { v };
            }
        }
    }
    fn string(&mut self) -> String {
        let n = self.0.iter().position(|&b| b == 0).unwrap();
        let s = String::from_utf8(self.0[..n].to_vec()).unwrap();
        self.0 = &self.0[n + 1..];
        s
    }
}

/// The file names and the sequences of a DWARF 4 `.debug_line` section with
/// one unit (DWARF 4, 6.2).
/// AArch64's advances count 4-byte instructions.
fn line_program(triple: &str, section: &[u8]) -> (Vec<String>, Vec<Vec<Row>>) {
    let mut c = Cursor(section);
    assert_eq!(c.uint(4) as usize, section.len() - 4, "one unit, its length");
    assert_eq!(c.uint(2), 4, "DWARF version");
    let header_length = c.uint(4) as usize;
    let program_at = section.len() - c.0.len() + header_length;
    let (min_inst, max_ops, default_is_stmt) = (c.u8(), c.u8(), c.u8());
    assert_eq!((min_inst, max_ops, default_is_stmt), (if triple.starts_with("aarch64") { 4 } else { 1 }, 1, 1));
    let min_inst = u64::from(min_inst);
    let (line_base, line_range, opcode_base) = (c.u8() as i8, c.u8(), c.u8());
    let lengths: Vec<u8> = (1..opcode_base).map(|_| c.u8()).collect();
    assert_eq!(c.u8(), 0, "no include directories");
    let mut files = Vec::new();
    loop {
        let name = c.string();
        if name.is_empty() {
            break;
        }
        assert_eq!((c.leb(false), c.leb(false), c.leb(false)), (0, 0, 0));
        files.push(name);
    }
    assert_eq!(section.len() - c.0.len(), program_at, "header_length");
    let mut sequences = Vec::new();
    let mut rows = Vec::new();
    let new = || Row { offset: 0, file: 1, line: 1, column: 0, prologue_end: false, end_sequence: false };
    let mut r = new();
    while !c.0.is_empty() {
        let op = c.u8();
        if op >= opcode_base {
            let adj = op - opcode_base;
            r.offset += min_inst * u64::from(adj / line_range);
            r.line += i64::from(line_base) + i64::from(adj % line_range);
            rows.push(r.clone());
            r.prologue_end = false;
            continue;
        }
        match op {
            0 => {
                let len = c.leb(false) as usize;
                match c.u8() {
                    1 => {
                        r.end_sequence = true;
                        rows.push(r.clone());
                        sequences.push(std::mem::take(&mut rows));
                        r = new();
                    }
                    2 => {
                        // (The address is the function's: a relocation.)
                        assert_eq!(len, 9);
                        c.uint(8);
                        r.offset = 0;
                    }
                    sub => panic!("extended opcode {sub}"),
                }
            }
            1 => {
                rows.push(r.clone());
                r.prologue_end = false;
            }
            2 => r.offset += min_inst * c.leb(false) as u64,
            3 => r.line += c.leb(true),
            4 => r.file = c.leb(false) as u64,
            5 => r.column = c.leb(false) as u64,
            8 => r.offset += min_inst * u64::from((255 - opcode_base) / line_range),
            10 => r.prologue_end = true,
            _ => panic!("opcode {op} (lengths {lengths:?})"),
        }
    }
    assert!(rows.is_empty(), "the last sequence ends");
    (files, sequences)
}

#[test]
fn the_object_has_a_line_program_with_the_rows_of_each_function() {
    for triple in TRIPLES {
        for level in [forge::OptLevel::O0, forge::OptLevel::O2] {
            let opts = forge::CompileOptions { triple: triple.to_string(), opt_level: level, verify: true, threads: 1, ..Default::default() };
            let bytes = forge::compile_module(module(true), &opts).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let section = |name: &str| obj.sections().find(|s| s.name().is_ok_and(|n| n == format!(".debug_{name}") || n == format!("__debug_{name}")));
            assert!(section("info").is_some() && section("abbrev").is_some() && section("str").is_some(), "{triple}");
            let (files, sequences) = line_program(triple, section("line").unwrap().data().unwrap());
            assert_eq!(files, ["lib.rs", "other.rs"], "{triple}");
            // `leaf` is a local function: inlined at O2, its code is gone.
            let inlined = level == forge::OptLevel::O2;
            let nfuncs = if inlined { 1 } else { 2 };
            // ELF: a sequence per function (its own section). Mach-O: the
            // functions of the text section share one.
            let macho = triple.ends_with("darwin");
            assert_eq!(sequences.len(), if macho { 1 } else { nfuncs }, "{triple} {level:?}");
            // The rows of each function: from its own row, the one before
            // the row that ends the prologue.
            let mut funcs = Vec::new();
            for seq in &sequences {
                let ctx = format!("{triple} {level:?}: {seq:#?}");
                let (end, rows) = seq.split_last().unwrap();
                assert!(end.end_sequence && rows.iter().all(|r| !r.end_sequence), "{ctx}");
                assert!(seq.is_sorted_by_key(|r| r.offset) && end.offset > 0, "{ctx}");
                assert!(rows[0].offset == 0, "{ctx}");
                let starts: Vec<usize> = (0..rows.len()).filter(|&i| rows.get(i + 1).is_some_and(|r| r.prologue_end)).collect();
                assert_eq!(starts[0], 0, "{ctx}");
                for (k, &i) in starts.iter().enumerate() {
                    funcs.push(rows[i..starts.get(k + 1).copied().unwrap_or(rows.len())].to_vec());
                }
            }
            assert_eq!(funcs.len(), nfuncs, "{triple} {level:?}");
            for rows in &funcs {
                let ctx = format!("{triple} {level:?}: {rows:#?}");
                // The function's own line, without a column, then its
                // code: the first row of it ends the prologue.
                let own = &rows[0];
                assert!(own.column == 0 && !own.prologue_end, "{ctx}");
                assert!([(1, 10), (2, 3)].contains(&(own.file, own.line)), "{ctx}");
                assert!(rows[1].prologue_end && rows.iter().filter(|r| r.prologue_end).count() == 1, "{ctx}");
                assert!(rows[1..].iter().all(|r| r.column != 0), "{ctx}");
            }
            let sequences = funcs;
            let work = sequences.iter().find(|s| s[0].file == 1).unwrap();
            let at: Vec<_> = work.iter().map(|r| (r.file as u32 - 1, r.line as u32, r.column as u32)).collect();
            assert!(in_order(&at, &WORK[..3]), "{triple} {level:?}: {at:?}");
            // The inlined body's lines are in the caller's sequence, with
            // their file.
            assert_eq!(in_order(&at, &LEAF), inlined, "{triple} {level:?}: {at:?}");
        }
    }
}

#[test]
fn nothing_is_written_without_debug_info() {
    for triple in TRIPLES {
        let opts = forge::CompileOptions { triple: triple.to_string(), verify: true, threads: 1, ..Default::default() };
        let bytes = forge::compile_module(module(false), &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(!obj.sections().any(|s| s.name().is_ok_and(|n| n.contains("debug_"))), "{triple}");
    }
}

#[test]
fn shrink_wrapped_function_keeps_valid_debug_line_and_identical_code() {
    let make = |debug: bool| {
        let loc = |line: u32| if debug { format!("  loc 0 {line} 5\n") } else { String::new() };
        let header = if debug {
            "debug \"forge\" \"unit\" \"/src\"\ndfile \"sw.rs\"\ndfunc @guarded \"m::guarded\" 0 10\n"
        } else {
            ""
        };
        let src = format!(
            "{header}decl @ext(i64, i64) -> i64 import\n\
             func @guarded(i64, i64, i64) -> i64 export {{\n\
             block0(a: i64, b: i64, c: i64):\n{}  brif c, block_body, block_ret\n\
             block_ret:\n{}  z = iconst.i64 0\n  return z\n\
             block_body:\n{}  r1 = call @ext(a, b)\n{}  r2 = call @ext(r1, a)\n{}  s = iadd r2, b\n  return s\n}}\n",
            loc(11),
            loc(12),
            loc(14),
            loc(15),
            loc(16),
        );
        forge::ir::parse::parse_module(&src).unwrap()
    };
    let (with, without) = (make(true), make(false));
    for triple in TRIPLES {
        let (a, b) = (compile(&with, triple), compile(&without, triple));
        assert_eq!(a[0].1.code, b[0].1.code, "{triple}: debug info changed shrink-wrapped code");
        let prologue_offset = match a[0].1.unwind {
            forge_codegen::UnwindInfo::CompactUnwindAt { prologue_offset, .. } => prologue_offset,
            // x86-64 ELF: the first row follows the prologue's `push rbp`.
            forge_codegen::UnwindInfo::DwarfCfi(ref cfi) if triple.starts_with("x86_64") && cfi[0] & 0xc0 == 0x40 => {
                u32::from(cfi[0] & 0x3f) - 1
            }
            ref u => panic!("{triple}: expected shrink-wrapping, got {u:?}"),
        };
        assert!(prologue_offset > 0, "{triple}: expected prologue_offset > 0");
        let opts = forge::CompileOptions { triple: triple.to_string(), opt_level: forge::OptLevel::O2, verify: true, threads: 1, ..Default::default() };
        let bytes = forge::compile_module(with.clone(), &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let line_sec = obj.sections().find(|s| s.name().is_ok_and(|n| n == ".debug_line" || n == "__debug_line")).unwrap();
        let (files, sequences) = line_program(triple, line_sec.data().unwrap());
        assert_eq!(files, ["sw.rs"], "{triple}");
        assert_eq!(sequences.len(), 1, "{triple}");
        assert!(sequences[0].is_sorted_by_key(|r| r.offset), "{triple}");
        if triple.contains("linux") {
            let eh = obj.section_by_name(".eh_frame").expect(".eh_frame").data().unwrap();
            let cie_len = u32::from_le_bytes(eh[0..4].try_into().unwrap()) as usize;
            let fde = &eh[4 + cie_len..];
            // To the prologue (AArch64), or past its `push rbp` (x86-64).
            let units = if triple.starts_with("aarch64") { prologue_offset / 4 } else { prologue_offset + 1 };
            assert!(units > 0 && units < 64, "{triple}: unexpected units {units}");
            assert_eq!(fde[17], 0x40 | units as u8, "{triple}: expected DW_CFA_advance_loc({units}), got {:#x}", fde[17]);
        }
    }
}

#[test]
fn debug_variables_emit_across_all_native_targets() {
    use forge::ir::{DebugTypeKind, DebugVar};

    let src = r#"
debug "forge" "vars" "/src"
dfile "vars.rs"
dfunc @leaf "vars::leaf" 0 1
dfunc @caller "vars::caller" 0 10
decl @ext(i64) -> i64 import

func @leaf(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  loc 0 2 5
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  c = iconst.i64 42
  store c, p1
  a = load.i64 p0
  b = load.i64 p1
  r = iadd a, b
  return r
}

func @caller(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 24 align 8
block0(v0: i64):
  loc 0 11 5
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  store v0, p1
  r0 = call @ext(v0)
  a = load.i64 p0
  b = load.i64 p1
  s = iadd a, b
  r = iadd s, r0
  return r
}
"#;
    let mut m = forge::ir::parse::parse_module(src).unwrap();
    let leaf = m.decls.func_by_name("leaf").unwrap();
    let caller = m.decls.func_by_name("caller").unwrap();
    m.decls.debug.as_mut().unwrap().vars = vec![
        DebugVar {
            func: leaf, name: "arg_x".into(), type_name: "i64".into(), type_size: 8,
            type_kind: DebugTypeKind::Signed, file: 0, line: 1, arg: true, slot: Some(0), offset: 0,
        },
        DebugVar {
            func: leaf, name: "local_k".into(), type_name: "i64".into(), type_size: 8,
            type_kind: DebugTypeKind::Signed, file: 0, line: 2, arg: false, slot: Some(1), offset: 0,
        },
        DebugVar {
            func: caller, name: "arg_y".into(), type_name: "u64".into(), type_size: 8,
            type_kind: DebugTypeKind::Unsigned, file: 0, line: 10, arg: true, slot: Some(0), offset: 0,
        },
        DebugVar {
            func: caller, name: "pair".into(), type_name: "vars::Pair".into(), type_size: 24,
            type_kind: DebugTypeKind::Composite, file: 0, line: 11, arg: false, slot: Some(1), offset: 0,
        },
    ];

    let has_dwarfdump = std::process::Command::new("dwarfdump").arg("--version").output().is_ok_and(|o| o.status.success());
    for triple in TRIPLES {
        let opts = forge::CompileOptions { triple: triple.to_string(), opt_level: forge::OptLevel::O0, verify: true, threads: 1, ..Default::default() };
        let bytes = forge::compile_module(m.clone(), &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let strtab = obj
            .sections()
            .find(|s| s.name().is_ok_and(|n| n == ".debug_str" || n == "__debug_str"))
            .unwrap()
            .data()
            .unwrap();
        for want in [b"arg_x\0".as_slice(), b"local_k\0", b"arg_y\0", b"pair\0", b"vars::Pair\0"] {
            assert!(strtab.windows(want.len()).any(|w| w == want), "{triple}: missing {:?}", String::from_utf8_lossy(want));
        }
        if has_dwarfdump {
            let p = std::env::temp_dir().join(format!("forge_dbg_vars_{triple}_{}.o", std::process::id()));
            std::fs::write(&p, &bytes).unwrap();
            let out = std::process::Command::new("dwarfdump").args(["--verify"]).arg(&p).output().unwrap();
            let _ = std::fs::remove_file(&p);
            assert!(
                out.status.success(),
                "{triple}: dwarfdump --verify failed:\n{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    for triple in ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"] {
        let parsed = forge::Triple::parse(triple).unwrap();
        let isa: Box<dyn forge::TargetIsa> = if triple.starts_with("x86_64") {
            Box::new(forge_x86_64::X64Isa::new(parsed.clone()))
        } else {
            Box::new(forge_aarch64::Aarch64Isa::new(parsed.clone()))
        };
        let (funcs, _) = forge::compile_functions(&*isa, &m, 1).unwrap();
        let bytes = forge_object::write_object(&parsed, &m.decls, &funcs, &forge_object::ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let debug_s: Vec<&[u8]> = obj
            .sections()
            .filter(|s| s.name() == Ok(".debug$S"))
            .map(|s| s.data().unwrap())
            .collect();
        for want in [b"arg_x\0".as_slice(), b"local_k\0", b"arg_y\0", b"pair\0"] {
            assert!(
                debug_s.iter().any(|sec| sec.windows(want.len()).any(|w| w == want)),
                "{triple}: missing {:?} in .debug$S",
                String::from_utf8_lossy(want)
            );
        }
        let debug_t = obj.section_by_name(".debug$T").unwrap().data().unwrap();
        assert!(debug_t.windows(b"vars::Pair\0".len()).any(|w| w == b"vars::Pair\0"), "{triple}: missing LF_STRUCTURE in .debug$T");
        if let Ok(readobj) = std::env::var("FORGE_LLVM_READOBJ") {
            let p = std::env::temp_dir().join(format!("forge_dbg_vars_{triple}_{}.obj", std::process::id()));
            std::fs::write(&p, &bytes).unwrap();
            let out = std::process::Command::new(readobj).args(["--codeview"]).arg(&p).output().unwrap();
            let _ = std::fs::remove_file(&p);
            assert!(
                out.status.success(),
                "{triple}: llvm-readobj --codeview failed:\n{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            for needle in ["S_LOCAL", "S_DEFRANGE_REGISTER_REL", "VarName: arg_x", "VarName: local_k", "VarName: arg_y", "VarName: pair", "LF_STRUCTURE", "Name: vars::Pair", "ForwardReference (0x80)"] {
                assert!(stdout.contains(needle), "{triple}: llvm-readobj missing `{needle}`:\n{stdout}");
            }
        }
    }
}

#[test]
fn prologue_end_lands_after_argument_spills() {
    use forge::ir::{DebugTypeKind, DebugVar};

    // Mirrors rustc_codegen_forge: prelude argument spills into debug stack slots
    // carry loc == 0, followed by the first body statement with a non-zero loc.
    let src = r#"
debug "forge" "entry_bp" "/src"
dfile "entry.rs"
dfunc @small_leaf "small_leaf" 0 1

func @small_leaf(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64, v1: i64):
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  store v1, p1
  loc 0 2 5
  a = load.i64 p0
  b = load.i64 p1
  r = iadd a, b
  return r
}
"#;
    let mut m = forge::ir::parse::parse_module(src).unwrap();
    let f = m.decls.func_by_name("small_leaf").unwrap();
    m.decls.debug.as_mut().unwrap().vars = vec![
        DebugVar {
            func: f, name: "a".into(), type_name: "i64".into(), type_size: 8,
            type_kind: DebugTypeKind::Signed, file: 0, line: 1, arg: true, slot: Some(0), offset: 0,
        },
        DebugVar {
            func: f, name: "b".into(), type_name: "i64".into(), type_size: 8,
            type_kind: DebugTypeKind::Signed, file: 0, line: 1, arg: true, slot: Some(1), offset: 0,
        },
    ];

    for triple in TRIPLES {
        let opts = forge::CompileOptions { triple: triple.to_string(), opt_level: forge::OptLevel::O0, verify: true, threads: 1, ..Default::default() };
        let bytes = forge::compile_module(m.clone(), &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let line_sec = obj.sections().find(|s| s.name().is_ok_and(|n| n == ".debug_line" || n == "__debug_line")).unwrap();
        let (_, sequences) = line_program(triple, line_sec.data().unwrap());
        assert_eq!(sequences.len(), 1, "{triple}");
        let rows = &sequences[0];
        assert!(rows.len() >= 3, "{triple}: {rows:#?}");
        assert_eq!((rows[0].offset, rows[0].line, rows[0].prologue_end), (0, 1, false), "{triple}: {rows:#?}");
        assert_eq!((rows[1].line, rows[1].prologue_end), (2, true), "{triple}: {rows:#?}");
        // The prologue and two 64-bit argument stores: 12 bytes, or 10 where the red zone needs no `sub rsp`.
        assert!(
            rows[1].offset >= 10,
            "{triple}: prologue_end at offset {} is before argument spills finished ({rows:#?})",
            rows[1].offset
        );
    }
}

#[test]
fn win64_msvc_cleanup_funclet_clamps_defrange_to_parent_body() {
    use forge::ir::{DebugTypeKind, DebugVar};

    let src = r#"
unwind
debug "forge" "drop_fn" "D:\\src"
dfile "drop.rs"
dfunc @with_drop "drop_fn::with_drop" 0 1
decl @thrower(i64) -> i64 import
decl @note(i64) import nounwind
decl @_Unwind_Resume(ptr) import cold

func @with_drop(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  loc 0 2 5
  v1 = load.i64 p0
  v2 = call @thrower(v1)
  invoke block1, unwind block2
block1:
  loc 0 3 5
  v3 = load.i64 p0
  v4 = iadd v2, v3
  return v4
block2: cold
  loc 0 4 5
  v5 = landingpad
  v6 = load.i64 p0
  call @note(v6)
  call @_Unwind_Resume(v5)
  trap 1
}
"#;
    let mut m = forge::ir::parse::parse_module(src).unwrap();
    let f = m.decls.func_by_name("with_drop").unwrap();
    m.decls.debug.as_mut().unwrap().vars = vec![DebugVar {
        func: f,
        name: "arg".into(),
        type_name: "i64".into(),
        type_size: 8,
        type_kind: DebugTypeKind::Signed,
        file: 0,
        line: 1,
        arg: true,
        slot: Some(0),
        offset: 0,
    }];
    forge::ir::verify::verify_module(&m).unwrap();

    let triple = forge::Triple::parse("x86_64-pc-windows-msvc").unwrap();
    let isa = forge_x86_64::X64Isa::new(triple.clone());
    let (funcs, _) = forge::compile_functions(&isa, &m, 1).unwrap();
    let (_, cf) = &funcs[0];
    let forge_codegen::UnwindInfo::WindowsX64 { code_len: parent_len, ref ranges, cxx: Some(_), .. } = cf.unwind else {
        panic!("expected Win64 C++ EH unwind info with funclets, got {:?}", cf.unwind);
    };
    assert!(!ranges.is_empty(), "expected cleanup funclet ranges");
    assert!(parent_len > 0 && parent_len < cf.code.len() as u32, "parent_len={parent_len}, total={}", cf.code.len());

    let bytes = forge_object::write_object(&triple, &m.decls, &funcs, &forge_object::ObjectOptions::default()).unwrap();
    let obj = object::File::parse(&*bytes).unwrap();
    let debug_s: Vec<&[u8]> = obj
        .sections()
        .filter(|s| s.name() == Ok(".debug$S"))
        .map(|s| s.data().unwrap())
        .collect();
    // Inspect the function's `.debug$S` (the second `.debug$S` after the module header).
    let data = debug_s.iter().find(|s| s.windows(b"arg\0".len()).any(|w| w == b"arg\0")).unwrap();
    let mut off = 4usize; // CV_SIGNATURE_C13
    let mut found_proc_len = None;
    let mut found_defrange_len = None;
    while off + 8 <= data.len() {
        let kind = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let len = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()) as usize;
        let sub = &data[off + 8..off + 8 + len];
        if kind == 0xf1 {
            let mut at = 0usize;
            while at + 4 <= sub.len() {
                let rlen = u16::from_le_bytes([sub[at], sub[at + 1]]) as usize;
                let rkind = u16::from_le_bytes([sub[at + 2], sub[at + 3]]);
                let rbody = &sub[at + 4..at + 2 + rlen];
                if rkind == 0x1147 {
                    found_proc_len = Some(u32::from_le_bytes(rbody[12..16].try_into().unwrap()));
                } else if rkind == 0x1145 {
                    found_defrange_len = Some(u16::from_le_bytes(rbody[14..16].try_into().unwrap()) as u32);
                }
                at += 2 + rlen;
            }
        }
        off += 8 + len.next_multiple_of(4);
    }
    assert_eq!(found_proc_len, Some(cf.code.len() as u32), "S_GPROC32_ID must cover full code");
    assert_eq!(
        found_defrange_len,
        Some(parent_len),
        "S_DEFRANGE_REGISTER_REL must be clamped to parent body length {parent_len}, not total {}",
        cf.code.len()
    );
}

#[test]
fn line_tables_only_emits_compact_dwarf_and_deduplicates_debug_str() {
    let mut m_full = module(true);
    let mut m_lt = module(true);
    m_lt.decls.debug.as_mut().unwrap().level = forge::ir::DebugLevel::LineTablesOnly;
    // Duplicate function name across two entries to test `.debug_str` dedup.
    let work_id = m_lt.decls.func_by_name("work").unwrap();
    let leaf_id = m_lt.decls.func_by_name("leaf").unwrap();
    for m in [&mut m_full, &mut m_lt] {
        let dbg = m.decls.debug.as_mut().unwrap();
        for df in &mut dbg.funcs {
            if df.func == work_id || df.func == leaf_id {
                df.name = "shared::generic::helper".into();
            }
        }
    }

    let dwarfdump = [
        "llvm-dwarfdump",
        "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/llvm-dwarfdump",
        "dwarfdump",
    ]
    .into_iter()
    .find(|bin| std::process::Command::new(bin).arg("--version").output().is_ok_and(|o| o.status.success()));

    for triple in TRIPLES {
        let opts = forge::CompileOptions { triple: triple.to_string(), opt_level: forge::OptLevel::O0, verify: true, threads: 1, ..Default::default() };
        let lt_bytes = forge::compile_module(m_lt.clone(), &opts).unwrap();
        let full_bytes = forge::compile_module(m_full.clone(), &opts).unwrap();

        let lt_obj = object::File::parse(&*lt_bytes).unwrap();
        let full_obj = object::File::parse(&*full_bytes).unwrap();
        let sec = |obj: &object::File<'_>, name: &str| -> Vec<u8> {
            obj.sections()
                .find(|s| s.name().is_ok_and(|n| n == format!(".debug_{name}") || n == format!("__debug_{name}")))
                .unwrap()
                .data()
                .unwrap()
                .to_vec()
        };

        let lt_abbrev = sec(&lt_obj, "abbrev");
        let lt_info = sec(&lt_obj, "info");
        let lt_str = sec(&lt_obj, "str");
        let full_abbrev = sec(&full_obj, "abbrev");
        let full_info = sec(&full_obj, "info");
        let full_str = sec(&full_obj, "str");

        // LineTablesOnly omits DW_AT_linkage_name (0x6e) and decl_file/line; Full keeps them.
        assert!(!lt_abbrev.windows(2).any(|w| w == [0x6e, 0x0e]), "{triple}: unexpected DW_AT_linkage_name");
        assert!(full_abbrev.windows(2).any(|w| w == [0x6e, 0x0e]), "{triple}: missing DW_AT_linkage_name");
        // Shared def path appears once in `.debug_str` / `__debug_str`.
        let needle = b"shared::generic::helper\0";
        assert_eq!(lt_str.windows(needle.len()).filter(|w| *w == needle).count(), 1, "{triple}");
        assert!(lt_info.len() < full_info.len(), "{triple}: lt={} full={}", lt_info.len(), full_info.len());
        assert!(lt_str.len() < full_str.len(), "{triple}: lt_str={} full_str={}", lt_str.len(), full_str.len());

        if let Some(bin) = dwarfdump {
            for (tag, bytes) in [("lt", &lt_bytes), ("full", &full_bytes)] {
                let p = std::env::temp_dir().join(format!("forge_lt_{triple}_{tag}_{}.o", std::process::id()));
                std::fs::write(&p, bytes).unwrap();
                let out = std::process::Command::new(bin).args(["--verify"]).arg(&p).output().unwrap();
                let _ = std::fs::remove_file(&p);
                assert!(
                    out.status.success(),
                    "{triple} {tag}: {bin} --verify failed:\n{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }
}
