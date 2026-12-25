//! Leaf frames, narrow bit scans and loop entries on x86-64.

use forge_codegen::{CompiledFunction, FramePointers, TargetIsa, Triple, UnwindInfo};

const LINUX: &str = "x86_64-unknown-linux-gnu";
const DARWIN: &str = "x86_64-apple-darwin";
const WINDOWS: &str = "x86_64-pc-windows-msvc";

fn compile(ir: &str, triple: &str) -> CompiledFunction {
    compile_named(ir, triple, None)
}

/// Compiles function `name` of `ir` (the first one if `None`).
fn compile_named(ir: &str, triple: &str, name: Option<&str>) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().find(|&(id, _)| name.is_none_or(|n| module.decls.func(id).name == n)).unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

fn count(code: &[u8], bytes: &[u8]) -> usize {
    code.windows(bytes.len()).filter(|w| *w == bytes).count()
}

#[test]
fn keep_a_final_one_byte_return_after_a_loop_unless_optimizing_for_size() {
    // The early exit precedes the loop. Sharing its ret makes a loop
    // exit jump backwards across any padding inserted at the header.
    let ir = r#"
func @sum(i64, i64) -> i64 export {
block0(n: i64, v: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  brif n, block2(n, v), block1
block1:
  return zero
block2(i: i64, a: i64):
  m = isub i, one
  x = iadd a, i
  brif m, block3, block5
block3:
  bit = band i, one
  brif bit, block2(m, x), block4
block4:
  y = iadd x, v
  jump block2(m, y)
block5:
  return x
}
"#;
    let compile_in_order = |src: &str| {
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut f = f.clone();
        f.emit_order = f.layout.clone();
        let isa = forge_x86_64::isa(Triple::parse(LINUX).unwrap());
        isa.compile_function(&m.decls, &f, &mut Default::default()).unwrap().code
    };
    let code = compile_in_order(ir);
    assert_eq!(code.last(), Some(&0xc3));
    assert_eq!(count(&code, &[0xc3]), 2);
    for mode in ["s", "z"] {
        let sized = compile_in_order(&ir.replace("export {", &format!("export {{\n  opt_size {mode}")));
        assert_eq!(count(&sized, &[0xc3]), 1);
    }
}

#[test]
fn size_policy_skips_optional_function_and_loop_padding() {
    let ir = leaf_loop(4, None);
    let speed = compile(&ir, LINUX);
    for policy in ["s", "z"] {
        let sized = compile(&ir.replace("export {\n", &format!("export {{\n  opt_size {policy}\n")), LINUX);
        assert_eq!(sized.align, 1);
        assert!(sized.code.len() <= speed.code.len());
    }
    assert!(speed.align >= 16);
}

/// Cold functions skip optional fetch padding only where their cold text is
/// link-isolated from hot text (Mach-O `__text_cold`, COFF `.text$z`): ELF
/// linkers interleave `.text.unlikely.*` with hot `.text`, so on ELF cold
/// placement must not change one byte. `noreturn` (`-> !`) functions keep
/// padding on every format (diverging functions commonly host hot
/// worker/event loops); a measured hot PGO entry count overrides a static
/// `cold` hint, and without a layout only a `cold` declaration ever skips.
#[test]
fn cold_fetch_padding_matrix_is_gated_by_object_format() {
    let compile_pgo = |ir: &str, triple: &str, pgo: Option<u64>| -> CompiledFunction {
        let mut module = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&module).unwrap();
        let id = module.decls.func_by_name("exits").unwrap();
        let body = module.bodies[id.index()].as_mut().unwrap();
        body.pgo_entry_count = pgo;
        let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
        isa.compile_function(&module.decls, body, &mut Default::default()).unwrap()
    };
    let hot_ir = leaf_loop(4, None);
    let cold_ir = hot_ir.replace("export {\n", "export cold {\n");
    // A diverging (`-> !`) function with a loop ending in `trap`.
    let noreturn_ir = r#"
func @exits(i64, i64) export noreturn {
block0(n: i64, x: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, x)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  a = iadd acc, i
  next = iadd i, one
  jump block1(next, a)
block3:
  trap 1
}
"#;
    for triple in [LINUX, DARWIN, WINDOWS] {
        let isolated = triple != LINUX;
        let hot = compile_pgo(&hot_ir, triple, None);
        assert!(hot.align >= 16, "{triple}");
        let cold = compile_pgo(&cold_ir, triple, None);
        if isolated {
            assert_eq!(cold.align, 4, "{triple}");
            assert!(cold.code.len() < hot.code.len(), "{triple}: cold loop got padding");
        } else {
            // Padding must match hot code exactly (a cold caller also drops
            // its GOT tail call for an imported callee, but that is
            // pre-existing main behavior, not this gate).
            assert_eq!(cold.align, hot.align, "{triple}: ELF cold placement lost fetch padding");
        }
        // `-> !` functions keep their fetch padding on every format.
        assert!(compile_pgo(noreturn_ir, triple, None).align >= 16, "{triple}");
        // Without a `cold` declaration a measured zero entry count alone must
        // not shrink a function: without a layout it stays in hot text.
        assert!(compile_pgo(&hot_ir, triple, Some(0)).align >= 16, "{triple}");
        // A measured hot entry count overrides the static cold hint.
        assert!(compile_pgo(&cold_ir, triple, Some(1000)).align >= 16, "{triple}");
        assert!(compile_pgo(noreturn_ir, triple, Some(1000)).align >= 16, "{triple}");
        // A measured zero count on a `cold` declaration skips padding only
        // where cold text is link-isolated.
        let cold_zero = compile_pgo(&cold_ir, triple, Some(0));
        if isolated {
            assert_eq!(cold_zero.align, 4, "{triple}");
        } else {
            assert!(cold_zero.align >= 16, "{triple}");
        }
    }
}

/// COFF weak cold functions keep fetch padding: they use per-symbol
/// `.text$<name>` COMDAT subsections that linkers merge into `.text` in name
/// order, not the isolated `.text$z` cold section.
#[test]
fn coff_weak_cold_keeps_fetch_padding() {
    // COFF places weak definitions in per-symbol `.text$<name>` COMDAT
    // subsections that linkers merge into `.text` in name order, not in the
    // isolated `.text$z` cold section; they must keep padding so shrinking
    // one cannot shift neighboring hot sections.
    let hot_ir = leaf_loop(4, None);
    let cold_ir = hot_ir.replace("export {\n", "export cold {\n");
    let weak_ir = hot_ir.replace("export {\n", "weak cold {\n");
    assert_eq!(compile(&cold_ir, WINDOWS).align, 4);
    let weak = compile(&weak_ir, WINDOWS);
    assert!(weak.align >= 16, "COFF weak cold lost fetch padding: {}", weak.align);
    // Mach-O keeps weak cold functions in the shared `__text_cold`.
    assert_eq!(compile(&weak_ir, DARWIN).align, 4);
}

/// On ELF, cold placement must not change generated code at all (for a
/// function without an imported callee whose GOT call selection is
/// pre-existing cold behavior): rust-lld interleaves `.text.unlikely.*`
/// with hot `.text`, so any size or alignment difference shifts hot code.
#[test]
fn elf_cold_declaration_matches_hot_code_bytes() {
    let hot_ir = r#"
func @exits(i64, i64) -> i64 export {
block0(n: i64, x: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, x)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  a = iadd acc, i
  next = iadd i, one
  jump block1(next, a)
block3:
  return acc
}
"#;
    let hot = compile(hot_ir, LINUX);
    let cold = compile(&hot_ir.replace("export {", "export cold {"), LINUX);
    assert_eq!((cold.align, cold.code.as_slice()), (hot.align, hot.code.as_slice()));
}

/// `n` values live around a loop that calls nothing, besides the counter
/// and the bound, then three ways out: a tail call and two returns. With a
/// `slot` of that many bytes, stored to on entry and read on the way out.
/// Seven values take callee-saved registers, fifteen or more many spills.
fn leaf_loop(n: usize, slot: Option<u32>) -> String {
    let mut s = String::from("decl @g(i64) -> i64 import\nfunc @exits(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {\n");
    if let Some(size) = slot {
        s += &format!("  ss0 = slot {size} align 8\n");
    }
    s += "block0(n: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64):\n";
    if slot.is_some() {
        s += "  buf = stack_addr ss0\n  store n, buf\n";
    }
    let init: Vec<String> = (1..=n).map(|k| if k % 8 == 0 { "n".to_string() } else { format!("a{}", k % 8) }).collect();
    s += &format!("  z = iconst.i64 0\n  jump block1(z, {})\n", init.join(", "));
    let params: Vec<String> = (1..=n).map(|k| format!("s{k}: i64")).collect();
    s += &format!("block1(i: i64, {}):\n", params.join(", "));
    for k in 1..=n {
        let op = if k % 2 == 1 { "iadd" } else { "bxor" };
        s += &format!("  t{k} = {op} s{k}, s{}\n", k % n + 1);
    }
    let next: Vec<String> = (1..=n).map(|k| format!("t{k}")).collect();
    s += &format!("  one = iconst.i64 1\n  i1 = iadd i, one\n  c = icmp ult i1, n\n  brif c, block1(i1, {}), block2\n", next.join(", "));
    s += "block2:\n  r1 = iadd s1, s2\n";
    for k in 3..=n {
        s += &format!("  r{} = iadd r{}, s{k}\n", k - 1, k - 2);
    }
    let mut last = format!("r{}", n - 1);
    if slot.is_some() {
        s += &format!("  ld = load.i64 buf\n  rl = iadd {last}, ld\n");
        last = "rl".into();
    }
    s += &format!(
        "  k = iconst.i64 7\n  c2 = icmp ult {last}, k\n  brif c2, block3, block4\nblock3:\n  t = call @g(r2)\n  return t\nblock4:\n  c3 = icmp ult {last}, n\n  brif c3, block5, block6\nblock5:\n  return r1\nblock6:\n  return {last}\n}}\n"
    );
    s
}

/// The DWARF call frame instructions in `cfi`, as `(opcode, operands)`;
/// `DW_CFA_advance_loc` and `DW_CFA_offset` keep their low bits in the
/// opcode.
fn cfi_ops(cfi: &[u8]) -> Vec<(u8, Vec<u64>)> {
    let mut ops = Vec::new();
    let mut k = 0;
    let uleb = |k: &mut usize| {
        let (mut v, mut shift) = (0u64, 0);
        loop {
            let b = cfi[*k];
            *k += 1;
            v |= u64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                return v;
            }
        }
    };
    while k < cfi.len() {
        let op = cfi[k];
        k += 1;
        let args = match op {
            0x00 | 0x0a | 0x0b => vec![],                      // nop, remember_state, restore_state
            0x40..=0x7f | 0xc0..=0xff => vec![],               // DW_CFA_advance_loc, DW_CFA_restore
            0x02 => {
                k += 1;
                vec![u64::from(cfi[k - 1])]
            }
            0x03 => {
                k += 2;
                vec![u64::from(u16::from_le_bytes([cfi[k - 2], cfi[k - 1]]))]
            }
            0x04 => {
                k += 4;
                vec![u64::from(u32::from_le_bytes(cfi[k - 4..k].try_into().unwrap()))]
            }
            0x0e | 0x0d => vec![uleb(&mut k)],                 // def_cfa_offset, def_cfa_register
            0x0c => vec![uleb(&mut k), uleb(&mut k)],          // def_cfa
            0x80..=0xbf => vec![uleb(&mut k)],                 // DW_CFA_offset
            0x10 => {
                // DW_CFA_expression: the register, then the expression's length.
                let (reg, len) = (uleb(&mut k), uleb(&mut k));
                k += len as usize;
                vec![reg, len]
            }
            _ => panic!("unexpected CFA opcode {op:#x} in {cfi:02x?}"),
        };
        ops.push((op, args));
    }
    ops
}

#[test]
fn elf_leaf_saves_registers_without_a_frame_record() {
    let cf = compile(&leaf_loop(7, None), LINUX);
    let code = &cf.code;
    // push rbx, or push r12..r15: no push rbp, no mov rbp, rsp.
    assert!(code[0] == 0x53 || (code[0] == 0x41 && (0x54..=0x57).contains(&code[1])), "{code:02x?}");
    assert_eq!(count(code, &[0x48, 0x89, 0xe5]), 0, "mov rbp, rsp: {code:02x?}");
    let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("expected DWARF CFI, got {:?}", cf.unwind) };
    let ops = cfi_ops(cfi);
    // The CFA stays rsp + n, one step of 8 per push, each push saving
    // its register at the new CFA - n.
    assert!(ops.iter().all(|(op, _)| !matches!(op, 0x0c | 0x0d)), "{ops:?}");
    let offs: Vec<u64> = ops.iter().filter(|(op, _)| *op == 0x0e).map(|(_, a)| a[0]).collect();
    let saves: Vec<u64> = ops.iter().filter(|(op, _)| op & 0xc0 == 0x80).map(|(_, a)| a[0] * 8).collect();
    assert!(saves.len() >= 2, "{ops:?}");
    assert_eq!(saves, (0..saves.len() as u64).map(|k| 16 + 8 * k).collect::<Vec<_>>(), "{ops:?}");
    assert_eq!(offs[..saves.len()], saves[..], "{ops:?}");
}

#[test]
fn darwin_leaf_keeps_its_frame_record() {
    let cf = compile(&leaf_loop(7, None), "x86_64-apple-darwin");
    assert_eq!(cf.code[0], 0x55, "push rbp: {:02x?}", cf.code);
    assert!(matches!(cf.unwind, UnwindInfo::CompactUnwind(_) | UnwindInfo::CompactUnwindAt { .. }), "{:?}", cf.unwind);
}

/// Compiles the first function of `ir` for x86-64 Linux under the
/// frame-pointer policy `fp`.
fn compile_fp(ir: &str, fp: FramePointers) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa_with_options(Triple::parse(LINUX).unwrap(), Default::default(), fp);
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// The CFA offsets of the prologue (`DW_CFA_def_cfa_offset`, in order) and
/// the number of registers it saves.
fn prologue_cfa(cf: &CompiledFunction) -> (Vec<u64>, usize) {
    let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("expected DWARF CFI, got {:?}", cf.unwind) };
    let ops = cfi_ops(cfi);
    assert!(ops.iter().all(|(op, _)| !matches!(op, 0x0c | 0x0d)), "CFA from rsp: {ops:?}");
    let mut offs = Vec::new();
    for (op, a) in &ops {
        match op {
            0x0e if offs.last().is_none_or(|&l| a[0] > l) => offs.push(a[0]),
            0x0e | 0x0a => break,
            _ => {}
        }
    }
    (offs, ops.iter().filter(|(op, _)| op & 0xc0 == 0x80).count())
}

/// Two calls, `n` live across the first and `x` across the second.
const FIB: &str = r#"
func @fib(i64) -> i64 export {
block0(n: i64):
  two = iconst.i64 2
  c = icmp ult n, two
  brif c, block1, block2
block1:
  return n
block2:
  one = iconst.i64 1
  a = isub n, one
  x = call @fib(a)
  b = isub n, two
  y = call @fib(b)
  s = iadd x, y
  return s
}
"#;

/// `a` live across the call (one callee-saved register), or nothing.
const ONE_CALL: &str = r#"
decl @g(i64) -> i64 import
func @f(i64) -> i64 export {
block0(a: i64):
  r = call @g(a)
  s = iadd r, a
  return s
}
"#;

const NO_LIVE_CALL: &str = r#"
decl @g(i64) -> i64 import
func @f(i64) -> i64 export {
block0(a: i64):
  r = call @g(a)
  k = iconst.i64 3
  s = iadd r, k
  return s
}
"#;

#[test]
fn may_omit_frame_pointers_drop_the_record_of_functions_with_calls() {
    // rustc's policy on x86-64 Linux: no `push rbp; mov rbp, rsp`, the CFA
    // stays rsp-based, and rsp is 16-byte aligned at each call (the full
    // CFA offset a multiple of 16: the CFA is 16-byte aligned).
    for (ir, saves, full) in [(FIB, 2, 32), (ONE_CALL, 1, 16), (NO_LIVE_CALL, 0, 16)] {
        let cf = compile_fp(ir, FramePointers::MayOmit);
        let code = &cf.code;
        assert_eq!(count(code, &[0x48, 0x89, 0xe5]), 0, "mov rbp, rsp: {code:02x?}");
        assert_ne!(code[0], 0x55, "push rbp: {code:02x?}");
        let (offs, saved) = prologue_cfa(&cf);
        assert_eq!(saved, saves, "{ir}{offs:?} {code:02x?}");
        assert_eq!(offs.last().copied(), Some(full), "{ir}{offs:?} {code:02x?}");
        // One 8-byte slot is a `push rax`, never `sub rsp, 8`.
        assert_eq!(count(code, &[0x48, 0x83, 0xec, 0x08]), 0, "sub rsp, 8: {code:02x?}");
        if (8 + 8 * saves) % 16 != 0 {
            assert_eq!(offs.len(), saves + 1, "{offs:?}");
            assert!(code.contains(&0x50), "push rax: {code:02x?}");
        } else {
            assert_eq!(offs.len(), saves, "{offs:?}");
        }
    }
}

#[test]
fn single_slot_supplies_call_alignment() {
    let ir = r#"
decl @use(i64) import
func @slot(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  store x, p
  call @use(p)
  r = load.i64 p
  return r
}
"#;
    let cf = compile_fp(ir, FramePointers::MayOmit);
    // The return address and the slot already make a 16-byte frame.
    assert_eq!(prologue_cfa(&cf), (vec![16], 0));
    assert_eq!(cf.code[0], 0x50); // push rax
}

/// The registers (by encoding) that `code` starts by pushing.
fn pushes(code: &[u8]) -> Vec<u8> {
    let mut regs = Vec::new();
    let mut pc = 0;
    loop {
        match code[pc..] {
            [0x41, b @ 0x50..=0x57, ..] => (regs.push(b - 0x50 + 8), pc += 2),
            [b @ 0x50..=0x57, ..] => (regs.push(b - 0x50), pc += 1),
            _ => return regs,
        };
    }
}

#[test]
fn frame_pointer_policies_follow_rustc() {
    // Non-leaf (the default, and Darwin's policy): the record in functions
    // with calls only. Always: in leaves too.
    for (ir, fp, record) in [
        (FIB, FramePointers::NonLeaf, true),
        (FIB, FramePointers::Always, true),
        (FIB, FramePointers::MayOmit, false),
        (leaf_loop(7, None).as_str(), FramePointers::NonLeaf, false),
        (leaf_loop(7, None).as_str(), FramePointers::MayOmit, false),
        (leaf_loop(7, None).as_str(), FramePointers::Always, true),
    ] {
        let code = compile_fp(ir, fp).code;
        assert_eq!(count(&code, &[0x48, 0x89, 0xe5]) == 1, record, "{fp:?} mov rbp, rsp: {code:02x?}\n{ir}");
    }
    // A leaf whose loop spills may hold a value in rbp only where nothing
    // follows frame pointers. Non-leaf promises them to stack walkers: a leaf
    // without a record leaves its caller's rbp alone.
    for n in 8..=14 {
        for slot in [None, Some(256)] {
            let ir = leaf_loop(n, slot);
            // rbp saved to hold a value: by a push and in the CFI, no record.
            let saves_rbp = |fp| {
                let cf = compile_fp(&ir, fp);
                let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("{:?}", cf.unwind) };
                let cfi_saves = cfi_rows(cfi).iter().any(|row| row.2.iter().any(|&(r, _)| r == 6));
                assert_eq!(cfi_saves, pushes(&cf.code).contains(&5), "{fp:?}: {:02x?}", cf.code);
                cfi_saves && count(&cf.code, &[0x48, 0x89, 0xe5]) == 0
            };
            assert!(!saves_rbp(FramePointers::NonLeaf), "{n} values, slot {slot:?}");
            if n >= 12 {
                assert!(saves_rbp(FramePointers::MayOmit), "{n} values, slot {slot:?}");
            }
        }
    }
}

/// A loop without calls that spills and, after it, a cold path with a call.
/// rbp holds a value of the loop: the CFI must give its save to unwinders
/// that start in the callee, and rsp must be 16-byte aligned at the call.
#[test]
fn a_spilling_loop_next_to_a_cold_call_saves_rbp_and_aligns_the_call() {
    for n in 12..=17 {
        for slot in [None, Some(8), Some(256)] {
            let ir = leaf_loop(n, slot)
                .replace("block3:\n  t = call @g(r2)\n  return t\n", "block3: cold\n  t = call @g(r2)\n  u = iadd t, r1\n  return u\n");
            assert!(ir.contains("cold"), "{ir}");
            let cf = compile_fp(&ir, FramePointers::MayOmit);
            let code = &cf.code;
            let what = format!("{n} values, slot {slot:?}: {code:02x?}");
            assert_eq!(count(code, &[0x48, 0x89, 0xe5]), 0, "mov rbp, rsp: {what}");
            let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("{:?}", cf.unwind) };
            let rows = cfi_rows(cfi);
            assert!(rows.iter().all(|r| r.3 == 7), "CFA from rsp: {rows:?} {what}");
            let full = rows.iter().map(|r| r.1).max().unwrap();
            // `call g` or `call [rip + g@GOTPCREL]`, in the frame.
            let calls: Vec<u32> = cf
                .relocs
                .iter()
                .filter_map(|r| match code[..r.offset as usize] {
                    [.., 0xff, 0x15] => Some(r.offset - 2),
                    [.., 0xe8] => Some(r.offset - 1),
                    _ => None,
                })
                .collect();
            assert_eq!(calls.len(), 1, "{what}");
            let at = rows.iter().rev().find(|r| r.0 <= calls[0]).unwrap();
            assert_eq!((at.1, at.1 % 16), (full, 0), "rsp at the call: {rows:?} {what}");
            // `push rbp` is the k-th push: it writes at CFA - 8 * (k + 2),
            // below the return address, where the CFI must find it.
            let push = pushes(code).iter().position(|&r| r == 5).unwrap_or_else(|| panic!("push rbp: {what}"));
            let saved = at.2.iter().find(|&&(r, _)| r == 6).unwrap_or_else(|| panic!("rbp is saved: {rows:?} {what}"));
            assert_eq!(saved.1, 8 * (push as u64 + 2), "{rows:?} {what}");
        }
    }
}

/// Six arguments live across a call, in straight-line code.
const SIX_ACROSS_A_CALL: &str = r#"
decl @g(i64) -> i64 import
func @six(i64, i64, i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64):
  r = call @g(a)
  s1 = iadd r, a
  s2 = bxor s1, b
  s3 = iadd s2, c
  s4 = bxor s3, d
  s5 = iadd s4, e
  s6 = bxor s5, f
  return s6
}
"#;

#[test]
fn rbp_gpr_holds_a_value_in_a_function_without_loops() {
    let compile_rbp = |on: bool| {
        let module = forge_ir::parse::parse_module(SIX_ACROSS_A_CALL).unwrap();
        let (_, body) = module.defined_funcs().next().unwrap();
        let isa = forge_x86_64::X64Isa::new(Triple::parse(LINUX).unwrap()).with_frame_pointers(FramePointers::MayOmit).with_rbp_gpr(on);
        isa.compile_function(&module.decls, body, &mut Default::default()).unwrap()
    };
    // Without it, only a call in a loop makes rbp worth its save: the
    // sixth value goes through a stack slot.
    let off = compile_rbp(false);
    assert!(!pushes(&off.code).contains(&5), "{:02x?}", off.code);
    let on = compile_rbp(true);
    let code = &on.code;
    assert!(pushes(code).contains(&5), "push rbp: {code:02x?}");
    assert_eq!(count(code, &[0x48, 0x89, 0xe5]), 0, "mov rbp, rsp: {code:02x?}");
    let UnwindInfo::DwarfCfi(cfi) = &on.unwind else { panic!("{:?}", on.unwind) };
    let rows = cfi_rows(cfi);
    assert!(rows.iter().all(|r| r.3 == 7), "CFA from rsp: {rows:?}");
    assert!(rows.iter().any(|row| row.2.iter().any(|&(r, _)| r == 6)), "rbp is saved: {rows:?}");
}

#[test]
fn elf_function_with_a_call_keeps_its_frame_record() {
    let ir = r#"
decl @g(i64) -> i64 import
func @f(i64) -> i64 export {
block0(a: i64):
  r = call @g(a)
  s = iadd r, a
  return s
}
"#;
    let cf = compile(ir, LINUX);
    assert_eq!(cf.code[0], 0x55, "push rbp: {:02x?}", cf.code);
}

/// `ctz` of an `i16` that the branch into its block tested for zero.
const CTZ16_TESTED: &str = r#"
func @low(i16) -> i64 export {
block0(m: i16):
  z = iconst.i16 0
  c = icmp ne m, z
  brif c, block1, block2
block1:
  t = ctz.i16 m
  r = uext.i64 t
  return r
block2:
  k = iconst.i64 99
  return k
}
"#;

const CTZ16: &str = r#"
func @low(i16) -> i64 export {
block0(m: i16):
  t = ctz.i16 m
  r = uext.i64 t
  return r
}
"#;

#[test]
fn narrow_ctz_of_a_tested_value_is_a_plain_bit_scan() {
    // `or r32, 0x10000` stops the scan of a zero `i16` at 16; a value the
    // branch proved nonzero needs no stop: its lowest set bit is among
    // its 16 bits whatever the register holds above them.
    let stop = [0x00, 0x00, 0x01, 0x00];
    let tested = compile(CTZ16_TESTED, LINUX);
    assert_eq!(count(&tested.code, &stop), 0, "{:02x?}", tested.code);
    assert_eq!(count(&tested.code, &[0x0f, 0xbc]), 1, "bsf: {:02x?}", tested.code);
    let any = compile(CTZ16, LINUX);
    assert_eq!(count(&any.code, &stop), 1, "{:02x?}", any.code);
    // No `cmov` fix-up for a zero input either way.
    for cf in [&tested, &any] {
        assert_eq!(count(&cf.code, &[0x0f, 0x44]) + count(&cf.code, &[0x0f, 0x45]), 0, "cmov: {:02x?}", cf.code);
    }
}

#[test]
fn bit_scan_uses_only_bounds_that_exclude_zero_on_its_edge() {
    for (predicate, fixup) in [("uge x, k", 0), ("ult k, x", 0), ("ult x, k", 1), ("ne x, k", 1)] {
        let ir = format!(r#"
func @width(i64) -> i64 export {{
block0(x: i64):
  k = iconst.i64 128
  c = icmp {predicate}
  brif c, block1, block2
block1:
  n = clz.i64 x
  return n
block2:
  return k
}}
"#);
        let code = compile(&ir, LINUX).code;
        assert_eq!(count(&code, &[0x0f, 0x44]), fixup, "{predicate}: {code:02x?}");
        if predicate == "uge x, k" {
            assert!(code.windows(3).any(|w| w[0] == 0x83 && w[2] == 127), "expected cmp imm8 127: {code:02x?}");
        }
    }
}

#[test]
fn imm8_compare_bound_narrowing_applies_unconditionally_for_branches() {
    let cases = [
        ("ult", 128i64, 127u8),
        ("uge", 128i64, 127u8),
        ("slt", 128i64, 127u8),
        ("sge", 128i64, 127u8),
        ("ule", -129i64, (-128i8) as u8),
        ("ugt", -129i64, (-128i8) as u8),
        ("sle", -129i64, (-128i8) as u8),
        ("sgt", -129i64, (-128i8) as u8),
    ];
    for (pred, imm, narrowed) in cases {
        let ir = format!(r#"
func @bound(i64) -> i64 export {{
block0(x: i64):
  k = iconst.i64 {imm}
  c = icmp {pred} x, k
  brif c, block1, block2
block1:
  a = iconst.i64 1
  return a
block2:
  b = iconst.i64 2
  return b
}}
"#);
        let orig_bytes = (imm as i32).to_le_bytes();
        for (label, variant) in [
            ("default", ir.clone()),
            ("opt_size s", ir.replace("export {\n", "export {\n  opt_size s\n")),
            ("opt_size z", ir.replace("export {\n", "export {\n  opt_size z\n")),
            ("cold", ir.replace("export {\n", "export cold {\n")),
        ] {
            let code = compile(&variant, LINUX).code;
            assert!(
                code.windows(3).any(|w| w[0] == 0x83 && w[1] & 0xf8 == 0xf8 && w[2] == narrowed),
                "{pred} {imm} {label} should narrow to imm8 {narrowed:#x}: {code:02x?}"
            );
            assert!(
                !code.windows(6).any(|w| w[0] == 0x81 && w[1] & 0xf8 == 0xf8 && w[2..6] == orig_bytes),
                "{pred} {imm} {label} should not keep imm32: {code:02x?}"
            );
        }
    }
}

/// ADC and SBB read the carry of `cmp x, 128`. The imm8 form `cmp x, 127`
/// answers `x <= 127` through two flags, and its carry misses x = 127.
#[test]
fn a_carry_reader_keeps_the_exact_bound_in_opt_size() {
    for (ty, compare) in [("i16", vec![0x66, 0x81]), ("i32", vec![0x81]), ("i64", vec![0x48, 0x81])] {
        for (pred, reader) in [("ult", 0xd0u8), ("uge", 0xd8)] {
            for policy in ["", "  opt_size s\n", "  opt_size z\n"] {
                let ir = format!(
                    r#"
func @count({ty}, i64) -> i64 export {{
{policy}block0(x: {ty}, n: i64):
  k = iconst.{ty} 128
  c = icmp {pred} x, k
  one = uext.i64 c
  r = iadd n, one
  return r
}}
"#
                );
                let code = compile(&ir, LINUX).code;
                let bound: &[u8] = if ty == "i16" { &[128, 0] } else { &[128, 0, 0, 0] };
                let n = compare.len();
                let exact = |w: &[u8]| w[..n] == compare[..] && w[n] & 0xf8 == 0xf8 && w[n + 1..] == *bound;
                assert!(code.windows(n + 1 + bound.len()).any(exact), "{ty} {pred} {policy:?}: {code:02x?}");
                let carry = |w: &[u8]| w[0] == 0x48 && w[1] == 0x83 && w[2] & 0xf8 == reader;
                assert!(code.windows(3).any(carry), "{ty} {pred} {policy:?}: {code:02x?}");
            }
        }
    }
}

#[test]
fn bit_length_folds_the_truncated_count_only_on_the_nonzero_edge() {
    for (pred, fixup) in [("uge", 0), ("ult", 1)] {
        let ir = format!(r#"
func @length(i64) -> i32 export {{
block0(x: i64):
  k = iconst.i64 128
  c = icmp {pred} x, k
  brif c, block1, block2
block1:
  n = clz.i64 x
  count = trunc.i32 n
  bias = iconst.i32 70
  result = isub bias, count
  return result
block2:
  one = iconst.i32 1
  return one
}}
"#);
        let code = compile(&ir, LINUX).code;
        assert_eq!(count(&code, &[0x0f, 0xbd]), 1, "{code:02x?}");
        assert_eq!(count(&code, &[0x0f, 0x44]), fixup, "{code:02x?}");
        assert_eq!(count(&code, &[63]), fixup, "{code:02x?}");
    }
}

#[test]
fn loop_is_entered_through_a_copy_of_its_test() {
    // `while i < n`: the entry runs a copy of the test at the bottom of
    // the loop and falls into the body; no jump to the test.
    let ir = r#"
func @f(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  z = iconst.i64 0
  jump block1(z, seed)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  k = iconst.i64 3
  t = imul i, k
  acc1 = bxor acc, t
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1, acc1)
block3:
  return acc
}
"#;
    let cf = compile(ir, LINUX);
    let code = &cf.code;
    // cmp of i with n, twice: rex.w 39/3b with a register-direct ModRM.
    let cmps = code.windows(3).filter(|w| w[0] & 0xf8 == 0x48 && matches!(w[1], 0x39 | 0x3b) && w[2] >= 0xc0).count();
    assert_eq!(cmps, 2, "{code:02x?}");
    // The first branch is a forward jcc past the loop, not a jmp.
    let first = code.iter().position(|&b| matches!(b, 0x70..=0x7f | 0xeb | 0xe9) || b == 0x0f).unwrap();
    let jcc = matches!(code[first], 0x70..=0x7f) || (code[first] == 0x0f && (0x80..=0x8f).contains(&code[first + 1]));
    assert!(jcc, "first branch at {first}: {code:02x?}");
}

/// The indirect calls in `code` through a register (`call r64`), as
/// register numbers.
fn call_regs(code: &[u8]) -> Vec<u8> {
    (0..code.len().saturating_sub(1))
        .filter(|&k| code[k] == 0xff && code[k + 1] & 0xf8 == 0xd0)
        .map(|k| (code[k + 1] & 7) | if k > 0 && code[k - 1] == 0x41 { 8 } else { 0 })
        .collect()
}

#[test]
fn callee_address_read_by_calls_keeps_a_callee_saved_register_through_them() {
    // `p` is recreated by one `lea`, so it gives up its registers at a
    // call it lives across. But the first call of each function reads it
    // as its target, and it lives past that call: there is no gap between
    // the read and the clobbers, so it keeps a callee-saved register
    // through the call instead of getting none ("no register available").
    // In `around` the direct call between does not read it.
    let ir = r#"
decl @g(i64) -> i64 import
func @h(i64) -> i64 local noinline {
block0(x: i64):
  return x
}
func @twice(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  p = symbol_addr @h
  a = call_indirect sig0, p(x)
  b = call_indirect sig0, p(a)
  s = iadd b, x
  return s
}
func @around(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  p = symbol_addr @h
  a = call_indirect sig0, p(x)
  b = call @g(a)
  c = call_indirect sig0, p(b)
  s = iadd c, x
  return s
}
"#;
    for name in ["twice", "around"] {
        let cf = compile_named(ir, LINUX, Some(name));
        let regs = call_regs(&cf.code);
        assert_eq!(regs.len(), 2, "{name}: {:02x?}", cf.code);
        // rbx, r12..r15.
        assert!(matches!(regs[0], 3 | 12..=15), "{name}: first call through r{}: {:02x?}", regs[0], cf.code);
    }
}

/// A CFI row: its code offset, the CFA offset from its register, the
/// saved registers (DWARF number, CFA offset, `u64::MAX` for an
/// expression), and the CFA register (DWARF number: 7 rsp, 6 rbp).
type CfiRow = (u32, u64, Vec<(u8, u64)>, u8);

/// The rows the call frame instructions `cfi` set, from the CIE's
/// `CFA = rsp + 8`. Each `remember_state` has its `restore_state`.
fn cfi_rows(cfi: &[u8]) -> Vec<CfiRow> {
    let mut rows = vec![(0u32, 8u64, Vec::new(), 7u8)];
    let mut stack = Vec::new();
    let mut pc = 0u32;
    for (op, args) in cfi_ops(cfi) {
        let (mut cfa, mut saved, mut reg) = rows.last().map(|r| (r.1, r.2.clone(), r.3)).unwrap();
        match op {
            0x40..=0x7f => {
                pc += u32::from(op & 0x3f);
                continue;
            }
            0x02..=0x04 => {
                pc += args[0] as u32;
                continue;
            }
            0x0e => cfa = args[0],
            0x0d => reg = args[0] as u8,
            0x0c => (reg, cfa) = (args[0] as u8, args[1]),
            0x80..=0xbf => {
                saved.retain(|&(r, _)| r != op & 0x3f);
                saved.push((op & 0x3f, args[0] * 8));
            }
            0x10 => {
                saved.retain(|&(r, _)| u64::from(r) != args[0]);
                saved.push((args[0] as u8, u64::MAX));
            }
            0xc0..=0xff => saved.retain(|&(r, _)| r != op & 0x3f),
            0x0a => {
                stack.push((cfa, saved.clone(), reg));
                continue;
            }
            0x0b => (cfa, saved, reg) = stack.pop().expect("restore_state without remember_state"),
            _ => panic!("unexpected CFA opcode {op:#x}"),
        }
        if rows.last().unwrap().0 == pc {
            *rows.last_mut().unwrap() = (pc, cfa, saved, reg);
        } else {
            rows.push((pc, cfa, saved, reg));
        }
    }
    assert!(stack.is_empty(), "remember_state without restore_state: {cfi:02x?}");
    rows
}

#[test]
fn elf_leaf_epilogues_are_described_by_the_cfi() {
    // The rows of the CFI follow rsp through the prologue and through
    // every epilogue: after `add rsp` and after each `pop` (whose register
    // holds the caller's value again), down to `CFA = rsp + 8` at the
    // `ret` or the tail call's `jmp`; the code after an epilogue is in
    // the frame again (`remember_state` / `restore_state`). Spills, then
    // a slot too: `add rsp, imm8` and `add rsp, imm32`. Where no function
    // needs a record, the spilling loop also saves rbp, as one more register
    // for its values.
    for (n, fp) in [(11, FramePointers::NonLeaf), (13, FramePointers::MayOmit)] {
        let spill_ir = leaf_loop(n, None);
        let slot_ir = leaf_loop(7, Some(256));
        assert!(count(&compile_fp(&spill_ir, fp).code, &[0x48, 0x83, 0xc4]) >= 1, "expected frameless `add rsp, imm8` epilogue");
        for ir in [spill_ir, slot_ir] {
            leaf_cfi_follows_rsp(&ir, fp);
        }
    }
}

fn leaf_cfi_follows_rsp(ir: &str, fp: FramePointers) {
    let cf = compile_fp(ir, fp);
    let code = &cf.code;
    assert_ne!(code[0], 0x55, "push rbp: {code:02x?}");
    let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("expected DWARF CFI, got {:?}", cf.unwind) };
    let rows = cfi_rows(cfi);
    assert!(rows.iter().all(|r| r.3 == 7), "CFA from rsp: {rows:?}");
    let full = rows.iter().map(|r| r.1).max().unwrap();
    let prologue = rows.iter().find(|r| r.1 == full).unwrap().clone();
    assert!(prologue.2.len() >= 2, "{rows:?}");
    let at = |pc: u32| rows.iter().rev().find(|r| r.0 <= pc).unwrap().clone();
    let mut exits = 0;
    for w in rows.windows(2) {
        let ((_, before, ..), (pc, cfa, saved, _)) = (&w[0], &w[1]);
        let pc = *pc as usize;
        if cfa >= before {
            continue;
        }
        // An epilogue's step: `pop r` (8 bytes) or `add rsp, imm`.
        let step = before - cfa;
        if code[pc - 1] & 0xf8 == 0x58 && step == 8 {
            // DWARF numbers rbx and r8 to r15 as the encoding does, and rbp 6.
            let reg = (code[pc - 1] & 7) | if code[pc - 2] == 0x41 { 8 } else { 0 };
            let reg = if reg == 5 { 6 } else { reg };
            assert!(prologue.2.iter().any(|&(r, _)| r == reg), "pop r{reg} at {pc:#x} was not saved: {rows:?}");
            assert!(!saved.iter().any(|&(r, _)| r == reg), "r{reg} not restored at {pc:#x}: {rows:?}");
        } else {
            let imm8 = code[pc - 4..pc - 1] == [0x48, 0x83, 0xc4] && u64::from(code[pc - 1]) == step;
            let imm32 = pc >= 7
                && code[pc - 7..pc - 4] == [0x48, 0x81, 0xc4]
                && u64::from(u32::from_le_bytes(code[pc - 4..pc].try_into().unwrap())) == step;
            assert!(imm8 || imm32, "CFA - {step} at {pc:#x} after no add rsp or pop: {code:02x?}\n{rows:?}");
        }
        if *cfa != 8 {
            continue;
        }
        // The end of an epilogue: the `ret` or the tail call is next, and
        // the code after it has the frame again.
        exits += 1;
        assert!(saved.is_empty(), "{rows:?}");
        let len = match code[pc..] {
            [0xc3, ..] => 1,
            [0xe9, ..] => 5,
            // `jmp [rip + g@GOTPCREL]`: `g` is an import.
            [0xff, 0x25, ..] => 6,
            [b, ..] => panic!("{b:#x} at {pc:#x} ends no epilogue: {code:02x?}\n{rows:?}"),
            [] => unreachable!(),
        };
        if pc + len < code.len() {
            let body = at((pc + len) as u32);
            assert_eq!((body.1, &body.2), (full, &prologue.2), "after the exit at {pc:#x}: {rows:?}");
        }
    }
    // The tail call and a return at least: one epilogue each.
    assert!(exits >= 2, "{exits} epilogues described: {code:02x?}\n{rows:?}");
}

/// Functions with a frame record: values in callee-saved registers across
/// calls, two stack arguments, and three ways out (a tail call and two
/// returns); a realigned frame left by an indirect tail call; Win64 frames
/// (`rsi`, `rdi` and `xmm6..15` saved), one realigned.
const RECORDS: &str = r#"
decl @g(i64) -> i64 import
func @calls(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(n: i64, sel: i64, a2: i64, a3: i64, a4: i64, a5: i64, s6: i64, s7: i64):
  c1 = call @g(a2)
  t1 = iadd c1, a3
  t2 = bxor t1, s6
  c2 = call @g(t2)
  u = iadd c2, s7
  w = bxor u, a4
  k1 = iconst.i64 1
  e1 = icmp eq sel, k1
  brif e1, block1, block2
block1:
  t = call @g(w)
  return t
block2:
  k2 = iconst.i64 2
  e2 = icmp eq sel, k2
  brif e2, block3, block4
block3:
  r = iadd w, a5
  return r
block4:
  r2 = bxor w, n
  return r2
}
func @align(i64, i64) -> i64 export {
  ss0 = slot 64 align 64
  sig0 = (i64) -> i64
block0(f: i64, x: i64):
  p = stack_addr ss0
  store x, p
  a = call_indirect sig0, f(x)
  v = load.i64 p
  b = iadd a, v
  r = call_indirect sig0, f(b)
  return r
}
func @win(i64, i64) -> i64 win64cc export {
block0(a: i64, b: i64):
  r = call @g(a)
  s = iadd r, b
  return s
}
func @win_al(i64, i64) -> i64 win64cc export {
  ss0 = slot 32 align 32
block0(a: i64, b: i64):
  p = stack_addr ss0
  store a, p
  r = call @g(b)
  v = load.i64 p
  s = iadd r, v
  return s
}
"#;

#[test]
fn elf_frame_record_epilogues_are_described_by_the_cfi() {
    // In the body the CFA is rbp + 16. In each epilogue a register holds
    // the caller's value again once its `pop` (or `movups`) restores it,
    // and the CFA is rsp + 8 from the `pop rbp` to the `ret` or the tail
    // call's `jmp`; the code after it has the body's rules again.
    for (name, exits, saves) in [("calls", 2, 4), ("align", 1, 1), ("win", 1, 12), ("win_al", 1, 12)] {
        let cf = compile_named(RECORDS, LINUX, Some(name));
        let code = &cf.code;
        assert_eq!(code[0], 0x55, "{name}: push rbp: {code:02x?}");
        let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("{name}: expected DWARF CFI, got {:?}", cf.unwind) };
        let rows = cfi_rows(cfi);
        let body = rows.iter().filter(|r| r.3 == 6).max_by_key(|r| r.2.len()).unwrap().clone();
        assert_eq!(body.1, 16, "{name}: {rows:?}");
        assert!(body.2.contains(&(6, 16)) && body.2.len() > saves, "{name}: {rows:?}");
        let at = |pc: usize| rows.iter().rev().find(|r| r.0 as usize <= pc).unwrap().clone();
        let mut seen = 0;
        for w in rows.windows(2) {
            let (before, row) = (&w[0], &w[1]);
            let pc = row.0 as usize;
            if before.3 == 6 && row.3 == 6 {
                if row.2.len() >= before.2.len() {
                    continue;
                }
                // A restore: `pop r` (`rex.b` for r12..r15), or an XMM load.
                let gone: Vec<u8> = before.2.iter().map(|s| s.0).filter(|&r| !row.2.iter().any(|s| s.0 == r)).collect();
                assert!(row.1 == 16 && gone.len() <= 1 && row.2.len() + gone.len() == before.2.len(), "{name} at {pc:#x}: {rows:?}");
                match gone[..] {
                    [r] if r < 16 => {
                        // DWARF rbx, rsi, rdi, r12..r15 to their encodings.
                        let enc = match r {
                            3 => 3,
                            4 => 6,
                            5 => 7,
                            _ => r,
                        };
                        let popped = (code[pc - 1] & 7) | if code[pc - 2] == 0x41 { 8 } else { 0 };
                        assert!(code[pc - 1] & 0xf8 == 0x58 && popped == enc, "{name}: DWARF register {r} restored at {pc:#x} after no pop of it: {code:02x?}");
                    }
                    [r] => assert!((23..=32).contains(&r), "{name}: register {r} restored at {pc:#x}: {rows:?}"),
                    _ => {}
                }
                continue;
            }
            if !(before.3 == 6 && row.3 == 7) {
                continue;
            }
            // `pop rbp`, then the `ret` or the tail call: `jmp rel32`,
            // `jmp [rip + f@GOTPCREL]` (an import) or `jmp r`.
            assert_eq!(code[pc - 1], 0x5d, "{name}: CFA from rsp at {pc:#x} after no pop rbp: {code:02x?}");
            assert_eq!((row.1, &row.2), (8, &Vec::new()), "{name} at {pc:#x}: {rows:?}");
            let len = match code[pc..] {
                [0xc3, ..] => 1,
                [0xe9, ..] => 5,
                [0xff, 0x25, ..] => 6,
                [0xff, m, ..] if m & 0xf8 == 0xe0 => 2,
                [0x41, 0xff, m, ..] if m & 0xf8 == 0xe0 => 3,
                _ => panic!("{name}: {:#x} at {pc:#x} ends no epilogue: {code:02x?}", code[pc]),
            };
            seen += 1;
            if pc + len < code.len() {
                let next = at(pc + len);
                assert_eq!((next.1, &next.2, next.3), (16, &body.2, 6), "{name}: after the exit at {pc:#x}: {rows:?}");
            }
        }
        assert!(seen >= exits, "{name}: {seen} epilogues described: {code:02x?}\n{rows:?}");
    }
}

/// A leaf that stores to and loads from a stack slot of `size` bytes.
fn slot_leaf(size: u32) -> String {
    format!(
        r#"
func @slot(i64) -> i64 export {{
  ss0 = slot {size} align 8
block0(x: i64):
  p = stack_addr ss0
  store x, p
  y = load.i64 p
  return y
}}
"#
    )
}

#[test]
fn elf_leaf_frame_over_a_kib_probes_the_stack() {
    // `test [rsp], esp` once rsp moved more than 1 KiB below the last
    // push, as with a frame record; a page or more keeps the record.
    let probe = [0x85, 0x24, 0x24];
    for (size, probed) in [(1000, false), (1100, true), (4000, true), (4072, true)] {
        let cf = compile(&slot_leaf(size), LINUX);
        assert_ne!(cf.code[0], 0x55, "slot {size}: push rbp: {:02x?}", cf.code);
        assert_eq!(count(&cf.code, &probe), usize::from(probed), "slot {size}: {:02x?}", cf.code);
    }
    let cf = compile(&slot_leaf(4096), LINUX);
    assert_eq!(cf.code[0], 0x55, "a page: push rbp: {:02x?}", cf.code);
}

/// `[base + disp8]` and `[base + disp32]` operands of `mov` and `lea` in
/// `code`, from rsp (a SIB byte with no index) and from rbp.
fn frame_disps(code: &[u8]) -> (usize, usize) {
    let (mut d8, mut d32) = (0, 0);
    for w in code.windows(3) {
        if !matches!(w[0], 0x89 | 0x8b | 0x8d) {
            continue;
        }
        match (w[1] & 0xc7, w[2]) {
            (0x44, 0x24) | (0x45, _) => d8 += 1,
            (0x84, 0x24) | (0x85, _) => d32 += 1,
            _ => {}
        }
    }
    (d8, d32)
}

#[test]
fn spilled_loop_branches_on_the_memory_decrement_flags() {
    // All 24 accumulators cross the branch. Check the final encoding after
    // register allocation, including any spill reloads on the loop edge.
    let ir = leaf_loop(24, None).replace("c = icmp ult i1, n", "old = load.i64 n
  next = isub old, one
  store next, n
  c = icmp ne next, z");
    let code = compile(&ir, LINUX).code;
    let (short, long) = frame_disps(&code);
    assert!(short + long > 10, "expected spills: {code:02x?}");
    // REX.W FF /1 [reg] followed immediately by short or near JZ/JNZ.
    assert!(code.windows(5).any(|w| {
        w[0] & 0xf8 == 0x48 && w[1] == 0xff && w[2] & 0xf8 == 0x08
            && (matches!(w[3], 0x74 | 0x75) || (w[3] == 0x0f && matches!(w[4], 0x84 | 0x85)))
    }), "{code:02x?}");
}

#[test]
fn optional_elf_frame_base_uses_both_halves_of_disp8() {
    // The last two arguments arrive on the stack. In size-optimized builds,
    // a 96-byte bias lets both (at rbp+112 and rbp+120) and the locals use
    // short offsets. Default (speed) builds keep the standard rbp = rsp base.
    // (with enough values to keep it: fewer go without a record).
    let large = leaf_loop(24, None);
    let speed = compile_fp(&large, FramePointers::MayOmit);
    assert!(speed.code.starts_with(&[0x55, 0x48, 0x89, 0xe5]), "{:02x?}", speed.code);
    let UnwindInfo::DwarfCfi(speed_cfi) = &speed.unwind else { panic!("{:?}", speed.unwind) };
    let speed_ops = cfi_ops(speed_cfi);
    assert!(!speed_ops.iter().any(|(op, args)| *op == 0x0c && args.first() == Some(&6)), "unexpected biased CFA: {speed_ops:?}");
    let cold = compile_fp(&large.replace("export {\n", "export cold {\n"), FramePointers::MayOmit);
    assert!(cold.code.starts_with(&[0x55, 0x48, 0x89, 0xe5]), "{:02x?}", cold.code);
    let UnwindInfo::DwarfCfi(cold_cfi) = &cold.unwind else { panic!("{:?}", cold.unwind) };
    assert!(!cfi_ops(cold_cfi).iter().any(|(op, args)| *op == 0x0c && args.first() == Some(&6)), "unexpected cold biased CFA");

    let ir = leaf_loop(20, None);
    for policy in ["s", "z"] {
        let sized_ir = ir.replace("export {\n", &format!("export {{\n  opt_size {policy}\n"));
        let cf = compile_fp(&sized_ir, FramePointers::MayOmit);
        assert!(cf.code.starts_with(&[0x55, 0x48, 0x8d, 0x6c, 0x24, 0xa0]), "{policy}: {:02x?}", cf.code);
        let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("{:?}", cf.unwind) };
        let ops = cfi_ops(cfi);
        assert!(ops.contains(&(0x0c, vec![6, 112])), "{policy}: CFA = rbp + 112: {ops:?}");
        assert!(ops.contains(&(0x0c, vec![7, 8])), "{policy}: CFA = rsp + 8 after pop rbp: {ops:?}");
        assert_eq!(frame_disps(&cf.code).1, 0, "{policy}");
        let fixed = compile_fp(&sized_ir, FramePointers::Always);
        assert!(fixed.code.starts_with(&[0x55, 0x48, 0x89, 0xe5]), "{policy}");
        assert!(cf.code.len() < fixed.code.len(), "{policy}: cf={} ({:?}) fixed={} ({:?})", cf.code.len(), frame_disps(&cf.code), fixed.code.len(), frame_disps(&fixed.code));
    }
}

#[test]
fn large_slot_fields_can_use_a_biased_base_across_a_call() {
    let ir = r#"
decl @use(i64) import
func @fields(i64) -> i64 export {
  ss0 = slot 4096 align 8
block0(x: i64):
  p = stack_addr ss0
  store x, p+3888
  store x, p+3952
  call @use(p)
  a = load.i64 p+3888
  b = load.i64 p+3952
  sum = iadd a, b
  return sum
}
"#;
    let live = ir.replace("return sum", "r = iadd sum, x\n  return r");

    // Default (speed) builds keep the unbiased rbp = rsp frame base.
    for src in [ir, live.as_str()] {
        let speed = compile_fp(src, FramePointers::MayOmit);
        assert!(speed.code.starts_with(&[0x55, 0x48, 0x89, 0xe5]), "{:02x?}", speed.code);
        let UnwindInfo::DwarfCfi(cfi) = &speed.unwind else { panic!("{:?}", speed.unwind) };
        let ops = cfi_ops(cfi);
        assert!(!ops.iter().any(|(op, args)| *op == 0x0c && args.first() == Some(&6)), "unexpected biased CFA: {ops:?}");
    }

    for policy in ["s", "z"] {
        let sized_ir = ir.replace("export {\n", &format!("export {{\n  opt_size {policy}\n"));
        let cf = compile_fp(&sized_ir, FramePointers::MayOmit);
        let fixed = compile_fp(&sized_ir, FramePointers::NonLeaf);
        assert!(cf.code.len() < fixed.code.len(), "{policy}: {:02x?} vs {:02x?}", cf.code, fixed.code);
        let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("{:?}", cf.unwind) };
        assert!(cfi_ops(cfi).contains(&(0x0c, vec![6, 136])), "{policy}");
        assert!(fixed.code.starts_with(&[0x55, 0x48, 0x89, 0xe5]), "{policy}");

        // Keeping x live over the call saves a GPR. Both LEAs now fit
        // with a 128-byte bias: -128 on entry and +120 on exit.
        let sized_live = live.replace("export {\n", &format!("export {{\n  opt_size {policy}\n"));
        let cf = compile_fp(&sized_live, FramePointers::MayOmit);
        assert!(cf.code.starts_with(&[0x55, 0x48, 0x8d, 0x6c, 0x24, 0x80]), "{policy}: {:02x?}", cf.code);
        assert_eq!(count(&cf.code, &[0x48, 0x8d, 0x65, 0x78]), 1, "{policy}");
        let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("{:?}", cf.unwind) };
        assert!(cfi_ops(cfi).contains(&(0x0c, vec![6, 144])), "{policy}");
    }
}

#[test]
fn elf_leaf_spills_take_short_displacements() {
    // A leaf's spills go within 128 bytes above rsp, the 256-byte slot
    // (used once) above them. A leaf with more spills than that window
    // holds keeps its frame record, whose window below rbp is shorter to
    // address: no spill takes a 4-byte displacement either way.
    for slot in [None, Some(256)] {
        for n in 6..=18 {
            let cf = compile(&leaf_loop(n, slot), LINUX);
            let (d8, d32) = frame_disps(&cf.code);
            let fp = cf.code[0] == 0x55;
            let what = format!("{n} values, slot {slot:?}: {d8} disp8, {d32} disp32, record {fp}: {:02x?}", cf.code);
            if n == 6 || (n == 7 && slot.is_none()) {
                assert!(!fp, "{what}");
            }
            if n >= 15 {
                assert!(fp && d8 >= 2 * n, "{what}");
            }
            // The slot's address and its store at most.
            assert!(d32 <= if slot.is_some() { 2 } else { 0 }, "{what}");
        }
    }
    // Where no function needs a record, rbp holds one of the values as long
    // as the spills fit in the window above rsp.
    for slot in [None, Some(256)] {
        for n in 6..=28 {
            let cf = compile_fp(&leaf_loop(n, slot), FramePointers::MayOmit);
            let (d8, d32) = frame_disps(&cf.code);
            let fp = cf.code[0] == 0x55;
            let what = format!("{n} values, slot {slot:?}: {d8} disp8, {d32} disp32, record {fp}: {:02x?}", cf.code);
            assert!(fp == (n >= 21), "{what}");
            if n >= 15 {
                assert!(d8 > n, "{what}");
            }
            // The slot's address and its store at most, and without a record
            // the two arguments that arrive on the stack, read once.
            let incoming = if !fp && n >= 16 { 2 } else { 0 };
            assert!(d32 <= incoming + if slot.is_some() { 2 } else { 0 }, "{what}");
        }
    }
}

/// A loop that calls a function with several values live across the call:
/// under `may-omit` on ELF, rbp is a sixth callee-saved GPR (saved and
/// restored with CFI) instead of a frame record.
#[test]
fn frameless_loop_calls_use_rbp_as_a_callee_saved_register() {
    let ir = r#"
decl @use(i64, i64, i64, i64, i64, i64) -> i64 import
func @loop_call(i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64):
  z = iconst.i64 0
  jump block1(z, a, b, c, d, e, f)
block1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  t = call @use(s0, s1, s2, s3, s4, s5)
  one = iconst.i64 1
  ni = iadd i, one
  n0 = iadd s0, t
  n1 = iadd s1, t
  n2 = iadd s2, t
  n3 = iadd s3, t
  n4 = iadd s4, t
  n5 = iadd s5, t
  jump block1(ni, n0, n1, n2, n3, n4, n5)
block3:
  r0 = iadd s0, s1
  r1 = iadd r0, s2
  r2 = iadd r1, s3
  r3 = iadd r2, s4
  r4 = iadd r3, s5
  return r4
}
"#;
    let cf = compile_fp(ir, FramePointers::MayOmit);
    let code = &cf.code;
    assert_eq!(count(code, &[0x48, 0x89, 0xe5]), 0, "mov rbp, rsp: {code:02x?}");
    assert_eq!(code[0], 0x53, "push rbx: {code:02x?}");
    assert!(code.starts_with(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x55]), "{code:02x?}");
    let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("expected DWARF CFI") };
    let ops = cfi_ops(cfi);
    // DWARF rbp = 6: its save is DW_CFA_offset(6) = 0x86 at CFA - 56 bytes
    // (return address + 5 callee-saved pushes + rbp), and the CFA stays rsp-relative.
    assert!(ops.iter().any(|(op, a)| *op == 0x86 && a[0] * 8 == 56), "{ops:?}");
    // Epilogue restores rbp: DW_CFA_restore(6) = 0xc6.
    assert!(ops.iter().any(|(op, _)| *op == 0xc6), "{ops:?}");
    assert!(ops.iter().all(|(op, _)| !matches!(op, 0x0c | 0x0d)), "{ops:?}");
}

/// A loop with a `slot_size`-byte stack slot and enough values live across
/// the call to require all six callee-saved GPRs (including `rbp`).
fn frameless_rbp_loop_with_slot(name: &str, slot_size: u32) -> String {
    format!(
        r#"
decl @use(i64, i64, i64, i64, i64, i64) -> i64 import
func @{name}(i64, i64, i64, i64, i64, i64, i64) -> i64 export {{
  ss0 = slot {slot_size} align 8
block0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64):
  p = stack_addr ss0
  store n, p
  z = iconst.i64 0
  jump block1(z, a, b, c, d, e, f)
block1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  t = call @use(s0, s1, s2, s3, s4, s5)
  store t, p
  one = iconst.i64 1
  ni = iadd i, one
  n0 = iadd s0, t
  n1 = iadd s1, t
  n2 = iadd s2, t
  n3 = iadd s3, t
  n4 = iadd s4, t
  n5 = iadd s5, t
  jump block1(ni, n0, n1, n2, n3, n4, n5)
block3:
  ld = load.i64 p
  r0 = iadd s0, s1
  r1 = iadd r0, s2
  r2 = iadd r1, s3
  r3 = iadd r2, s4
  r4 = iadd r3, s5
  r5 = iadd r4, ld
  return r5
}}
"#
    )
}

/// A frameless function with a >4 KiB loop frame that allocates `rbp` probes
/// the stack pages.
#[test]
fn frameless_large_loop_frame_probes_the_stack() {
    let ir = frameless_rbp_loop_with_slot("probe", 8192);
    let cf = compile_fp(&ir, FramePointers::MayOmit);
    assert_eq!(count(&cf.code, &[0x48, 0x89, 0xe5]), 0, "mov rbp, rsp: {:02x?}", cf.code);
    // Stack-clash probes touch the page(s) while lowering rsp.
    assert!(cf.code.windows(3).any(|w| w == [0x48, 0x81, 0xec]), "expected page probe/sub: {:02x?}", cf.code);
}

/// A >=4 KiB loop frame that never allocates `rbp` keeps the framed prologue
/// instead of entering `leaf_prologue`.
#[test]
fn large_loop_without_rbp_allocation_keeps_frame_record() {
    let ir = r#"
decl @use(i64) -> i64 import
func @probe_no_rbp(i64) export {
  ss0 = slot 8192 align 8
block0(n: i64):
  p = stack_addr ss0
  store n, p
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  t = call @use(i)
  store t, p
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
"#;
    let cf = compile_fp(ir, FramePointers::MayOmit);
    assert_eq!(cf.code[0], 0x55, "push rbp: {:02x?}", cf.code);
    assert!(cf.code.windows(3).any(|w| w == [0x48, 0x89, 0xe5]), "mov rbp, rsp: {:02x?}", cf.code);
}

/// Over-aligned stack slots keep the frame record, so rbp stays the frame
/// pointer rather than becoming an allocatable GPR.
#[test]
fn over_aligned_frameless_loop_keeps_the_frame_record() {
    let ir = r#"
decl @use(i64) -> i64 import
func @aligned(i64) export {
  ss0 = slot 32 align 32
block0(n: i64):
  p = stack_addr ss0
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  t = call @use(i)
  store t, p
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
"#;
    let cf = compile_fp(ir, FramePointers::MayOmit);
    assert_eq!(cf.code[0], 0x55, "push rbp: {:02x?}", cf.code);
    assert!(cf.code.windows(3).any(|w| w == [0x48, 0x89, 0xe5]), "mov rbp, rsp: {:02x?}", cf.code);
}

/// Beyond four pages a frameless prologue that allocates `rbp` probes
/// strictly top-down in a loop.
#[test]
fn frameless_multipage_loop_frame_probes_in_a_loop() {
    let ir = frameless_rbp_loop_with_slot("probe_big", 20480);
    let cf = compile_fp(&ir, FramePointers::MayOmit);
    assert_eq!(count(&cf.code, &[0x48, 0x89, 0xe5]), 0, "mov rbp, rsp: {:02x?}", cf.code);
    // Probe pages strictly top-down using negative offsets in r11 before one final `sub rsp`.
    assert!(cf.code.windows(7).any(|w| w == [0x49, 0xc7, 0xc3, 0x00, 0xf0, 0xff, 0xff]), "mov r11, -4096: {:02x?}", cf.code);
    assert!(cf.code.windows(4).any(|w| w == [0x4e, 0x85, 0x1c, 0x1c]), "test [rsp + r11], r11: {:02x?}", cf.code);
    assert!(cf.code.windows(7).any(|w| w == [0x49, 0x81, 0xeb, 0x00, 0x10, 0x00, 0x00]), "sub r11, 4096: {:02x?}", cf.code);
    assert_eq!(count(&cf.code, &[0x48, 0x81, 0xec]), 1, "one final sub rsp: {:02x?}", cf.code);
    let (offs, _) = prologue_cfa(&cf);
    assert!(offs.last().is_some_and(|&o| o > 20480), "CFA offset: {offs:?}");
}

/// Stack-clash protection in `leaf_prologue`: frames at least 4096 B (including
/// frames >= 12288 B and frames with a >1024 B tail remainder) must probe
/// strictly top-down starting at `rsp - 4096`, decrementing `r11` by 4096 each
/// iteration, never jumping directly to `rsp - locals` first.
#[test]
fn frameless_large_loop_probes_strictly_top_down() {
    let mov_r11_neg_page = [0x49u8, 0xc7, 0xc3, 0x00, 0xf0, 0xff, 0xff]; // mov r11, -4096
    let test_rsp_r11 = [0x4eu8, 0x85, 0x1c, 0x1c]; // test [rsp + r11], r11
    let sub_r11_page = [0x49u8, 0x81, 0xeb, 0x00, 0x10, 0x00, 0x00]; // sub r11, 4096
    let add_r11_page = [0x49u8, 0x81, 0xc3, 0x00, 0x10, 0x00, 0x00]; // forbidden bottom-up add r11, 4096
    let cmp_r11_imm32 = [0x49u8, 0x81, 0xfb]; // cmp r11, imm32
    let jge_back_20 = [0x7du8, 0xec]; // jge -20 (back to test [rsp + r11], r11)
    let sub_rsp_imm32 = [0x48u8, 0x81, 0xec]; // sub rsp, imm32
    let probe_rsp = [0x85u8, 0x24, 0x24]; // test [rsp], esp

    for slot_size in [4096u32, 6144, 8192, 12288, 14336, 20480] {
        let ir = frameless_rbp_loop_with_slot(&format!("probe_{slot_size}"), slot_size);
        let cf = compile_fp(&ir, FramePointers::MayOmit);
        let code = &cf.code;
        assert_eq!(count(code, &[0x48, 0x89, 0xe5]), 0, "slot {slot_size}: unexpected mov rbp, rsp: {code:02x?}");
        // Must never emit bottom-up `add r11, 4096` or `mov r11, rsp`.
        assert_eq!(count(code, &add_r11_page), 0, "slot {slot_size}: bottom-up add r11, 4096 found: {code:02x?}");
        assert_eq!(count(code, &[0x49, 0x89, 0xe3]), 0, "slot {slot_size}: mov r11, rsp found: {code:02x?}");

        // Locate the exact top-down probe sequence before `sub rsp, locals`.
        let start = code
            .windows(mov_r11_neg_page.len())
            .position(|w| w == mov_r11_neg_page)
            .unwrap_or_else(|| panic!("slot {slot_size}: missing `mov r11, -4096`: {code:02x?}"));
        let mut p = start + mov_r11_neg_page.len();
        assert_eq!(&code[p..p + 4], &test_rsp_r11, "slot {slot_size}: expected `test [rsp + r11], r11`: {code:02x?}");
        p += 4;
        assert_eq!(&code[p..p + 7], &sub_r11_page, "slot {slot_size}: expected `sub r11, 4096`: {code:02x?}");
        p += 7;
        assert_eq!(&code[p..p + 3], &cmp_r11_imm32, "slot {slot_size}: expected `cmp r11, -locals`: {code:02x?}");
        let neg_locals = i32::from_le_bytes(code[p + 3..p + 7].try_into().unwrap());
        p += 7;
        assert_eq!(&code[p..p + 2], &jge_back_20, "slot {slot_size}: expected `jge top` (-20): {code:02x?}");
        p += 2;
        assert_eq!(&code[p..p + 3], &sub_rsp_imm32, "slot {slot_size}: expected `sub rsp, locals`: {code:02x?}");
        let locals = i32::from_le_bytes(code[p + 3..p + 7].try_into().unwrap());
        p += 7;

        assert!(locals >= slot_size as i32, "slot {slot_size}: locals {locals} < slot size");
        assert_eq!(neg_locals, -locals, "slot {slot_size}: cmp limit {neg_locals} != -{locals}");

        let rem = (locals as u32) % 4096;
        let has_tail_probe = code.get(p..p + 3) == Some(&probe_rsp[..]);
        assert_eq!(
            has_tail_probe,
            rem > 1024,
            "slot {slot_size} (locals={locals}, rem={rem}): tail probe mismatch: {code:02x?}"
        );

        // Simulate the decoded loop and verify strictly top-down page-by-page probing.
        let mut probed: Vec<i64> = Vec::new();
        let mut r11: i64 = -4096;
        loop {
            probed.push(r11);
            r11 -= 4096;
            if r11 < i64::from(neg_locals) {
                break;
            }
        }
        if has_tail_probe {
            probed.push(-i64::from(locals));
        }
        assert_eq!(probed[0], -4096, "slot {slot_size}: first probe must be rsp - 4096, got {probed:?}");
        if locals > 4096 {
            assert!(
                probed[0] > -i64::from(locals),
                "slot {slot_size}: first probe must happen before rsp - locals: {probed:?}"
            );
        }
        let mut prev = 0i64;
        for &off in &probed {
            assert!(off < prev, "slot {slot_size}: probes must decrease strictly top-down: {probed:?}");
            assert!(prev - off <= 4096, "slot {slot_size}: probe gap > 4096 between {prev} and {off}: {probed:?}");
            prev = off;
        }
        let unprobed_tail = prev - (-i64::from(locals));
        assert!(
            (0..=1024).contains(&unprobed_tail),
            "slot {slot_size}: unprobed tail {unprobed_tail} out of [0, 1024]: {probed:?}"
        );
    }
}

/// Frames at 64 KiB+ keep the frame record so `leaf_prologue` never probes
/// more than 64 KiB below `rsp` without moving `rsp` (required for Linux <
/// 4.20 main-thread stack expansion).
#[test]
fn frameless_64k_loop_keeps_the_frame_record() {
    let ir = frameless_rbp_loop_with_slot("probe_64k", 65536);
    let cf = compile_fp(&ir, FramePointers::MayOmit);
    assert_eq!(cf.code[0], 0x55, "push rbp: {:02x?}", cf.code);
    assert!(cf.code.windows(3).any(|w| w == [0x48, 0x89, 0xe5]), "mov rbp, rsp: {:02x?}", cf.code);
}

/// A register-heavy hot loop with 100+ vregs and small locals stays well
/// under the 60 KiB stack bound and still allocates `rbp` as a callee-saved GPR.
#[test]
fn register_heavy_small_loop_still_allocates_rbp() {
    let mut ir = String::from(
        "decl @use(i64, i64, i64, i64, i64, i64) -> i64 import\n\
         func @heavy_loop(i64, i64, i64, i64, i64, i64, i64) -> i64 export {\n\
           ss0 = slot 64 align 8\n\
         block0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64):\n\
           p = stack_addr ss0\n\
           store n, p\n\
           z = iconst.i64 0\n\
           jump block1(z, a, b, c, d, e, f)\n\
         block1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64):\n\
           go = icmp ult i, n\n\
           brif go, block2, block3\n\
         block2:\n\
           t = call @use(s0, s1, s2, s3, s4, s5)\n\
           v0 = iadd s0, t\n",
    );
    // Generate >120 intermediate scalar vregs in the loop body.
    for k in 1..=120 {
        let op = if k % 2 == 1 { "bxor" } else { "iadd" };
        let rhs = ["s0", "s1", "s2", "s3", "s4", "s5"][k % 6];
        ir += &format!("  v{k} = {op} v{}, {rhs}\n", k - 1);
    }
    ir += "  store v120, p\n\
           one = iconst.i64 1\n\
           ni = iadd i, one\n\
           n0 = iadd s0, v120\n\
           n1 = iadd s1, t\n\
           n2 = iadd s2, t\n\
           n3 = iadd s3, t\n\
           n4 = iadd s4, t\n\
           n5 = iadd s5, t\n\
           jump block1(ni, n0, n1, n2, n3, n4, n5)\n\
         block3:\n\
           ld = load.i64 p\n\
           r0 = iadd s0, s1\n\
           r1 = iadd r0, s2\n\
           r2 = iadd r1, s3\n\
           r3 = iadd r2, s4\n\
           r4 = iadd r3, s5\n\
           r5 = iadd r4, ld\n\
           return r5\n\
         }\n";
    let cf = compile_fp(&ir, FramePointers::MayOmit);
    let code = &cf.code;
    assert_eq!(count(code, &[0x48, 0x89, 0xe5]), 0, "mov rbp, rsp: {code:02x?}");
    assert!(code.starts_with(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x55]), "expected rbp allocated: {code:02x?}");
    let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("expected DWARF CFI") };
    let ops = cfi_ops(cfi);
    assert!(ops.iter().any(|(op, a)| *op == 0x86 && a[0] * 8 == 56), "{ops:?}");
    assert!(ops.iter().all(|(op, _)| !matches!(op, 0x0c | 0x0d)), "{ops:?}");
}

/// A huge frame with a loop and call keeps the frame record instead of
/// entering the bounded frameless-`rbp` path.
#[test]
fn huge_loop_frame_keeps_the_frame_record() {
    let ir = r#"
decl @use(i64) -> i64 import
func @probe_huge(i64) export {
  ss0 = slot 2000000000 align 8
block0(n: i64):
  p = stack_addr ss0
  store n, p
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  t = call @use(i)
  store t, p
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
"#;
    let cf = compile_fp(ir, FramePointers::MayOmit);
    assert_eq!(cf.code[0], 0x55, "push rbp: {:02x?}", cf.code);
    assert!(cf.code.windows(3).any(|w| w == [0x48, 0x89, 0xe5]), "mov rbp, rsp: {:02x?}", cf.code);
}

/// Size-optimized (`-Os`/`-Oz`) functions keep `rbp` as frame pointer so the
/// `[rbp - disp8]` window and `fp_bias` shrink stack accesses.
#[test]
fn opt_size_loop_with_calls_keeps_frame_record() {
    let ir = r#"
decl @use(i64, i64, i64, i64, i64, i64) -> i64 import
func @loop_call_oz(i64, i64, i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 160 align 8
block0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64):
  p = stack_addr ss0
  store n, p
  z = iconst.i64 0
  jump block1(z, a, b, c, d, e, f)
block1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  t = call @use(s0, s1, s2, s3, s4, s5)
  store t, p
  one = iconst.i64 1
  ni = iadd i, one
  n0 = iadd s0, t
  n1 = iadd s1, t
  n2 = iadd s2, t
  n3 = iadd s3, t
  n4 = iadd s4, t
  n5 = iadd s5, t
  jump block1(ni, n0, n1, n2, n3, n4, n5)
block3:
  ld = load.i64 p
  r0 = iadd s0, s1
  r1 = iadd r0, s2
  r2 = iadd r1, s3
  r3 = iadd r2, s4
  r4 = iadd r3, s5
  r5 = iadd r4, ld
  return r5
}
"#;
    for opt in [forge_ir::OptSize::Size, forge_ir::OptSize::MinSize] {
        let mut m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        m.bodies.iter_mut().find_map(|b| b.as_mut()).unwrap().opt_size = opt;
        let isa = forge_x86_64::X64Isa::new(Triple::parse(LINUX).unwrap()).with_frame_pointers(FramePointers::MayOmit);
        let (_, f) = m.defined_funcs().next().unwrap();
        let cf = forge_codegen::TargetIsa::compile_function(&isa, &m.decls, f, &mut forge_codegen::CodegenContext::default()).unwrap();
        assert_eq!(cf.code[0], 0x55, "{opt:?}: push rbp expected: {:02x?}", cf.code);
        let sets_fp = cf.code.windows(3).any(|w| w == [0x48, 0x89, 0xe5])
            || cf.code.windows(4).any(|w| w == [0x48, 0x8d, 0x6c, 0x24]);
        assert!(sets_fp, "{opt:?}: mov rbp, rsp or biased lea rbp, [rsp + disp8] expected: {:02x?}", cf.code);
    }
}

/// A function whose only calls are outside loops does not allocate `rbp` as a
/// sixth callee-saved GPR when its stack frame benefits from `[rbp - disp8]`.
#[test]
fn call_free_loop_with_outside_call_keeps_frame_record() {
    let ir = r#"
decl @setup(i64) -> i64 import
func @outside_call(i64, i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 160 align 8
block0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64):
  p = stack_addr ss0
  t = call @setup(n)
  store t, p
  store a, p+8
  store b, p+16
  store c, p+24
  store d, p+32
  store e, p+40
  store t, p+48
  store a, p+56
  store b, p+64
  store c, p+72
  z = iconst.i64 0
  jump block1(z, a, b, c, d, e)
block1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  n0 = iadd s0, s1
  n1 = iadd s1, s2
  n2 = iadd s2, s3
  n3 = iadd s3, s4
  n4 = iadd s4, t
  jump block1(ni, n0, n1, n2, n3, n4)
block3:
  l0 = load.i64 p
  l1 = load.i64 p+8
  l2 = load.i64 p+16
  r0 = iadd s0, s1
  r1 = iadd r0, s2
  r2 = iadd r1, s3
  r3 = iadd r2, s4
  r4 = iadd r3, l0
  r5 = iadd r4, l1
  r6 = iadd r5, l2
  return r6
}
"#;
    let cf = compile_fp(ir, FramePointers::MayOmit);
    assert_eq!(cf.code[0], 0x55, "push rbp expected: {:02x?}", cf.code);
    assert!(cf.code.windows(3).any(|w| w == [0x48, 0x89, 0xe5]), "mov rbp, rsp expected: {:02x?}", cf.code);
}

/// A stack-heavy function (`> 128` B slots and many direct slot accesses) keeps
/// `rbp` as its frame pointer even when a loop makes calls, avoiding `[rsp + disp32]`
/// encoding bloat across the frame.
#[test]
fn stack_heavy_loop_with_calls_keeps_frame_record() {
    let ir = r#"
decl @use(i64, i64, i64, i64, i64, i64) -> i64 import
func @stack_heavy(i64, i64, i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 192 align 8
block0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64):
  p = stack_addr ss0
  store a, p
  store b, p+8
  store c, p+16
  store d, p+24
  store e, p+32
  store f, p+40
  store n, p+48
  store a, p+56
  store b, p+64
  store c, p+72
  store d, p+80
  store e, p+88
  z = iconst.i64 0
  jump block1(z, a, b, c, d, e, f)
block1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  t = call @use(s0, s1, s2, s3, s4, s5)
  one = iconst.i64 1
  ni = iadd i, one
  n0 = iadd s0, t
  n1 = iadd s1, t
  n2 = iadd s2, t
  n3 = iadd s3, t
  n4 = iadd s4, t
  n5 = iadd s5, t
  jump block1(ni, n0, n1, n2, n3, n4, n5)
block3:
  l0 = load.i64 p
  l1 = load.i64 p+8
  l2 = load.i64 p+16
  l3 = load.i64 p+24
  l4 = load.i64 p+32
  l5 = load.i64 p+40
  l6 = load.i64 p+48
  l7 = load.i64 p+56
  r0 = iadd s0, s1
  r1 = iadd r0, s2
  r2 = iadd r1, s3
  r3 = iadd r2, s4
  r4 = iadd r3, s5
  r5 = iadd r4, l0
  r6 = iadd r5, l1
  r7 = iadd r6, l2
  r8 = iadd r7, l3
  r9 = iadd r8, l4
  r10 = iadd r9, l5
  r11 = iadd r10, l6
  r12 = iadd r11, l7
  return r12
}
"#;
    let cf = compile_fp(ir, FramePointers::MayOmit);
    assert_eq!(cf.code[0], 0x55, "push rbp expected: {:02x?}", cf.code);
    assert!(cf.code.windows(3).any(|w| w == [0x48, 0x89, 0xe5]), "mov rbp, rsp expected: {:02x?}", cf.code);
}

#[test]
fn sysv_leaf_red_zone_elides_sub_add_rsp_and_respects_all_guards() {
    use forge_codegen::TargetIsa;
    let compile_opts = |ir: &str, triple: &str, fp: FramePointers, disable_redzone: bool| -> CompiledFunction {
        let module = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&module).unwrap();
        let (_, body) = module.defined_funcs().next().unwrap();
        let isa = forge_x86_64::X64Isa::new(Triple::parse(triple).unwrap())
            .with_frame_pointers(fp)
            .with_disable_redzone(disable_redzone);
        isa.compile_function(&module.decls, body, &mut Default::default()).unwrap()
    };

    // (a) Pure SysV leaf with a 16-byte aligned slot (`locals = 24 <= 128` for skew=8):
    // omits `sub rsp` / `add rsp`, accesses `[rsp - 24]` (16-byte aligned since
    // `(rsp_entry - 24) & 15 == 0` when `rsp_entry & 15 == 8`), and uses negative `disp8`.
    let leaf16 = r#"
func @rz16(v128) -> v128 export {
  ss0 = slot 16 align 16
block0(v: v128):
  p = stack_addr ss0
  store v, p
  r = load.v128 p
  return r
}
"#;
    let cf_linux = compile_opts(leaf16, LINUX, FramePointers::NonLeaf, false);
    assert_eq!(count(&cf_linux.code, &[0x48, 0x83, 0xec]), 0, "red-zone leaf must omit sub rsp: {:02x?}", cf_linux.code);
    assert_eq!(count(&cf_linux.code, &[0x48, 0x83, 0xc4]), 0, "red-zone leaf must omit add rsp: {:02x?}", cf_linux.code);
    // Negative disp8 `-24` (`0xe8`) from `[rsp - 24]` preserves 16-byte alignment!
    assert!(
        cf_linux.code.windows(2).any(|w| w == [0x24, (-24i8) as u8]),
        "expected `[rsp - 24]` (16B aligned red-zone disp8) in {:02x?}",
        cf_linux.code
    );

    // Framed red-zone leaf (Darwin / `FramePointers::Always`): keeps `push rbp; mov rbp, rsp; ...; pop rbp; ret`
    // while omitting `sub rsp` and `leave`/`lea rsp`.
    let cf_darwin = compile_opts(leaf16, DARWIN, FramePointers::Always, false);
    assert_eq!(cf_darwin.code[0], 0x55, "Darwin keeps push rbp: {:02x?}", cf_darwin.code);
    assert_eq!(count(&cf_darwin.code, &[0x48, 0x83, 0xec]), 0, "Darwin red-zone leaf must omit sub rsp: {:02x?}", cf_darwin.code);
    assert_eq!(count(&cf_darwin.code, &[0x48, 0x83, 0xc4]), 0, "Darwin red-zone leaf must omit add rsp: {:02x?}", cf_darwin.code);
    assert!(cf_darwin.code.ends_with(&[0x5d, 0xc3]), "framed red-zone leaf ends with `pop rbp; ret`: {:02x?}", cf_darwin.code);

    // Boundary check: 120 bytes with skew=8 (`locals = 120 <= 128`) uses red-zone,
    // while 128 bytes with skew=8 (`locals = 136 > 128`) disables red-zone.
    let cf_120 = compile_opts(&slot_leaf(120), LINUX, FramePointers::NonLeaf, false);
    assert_eq!(count(&cf_120.code, &[0x48, 0x83, 0xec]), 0, "120B fits in red-zone: {:02x?}", cf_120.code);
    let cf_128 = compile_opts(&slot_leaf(128), LINUX, FramePointers::NonLeaf, false);
    assert_eq!(count(&cf_128.code, &[0x48, 0x81, 0xec]), 1, "128B+skew=136B exceeds red-zone and must emit sub rsp: {:02x?}", cf_128.code);

    // (b) `disable_redzone = true` disables red-zone and emits `sub rsp` / `add rsp`.
    let cf_disabled = compile_opts(leaf16, LINUX, FramePointers::NonLeaf, true);
    assert_eq!(count(&cf_disabled.code, &[0x48, 0x83, 0xec, 24]), 1, "disable_redzone must emit sub rsp, 24: {:02x?}", cf_disabled.code);
    assert_eq!(count(&cf_disabled.code, &[0x48, 0x83, 0xc4, 24]), 1, "disable_redzone must emit add rsp, 24: {:02x?}", cf_disabled.code);

    // (c) `-Oz` `mov_ri_compact` must NEVER emit `push imm8; pop r64` (`0x6a imm8 0x58..0x5f`)
    // in a framed red-zone leaf function (would clobber `[rsp - 8]`!).
    let oz_leaf = r#"
func @oz_rz(i64) -> i64 export {
  opt_size z
  ss0 = slot 16 align 8
block0(x: i64):
  p = stack_addr ss0
  store x, p
  c = iconst.i64 42
  y = load.i64 p
  r = iadd y, c
  store r, p+8
  z = load.i64 p+8
  k = iconst.i64 7
  s = imul z, k
  return s
}
"#;
    let cf_oz = compile_opts(oz_leaf, LINUX, FramePointers::Always, false);
    assert_eq!(count(&cf_oz.code, &[0x48, 0x83, 0xec]), 0, "framed -Oz leaf uses red-zone: {:02x?}", cf_oz.code);
    let has_push_imm8 = cf_oz.code.windows(3).any(|w| w[0] == 0x6a && (w[2] & 0xf8) == 0x58);
    assert!(!has_push_imm8, "-Oz mov_ri_compact must NOT emit `push imm8; pop` in a red-zone leaf: {:02x?}", cf_oz.code);

    // (d) Win64 NEVER uses red-zone.
    let cf_win = compile_opts(leaf16, WINDOWS, FramePointers::Always, false);
    assert!(
        count(&cf_win.code, &[0x48, 0x83, 0xec]) >= 1,
        "Win64 must NEVER use red-zone (expected sub rsp): {:02x?}",
        cf_win.code
    );
}

/// The loop of issue #1485: a scan of a byte stream with nine loop-carried
/// values and five that only the turns read. They do not all fit in the GPRs,
/// and the first ones to leave in memory are those that no turn changes. The
/// counters stay in registers: each would cost a store and a reload per turn.
#[test]
fn byte_scan_with_many_counters_keeps_them_in_registers() {
    let ir = r#"
func @scan(i64, i64, i64, i64, i64, i64, i64) -> i64, i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64, v6: i64):
  v10 = iconst.i64 0
  v11 = iconst.i64 -1
  v12 = iadd v1, v0
  jump block1(v0, v10, v10, v10, v11, v10, v10, v10, v10, v10)
block1(v13: i64, v14: i64, v15: i64, v16: i64, v17: i64, v18: i64, v19: i64, v20: i64, v21: i64, v22: i64):
  v23 = icmp eq v12, v13
  brif v23, block10, block2
block2:
  v24 = iconst.i64 1
  v25 = iadd v13, v24
  v26 = load.i8 notrap aligned v25-1
  v27 = uext.i64 v26
  v28 = icmp eq v20, v27
  brif v28, block1(v25, v14, v15, v16, v17, v18, v19, v20, v21, v22), block3
block3:
  v29 = imul v4, v20
  v30 = iadd v29, v27
  v31 = icmp ugt v3, v30
  brif v31, block4, block12
block4:
  v32 = iconst.i64 2
  v33 = ishl v30, v32
  v34 = iadd v2, v33
  v35 = load.i32 notrap aligned v34
  v36 = trunc.i16 v35
  v37 = iconst.i16 65535
  v38 = icmp eq v36, v37
  brif v38, block9, block5
block5:
  v39 = iconst.i32 16
  v40 = ushr v35, v39
  v41 = uext.i64 v36
  brif v40, block6, block8(v10)
block6:
  v42 = uext.i64 v40
  v43 = iadd v11, v42
  v44 = icmp ugt v6, v43
  brif v44, block7, block11
block7:
  v45 = ishl v43, v32
  v46 = iadd v5, v45
  v47 = load.i32 notrap aligned v46
  v48 = uext.i64 v47
  jump block8(v48)
block8(v49: i64):
  v50 = iadd v41, v49
  v51 = iadd v14, v50
  v52 = umin v17, v50
  v53 = icmp ult v21, v50
  v54 = isub v50, v21
  v55 = isub v21, v50
  v56 = select v53, v54, v55
  v57 = iadd v19, v56
  v58 = icmp ne v21, v50
  v59 = uext.i64 v58
  v60 = iadd v18, v59
  v61 = umax v15, v50
  v62 = iconst.i64 128
  v63 = icmp ult v50, v62
  v64 = iadd v22, v24
  v65 = select v63, v64, v10
  v66 = umax v16, v65
  jump block1(v25, v51, v61, v66, v52, v60, v57, v27, v50, v65)
block9:
  return v10, v10
block10:
  v67 = iadd v14, v15
  v68 = iadd v16, v67
  v69 = iadd v17, v68
  v70 = iadd v18, v69
  v71 = iadd v19, v70
  return v12, v71
block11: cold
  return v43, v6
block12: cold
  return v30, v3
}
"#;
    let cf = compile_fp(ir, FramePointers::MayOmit);
    let code = &cf.code;
    assert!(code.starts_with(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x55]), "rbp holds a value: {code:02x?}");
    // Past the load of the byte (`movzx r32, byte [r]`), the start of the
    // turn: `mov [rsp], r64` or `mov [rsp + disp8], r64`, and the reverse.
    let turn = code.windows(2).position(|w| w == [0x0f, 0xb6]).expect("movzx");
    let moves = |opcode: u8| {
        code[turn..].windows(4).filter(|w| w[0] & 0xfb == 0x48 && w[1] == opcode && matches!(w[2] & 0xc7, 0x04 | 0x44) && w[3] == 0x24).count()
    };
    assert!(moves(0x89) <= 2, "{} spill stores: {code:02x?}", moves(0x89));
    assert!(moves(0x8b) <= 6, "{} reloads: {code:02x?}", moves(0x8b));
}
