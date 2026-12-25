//! MSVC C++ EH (`__CxxFrameHandler3`): a function with unwind edges is
//! compiled as its parent and funclets, laid out as one function with
//! several `.pdata` ranges and a `FuncInfo`. These tests check the layout
//! and the tables on any host; the C++ exceptions that run through them
//! are in `crates/forge/tests/e2e_unwind.rs` (`x86_64-pc-windows-msvc`
//! hosts).

use forge_codegen::{
    CodegenContext, CompiledFunction, CxxFuncInfo, CxxHandler, LibCall, RelocKind, RelocTarget, Triple, UnwindInfo, Win64Range,
};
use forge_ir::Module;
use forge_ir::parse::parse_module;
use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget};

const DECLS: &str = "unwind
decl @thrower(i64) -> i64 import
decl @note(i64) import nounwind
decl @_Unwind_Resume(ptr) import cold
";

fn module(body: &str) -> Module {
    let m = parse_module(&format!("{DECLS}{body}")).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    m
}

fn compile(m: &Module, name: &str) -> Result<CompiledFunction, forge_codegen::CodegenError> {
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-pc-windows-msvc").unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default())
}

/// The parent's length, the further ranges and the C++ EH tables.
fn parts(cf: &CompiledFunction) -> (u32, &[Win64Range], &CxxFuncInfo) {
    let UnwindInfo::WindowsX64 { code_len, ranges, cxx: Some(cxx), .. } = &cf.unwind else { panic!("no C++ EH tables: {:?}", cf.unwind) };
    assert!(cf.lsda.is_empty());
    (*code_len, ranges, cxx)
}

/// Offsets of the `call rel32`s to `name`.
fn calls_to(m: &Module, cf: &CompiledFunction, name: &str) -> Vec<u32> {
    let id = m.decls.func_by_name(name).unwrap();
    cf.relocs.iter().filter(|r| r.target == RelocTarget::Func(id) && r.kind == RelocKind::X86CallPc32).map(|r| r.offset - 1).collect()
}

fn find(code: &[u8], at: u32, bytes: &[u8]) -> bool {
    code[at as usize..].starts_with(bytes)
}

fn has(code: &[u8], bytes: &[u8]) -> bool {
    code.windows(bytes.len()).any(|w| w == bytes)
}

/// `jmp rel32` at `at`: its target.
fn jmp_target(code: &[u8], at: u32) -> u32 {
    assert_eq!(code[at as usize], 0xE9);
    let rel = i32::from_le_bytes(code[at as usize + 1..at as usize + 5].try_into().unwrap());
    (at as i64 + 5 + rel as i64) as u32
}

/// mov [rsp+16], rdx; push rbp: the funclet saves the parent's frame where
/// the CRT looks for it.
const FUNCLET_ENTRY: [u8; 6] = [0x48, 0x89, 0x54, 0x24, 0x10, 0x55];
/// mov rbp, rdx
const MOV_RBP_RDX: [u8; 3] = [0x48, 0x89, 0xD5];

const CLEANUP: &str = "func @cleanup(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 100
  v2 = iadd v0, v1
  v3 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v4 = iadd v3, v2
  return v4
block2: cold
  v5 = landingpad
  call @note(v2)
  call @_Unwind_Resume(v5)
  trap 1
}
";

#[test]
fn a_cleanup_runs_in_a_funclet_entered_with_its_selector() {
    let m = module(CLEANUP);
    let cf = compile(&m, "cleanup").unwrap();
    let (parent_len, ranges, cxx) = parts(&cf);
    // push rbp; mov rbp, rsp: the parent keeps its prologue.
    assert!(find(&cf.code, 0, &[0x55, 0x48, 0x89, 0xE5]));
    // mov qword [rbp+d], -2: UnwindHelp.
    assert!(cf.code[..parent_len as usize].windows(8).any(|w| w[..3] == [0x48, 0xC7, 0x45] && w[4..] == [0xFE, 0xFF, 0xFF, 0xFF]));
    // The cleanup funclet, then its entry: mov ecx, 0; jmp funclet.
    let [funclet, entry] = ranges else { panic!("{ranges:?}") };
    assert!(!funclet.handler && !entry.handler);
    assert_eq!(funclet.start % 16, 0);
    assert!(find(&cf.code, funclet.start, &FUNCLET_ENTRY));
    assert!(has(&cf.code[funclet.start as usize..funclet.end as usize], &MOV_RBP_RDX));
    assert!(find(&cf.code, entry.start, &[0xB9, 0, 0, 0, 0]));
    assert_eq!(jmp_target(&cf.code, entry.start + 5), funclet.start);
    assert_eq!(entry.record, [1, 0, 0, 0]);
    // One state: the call to @thrower, which runs the entry.
    assert_eq!(cxx.unwind_map.len(), 1);
    assert_eq!((cxx.unwind_map[0].to_state, cxx.unwind_map[0].action), (-1, Some(entry.start)));
    assert!(cxx.try_blocks.is_empty());
    let [call] = calls_to(&m, &cf, "thrower")[..] else { panic!() };
    assert_eq!(cxx.ip_to_state, [(0, -1), (call + 1, 0), (call + 6, -1)]);
    // The funclet reads the parent's value from the parent's frame.
    let [note] = calls_to(&m, &cf, "note")[..] else { panic!() };
    assert!(note > funclet.start && note < funclet.end);
}

/// The normal code and the cleanup of the first call take the same panic
/// path, whose call may unwind (#1199: tokio's `CurrentThread::shutdown`
/// after tail merging).
const SHARED_PANIC: &str = "func @shared_panic(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = call @thrower(v0)
  invoke block1, unwind block4
block1:
  brif v1, block2, block3
block2: cold
  v10 = call @thrower(v1)
  invoke block6, unwind block7
block3:
  return v2
block4: cold
  v3 = landingpad
  call @note(v0)
  brif v1, block2, block5(v3)
block5(v4: ptr): cold
  call @_Unwind_Resume(v4)
  trap 1
block6: cold
  trap 1
block7: cold
  v5 = landingpad
  jump block5(v5)
}
";

#[test]
fn a_cleanup_runs_a_copy_of_the_panic_path_it_shares_with_the_parent() {
    let m = module(SHARED_PANIC);
    let cf = compile(&m, "shared_panic").unwrap();
    let (parent_len, ranges, cxx) = parts(&cf);
    // The cleanup funclet, then the entries of the two cleanups.
    let [funclet, e0, e1] = ranges else { panic!("{ranges:?}") };
    assert!(!funclet.handler && !e0.handler && !e1.handler);
    assert!(find(&cf.code, funclet.start, &FUNCLET_ENTRY));
    // Both calls of the parent unwind to a cleanup of their own, which
    // continues to the caller.
    assert_eq!(cxx.unwind_map.len(), 2);
    assert!(cxx.unwind_map.iter().all(|s| s.to_state == -1 && s.action.is_some()));
    assert!(cxx.try_blocks.is_empty());
    // The panic's call: in the parent, with a state, and in the funclet.
    let calls = calls_to(&m, &cf, "thrower");
    let (parent, funclet_calls): (Vec<u32>, Vec<u32>) = calls.iter().partition(|&&c| c < parent_len);
    assert_eq!(parent.len(), 2, "{calls:?}");
    assert_eq!(funclet_calls.len(), 1, "{calls:?}");
    assert!(funclet_calls[0] > funclet.start && funclet_calls[0] < funclet.end);
    for c in parent {
        let state = cxx.ip_to_state.iter().rev().find(|&&(ip, _)| ip <= c + 1).unwrap().1;
        assert!(state >= 0, "call at {c}: {:?}", cxx.ip_to_state);
    }
}

const CATCHER: &str = "func @catcher(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 1000
  v2 = iadd v0, v1
  v3 = call @thrower(v0)
  invoke block1, catch block2
block1:
  return v3
block2: cold
  v5 = landingpad
  call @note(v2)
  v7 = iconst.i64 -1
  return v7
}
";

#[test]
fn a_catch_all_funclet_returns_its_landing_in_the_parent() {
    let m = module(CATCHER);
    let cf = compile(&m, "catcher").unwrap();
    let (parent_len, ranges, cxx) = parts(&cf);
    let [funclet] = ranges else { panic!("{ranges:?}") };
    assert!(funclet.handler);
    assert!(find(&cf.code, funclet.start, &FUNCLET_ENTRY));
    // try 0, handler state 1: `catch (...)`, whose funclet frame is
    // push rbp + 32 bytes; the parent's frame is 16 bytes above it.
    let [t] = &cxx.try_blocks[..] else { panic!() };
    assert_eq!((t.try_low, t.try_high, t.catch_high), (0, 0, 1));
    assert_eq!(t.handlers, [CxxHandler { adjectives: 0x40, type_descriptor: None, catch_obj: 0, handler: funclet.start, frame: 8 + 32 + 16 }]);
    assert_eq!(cxx.unwind_map.iter().map(|e| (e.to_state, e.action)).collect::<Vec<_>>(), [(-1, None), (-1, None)]);
    let [call] = calls_to(&m, &cf, "thrower")[..] else { panic!() };
    assert_eq!(cxx.ip_to_state, [(0, -1), (call + 1, 0), (call + 6, -1), (funclet.start, 1)]);
    // lea rax, [catcher + landing]: a block of the parent.
    let id = m.decls.func_by_name("catcher").unwrap();
    let [landing] = cf.relocs.iter().filter(|r| r.target == RelocTarget::Func(id)).collect::<Vec<_>>()[..] else { panic!() };
    assert_eq!(landing.kind, RelocKind::X86PcRel32);
    assert!(landing.offset > funclet.start && landing.offset < funclet.end);
    assert!(landing.addend > call as i64 + 5 && landing.addend < parent_len as i64, "{landing:?}");
}

#[test]
fn a_rust_catch_takes_the_panic_by_reference_and_anything_else_as_null() {
    let src = r#"data @??_7type_info@@6B@ import rodata align 8 = ""
data @__forge_eh_catch_typeinfo weak rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00rust_panic\00" reloc 0 @??_7type_info@@6B@
func @catcher(i64) -> i64 export {
block0(v0: i64):
  v1 = call @thrower(v0)
  invoke block1, catch block2
block1:
  return v1
block2: cold
  v2 = landingpad
  v3 = load.i64 v2
  return v3
}
"#;
    let m = module(src);
    let cf = compile(&m, "catcher").unwrap();
    let (_, ranges, cxx) = parts(&cf);
    let [body, entry] = ranges else { panic!("{ranges:?}") };
    assert!(body.handler && entry.handler);
    let [t] = &cxx.try_blocks[..] else { panic!() };
    let [by_ref, all] = &t.handlers[..] else { panic!() };
    let typeinfo = m.decls.data_by_name("__forge_eh_catch_typeinfo");
    assert_eq!((by_ref.adjectives, by_ref.type_descriptor, by_ref.handler), (0x8, typeinfo, body.start));
    assert!(by_ref.catch_obj > 0);
    // catch (...): mov qword [rdx + catch object], 0; jmp body.
    assert_eq!((all.adjectives, all.type_descriptor, all.handler, all.frame), (0x40, None, entry.start, by_ref.frame));
    assert!(find(&cf.code, entry.start, &[0x48, 0xC7, 0x82]));
    assert_eq!(cf.code[entry.start as usize + 3..entry.start as usize + 11], [by_ref.catch_obj.to_le_bytes(), [0; 4]].concat()[..]);
    assert_eq!(jmp_target(&cf.code, entry.start + 11), body.start);
    // The stub runs in no state, the body in the handler's.
    assert!(cxx.ip_to_state.contains(&(body.start, 1)) && cxx.ip_to_state.contains(&(entry.start, -1)));

    // Without the type descriptor, the module cannot catch Rust panics.
    let m = module(&src[src.find("func @").unwrap()..]);
    let e = compile(&m, "catcher").unwrap_err().to_string();
    assert!(e.contains("__forge_eh_catch_typeinfo"), "{e}");
}

#[test]
fn shapes_without_funclets_are_refused() {
    // A cleanup that continues in a catch handler (what `chain_resumes`
    // makes of a resume into a catch pad on other targets).
    let m = module(
        "func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v2 = call @thrower(v1)
  invoke block3, catch block4
block3:
  return v2
block2: cold
  v3 = landingpad
  call @note(v0)
  jump block5(v3)
block4: cold
  v4 = landingpad
  jump block5(v4)
block5(v5: ptr): cold
  v6 = iconst.i64 -1
  return v6
}
",
    );
    let e = compile(&m, "f").unwrap_err().to_string();
    assert!(e.contains("f: MSVC C++ EH: ") && e.contains("cleanup code continues in the code of catch handler"), "{e}");
}

#[test]
fn i128_values_are_legalized_in_each_piece() {
    // A call returning i128 and the value live into the cleanup: the
    // pieces are outlined from the function as written, then legalized.
    let m = module(
        "decl @wide(i64) -> i128 import
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = call @wide(v0)
  v2 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v3 = trunc.i64 v1
  v4 = iadd v3, v2
  return v4
block2: cold
  v5 = landingpad
  v6 = trunc.i64 v1
  call @note(v6)
  call @_Unwind_Resume(v5)
  trap 1
}
",
    );
    let cf = compile(&m, "f").unwrap();
    let (_, ranges, cxx) = parts(&cf);
    let [funclet, _entry] = ranges else { panic!("{ranges:?}") };
    let [note] = calls_to(&m, &cf, "note")[..] else { panic!() };
    assert!(note > funclet.start && note < funclet.end);
    assert_eq!(cxx.unwind_map.len(), 1);
}

/// Decodes a Win64 `UNWIND_INFO` record into `(pushed_gprs, stack_alloc, saved_xmms)`.
fn decode_win64_unwind(record: &[u8]) -> (u32, u32, u32) {
    assert!(record.len() >= 4 && record[0] == 1, "bad UNWIND_INFO header: {record:?}");
    let count = usize::from(record[2]);
    assert!(record.len() >= 4 + 2 * count, "truncated UNWIND_INFO: {record:?}");
    let mut pushes = 0u32;
    let mut alloc = 0u32;
    let mut xmms = 0u32;
    let mut i = 0;
    while i < count {
        let off = 4 + 2 * i;
        let op = record[off + 1] & 0x0f;
        let info = record[off + 1] >> 4;
        match op {
            0 => {
                // UWOP_PUSH_NONVOL
                pushes += 1;
                i += 1;
            }
            1 => {
                // UWOP_ALLOC_LARGE
                if info == 0 {
                    alloc += u32::from(u16::from_le_bytes([record[off + 2], record[off + 3]])) * 8;
                    i += 2;
                } else {
                    alloc += u32::from_le_bytes(record[off + 2..off + 6].try_into().unwrap());
                    i += 3;
                }
            }
            2 => {
                // UWOP_ALLOC_SMALL
                alloc += (u32::from(info) + 1) * 8;
                i += 1;
            }
            8 => {
                // UWOP_SAVE_XMM128
                xmms += 1;
                i += 2;
            }
            9 => {
                // UWOP_SAVE_XMM128_FAR
                xmms += 1;
                i += 3;
            }
            other => panic!("unexpected unwind op {other} in {record:?}"),
        }
    }
    (pushes, alloc, xmms)
}

const SYSV64_TWO_CLEANUPS: &str = "func @sysv_cleanups(i64) -> i64 sysv64 export {
block0(v0: i64):
  v1 = iconst.i64 100
  v2 = iadd v0, v1
  v3 = call @thrower(v0)
  invoke block1, unwind block3
block1:
  v4 = iconst.i64 200
  v5 = iadd v3, v4
  v6 = call @thrower(v5)
  invoke block2, unwind block4
block2:
  v7 = iadd v6, v2
  return v7
block3: cold
  v8 = landingpad
  call @note(v2)
  call @_Unwind_Resume(v8)
  trap 1
block4: cold
  v9 = landingpad
  call @note(v5)
  call @_Unwind_Resume(v9)
  trap 1
}
";

#[test]
fn sysv64_parent_cleanup_funclets_use_win64_abi() {
    let m = module(SYSV64_TWO_CLEANUPS);
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == "sysv_cleanups").unwrap();
    // Outlining must give funclets the default Win64 calling convention,
    // never the parent's `sysv64`, so the CRT's `ecx` selector and Win64
    // callee-saved registers are respected.
    let outlined = forge_codegen::wineh::outline(f, &m.decls).unwrap().unwrap();
    assert_eq!(outlined.funclets[0].func.sig.call_conv, forge_ir::CallConv::SysV64);
    for fl in &outlined.funclets[1..] {
        assert_eq!(fl.func.sig.call_conv, forge_ir::CallConv::Default);
    }

    let cf = compile(&m, "sysv_cleanups").unwrap();
    let (_, ranges, cxx) = parts(&cf);
    let [funclet, entry0, entry1] = ranges else { panic!("{ranges:?}") };
    assert!(!funclet.handler && !entry0.handler && !entry1.handler);
    assert!(find(&cf.code, entry0.start, &[0xB9, 0, 0, 0, 0]));
    assert_eq!(jmp_target(&cf.code, entry0.start + 5), funclet.start);
    assert!(find(&cf.code, entry1.start, &[0xB9, 1, 0, 0, 0]));
    assert_eq!(jmp_target(&cf.code, entry1.start + 5), funclet.start);

    // The cleanup funclet body dispatches on `ecx` (Win64 param 0), not `edi` (SysV param 0).
    let body = &cf.code[funclet.start as usize..funclet.end as usize];
    assert!(body.starts_with(&FUNCLET_ENTRY));
    assert!(has(body, &MOV_RBP_RDX));
    let reads_ecx = has(body, &[0x85, 0xC9]) || has(body, &[0x83, 0xF9]);
    let reads_edi = has(body, &[0x85, 0xFF]) || has(body, &[0x83, 0xFF]);
    assert!(reads_ecx && !reads_edi, "expected ecx selector dispatch, got {body:02x?}");

    assert_eq!(cxx.unwind_map.len(), 2);
    assert_eq!(cxx.unwind_map[0].action, Some(entry0.start));
    assert_eq!(cxx.unwind_map[1].action, Some(entry1.start));
}

const TRY_IN_CATCH: &str = "func @nested(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = call @thrower(v0)
  invoke block1, catch block2
block1:
  return v2
block2: cold
  v3 = landingpad
  v4 = call @thrower(v1)
  invoke block3, catch block4
block3: cold
  v5 = iadd v4, v0
  return v5
block4: cold
  v6 = landingpad
  call @note(v1)
  v7 = iconst.i64 -2
  return v7
}
";

#[test]
fn try_in_catch_inner_landing_sits_in_outer_funclet() {
    let m = module(TRY_IN_CATCH);
    let cf = compile(&m, "nested").unwrap();
    let (parent_len, ranges, cxx) = parts(&cf);
    assert_eq!(ranges.len(), 2, "{ranges:?}");
    assert!(ranges.iter().all(|r| r.handler));
    assert_eq!(cxx.try_blocks.len(), 2, "{:?}", cxx.try_blocks);

    // Find which try block is outer and which is nested in its catch handler.
    let (outer_try, inner_try) = if cxx.try_blocks[0].try_high < cxx.try_blocks[1].try_low
        && cxx.try_blocks[1].catch_high <= cxx.try_blocks[0].catch_high
    {
        (&cxx.try_blocks[0], &cxx.try_blocks[1])
    } else {
        panic!("expected inner try nested in outer catch: {:?}", cxx.try_blocks);
    };
    let outer_start = outer_try.handlers[0].handler;
    let inner_start = inner_try.handlers[0].handler;
    let outer = ranges.iter().find(|r| r.start == outer_start).unwrap();
    let inner = ranges.iter().find(|r| r.start == inner_start).unwrap();

    // Outer catch funclet returns a landing in the parent; inner catch
    // funclet returns a landing inside the outer catch funclet.
    let id = m.decls.func_by_name("nested").unwrap();
    let outer_landings: Vec<_> = cf
        .relocs
        .iter()
        .filter(|r| r.target == RelocTarget::Func(id) && r.kind == RelocKind::X86PcRel32 && r.offset > outer.start && r.offset < outer.end)
        .collect();
    let inner_landings: Vec<_> = cf
        .relocs
        .iter()
        .filter(|r| r.target == RelocTarget::Func(id) && r.kind == RelocKind::X86PcRel32 && r.offset > inner.start && r.offset < inner.end)
        .collect();
    assert_eq!(outer_landings.len(), 1, "{outer_landings:?}");
    assert_eq!(inner_landings.len(), 1, "{inner_landings:?}");
    assert!(outer_landings[0].addend > 0 && outer_landings[0].addend < i64::from(parent_len), "{outer_landings:?}");
    assert!(
        inner_landings[0].addend > i64::from(outer.start) && inner_landings[0].addend < i64::from(outer.end),
        "inner landing {:?} must sit inside outer funclet {outer:?}",
        inner_landings[0],
    );

    // The inner call sits in the outer funclet and maps to the inner try's state.
    let calls = calls_to(&m, &cf, "thrower");
    let inner_call = calls.iter().copied().find(|&c| c > outer.start && c < outer.end).expect("inner @thrower call in outer funclet");
    assert!(cxx.ip_to_state.contains(&(inner_call + 1, inner_try.try_low)), "{:?}", cxx.ip_to_state);
}

// Both calls that run the cleanup are in catch funclets. There is no
// invoke edge to the final handler's landing in the parent itself.
const SIBLING_CALLS: &str = "
  x = call @thrower(a)
  invoke block1, catch block3
block1:
  y = call @thrower(b)
  invoke block2, catch block4
block3: cold
  e = landingpad
  z = call @thrower(b)
  invoke block9, unwind block5
block4: cold
  f = landingpad
  w = call @thrower(a)
  invoke block9, unwind block6
";

const SHARED_RESUME: &str = "
block5: cold
  g = landingpad
  jump block7(g)
block6: cold
  h = landingpad
  jump block7(h)
block7(p: ptr): cold
  call @note(a)
  call @_Unwind_Resume(p)
  invoke block9, catch block8
block9: cold
  trap 1
block8: cold
  i = landingpad
";

/// The continuation address returned by the shared catch handler.
fn shared_landing(m: &Module, cf: &CompiledFunction) -> usize {
    let (parent_len, ranges, cxx) = parts(cf);
    let start = cxx.try_blocks.last().unwrap().handlers[0].handler;
    let handler = ranges.iter().find(|r| r.start == start).unwrap();
    let id = m.decls.func_by_name("siblings").unwrap();
    let landing = cf
        .relocs
        .iter()
        .find(|r| r.target == RelocTarget::Func(id) && r.kind == RelocKind::X86PcRel32 && (start..handler.end).contains(&r.offset))
        .expect("shared catch handler must return a landing address");
    assert!((1..i64::from(parent_len)).contains(&landing.addend));
    landing.addend as usize
}

#[test]
fn a_shared_landing_reached_only_from_handlers_has_code_in_the_parent() {
    let m = module(&format!("func @siblings(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
{SIBLING_CALLS}
block2:
  return y
{SHARED_RESUME}
  return a
}}"));
    let cf = compile(&m, "siblings").unwrap();
    let (_, _, cxx) = parts(&cf);
    let [left, right, shared] = &cxx.try_blocks[..] else { panic!("{cxx:?}") };
    assert!(shared.try_low < left.try_low && left.catch_high < right.try_low && right.catch_high <= shared.try_high);
    shared_landing(&m, &cf);
}

fn check_loop_after_shared_resume(calls: &str) {
    let m = module(&format!("func @siblings(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
{calls}
block2:
  z0 = iconst.i64 0
  jump block10(z0, y)
{SHARED_RESUME}
  z1 = iconst.i64 0
  z2 = iconst.i64 7
  jump block10(z1, z2)
block10(j: i64, s: i64):
  v0 = load.v128 volatile a
  v1 = load.v128 volatile a+16
  f0 = vfabs.f32x4 v0
  f1 = vfabs.f32x4 v1
  sum = vfadd.f32x4 f0, f1
  store volatile sum, a+32
  k = iconst.i64 81985529216486895
  m = imul s, k
  q = bxor m, j
  one = iconst.i64 1
  j2 = iadd j, one
  c = icmp ult j2, b
  brif c, block10(j2, q), block11
block11:
  return q
}}"));
    let cf = compile(&m, "siblings").unwrap();
    let landing = shared_landing(&m, &cf);
    let parent = &cf.code[..parts(&cf).0 as usize];
    // The cold landing reloads the two block arguments and jumps back
    // into the loop. Its target must include the movabs before imul.
    let jump = landing + parent[landing..].iter().position(|&b| b == 0xEB).expect("short jump into the loop");
    let header = (jump + 2).checked_add_signed(parent[jump + 1] as i8 as isize).unwrap();
    let body = &parent[header..landing];
    let mul = body.windows(2).position(|w| w == [0x0F, 0xAF]).expect("imul");
    assert!(has(&body[..mul], &0x0123_4567_89ab_cdef_u64.to_le_bytes()), "{body:02x?}");
    // Both vfabs instructions must read their sign mask inside the loop.
    let [mask] = &cf.constants[..] else { panic!("{:?}", cf.constants) };
    assert_eq!(mask.refs.len(), 2);
    assert!(mask.refs.iter().all(|&at| (header..landing).contains(&(at as usize))));
}

#[test]
fn a_loop_after_sibling_catches_materializes_its_constants() {
    check_loop_after_shared_resume(SIBLING_CALLS);
}

#[test]
fn a_loop_after_parent_cleanups_materializes_its_constants() {
    // The CRT skips the individual cleanup pads on the way back to the
    // parent and jumps straight to the shared landing.
    check_loop_after_shared_resume(
        "  x = call @thrower(a)
  invoke block1, unwind block5
block1:
  y = call @thrower(b)
  invoke block2, unwind block6
",
    );
}

#[test]
fn a_shared_landing_returns_the_original_struct_return_pointer() {
    let m = module(&format!("func @siblings(ptr sret, i64, i64) export {{
block0(r: ptr, a: i64, b: i64):
{SIBLING_CALLS}
block2:
  call @note(y)
  trap 1
{SHARED_RESUME}
  seven = iconst.i64 7
  store seven, r
  return
}}"));
    let cf = compile(&m, "siblings").unwrap();
    let landing = shared_landing(&m, &cf);
    // mov rax, [rbp+d] must read the same slot that mov [rbp+d], rcx
    // filled before the first call, even when only the handler returns.
    let first_call = calls_to(&m, &cf, "thrower")[0] as usize;
    assert!(find(&cf.code, landing as u32, &[0x48, 0x8B, 0x45]));
    let disp = cf.code[landing + 3];
    assert!(has(&cf.code[..first_call], &[0x48, 0x89, 0x4D, disp]));
}

fn xmm_saving_catch_ir() -> String {
    let mut s = String::from(
        "func @xmm_catch(i64, f64, f64) -> f64 export {\n\
         block0(v0: i64, v1: f64, v2: f64):\n\
           v3 = call @thrower(v0)\n\
           invoke block1, catch block2\n\
         block1:\n\
           return v1\n\
         block2: cold\n\
           v4 = landingpad\n",
    );
    for k in 0..8 {
        s += &format!("  fk{k} = fconst.f64 {:#x}\n  x{k} = fmul v1, fk{k}\n  y{k} = fadd x{k}, v2\n", (k as f64 + 1.5).to_bits());
    }
    s += "  call @note(v0)\n";
    let mut acc = String::from("y0");
    for k in 1..8 {
        s += &format!("  acc{k} = fadd {acc}, y{k}\n");
        acc = format!("acc{k}");
    }
    s += &format!("  return {acc}\n}}\n");
    s
}

#[test]
fn catch_funclet_saving_xmm_registers_adjusts_disp_frame() {
    let ir = xmm_saving_catch_ir();
    let m = module(&ir);
    let cf = compile(&m, "xmm_catch").unwrap();
    let (_, ranges, cxx) = parts(&cf);
    let [funclet] = ranges else { panic!("{ranges:?}") };
    assert!(funclet.handler);

    let (pushes, alloc, xmms) = decode_win64_unwind(&funclet.record);
    assert!(xmms > 0, "expected callee-saved XMM registers in funclet unwind record: {:?}", funclet.record);

    let [t] = &cxx.try_blocks[..] else { panic!() };
    let [h] = &t.handlers[..] else { panic!() };
    // dispFrame = funclet's pushes + stack allocation + 16 (return address + rcx home to [entry_rsp+16]).
    assert_eq!(h.frame, 8 * pushes + alloc + 16);
    assert!(h.frame > 8 + 32 + 16, "expected XMM saves to grow dispFrame beyond minimal 56, got {}", h.frame);
}

fn large_funclet_ir() -> String {
    // 530 i64 values live across `call @note(v0)` inside the catch funclet
    // force > 4096 bytes of spills in the funclet's own frame.
    let n = 530;
    let mut s = String::from(
        "func @big_catch(i64) -> i64 export {\n\
         block0(v0: i64):\n\
           v1 = call @thrower(v0)\n\
           invoke block1, catch block2\n\
         block1:\n\
           return v1\n\
         block2: cold\n\
           v2 = landingpad\n",
    );
    for k in 0..n {
        s += &format!("  c{k} = iconst.i64 {}\n  w{k} = iadd v0, c{k}\n", k + 7);
    }
    s += "  call @note(v0)\n";
    let mut acc = String::from("w0");
    for k in 1..n {
        s += &format!("  s{k} = iadd {acc}, w{k}\n");
        acc = format!("s{k}");
    }
    s += &format!("  return {acc}\n}}\n");
    s
}

#[test]
fn large_funclet_frame_calls_chkstk_and_preserves_rdx() {
    let ir = large_funclet_ir();
    let m = module(&ir);
    let cf = compile(&m, "big_catch").unwrap();
    let (_, ranges, cxx) = parts(&cf);
    let [funclet] = ranges else { panic!("{ranges:?}") };
    assert!(funclet.handler);

    let (pushes, alloc, _) = decode_win64_unwind(&funclet.record);
    assert!(alloc >= 4096, "expected funclet frame >= 4096 bytes, got {alloc}");

    let chkstk: Vec<u32> = cf
        .relocs
        .iter()
        .filter(|r| {
            r.target == RelocTarget::LibCall(LibCall::WinChkstkMsvc)
                && r.kind == RelocKind::X86CallPc32
                && r.offset > funclet.start
                && r.offset < funclet.end
        })
        .map(|r| r.offset - 1)
        .collect();
    assert_eq!(chkstk.len(), 1, "expected one __chkstk call in funclet: {chkstk:?}");
    let chkstk_at = chkstk[0];

    // The funclet saves rdx before pushing, calls __chkstk (which preserves rdx
    // on MSVC), allocates the stack, and then moves rdx into rbp.
    assert!(find(&cf.code, funclet.start, &FUNCLET_ENTRY));
    let after_chkstk = &cf.code[chkstk_at as usize + 5..funclet.end as usize];
    assert!(has(after_chkstk, &MOV_RBP_RDX), "expected `mov rbp, rdx` after __chkstk");

    let [t] = &cxx.try_blocks[..] else { panic!() };
    let [h] = &t.handlers[..] else { panic!() };
    assert_eq!(h.frame, 8 * pushes + alloc + 16);
    assert!(h.frame >= 4096 + 16);
}

const STACK_PROTECTED_PARENT: &str = "func @guarded(i64) -> i64 export {
  stack_protector all
  ss0 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1
  v2 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v3 = load.i64 v1
  v4 = iadd v2, v3
  return v4
block2: cold
  v5 = landingpad
  v6 = load.i64 v1
  call @note(v6)
  call @_Unwind_Resume(v5)
  trap 1
}
";

#[test]
fn stack_protected_parent_preserves_funclets() {
    let m = module(STACK_PROTECTED_PARENT);
    let cf = compile(&m, "guarded").unwrap();
    let (parent_len, ranges, cxx) = parts(&cf);
    let [funclet, entry] = ranges else { panic!("{ranges:?}") };
    assert!(!funclet.handler && !entry.handler);

    // Parent gets the MSVC security cookie guard and check; funclets do not.
    let has_cookie = cf.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::SecurityCookie) && r.offset < parent_len);
    let has_check = cf.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::SecurityCheckCookie) && r.offset < parent_len);
    assert!(has_cookie && has_check, "expected __security_cookie & __security_check_cookie in parent: {:?}", cf.relocs);
    let funclet_cookie = cf.relocs.iter().any(|r| {
        matches!(r.target, RelocTarget::LibCall(LibCall::SecurityCookie | LibCall::SecurityCheckCookie)) && r.offset >= parent_len
    });
    assert!(!funclet_cookie, "funclets must not emit stack protector checks");

    // Parent still initializes UnwindHelp to -2 and unwind map points to entry.
    assert!(cf.code[..parent_len as usize].windows(8).any(|w| w[..3] == [0x48, 0xC7, 0x45] && w[4..] == [0xFE, 0xFF, 0xFF, 0xFF]));
    assert_eq!(cxx.unwind_map.len(), 1);
    assert_eq!(cxx.unwind_map[0].action, Some(entry.start));
}

#[test]
fn coff_round_trip_validates_every_funclet_shape() {
    let triple = Triple::parse("x86_64-pc-windows-msvc").unwrap();
    let opts = forge_object::ObjectOptions { unwind_info: true, ..Default::default() };

    let emit_and_check = |src: &str, name: &str| -> CompiledFunction {
        let m = module(src);
        let id = m.decls.func_by_name(name).unwrap();
        let cf = compile(&m, name).unwrap();
        let bytes = forge_object::write_object(&triple, &m.decls, &[(id, cf.clone())], &opts)
            .unwrap_or_else(|e| panic!("{name}: COFF validation failed: {e}"));
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(obj.section_by_name(".text").is_some(), "{name}: missing .text");
        assert!(obj.section_by_name(".pdata").is_some(), "{name}: missing .pdata");
        let xdata = obj.section_by_name(".xdata").unwrap_or_else(|| panic!("{name}: missing .xdata"));
        let has_cxx_handler = xdata.relocations().any(|(_, r)| {
            let RelocationTarget::Symbol(sym) = r.target() else { return false };
            obj.symbol_by_index(sym).ok().and_then(|s| s.name().ok()) == Some("__CxxFrameHandler3")
        });
        assert!(has_cxx_handler, "{name}: .xdata must reference __CxxFrameHandler3");
        cf
    };

    // 1. Cleanup
    emit_and_check(CLEANUP, "cleanup");
    // 2. Catch-all
    emit_and_check(CATCHER, "catcher");
    // 3. Rust panic catch with typeinfo + catch-all stub
    let rust_catch = r#"data @??_7type_info@@6B@ import rodata align 8 = ""
data @__forge_eh_catch_typeinfo weak rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00rust_panic\00" reloc 0 @??_7type_info@@6B@
func @rust_catcher(i64) -> i64 export {
block0(v0: i64):
  v1 = call @thrower(v0)
  invoke block1, catch block2
block1:
  return v1
block2: cold
  v2 = landingpad
  v3 = load.i64 v2
  return v3
}
"#;
    emit_and_check(rust_catch, "rust_catcher");
    // 4. SysV64 parent with two cleanups
    emit_and_check(SYSV64_TWO_CLEANUPS, "sysv_cleanups");
    // 5. Try-in-catch
    emit_and_check(TRY_IN_CATCH, "nested");
    // 6. Catch funclet saving XMM registers
    emit_and_check(&xmm_saving_catch_ir(), "xmm_catch");
    // 7. Large funclet frame (>= 4096B with __chkstk)
    emit_and_check(&large_funclet_ir(), "big_catch");
    // 8. Stack-protected parent
    emit_and_check(STACK_PROTECTED_PARENT, "guarded");
    // 9. Piece ending in `call; nop` with no trailing entry stubs (no IP-map past code)
    let call_at_end = "no_trap_after_noreturn
unreachable_traps
func @tail_throw(i64) -> i64 export {
block0(v0: i64):
  brif v0, block1, block4
block4:
  return v0
block1: cold
  v1 = call @thrower(v0)
  invoke block2, catch block3
block2: cold
  trap 1
block3: cold
  v2 = landingpad
  v3 = iconst.i64 -1
  return v3
}
";
    emit_and_check(call_at_end, "tail_throw");
    // 10. Piece with a 32-byte aligned tight loop preserves piece alignment
    let aligned_loop = "func @loop_and_catch(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(i: i64, acc: i64):
  nacc = iadd acc, i
  one = iconst.i64 1
  ni = iadd i, one
  more = icmp ult ni, v0
  brif more, block1(ni, nacc), block2
block2:
  v2 = call @thrower(nacc)
  invoke block3, catch block4
block3:
  return v2
block4: cold
  v3 = landingpad
  call @note(nacc)
  v4 = iconst.i64 -1
  return v4
}
";
    let cf = emit_and_check(aligned_loop, "loop_and_catch");
    // 11. A cleanup that shares a panic path with the parent
    emit_and_check(SHARED_PANIC, "shared_panic");
    assert!(cf.align >= 32, "expected 32-byte loop alignment to be preserved, got {}", cf.align);
}

/// Issue #1360: a 48-arm exhaustive match on Windows MSVC where each arm
/// binds two 32 KiB structs (plus a 64 KiB sret tuple) with cleanup funclets
/// must still color its disjoint scoped slots so the parent frame stays O(1
/// arm) instead of blowing past Windows' 2 MiB test stack.
#[test]
fn msvc_funclets_color_disjoint_48_arm_match_slots() {
    let arms = 48usize;
    let mut body = String::from(
        "decl @make_pair(ptr sret, i64) import\n\
         decl @mutate(ptr, i64) import\n\
         decl @drop_state(ptr) import\n\
         func @dispatch_48(i64) -> i64 export {\n",
    );
    for k in 0..arms {
        body += &format!("  ss{} = slot 65536 align 8\n", k * 3);
        body += &format!("  ss{} = slot 32768 align 8\n", k * 3 + 1);
        body += &format!("  ss{} = slot 32768 align 8\n", k * 3 + 2);
    }
    let exit_blk = arms * 3 + 1;
    let cases: Vec<String> = (0..arms).map(|k| format!("{k}: block{}", k * 3 + 1)).collect();
    body += &format!(
        "block0(v0: i64):\n  z = iconst.i64 0\n  switch v0, block{exit_blk}(z) [{}]\n",
        cases.join(", ")
    );
    for k in 0..arms {
        let (st, sa, sb) = (k * 3, k * 3 + 1, k * 3 + 2);
        let (b_arm, b_cont, b_clean) = (k * 3 + 1, k * 3 + 2, k * 3 + 3);
        body += &format!(
            "block{b_arm}:\n\
              lifetime_start ss{st}\n\
              k{k} = iconst.i64 {k}\n\
              pt{k} = stack_addr ss{st}\n\
              call @make_pair(pt{k}, k{k})\n\
              lifetime_start ss{sa}\n\
              pa{k} = stack_addr ss{sa}\n\
              sz{k} = iconst.i64 32768\n\
              memcpy pa{k}, pt{k}, sz{k}\n\
              lifetime_start ss{sb}\n\
              pb{k} = stack_addr ss{sb}\n\
              ptb{k} = stack_addr ss{st}+32768\n\
              memcpy pb{k}, ptb{k}, sz{k}\n\
              lifetime_end ss{st}\n\
              call @mutate(pa{k}, k{k})\n\
              invoke block{b_cont}, unwind block{b_clean}\n\
            block{b_cont}:\n\
              la{k} = load.i64 pa{k}\n\
              lb{k} = load.i64 pb{k}\n\
              r{k} = iadd la{k}, lb{k}\n\
              call @drop_state(pb{k})\n\
              call @drop_state(pa{k})\n\
              lifetime_end ss{sb}\n\
              lifetime_end ss{sa}\n\
              jump block{exit_blk}(r{k})\n\
            block{b_clean}: cold\n\
              lp{k} = landingpad\n\
              call @drop_state(pb{k})\n\
              call @drop_state(pa{k})\n\
              call @_Unwind_Resume(lp{k})\n\
              trap 1\n"
        );
    }
    body += &format!("block{exit_blk}(res: i64):\n  return res\n}}\n");

    let m = module(&body);
    let cf = compile(&m, "dispatch_48").unwrap();
    let UnwindInfo::WindowsX64 { record, ranges, cxx: Some(_), .. } = &cf.unwind else {
        panic!("expected MSVC C++ EH funclets: {:?}", cf.unwind);
    };
    assert!(!ranges.is_empty(), "expected cleanup funclet ranges");
    let (_, alloc, _) = decode_win64_unwind(record);
    // Uncolored: 48 * 128 KiB = 6 MiB. Colored: ~128 KiB + EH/demoted overhead.
    assert!(
        (131_072..262_144).contains(&alloc),
        "expected colored parent frame in [128 KiB, 256 KiB), got {alloc} bytes"
    );
}

/// Soundness: under MSVC EH funclets, a slot written before an `invoke` and
/// read only inside a catch funclet must NOT share frame memory with a slot
/// written by the invoking call.
#[test]
fn msvc_funclets_do_not_merge_slot_live_into_catch_funclet() {
    let body = "decl @fill(ptr, i64) import
func @keep_both(i64) -> i64 export {
  ss0 = slot 4096 align 8
  ss1 = slot 4096 align 8
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  call @fill(p1, v0)
  invoke block1, catch block2
block1:
  v1 = load.i64 p1
  return v1
block2: cold
  lp = landingpad
  v2 = load.i64 p0
  return v2
}
";
    let m = module(body);
    let cf = compile(&m, "keep_both").unwrap();
    let UnwindInfo::WindowsX64 { record, cxx: Some(_), .. } = &cf.unwind else {
        panic!("expected MSVC C++ EH funclets: {:?}", cf.unwind);
    };
    let (_, alloc, _) = decode_win64_unwind(record);
    assert!(
        alloc >= 8192,
        "overlapping parent/catch slots must not share memory (expected >= 8192 B, got {alloc} B)"
    );
}

#[test]
fn msvc_funclets_fast_o0_preserves_slot_coloring_and_eh_tables() {
    let compile_fast = |m: &Module, name: &str| {
        let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).unwrap();
        let isa = forge_x86_64::isa(Triple::parse("x86_64-pc-windows-msvc").unwrap());
        let mut ctx = CodegenContext::default();
        ctx.fast = true;
        isa.compile_function(&m.decls, f, &mut ctx).unwrap()
    };

    // 1. Cleanup and catch funclets still produce valid C++ EH tables under fast -O0.
    let m_clean = module(CLEANUP);
    let cf_clean = compile_fast(&m_clean, "cleanup");
    let (_, ranges_clean, cxx_clean) = parts(&cf_clean);
    assert_eq!(ranges_clean.len(), 2);
    assert_eq!(cxx_clean.unwind_map.len(), 1);

    let m_catch = module(CATCHER);
    let cf_catch = compile_fast(&m_catch, "catcher");
    let (_, ranges_catch, cxx_catch) = parts(&cf_catch);
    assert_eq!(ranges_catch.len(), 1);
    assert_eq!(cxx_catch.try_blocks.len(), 1);

    // 2. 48-arm match with cleanup funclets (#1362): fast -O0 MUST still run
    // pre-outlining stack-slot coloring so the parent frame stays compact.
    let arms = 48usize;
    let mut body = String::from(
        "decl @make_pair(ptr sret, i64) import\n\
         decl @mutate(ptr, i64) import\n\
         decl @drop_state(ptr) import\n\
         func @dispatch_48(i64) -> i64 export {\n",
    );
    for k in 0..arms {
        body += &format!("  ss{} = slot 65536 align 8\n", k * 3);
        body += &format!("  ss{} = slot 32768 align 8\n", k * 3 + 1);
        body += &format!("  ss{} = slot 32768 align 8\n", k * 3 + 2);
    }
    let exit_blk = arms * 3 + 1;
    let cases: Vec<String> = (0..arms).map(|k| format!("{k}: block{}", k * 3 + 1)).collect();
    body += &format!(
        "block0(v0: i64):\n  z = iconst.i64 0\n  switch v0, block{exit_blk}(z) [{}]\n",
        cases.join(", ")
    );
    for k in 0..arms {
        let (st, sa, sb) = (k * 3, k * 3 + 1, k * 3 + 2);
        let (b_arm, b_cont, b_clean) = (k * 3 + 1, k * 3 + 2, k * 3 + 3);
        body += &format!(
            "block{b_arm}:\n\
              lifetime_start ss{st}\n\
              k{k} = iconst.i64 {k}\n\
              pt{k} = stack_addr ss{st}\n\
              call @make_pair(pt{k}, k{k})\n\
              lifetime_start ss{sa}\n\
              pa{k} = stack_addr ss{sa}\n\
              sz{k} = iconst.i64 32768\n\
              memcpy pa{k}, pt{k}, sz{k}\n\
              lifetime_start ss{sb}\n\
              pb{k} = stack_addr ss{sb}\n\
              ptb{k} = stack_addr ss{st}+32768\n\
              memcpy pb{k}, ptb{k}, sz{k}\n\
              lifetime_end ss{st}\n\
              call @mutate(pa{k}, k{k})\n\
              invoke block{b_cont}, unwind block{b_clean}\n\
            block{b_cont}:\n\
              la{k} = load.i64 pa{k}\n\
              lb{k} = load.i64 pb{k}\n\
              r{k} = iadd la{k}, lb{k}\n\
              call @drop_state(pb{k})\n\
              call @drop_state(pa{k})\n\
              lifetime_end ss{sb}\n\
              lifetime_end ss{sa}\n\
              jump block{exit_blk}(r{k})\n\
            block{b_clean}: cold\n\
              lp{k} = landingpad\n\
              call @drop_state(pb{k})\n\
              call @drop_state(pa{k})\n\
              call @_Unwind_Resume(lp{k})\n\
              trap 1\n"
        );
    }
    body += &format!("block{exit_blk}(res: i64):\n  return res\n}}\n");

    let m_48 = module(&body);
    let cf_48 = compile_fast(&m_48, "dispatch_48");
    let UnwindInfo::WindowsX64 { record, ranges, cxx: Some(_), .. } = &cf_48.unwind else {
        panic!("expected MSVC C++ EH funclets under fast -O0: {:?}", cf_48.unwind);
    };
    assert!(!ranges.is_empty());
    let (_, alloc, _) = decode_win64_unwind(record);
    assert!(
        (131_072..262_144).contains(&alloc),
        "fast -O0 must preserve MSVC funclet slot coloring in [128 KiB, 256 KiB), got {alloc} bytes"
    );

    // 3. Overlapping parent/catch slots stay disjoint under fast -O0 too.
    let m_keep = module(
        "decl @fill(ptr, i64) import\n\
         func @keep_both(i64) -> i64 export {\n\
           ss0 = slot 4096 align 8\n\
           ss1 = slot 4096 align 8\n\
         block0(v0: i64):\n\
           p0 = stack_addr ss0\n\
           store v0, p0\n\
           p1 = stack_addr ss1\n\
           call @fill(p1, v0)\n\
           invoke block1, catch block2\n\
         block1:\n\
           v1 = load.i64 p1\n\
           return v1\n\
         block2: cold\n\
           lp = landingpad\n\
           v2 = load.i64 p0\n\
           return v2\n\
         }\n",
    );
    let cf_keep = compile_fast(&m_keep, "keep_both");
    let UnwindInfo::WindowsX64 { record, cxx: Some(_), .. } = &cf_keep.unwind else {
        panic!("expected MSVC C++ EH funclets: {:?}", cf_keep.unwind);
    };
    let (_, alloc_keep, _) = decode_win64_unwind(record);
    assert!(alloc_keep >= 8192, "overlapping parent/catch slots merged under fast -O0: {alloc_keep}");
}
