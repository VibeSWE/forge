use forge_codegen::{CodegenContext, CompiledFunction, DebugFrameBase, TargetIsa, Triple};
use forge_ir::{DebugFunc, DebugInfo, DebugTypeKind, DebugVar};
use forge_x86_64::X64Isa;

const LINUX: &str = "x86_64-unknown-linux-gnu";
const DARWIN: &str = "x86_64-apple-darwin";
const WIN64: &str = "x86_64-pc-windows-msvc";

fn attach_debug_vars(m: &mut forge_ir::Module, func_name: &str, slots: &[u32]) {
    let fid = m.decls.func_by_name(func_name).unwrap();
    let dbg = m.decls.debug.get_or_insert_with(|| {
        Box::new(DebugInfo {
            producer: "test".into(),
            name: "u".into(),
            comp_dir: "/".into(),
            files: vec!["t.rs".into()],
            funcs: Vec::new(),
            vars: Vec::new(),
            ..Default::default()
        })
    });
    dbg.funcs.push(DebugFunc {
        func: fid,
        name: func_name.into(),
        linkage_name: func_name.into(),
        file: 0,
        line: 1,
    });
    for &s in slots {
        dbg.vars.push(DebugVar {
            func: fid,
            name: format!("v{s}"),
            type_name: "i64".into(),
            type_size: 8,
            type_kind: DebugTypeKind::Signed,
            file: 0,
            line: 2,
            arg: s == 0,
            slot: Some(s),
            offset: 0,
        });
    }
    dbg.vars.sort_by_key(|v| v.func);
}

fn compile_fn(m: &forge_ir::Module, name: &str, triple: &str, fast: bool) -> CompiledFunction {
    let fid = m.decls.func_by_name(name).unwrap();
    let f = m.body(fid).unwrap();
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let mut ctx = CodegenContext::default();
    ctx.fast = fast;
    isa.compile_function(&m.decls, f, &mut ctx).unwrap()
}

/// Parses the prologue of an x86-64 function and returns
/// `(has_fp, pushed_callee_bytes, locals_bytes)` where `CFA - final_rsp ==
/// (if has_fp { 16 } else { 8 }) + pushed_callee_bytes + locals_bytes`.
fn parse_x64_prologue(code: &[u8]) -> (bool, i64, i64) {
    let mut i = 0;
    let mut has_fp = false;
    // push rbp (0x55); mov rbp, rsp (48 89 e5) or lea rbp, [rsp + disp]
    if code.get(i..i + 4) == Some(&[0x55, 0x48, 0x89, 0xe5]) {
        has_fp = true;
        i += 4;
    }
    // Callee-saved pushes: 53 (rbx), 55 (rbp), 56 (rsi), 57 (rdi), 41 54..57 (r12..r15)
    let mut pushed = 0i64;
    loop {
        if i < code.len() && matches!(code[i], 0x53 | 0x56 | 0x57) {
            pushed += 8;
            i += 1;
        } else if i + 1 < code.len() && code[i] == 0x41 && matches!(code[i + 1], 0x54..=0x57) {
            pushed += 8;
            i += 2;
        } else {
            break;
        }
    }
    // Local allocation: push rax (0x50 = 8B), sub rsp, imm8 (48 83 ec imm8),
    // sub rsp, imm32 (48 81 ec imm32), or unrolled/looped 4096-byte probes.
    let mut locals = 0i64;
    loop {
        if i < code.len() && code[i] == 0x50 {
            locals += 8;
            break;
        } else if i + 3 < code.len() && code[i..i + 3] == [0x48, 0x83, 0xec] {
            locals += i64::from(code[i + 3] as i8);
            break;
        } else if i + 6 < code.len() && code[i..i + 3] == [0x48, 0x81, 0xec] {
            let imm = i32::from_le_bytes(code[i + 3..i + 7].try_into().unwrap());
            locals += i64::from(imm);
            i += 7;
            // Skip `test [rsp], esp` (85 24 24) if part of probe sequence.
            if code.get(i..i + 3) == Some(&[0x85, 0x24, 0x24]) {
                i += 3;
                continue;
            }
            break;
        } else {
            break;
        }
    }
    (has_fp, pushed, locals)
}

#[test]
fn leaf_without_fp_uses_exact_cfa_offset() {
    let ir = r#"
func @leaf(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  v1 = iconst.i64 42
  store v1, p1
  a = load.i64 p0
  b = load.i64 p1
  r = iadd a, b
  return r
}
"#;
    for fast in [false, true] {
        let mut m = forge_ir::parse::parse_module(ir).unwrap();
        attach_debug_vars(&mut m, "leaf", &[0, 1]);
        let cf = compile_fn(&m, "leaf", LINUX, fast);
        let (has_fp, pushed, locals) = parse_x64_prologue(&cf.code);
        assert!(!has_fp, "fast={fast}: small ELF leaf should omit frame pointer: {:02x?}", cf.code);
        assert_eq!(locals, 0, "fast={fast}: small SysV leaf uses 128B red zone without sub rsp: {:02x?}", cf.code);
        assert_eq!(cf.debug_frame_base, DebugFrameBase::Cfa);
        assert_eq!(cf.debug_slots.len(), 2);
        // Red-zone leaf: CFA = rsp + 8 + pushed, and slots live in the red zone
        // at negative offsets below rsp (for two 8B slots with skew=8, locals=24 -> rsp-24, rsp-16).
        let cfa_dist = 8 + pushed;
        let mut rsp_offs: Vec<i64> = cf.debug_slots.iter().map(|&(_, o)| o + cfa_dist).collect();
        rsp_offs.sort();
        assert_eq!(rsp_offs, [-24, -16], "fast={fast}: pushed={pushed}, debug_slots={:?}", cf.debug_slots);
        // With red-zone disabled, `sub rsp, 24` puts the two slots at rsp+0 and rsp+8.
        let fid = m.decls.func_by_name("leaf").unwrap();
        let f = m.body(fid).unwrap();
        let isa = X64Isa::new(Triple::parse(LINUX).unwrap()).with_disable_redzone(true);
        let mut ctx = CodegenContext::default();
        ctx.fast = fast;
        let cf_no_rz = isa.compile_function(&m.decls, f, &mut ctx).unwrap();
        let (has_fp2, pushed2, locals2) = parse_x64_prologue(&cf_no_rz.code);
        assert!(!has_fp2);
        assert_eq!(locals2, 24);
        let cfa_dist2 = 8 + pushed2 + locals2;
        let mut rsp_offs2: Vec<i64> = cf_no_rz.debug_slots.iter().map(|&(_, o)| o + cfa_dist2).collect();
        rsp_offs2.sort();
        assert_eq!(rsp_offs2, [0, 8], "fast={fast} no-redzone: locals={locals2}, pushed={pushed2}");
    }
}

#[test]
fn leaf_with_callee_saved_pushes_fast_o0_uses_exact_cfa_offset() {
    // Force live values across operations in fast -O0 mode so the leaf pushes
    // callee-saved GPRs while still omitting FP on ELF.
    let ir = r#"
func @leaf_cs(i64, i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64):
  p0 = stack_addr ss0
  store a0, p0
  t0 = iadd a0, a1
  t1 = iadd a1, a2
  t2 = iadd a2, a3
  t3 = iadd a3, a4
  t4 = iadd a4, a5
  t5 = imul t0, t1
  t6 = imul t2, t3
  t7 = imul t4, a5
  t8 = iadd t5, t6
  t9 = iadd t8, t7
  t10 = iadd t9, t0
  t11 = iadd t10, t1
  t12 = iadd t11, t2
  t13 = iadd t12, t3
  t14 = iadd t13, t4
  v0 = load.i64 p0
  r = iadd t14, v0
  return r
}
"#;
    let mut m = forge_ir::parse::parse_module(ir).unwrap();
    attach_debug_vars(&mut m, "leaf_cs", &[0]);
    let cf = compile_fn(&m, "leaf_cs", LINUX, true);
    let (has_fp, pushed, locals) = parse_x64_prologue(&cf.code);
    assert_eq!(cf.debug_frame_base, DebugFrameBase::Cfa);
    let cfa_dist = (if has_fp { 16 } else { 8 }) + pushed + locals;
    let rsp_off = cf.debug_slots[0].1 + cfa_dist;
    assert!(
        (-128..0).contains(&rsp_off) || (0..locals).contains(&rsp_off),
        "has_fp={has_fp} pushed={pushed} locals={locals} cfa_off={} rsp_off={rsp_off}",
        cf.debug_slots[0].1
    );
    // Verify the emitted `mov [rsp + disp8], rdi` (48 89 7c 24 <disp8> or 48 89 3c 24)
    // matches `rsp_off` exactly when !has_fp (including negative red-zone disp8!).
    if !has_fp {
        let store_at_0 = cf.code.windows(4).any(|w| w == [0x48, 0x89, 0x3c, 0x24]);
        let store_at_disp = (-128..128).contains(&rsp_off)
            && rsp_off != 0
            && cf.code.windows(5).any(|w| w == [0x48, 0x89, 0x7c, 0x24, rsp_off as i8 as u8]);
        assert!(
            (rsp_off == 0 && store_at_0) || store_at_disp,
            "emitted store to slot 0 must match rsp_off={rsp_off}: {:02x?}",
            cf.code
        );
    }
}

#[test]
fn non_leaf_large_frame_incoming_args_and_macho_offsets() {
    let ir = r#"
decl @ext(i64) -> i64 import
func @non_leaf(i64, i64, i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64):
  p0 = stack_addr ss0
  store a0, p0
  p1 = stack_addr ss1
  store a6, p1
  c = call @ext(a1)
  v0 = load.i64 p0
  v1 = load.i64 p1
  s = iadd v0, v1
  r = iadd s, c
  return r
}
func @large_frame(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8192 align 8
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  store v0, p1
  a = load.i64 p0
  b = load.i64 p1
  r = iadd a, b
  return r
}
"#;
    for triple in [LINUX, DARWIN] {
        for fast in [false, true] {
            let mut m = forge_ir::parse::parse_module(ir).unwrap();
            attach_debug_vars(&mut m, "non_leaf", &[0, 1]);
            attach_debug_vars(&mut m, "large_frame", &[0, 1]);

            let cf = compile_fn(&m, "non_leaf", triple, fast);
            let (has_fp, pushed, locals) = parse_x64_prologue(&cf.code);
            assert!(has_fp, "{triple} fast={fast}: non-leaf must establish rbp frame");
            assert_eq!(cf.debug_frame_base, DebugFrameBase::Cfa);
            let cfa_dist = 16 + pushed + locals;
            let mut rsp_offs: Vec<i64> = cf.debug_slots.iter().map(|&(_, o)| o + cfa_dist).collect();
            rsp_offs.sort();
            assert_eq!(rsp_offs, [0, 8], "{triple} fast={fast}: pushed={pushed} locals={locals}");

            let lf = compile_fn(&m, "large_frame", triple, fast);
            let (l_fp, l_pushed, l_locals) = parse_x64_prologue(&lf.code);
            assert!(l_fp, "{triple} fast={fast}: large frame (>4 KiB) must establish rbp frame");
            assert!(l_locals >= 8200, "{triple} fast={fast}: l_locals={l_locals}");
            assert_eq!(lf.debug_frame_base, DebugFrameBase::Cfa);
            let l_cfa_dist = 16 + l_pushed + l_locals;
            for &(slot, off) in &lf.debug_slots {
                let rsp_off = off + l_cfa_dist;
                assert!(
                    (0..l_locals).contains(&rsp_off),
                    "{triple} fast={fast}: slot {slot} rsp_off={rsp_off} outside 0..{l_locals}"
                );
            }
        }
    }
}

#[test]
fn realigned_frame_uses_stack_pointer_base() {
    let ir = r#"
func @aligned(i64) -> i64 export {
  ss0 = slot 32 align 32
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  r = load.i64 p0
  return r
}
"#;
    let mut m = forge_ir::parse::parse_module(ir).unwrap();
    attach_debug_vars(&mut m, "aligned", &[0]);
    let cf = compile_fn(&m, "aligned", LINUX, true);
    assert_eq!(cf.debug_frame_base, DebugFrameBase::StackPointer);
    assert_eq!(cf.debug_slots, vec![(0, 0)]);
}

#[test]
fn win64_msvc_uses_rbp_relative_offsets() {
    let ir = r#"
decl @ext(i64) -> i64 import
func @win_fn(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  v1 = iconst.i64 99
  store v1, p1
  c = call @ext(v0)
  a = load.i64 p0
  b = load.i64 p1
  s = iadd a, b
  r = iadd s, c
  return r
}
"#;
    let mut m = forge_ir::parse::parse_module(ir).unwrap();
    attach_debug_vars(&mut m, "win_fn", &[0, 1]);
    let cf = compile_fn(&m, "win_fn", WIN64, true);
    let (has_fp, pushed, locals) = parse_x64_prologue(&cf.code);
    assert!(has_fp, "Win64 non-leaf must establish rbp frame");
    assert_eq!(cf.debug_frame_base, DebugFrameBase::FramePointer);
    // Win64 rbp points to saved rbp, so rsp = rbp - pushed - locals.
    // Slot offsets relative to rsp start at 32 (Win64 32-byte shadow space!).
    let rbp_dist = pushed + locals;
    let mut rsp_offs: Vec<i64> = cf.debug_slots.iter().map(|&(_, o)| o + rbp_dist).collect();
    rsp_offs.sort();
    assert_eq!(rsp_offs, [32, 40], "Win64 slots must sit above 32-byte shadow space: pushed={pushed} locals={locals}");
}

#[test]
fn fast_o0_big_frame_still_shares_slots_when_other_fn_has_debug_vars() {
    let mut ir = String::from(
        "func @has_dbg(i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(v0: i64):\n  p = stack_addr ss0\n  store v0, p\n  r = load.i64 p\n  return r\n}\n",
    );
    ir.push_str("func @big_frame(i64) -> i64 export {\n");
    for i in 0..8 {
        ir.push_str(&format!("  ss{i} = slot 1024 align 8\n"));
    }
    ir.push_str("block0(v0: i64):\n");
    for i in 0..8 {
        ir.push_str(&format!(
            "  p{i} = stack_addr ss{i}\n  lifetime_start ss{i}\n  store v0, p{i}\n  l{i} = load.i64 p{i}\n  lifetime_end ss{i}\n"
        ));
    }
    ir.push_str("  r = iadd l0, l7\n  return r\n}\n");

    let mut m = forge_ir::parse::parse_module(&ir).unwrap();
    attach_debug_vars(&mut m, "has_dbg", &[0]);
    let big = compile_fn(&m, "big_frame", LINUX, true);
    let (_, _, locals) = parse_x64_prologue(&big.code);
    assert!(
        locals <= 1100,
        "big_frame locals must stay ~1032 B via slot coloring, got {locals} B"
    );
    assert!(big.debug_slots.is_empty(), "unrelated function without DebugVars emits no debug_slots");
}
