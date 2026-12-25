use forge_codegen::{CodegenContext, Triple};
use forge_ir::builder::{FunctionBuilder, SsaState};
use forge_ir::{
    AtomicOrdering, AtomicRmwOp, BinaryOp, DataKind, DataReloc, FloatCC, Function, IntCC, Linkage,
    MemFlags, MemOpKind, Module, OverflowOp, Signature, Symbol, Type, UnaryOp,
};

use crate::abi::{lower_sig, varargs_layout};
use crate::cfg::{CfgPlan, analyze_cfg};
use crate::encode::{
    ValType, patch_sleb32_padded5, patch_uleb32_padded5, sleb32, sleb32_padded5, sleb64, uleb32,
    uleb32_padded5,
};
use crate::isa;
use crate::object;

// ------------------------------------------------------------------ binary parser for validation

fn read_uleb(b: &[u8], i: &mut usize) -> u32 {
    let mut res = 0u32;
    let mut shift = 0u32;
    loop {
        let byte = b[*i];
        *i += 1;
        res |= u32::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return res;
        }
        shift += 7;
    }
}

fn read_sleb32(b: &[u8], i: &mut usize) -> i32 {
    let mut res = 0i32;
    let mut shift = 0u32;
    loop {
        let byte = b[*i];
        *i += 1;
        res |= i32::from(byte & 0x7F) << shift;
        shift += 7;
        if (byte & 0x80) == 0 {
            if shift < 32 && (byte & 0x40) != 0 {
                res |= !0i32 << shift;
            }
            return res;
        }
    }
}

fn read_sleb64(b: &[u8], i: &mut usize) -> i64 {
    let mut res = 0i64;
    let mut shift = 0u32;
    loop {
        let byte = b[*i];
        *i += 1;
        res |= i64::from(byte & 0x7F) << shift;
        shift += 7;
        if (byte & 0x80) == 0 {
            if shift < 64 && (byte & 0x40) != 0 {
                res |= !0i64 << shift;
            }
            return res;
        }
    }
}

#[derive(Debug)]
struct ParsedWasmObj {
    section_ids: Vec<u8>,
    custom_names: Vec<String>,
    linking_version: Option<u32>,
    sym_count: usize,
    seg_count: usize,
    code_relocs: Vec<(u8, u32, u32)>,
    data_relocs: Vec<(u8, u32, u32)>,
    features: Vec<String>,
}

fn validate_wasm_object(bytes: &[u8]) -> ParsedWasmObj {
    assert!(bytes.len() >= 8, "object too short");
    assert_eq!(&bytes[0..8], b"\0asm\x01\x00\x00\x00", "bad wasm magic/version");

    let mut i = 8;
    let mut section_ids = Vec::new();
    let mut custom_names = Vec::new();
    let mut linking_version = None;
    let mut sym_count = 0usize;
    let mut seg_count = 0usize;
    let mut code_relocs = Vec::new();
    let mut data_relocs = Vec::new();
    let mut features = Vec::new();
    let mut code_sec_idx = None;
    let mut data_sec_idx = None;

    let mut std_order = 0u8;
    while i < bytes.len() {
        let sec_idx = section_ids.len() as u32;
        let sid = bytes[i];
        i += 1;
        let slen = read_uleb(bytes, &mut i) as usize;
        let end = i + slen;
        assert!(end <= bytes.len(), "section {sid} overflows object");
        section_ids.push(sid);

        if sid != 0 {
            // Standard sections appear in canonical order (with DataCount=12 before Code=10).
            let ord = match sid {
                12 => 95,
                10 => 100,
                11 => 110,
                other => other * 10,
            };
            assert!(ord > std_order, "out-of-order standard section {sid}");
            std_order = ord;
            if sid == 10 {
                code_sec_idx = Some(sec_idx);
            } else if sid == 11 {
                data_sec_idx = Some(sec_idx);
            }
        } else {
            let mut j = i;
            let nlen = read_uleb(bytes, &mut j) as usize;
            let name = std::str::from_utf8(&bytes[j..j + nlen]).unwrap().to_string();
            j += nlen;
            custom_names.push(name.clone());

            match name.as_str() {
                "linking" => {
                    let ver = read_uleb(bytes, &mut j);
                    linking_version = Some(ver);
                    assert_eq!(ver, 2, "expected linking version 2");
                    while j < end {
                        let sub = bytes[j];
                        j += 1;
                        let sublen = read_uleb(bytes, &mut j) as usize;
                        let subend = j + sublen;
                        assert!(subend <= end, "linking subsection {sub} overflows");
                        if sub == 8 {
                            sym_count = read_uleb(bytes, &mut j) as usize;
                        } else if sub == 5 {
                            seg_count = read_uleb(bytes, &mut j) as usize;
                        }
                        j = subend;
                    }
                }
                "reloc.CODE" | "reloc.DATA" => {
                    let target_sec = read_uleb(bytes, &mut j);
                    if name == "reloc.CODE" {
                        assert_eq!(Some(target_sec), code_sec_idx, "reloc.CODE section index mismatch");
                    } else {
                        assert_eq!(Some(target_sec), data_sec_idx, "reloc.DATA section index mismatch");
                    }
                    let count = read_uleb(bytes, &mut j);
                    let mut prev_off = None;
                    for _ in 0..count {
                        let rtype = bytes[j];
                        j += 1;
                        let off = read_uleb(bytes, &mut j);
                        let idx = read_uleb(bytes, &mut j);
                        if matches!(rtype, 3..=5 | 21) {
                            let _addend = read_sleb32(bytes, &mut j);
                        }
                        if let Some(p) = prev_off {
                            assert!(off > p, "relocations in {name} must be strictly sorted by offset");
                        }
                        prev_off = Some(off);
                        if name == "reloc.CODE" {
                            code_relocs.push((rtype, off, idx));
                        } else {
                            data_relocs.push((rtype, off, idx));
                        }
                    }
                    assert_eq!(j, end, "trailing bytes in {name}");
                }
                "target_features" => {
                    let count = read_uleb(bytes, &mut j);
                    for _ in 0..count {
                        let prefix = bytes[j] as char;
                        j += 1;
                        let flen = read_uleb(bytes, &mut j) as usize;
                        let fname = std::str::from_utf8(&bytes[j..j + flen]).unwrap();
                        j += flen;
                        features.push(format!("{prefix}{fname}"));
                    }
                    assert_eq!(j, end, "trailing bytes in target_features");
                }
                _ => {}
            }
        }
        i = end;
    }
    assert_eq!(i, bytes.len());

    ParsedWasmObj {
        section_ids,
        custom_names,
        linking_version,
        sym_count,
        seg_count,
        code_relocs,
        data_relocs,
        features,
    }
}

fn compile_wasm_module(m: &Module) -> Vec<u8> {
    forge_ir::verify::verify_module(m).expect("IR verification failed");
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let backend = isa(triple.clone());
    assert_eq!(backend.name(), "wasm32");
    assert_eq!(backend.pointer_bytes(), 4);
    let mut ctx = CodegenContext::new();
    let mut compiled = Vec::new();
    for (id, f) in m.defined_funcs() {
        let cf = backend.compile_function(&m.decls, f, &mut ctx).expect("compile_function failed");
        compiled.push((id, cf));
    }
    object::write(&triple, &m.decls, &compiled, None).expect("wasm object write failed")
}

fn new_ptr32_module() -> Module {
    let mut m = Module::new();
    m.decls.ptr_32 = true;
    m
}

#[test]
fn cached_object_needs_linking_and_the_complete_final_section() {
    use crate::shrink::complete_object;
    let mut obj = compile_wasm_module(&new_ptr32_module());
    assert!(complete_object(&obj));
    for n in 0..obj.len() {
        assert!(!complete_object(&obj[..n]), "accepted {n}/{} bytes", obj.len());
    }
    obj.push(0);
    assert!(!complete_object(&obj));
    obj.pop();
    let linking = obj.windows(7).position(|w| w == b"linking").unwrap();
    obj[linking + 7] = 1;
    assert!(!complete_object(&obj));
    obj[linking] = b'x';
    assert!(!complete_object(&obj));
}

// ------------------------------------------------------------------ encoding & ABI tests

#[test]
fn leb128_roundtrips() {
    for v in [0u32, 1, 127, 128, 16383, 16384, 0x0FFF_FFFF, u32::MAX] {
        let mut buf = Vec::new();
        uleb32(&mut buf, v);
        let mut pos = 0;
        assert_eq!(read_uleb(&buf, &mut pos), v);
        assert_eq!(pos, buf.len());

        buf.clear();
        uleb32_padded5(&mut buf, v);
        assert_eq!(buf.len(), 5);
        pos = 0;
        assert_eq!(read_uleb(&buf, &mut pos), v);
        assert_eq!(pos, 5);

        let mut patched = [0u8; 5];
        patch_uleb32_padded5(&mut patched, 0, v);
        assert_eq!(&patched[..], &buf[..]);
    }

    for v in [0i32, 1, -1, 63, -64, 64, -65, 100_000, -100_000, i32::MAX, i32::MIN] {
        let mut buf = Vec::new();
        sleb32(&mut buf, v);
        let mut pos = 0;
        assert_eq!(read_sleb32(&buf, &mut pos), v);
        assert_eq!(pos, buf.len());

        buf.clear();
        sleb32_padded5(&mut buf, v);
        assert_eq!(buf.len(), 5);
        pos = 0;
        assert_eq!(read_sleb32(&buf, &mut pos), v);
        assert_eq!(pos, 5);

        let mut patched = [0u8; 5];
        patch_sleb32_padded5(&mut patched, 0, v);
        assert_eq!(&patched[..], &buf[..]);
    }

    for v in [0i64, 1, -1, i64::MAX, i64::MIN, 0x1234_5678_9ABC_DEF0] {
        let mut buf = Vec::new();
        sleb64(&mut buf, v);
        let mut pos = 0;
        assert_eq!(read_sleb64(&buf, &mut pos), v);
        assert_eq!(pos, buf.len());
    }
}

#[test]
fn abi_sret_and_varargs_layouts() {
    // Single scalar return: no hidden sret.
    let s1 = lower_sig(&Signature::new(&[Type::I32, Type::I64], &[Type::I32])).unwrap();
    assert!(s1.sret.is_none());
    assert_eq!(s1.wasm_type.params, vec![ValType::I32, ValType::I64]);
    assert_eq!(s1.wasm_type.results, vec![ValType::I32]);

    // i128 return: hidden sret at param 0, i128 params split to (i64, i64).
    let s128 = lower_sig(&Signature::new(&[Type::I128], &[Type::I128])).unwrap();
    let sret = s128.sret.as_ref().expect("i128 needs hidden sret");
    assert_eq!(sret.size, 16);
    assert_eq!(sret.fields.as_slice(), &[(0, Type::I128)]);
    assert_eq!(s128.wasm_type.params, vec![ValType::I32, ValType::I64, ValType::I64]);
    assert!(s128.wasm_type.results.is_empty());

    // Pair returns match LLVM wasm32 struct offsets.
    let sp1 = lower_sig(&Signature::new(&[Type::I8, Type::I32], &[Type::I8, Type::I32])).unwrap();
    let sret1 = sp1.sret.as_ref().unwrap();
    assert_eq!(sret1.fields.as_slice(), &[(0, Type::I8), (4, Type::I32)]);
    assert_eq!(sret1.size, 8);

    let sp2 = lower_sig(&Signature::new(&[Type::I8, Type::I16], &[Type::I8, Type::I16])).unwrap();
    let sret2 = sp2.sret.as_ref().unwrap();
    assert_eq!(sret2.fields.as_slice(), &[(0, Type::I8), (2, Type::I16)]);
    assert_eq!(sret2.size, 4);
    for pair in [sp1, sp2] {
        assert_eq!(pair.wasm_type.params, vec![ValType::I32; 3]);
        assert!(pair.wasm_type.results.is_empty());
    }

    // C ABI aggregate returns already have an explicit return pointer.
    let mut c = Signature::new(&[Type::I32, Type::I32, Type::I64], &[]);
    c.params[0] = forge_ir::AbiParam::sret_for(Type::I32);
    let c = lower_sig(&c).unwrap();
    assert!(c.sret.is_none());
    assert_eq!(c.wasm_type.params, vec![ValType::I32, ValType::I32, ValType::I64]);
    assert!(c.wasm_type.results.is_empty());

    // Variadic layout aligns i64 to 8 bytes.
    let (sz, align, offs) = varargs_layout(&[Type::I32, Type::I64, Type::I8]).unwrap();
    assert_eq!(align, 8);
    assert_eq!(offs.as_slice(), &[0, 8, 16]);
    assert_eq!(sz, 24);
}

// ------------------------------------------------------------------ CFG & IR coverage tests

#[test]
fn cfg_irreducible_loop_detected_and_compiled() {
    // Build a classic two-entry irreducible loop:
    //   entry(c, n) -> brif c, L1(n, 0), L2(n, 1)
    //   L1(k, acc): if k <= 0 -> exit(acc) else -> L2(k - 1, acc + 10)
    //   L2(k, acc): if k <= 0 -> exit(acc) else -> L1(k - 1, acc + 1)
    //   exit(res): return res
    let mut m = new_ptr32_module();
    let sig = Signature::new(&[Type::I32, Type::I32], &[Type::I32]);
    let fid = m.declare_func("irred", sig.clone(), Linkage::Export);
    let mut f = Function::new_with_ptr("irred", sig, true);
    let mut ssa = SsaState::default();
    {
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let l1 = b.create_block();
        let l2 = b.create_block();
        let exit = b.create_block();

        let c = b.append_block_param(entry, Type::I32);
        let n = b.append_block_param(entry, Type::I32);
        let k1 = b.append_block_param(l1, Type::I32);
        let acc1 = b.append_block_param(l1, Type::I32);
        let k2 = b.append_block_param(l2, Type::I32);
        let acc2 = b.append_block_param(l2, Type::I32);
        let res = b.append_block_param(exit, Type::I32);

        b.switch_to_block(entry);
        let z0 = b.iconst(Type::I32, 0);
        let z1 = b.iconst(Type::I32, 1);
        b.brif(c, l1, &[n, z0], l2, &[n, z1]);

        b.switch_to_block(l1);
        let done1 = b.icmp_imm(IntCC::Sle, k1, 0);
        let k1_next = b.iadd_imm(k1, -1);
        let acc1_next = b.iadd_imm(acc1, 10);
        b.brif(done1, exit, &[acc1], l2, &[k1_next, acc1_next]);

        b.switch_to_block(l2);
        let done2 = b.icmp_imm(IntCC::Sle, k2, 0);
        let k2_next = b.iadd_imm(k2, -1);
        let acc2_next = b.iadd_imm(acc2, 1);
        b.brif(done2, exit, &[acc2], l1, &[k2_next, acc2_next]);

        b.switch_to_block(exit);
        b.ret(&[res]);
        b.finalize();
    }
    assert!(matches!(analyze_cfg(&f), CfgPlan::Irreducible { .. }));
    m.define_func(fid, f);

    let obj = compile_wasm_module(&m);
    let parsed = validate_wasm_object(&obj);
    assert!(parsed.section_ids.contains(&1)); // Type
    assert!(parsed.section_ids.contains(&2)); // Import
    assert!(parsed.section_ids.contains(&3)); // Function
    assert!(parsed.section_ids.contains(&10)); // Code
    assert_eq!(parsed.linking_version, Some(2));
    assert_eq!(parsed.sym_count, 1);
    assert!(parsed.custom_names.contains(&"target_features".to_string()));
}

#[test]
fn cfg_reducible_loop_parallel_copy_swap() {
    // Fibonacci using simultaneous block-param swap `(a, b) := (b, a + b)`.
    let mut m = new_ptr32_module();
    let sig = Signature::new(&[Type::I32], &[Type::I32]);
    let fid = m.declare_func("swap_loop", sig.clone(), Linkage::Export);
    let mut f = Function::new_with_ptr("swap_loop", sig, true);
    let mut ssa = SsaState::default();
    {
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let head = b.create_block();
        let body = b.create_block();
        let done = b.create_block();

        let n = b.append_block_param(entry, Type::I32);
        let i = b.append_block_param(head, Type::I32);
        let x = b.append_block_param(head, Type::I32);
        let y = b.append_block_param(head, Type::I32);

        b.switch_to_block(entry);
        let c1 = b.iconst(Type::I32, 10);
        let c2 = b.iconst(Type::I32, 20);
        b.jump(head, &[n, c1, c2]);

        b.switch_to_block(head);
        let cond = b.icmp_imm(IntCC::Sgt, i, 0);
        b.brif(cond, body, &[], done, &[]);

        b.switch_to_block(body);
        let next_i = b.iadd_imm(i, -1);
        // True swap cycle: x <- y, y <- x!
        b.jump(head, &[next_i, y, x]);

        b.switch_to_block(done);
        b.ret(&[x]);
        b.finalize();
    }
    assert!(matches!(analyze_cfg(&f), CfgPlan::Reducible(_)));
    m.define_func(fid, f);

    let obj = compile_wasm_module(&m);
    let parsed = validate_wasm_object(&obj);
    assert!(parsed.section_ids.contains(&1)); // Type
    assert!(parsed.section_ids.contains(&2)); // Import
    assert!(parsed.section_ids.contains(&3)); // Function
    assert!(parsed.section_ids.contains(&10)); // Code
    assert_eq!(parsed.linking_version, Some(2));
}

#[test]
fn i128_floats_stack_atomics_memops_switches_and_relocs() {
    let mut m = new_ptr32_module();

    // Global data with a data->data reloc and a data->func reloc.
    let d_target = m.declare_data("target_val", Linkage::Export, DataKind::ReadOnly);
    m.decls.define_data(d_target, 4, 0x1122_3344u32.to_le_bytes().to_vec(), vec![]);

    let helper_sig = Signature::new(&[Type::I32], &[Type::I32]);
    let helper_id = m.declare_func("helper_fn", helper_sig.clone(), Linkage::Export);
    let mut hf = Function::new_with_ptr("helper_fn", helper_sig.clone(), true);
    let mut ssa = SsaState::default();
    {
        let mut b = FunctionBuilder::new(&mut hf, &mut ssa);
        let e = b.create_block();
        let x = b.append_block_param(e, Type::I32);
        b.switch_to_block(e);
        let r = b.iadd_imm(x, 7);
        b.ret(&[r]);
        b.finalize();
    }
    m.define_func(helper_id, hf);

    let d_table = m.declare_data("ptr_table", Linkage::Export, DataKind::Writable);
    m.decls.define_data(
        d_table,
        4,
        vec![0u8; 8],
        vec![
            DataReloc { offset: 0, target: Symbol::Data(d_target), addend: 0 },
            DataReloc { offset: 4, target: Symbol::Func(helper_id), addend: 0 },
        ],
    );

    // Comprehensive function exercising i128, floats, stack slots, memop, atomics,
    // indirect calls, switches, symbol_addr, and overflow ops.
    let sig = Signature::new(&[Type::I128, Type::I128, Type::F64, Type::I32], &[Type::I128]);
    let fid = m.declare_func("kitchen_sink", sig.clone(), Linkage::Export);
    let mut f = Function::new_with_ptr("kitchen_sink", sig, true);
    {
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let b_case0 = b.create_block();
        let b_case1 = b.create_block();
        let b_case2 = b.create_block();
        let b_def = b.create_block();
        let b_join = b.create_block();

        let a = b.append_block_param(entry, Type::I128);
        let bval = b.append_block_param(entry, Type::I128);
        let flt = b.append_block_param(entry, Type::F64);
        let sel = b.append_block_param(entry, Type::I32);
        let join_res = b.append_block_param(b_join, Type::I128);

        let slot = b.func.create_stack_slot(32, 16);
        let sig_ref = b.func.import_signature(helper_sig);

        b.switch_to_block(entry);
        let sp = b.stack_addr(slot, 0);
        let sp2 = b.stack_addr(slot, 16);
        // MemOp Set + Copy + Move
        let byte = b.iconst(Type::I8, 0x5A);
        let len16 = b.iconst(Type::I32, 16);
        b.memop(MemOpKind::Set, sp, byte, len16);
        b.memop(MemOpKind::Copy, sp2, sp, len16);
        b.memop(MemOpKind::Move, sp, sp2, len16);

        // Store & Load i128 with negative offset
        b.store(MemFlags::ALIGNED, a, sp2, -16);
        let loaded = b.load(Type::I128, MemFlags::ALIGNED, sp, 0);

        // Atomics on stack slot
        let _old = b.atomic_rmw(AtomicRmwOp::Add, AtomicOrdering::SeqCst, sp, bval);
        let _cas = b.atomic_cas(AtomicOrdering::AcqRel, sp, loaded, a);
        b.fence(AtomicOrdering::SeqCst);

        // i128 ops: add, sub, mul, umulhi, smulhi, shifts, rotates, clz/ctz/popcnt/bswap/bitrev, overflow
        let s1 = b.binary(BinaryOp::Iadd, a, bval);
        let s2 = b.binary(BinaryOp::Imul, s1, bval);
        let s3 = b.binary(BinaryOp::Umulhi, s2, a);
        let s4 = b.binary(BinaryOp::Smulhi, s3, bval);
        let s5 = b.binary(BinaryOp::Rotl, s4, a);
        let s6 = b.unary(UnaryOp::Bswap, Type::I128, s5);
        let s7 = b.unary(UnaryOp::Bitrev, Type::I128, s6);
        let s8 = b.unary(UnaryOp::Clz, Type::I128, s7);
        let s9 = b.unary(UnaryOp::Ctz, Type::I128, s8);
        let s10 = b.unary(UnaryOp::Popcnt, Type::I128, s9);
        let (ov_v, ov_f) = b.overflow(OverflowOp::Smul, s10, a);
        let _div = b.binary(BinaryOp::Udiv, a, bval);

        // Float ops: fmin, fmax, round, fcmp Ord/Uno, trunc_sat
        let f2 = b.fconst_bits(Type::F64, 2.5f64.to_bits());
        let fm = b.binary(BinaryOp::Fmin, flt, f2);
        let fr = b.unary(UnaryOp::Round, Type::F64, fm);
        let ord = b.fcmp(FloatCC::Ord, fr, f2);
        let sat = b.unary(UnaryOp::FToSSat, Type::I32, fr);

        // Indirect call via loaded function pointer from data reloc
        let tbl_addr = b.symbol_addr(Symbol::Data(d_table), 4);
        let fp = b.load(Type::I32, MemFlags::ALIGNED, tbl_addr, 0);
        let ci = b.call_indirect(sig_ref, fp, &[sat]);
        let ci_res = b.func.first_result(ci);
        let _comb = b.select(ord, ci_res, sel);
        let _cond_sel = b.select(ov_f, ov_v, s1);

        // Dense switch
        b.switch(sel, &[(0, b_case0), (1, b_case1), (2, b_case2)], b_def);

        b.switch_to_block(b_case0);
        b.jump(b_join, &[a]);

        b.switch_to_block(b_case1);
        b.jump(b_join, &[bval]);

        b.switch_to_block(b_case2);
        b.jump(b_join, &[ov_v]);

        b.switch_to_block(b_def);
        b.jump(b_join, &[_cond_sel]);

        b.switch_to_block(b_join);
        b.ret(&[join_res]);
        b.finalize();
    }
    m.define_func(fid, f);

    let obj = compile_wasm_module(&m);
    let parsed = validate_wasm_object(&obj);
    assert!(parsed.section_ids.contains(&1)); // Type
    assert!(parsed.section_ids.contains(&2)); // Import
    assert!(parsed.section_ids.contains(&3)); // Function
    assert!(parsed.section_ids.contains(&9)); // Element
    assert!(parsed.section_ids.contains(&12)); // DataCount
    assert!(parsed.section_ids.contains(&10)); // Code
    assert!(parsed.section_ids.contains(&11)); // Data
    assert_eq!(parsed.linking_version, Some(2));
    assert_eq!(parsed.seg_count, 2);
    assert!(parsed.code_relocs.iter().any(|&(k, _, _)| k == 7), "missing R_WASM_GLOBAL_INDEX_LEB");
    assert!(parsed.code_relocs.iter().any(|&(k, _, _)| k == 0), "missing R_WASM_FUNCTION_INDEX_LEB");
    assert!(parsed.code_relocs.iter().any(|&(k, _, _)| k == 4), "missing R_WASM_MEMORY_ADDR_SLEB");
    assert!(parsed.code_relocs.iter().any(|&(k, _, _)| k == 6), "missing R_WASM_TYPE_INDEX_LEB");
    assert!(parsed.code_relocs.iter().any(|&(k, _, _)| k == 20), "missing R_WASM_TABLE_NUMBER_LEB");
    assert_eq!(parsed.data_relocs.len(), 2);
    assert!(parsed.data_relocs.iter().any(|&(k, _, _)| k == 5), "missing R_WASM_MEMORY_ADDR_I32");
    assert!(parsed.data_relocs.iter().any(|&(k, _, _)| k == 2), "missing R_WASM_TABLE_INDEX_I32");
    assert!(parsed.features.contains(&"+bulk-memory".to_string()));
    assert!(parsed.features.contains(&"+sign-ext".to_string()));
    assert!(parsed.features.contains(&"+nontrapping-fptoint".to_string()));
}

fn runtime_linker() -> Option<std::path::PathBuf> {
    use std::process::Command;

    let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
    if !sysroot.status.success() || !Command::new("node").arg("--version").output().ok()?.status.success() {
        return None;
    }
    let sysroot = String::from_utf8_lossy(&sysroot.stdout);
    std::fs::read_dir(std::path::Path::new(sysroot.trim()).join("lib/rustlib"))
        .ok()?
        .flatten()
        .map(|entry| entry.path().join("bin/rust-lld"))
        .find(|path| path.is_file())
}

/// Links a Forge-compiled Wasm object with `rust-lld` and executes it in `node`
/// when both tools are installed, checking exact runtime results for irreducible
/// loops, parallel-copy cycles, i128 arithmetic, float min/max/round, indirect
/// calls, switches, and stack slots.
#[test]
fn runtime_execution_irreducible_and_primitives() {
    let Some(rust_lld) = runtime_linker() else { return };

    // Build a module with:
    // 1. `irred(c, n) -> i32`: irreducible two-entry loop
    // 2. `swap_loop(n) -> i32`: parallel-copy cycle `(x, y) := (y, x)`
    // 3. `fmin_nan(a, b) -> f64`: IEEE NaN-ignoring min
    // 4. `fround(x) -> f64`: ties-away-from-zero round
    // 5. `indirect(sel, x) -> i32`: FuncAddr + CallIndirect
    let mut m = new_ptr32_module();
    let mut ssa = SsaState::default();

    // 1. irred
    let sig_ii_i = Signature::new(&[Type::I32, Type::I32], &[Type::I32]);
    let f_irred = m.declare_func("irred", sig_ii_i.clone(), Linkage::Export);
    let mut func = Function::new_with_ptr("irred", sig_ii_i.clone(), true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let entry = b.create_block();
        let l1 = b.create_block();
        let l2 = b.create_block();
        let exit = b.create_block();
        let c = b.append_block_param(entry, Type::I32);
        let n = b.append_block_param(entry, Type::I32);
        let k1 = b.append_block_param(l1, Type::I32);
        let a1 = b.append_block_param(l1, Type::I32);
        let k2 = b.append_block_param(l2, Type::I32);
        let a2 = b.append_block_param(l2, Type::I32);
        let res = b.append_block_param(exit, Type::I32);

        b.switch_to_block(entry);
        let z0 = b.iconst(Type::I32, 0);
        let z1 = b.iconst(Type::I32, 1);
        b.brif(c, l1, &[n, z0], l2, &[n, z1]);

        b.switch_to_block(l1);
        let d1 = b.icmp_imm(IntCC::Sle, k1, 0);
        let kn1 = b.iadd_imm(k1, -1);
        let an1 = b.iadd_imm(a1, 10);
        b.brif(d1, exit, &[a1], l2, &[kn1, an1]);

        b.switch_to_block(l2);
        let d2 = b.icmp_imm(IntCC::Sle, k2, 0);
        let kn2 = b.iadd_imm(k2, -1);
        let an2 = b.iadd_imm(a2, 1);
        b.brif(d2, exit, &[a2], l1, &[kn2, an2]);

        b.switch_to_block(exit);
        b.ret(&[res]);
        b.finalize();
    }
    m.define_func(f_irred, func);

    // 2. swap_loop
    let sig_i_i = Signature::new(&[Type::I32], &[Type::I32]);
    let f_swap = m.declare_func("swap_loop", sig_i_i.clone(), Linkage::Export);
    let mut func = Function::new_with_ptr("swap_loop", sig_i_i.clone(), true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let entry = b.create_block();
        let head = b.create_block();
        let body = b.create_block();
        let done = b.create_block();
        let n = b.append_block_param(entry, Type::I32);
        let i = b.append_block_param(head, Type::I32);
        let x = b.append_block_param(head, Type::I32);
        let y = b.append_block_param(head, Type::I32);
        b.switch_to_block(entry);
        let c1 = b.iconst(Type::I32, 10);
        let c2 = b.iconst(Type::I32, 20);
        b.jump(head, &[n, c1, c2]);
        b.switch_to_block(head);
        let cond = b.icmp_imm(IntCC::Sgt, i, 0);
        b.brif(cond, body, &[], done, &[]);
        b.switch_to_block(body);
        let ni = b.iadd_imm(i, -1);
        b.jump(head, &[ni, y, x]);
        b.switch_to_block(done);
        b.ret(&[x]);
        b.finalize();
    }
    m.define_func(f_swap, func);

    // 3. fmin_nan
    let sig_ff_f = Signature::new(&[Type::F64, Type::F64], &[Type::F64]);
    let f_min = m.declare_func("fmin_nan", sig_ff_f.clone(), Linkage::Export);
    let mut func = Function::new_with_ptr("fmin_nan", sig_ff_f, true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let e = b.create_block();
        let a = b.append_block_param(e, Type::F64);
        let bv = b.append_block_param(e, Type::F64);
        b.switch_to_block(e);
        let r = b.binary(BinaryOp::Fmin, a, bv);
        b.ret(&[r]);
        b.finalize();
    }
    m.define_func(f_min, func);

    // 4. fround
    let sig_f_f = Signature::new(&[Type::F64], &[Type::F64]);
    let f_round = m.declare_func("fround", sig_f_f.clone(), Linkage::Export);
    let mut func = Function::new_with_ptr("fround", sig_f_f, true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let e = b.create_block();
        let x = b.append_block_param(e, Type::F64);
        b.switch_to_block(e);
        let r = b.unary(UnaryOp::Round, Type::F64, x);
        b.ret(&[r]);
        b.finalize();
    }
    m.define_func(f_round, func);

    // 5. indirect
    let f_add1 = m.declare_func("add1", sig_i_i.clone(), Linkage::Local);
    let mut func = Function::new_with_ptr("add1", sig_i_i.clone(), true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let e = b.create_block();
        let x = b.append_block_param(e, Type::I32);
        b.switch_to_block(e);
        let r = b.iadd_imm(x, 1);
        b.ret(&[r]);
        b.finalize();
    }
    m.define_func(f_add1, func);

    let f_mul3 = m.declare_func("mul3", sig_i_i.clone(), Linkage::Local);
    let mut func = Function::new_with_ptr("mul3", sig_i_i.clone(), true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let e = b.create_block();
        let x = b.append_block_param(e, Type::I32);
        b.switch_to_block(e);
        let r = b.imul_imm(x, 3);
        b.ret(&[r]);
        b.finalize();
    }
    m.define_func(f_mul3, func);

    let f_ind = m.declare_func("indirect", sig_ii_i.clone(), Linkage::Export);
    let mut func = Function::new_with_ptr("indirect", sig_ii_i, true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let e = b.create_block();
        let sel = b.append_block_param(e, Type::I32);
        let x = b.append_block_param(e, Type::I32);
        let sref = b.func.import_signature(sig_i_i);
        b.switch_to_block(e);
        let p1 = b.symbol_addr(Symbol::Func(f_add1), 0);
        let p2 = b.symbol_addr(Symbol::Func(f_mul3), 0);
        let fp = b.select(sel, p1, p2);
        let c = b.call_indirect(sref, fp, &[x]);
        let r = b.func.first_result(c);
        b.ret(&[r]);
        b.finalize();
    }
    m.define_func(f_ind, func);

    let obj = compile_wasm_module(&m);
    let tmp = std::env::temp_dir().join(format!("forge-wasm-unit-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let obj_path = tmp.join("test.o");
    let wasm_path = tmp.join("test.wasm");
    std::fs::write(&obj_path, &obj).unwrap();

    let link = std::process::Command::new(&rust_lld)
        .args([
            "-flavor",
            "wasm",
            "--no-entry",
            "--export=irred",
            "--export=swap_loop",
            "--export=fmin_nan",
            "--export=fround",
            "--export=indirect",
        ])
        .arg(&obj_path)
        .arg("-o")
        .arg(&wasm_path)
        .output()
        .expect("failed to run rust-lld");
    assert!(link.status.success(), "rust-lld failed: {}", String::from_utf8_lossy(&link.stderr));

    let js = format!(
        r#"
        const fs = require("fs");
        const assert = require("assert");
        (async () => {{
          const m = await WebAssembly.instantiate(fs.readFileSync({:?}));
          const e = m.instance.exports;
          // irred(1, 4): L1(4,0)->L2(3,10)->L1(2,11)->L2(1,21)->L1(0,22)->22
          assert.strictEqual(e.irred(1, 4), 22);
          // irred(0, 4): L2(4,1)->L1(3,2)->L2(2,12)->L1(1,13)->L2(0,23)->23
          assert.strictEqual(e.irred(0, 4), 23);
          assert.strictEqual(e.swap_loop(0), 10);
          assert.strictEqual(e.swap_loop(1), 20);
          assert.strictEqual(e.swap_loop(5), 20);
          assert.strictEqual(e.swap_loop(6), 10);
          assert.strictEqual(e.fmin_nan(NaN, 3.5), 3.5);
          assert.strictEqual(e.fmin_nan(3.5, NaN), 3.5);
          assert.strictEqual(Object.is(e.fmin_nan(-0.0, 0.0), -0.0), true);
          assert.strictEqual(e.fround(0.5), 1.0);
          assert.strictEqual(e.fround(-0.5), -1.0);
          assert.strictEqual(e.fround(2.5), 3.0);
          assert.strictEqual(e.fround(-2.5), -3.0);
          assert.strictEqual(e.indirect(1, 9), 10);
          assert.strictEqual(e.indirect(0, 9), 27);
        }})().catch(err => {{ console.error(err); process.exit(1); }});
        "#,
        wasm_path.to_string_lossy()
    );
    let run = std::process::Command::new("node").args(["-e", &js]).output().expect("failed to run node");
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(run.status.success(), "node test failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn runtime_i8_i16_i128_sparse_switch_stack_and_atomics() {
    let Some(rust_lld) = runtime_linker() else { return };

    let mut m = new_ptr32_module();
    let mut ssa = SsaState::default();

    // 1. i8 ops with dirty upper bits: wrap(a) = (a + 200), then clz/ctz/popcnt/rotl/sdiv
    let sig_i32_i32 = Signature::new(&[Type::I32], &[Type::I32]);
    let f_i8 = m.declare_func("test_i8", sig_i32_i32.clone(), Linkage::Export);
    let mut func = Function::new_with_ptr("test_i8", sig_i32_i32.clone(), true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let e = b.create_block();
        let x = b.append_block_param(e, Type::I32);
        b.switch_to_block(e);
        let x8 = b.unary(UnaryOp::Trunc, Type::I8, x);
        let c1 = b.unary(UnaryOp::Clz, Type::I8, x8);
        let c2 = b.unary(UnaryOp::Ctz, Type::I8, x8);
        let c3 = b.unary(UnaryOp::Popcnt, Type::I8, x8);
        let k2 = b.iconst(Type::I8, 2);
        let r = b.binary(BinaryOp::Rotl, x8, k2);
        let u1 = b.unary(UnaryOp::Uext, Type::I32, c1);
        let u2 = b.unary(UnaryOp::Uext, Type::I32, c2);
        let u3 = b.unary(UnaryOp::Uext, Type::I32, c3);
        let u4 = b.unary(UnaryOp::Uext, Type::I32, r);
        // pack: (u1 << 24) | (u2 << 16) | (u3 << 8) | u4
        let s24 = b.iconst(Type::I32, 24);
        let s16 = b.iconst(Type::I32, 16);
        let s8 = b.iconst(Type::I32, 8);
        let p1 = b.binary(BinaryOp::Ishl, u1, s24);
        let p2 = b.binary(BinaryOp::Ishl, u2, s16);
        let p3 = b.binary(BinaryOp::Ishl, u3, s8);
        let t1 = b.binary(BinaryOp::Bor, p1, p2);
        let t2 = b.binary(BinaryOp::Bor, t1, p3);
        let out = b.binary(BinaryOp::Bor, t2, u4);
        b.ret(&[out]);
        b.finalize();
    }
    m.define_func(f_i8, func);

    // 2. i128 mul + overflow check: takes (a_lo, a_hi, b_lo, b_hi) -> i32 (1 if smul overflows)
    let sig_4i64_i32 = Signature::new(&[Type::I64, Type::I64, Type::I64, Type::I64], &[Type::I32]);
    let f_ovf = m.declare_func("i128_smul_ovf", sig_4i64_i32.clone(), Linkage::Export);
    let mut func = Function::new_with_ptr("i128_smul_ovf", sig_4i64_i32, true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let e = b.create_block();
        let alo = b.append_block_param(e, Type::I64);
        let ahi = b.append_block_param(e, Type::I64);
        let blo = b.append_block_param(e, Type::I64);
        let bhi = b.append_block_param(e, Type::I64);
        b.switch_to_block(e);
        let s64 = b.iconst(Type::I128, 64);
        let al = b.unary(UnaryOp::Uext, Type::I128, alo);
        let ah = b.unary(UnaryOp::Uext, Type::I128, ahi);
        let ahs = b.binary(BinaryOp::Ishl, ah, s64);
        let a = b.binary(BinaryOp::Bor, al, ahs);
        let bl = b.unary(UnaryOp::Uext, Type::I128, blo);
        let bh = b.unary(UnaryOp::Uext, Type::I128, bhi);
        let bhs = b.binary(BinaryOp::Ishl, bh, s64);
        let bv = b.binary(BinaryOp::Bor, bl, bhs);
        let (_, ovf) = b.overflow(OverflowOp::Smul, a, bv);
        let r = b.unary(UnaryOp::Uext, Type::I32, ovf);
        b.ret(&[r]);
        b.finalize();
    }
    m.define_func(f_ovf, func);

    // 3. Sparse 64-bit switch (10 cases -> exercises binary search tree)
    let sig_i64_i32 = Signature::new(&[Type::I64], &[Type::I32]);
    let f_sw = m.declare_func("sparse_switch", sig_i64_i32.clone(), Linkage::Export);
    let mut func = Function::new_with_ptr("sparse_switch", sig_i64_i32, true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let e = b.create_block();
        let x = b.append_block_param(e, Type::I64);
        let keys: [u64; 10] = [0, 7, 100, 1000, 10_000, 1_000_000, 1u64 << 40, 1u64 << 50, 1u64 << 62, u64::MAX];
        let mut cases = Vec::new();
        let def = b.create_block();
        for (idx, &k) in keys.iter().enumerate() {
            let blk = b.create_block();
            cases.push((k, blk));
            b.switch_to_block(blk);
            let r = b.iconst(Type::I32, (idx as i64) + 1);
            b.ret(&[r]);
        }
        b.switch_to_block(def);
        let minus1 = b.iconst(Type::I32, -1);
        b.ret(&[minus1]);
        b.switch_to_block(e);
        b.switch(x, &cases, def);
        b.finalize();
    }
    m.define_func(f_sw, func);

    // 4. Stack slot + MemOp + AtomicRmw + AtomicCas
    let f_mem = m.declare_func("stack_mem_atomic", sig_i32_i32.clone(), Linkage::Export);
    let mut func = Function::new_with_ptr("stack_mem_atomic", sig_i32_i32, true);
    {
        let mut b = FunctionBuilder::new(&mut func, &mut ssa);
        let e = b.create_block();
        let x = b.append_block_param(e, Type::I32);
        let slot = b.func.create_stack_slot(16, 8);
        b.switch_to_block(e);
        let p0 = b.stack_addr(slot, 0);
        let p4 = b.stack_addr(slot, 4);
        let z = b.iconst(Type::I8, 0);
        let n16 = b.iconst(Type::I32, 16);
        b.memop(MemOpKind::Set, p0, z, n16);
        b.store(MemFlags::ALIGNED, x, p0, 0);
        let n4 = b.iconst(Type::I32, 4);
        b.memop(MemOpKind::Copy, p4, p0, n4);
        let c5 = b.iconst(Type::I32, 5);
        let _old = b.atomic_rmw(AtomicRmwOp::Add, AtomicOrdering::SeqCst, p4, c5);
        let expected = b.iadd_imm(x, 5);
        let c99 = b.iconst(Type::I32, 99);
        let cas_old = b.atomic_cas(AtomicOrdering::SeqCst, p4, expected, c99);
        let final_v = b.load(Type::I32, MemFlags::ALIGNED, p4, 0);
        let sum = b.iadd(cas_old, final_v);
        b.ret(&[sum]);
        b.finalize();
    }
    m.define_func(f_mem, func);

    let obj = compile_wasm_module(&m);
    let tmp = std::env::temp_dir().join(format!("forge-wasm-unit2-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let obj_path = tmp.join("test2.o");
    let wasm_path = tmp.join("test2.wasm");
    std::fs::write(&obj_path, &obj).unwrap();

    let link = std::process::Command::new(&rust_lld)
        .args([
            "-flavor",
            "wasm",
            "--no-entry",
            "--export=test_i8",
            "--export=i128_smul_ovf",
            "--export=sparse_switch",
            "--export=stack_mem_atomic",
        ])
        .arg(&obj_path)
        .arg("-o")
        .arg(&wasm_path)
        .output()
        .expect("failed to run rust-lld");
    assert!(link.status.success(), "rust-lld failed: {}", String::from_utf8_lossy(&link.stderr));

    let js = format!(
        r#"
        const fs = require("fs");
        const assert = require("assert");
        (async () => {{
          const m = await WebAssembly.instantiate(fs.readFileSync({:?}));
          const e = m.instance.exports;
          // test_i8(0x12340081): low byte is 0x81 = 0b1000_0001
          // clz=0, ctz=0, popcnt=2, rotl(0x81, 2)=0x06 -> 0x00_00_02_06
          assert.strictEqual(e.test_i8(0x12340081), 0x00000206);
          // test_i8(0xFFFFFF00): low byte is 0x00 -> clz=8, ctz=8, popcnt=0, rotl=0 -> 0x08080000
          assert.strictEqual(e.test_i8(0xFFFFFF00 | 0), 0x08080000);
          // i128_smul_ovf: 2^62 * 2^62 = 2^124 (fits in i128!) -> 0
          assert.strictEqual(e.i128_smul_ovf(1n << 62n, 0n, 1n << 62n, 0n), 0);
          // 2^63 * 2^64 = 2^127 (overflows signed i128!) -> 1
          assert.strictEqual(e.i128_smul_ovf(1n << 63n, 0n, 0n, 1n), 1);
          // -1 * -1 = 1 -> 0
          assert.strictEqual(e.i128_smul_ovf(-1n, -1n, -1n, -1n), 0);
          // sparse_switch
          assert.strictEqual(e.sparse_switch(0n), 1);
          assert.strictEqual(e.sparse_switch(1000n), 4);
          assert.strictEqual(e.sparse_switch(1n << 50n), 8);
          assert.strictEqual(e.sparse_switch(-1n), 10);
          assert.strictEqual(e.sparse_switch(999n), -1);
          // stack_mem_atomic(10): cas_old=15, final_v=99 -> 114
          assert.strictEqual(e.stack_mem_atomic(10), 114);
        }})().catch(err => {{ console.error(err); process.exit(1); }});
        "#,
        wasm_path.to_string_lossy()
    );
    let run = std::process::Command::new("node").args(["-e", &js]).output().expect("failed to run node");
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(run.status.success(), "node test failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn ptr32_ir_parse_print_and_wire_roundtrip() {
    let ir = r#"
ptr32
data @msg export rodata align 1 = "hi\00"
func @addr() -> i32 export {
block0:
  v0 = symbol_addr @msg
  return v0
}
"#;
    let m = forge_ir::parse::parse_module(ir).expect("parse ptr32 failed");
    assert!(m.decls.ptr_32);
    forge_ir::verify::verify_module(&m).expect("verify ptr32 failed");
    let printed = m.to_string();
    assert!(printed.starts_with("ptr32\n"));
    let reparsed = forge_ir::parse::parse_module(&printed).expect("reparse ptr32 failed");
    assert!(reparsed.decls.ptr_32);
    forge_ir::verify::verify_module(&reparsed).expect("verify reparsed ptr32 failed");
    let bytes = forge_ir::sidecar::encode_wire_module(&reparsed).unwrap();
    let decoded = forge_ir::sidecar::decode_wire_module(&bytes).unwrap();
    assert!(decoded.decls.ptr_32);
    assert!(decoded.defined_funcs().all(|(_, f)| f.ptr_32));
    assert_eq!(decoded.to_string(), printed);
    let obj = compile_wasm_module(&decoded);
    assert_eq!(validate_wasm_object(&obj).seg_count, 1);
}

#[test]
fn explicit_host_import_survives_text_wire_and_object_output() {
    let ir = r#"
ptr32
decl @linked_name(i32) -> i32 import wasmimport "host-api" "host_field"
func @call_host(i32) -> i32 export {
block0(x: i32):
  y = call @linked_name(x)
  return y
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    let m = forge_ir::parse::parse_module(&m.to_string()).unwrap();
    let bytes = forge_ir::sidecar::encode_wire_module(&m).unwrap();
    let m = forge_ir::sidecar::decode_wire_module(&bytes).unwrap();
    let other = forge_ir::parse::parse_module("ptr32\ndecl @linked_name(i32) -> i32 import\n").unwrap();
    let m = forge_ir::try_merge_modules(vec![other, m]).unwrap();
    let f = m.decls.func_by_name("linked_name").unwrap();
    assert_eq!(m.decls.func(f).wasm_import.as_deref(), Some(&forge_ir::WasmImport {
        module: "host-api".to_owned(),
        name: "host_field".to_owned(),
    }));
    let obj = compile_wasm_module(&m);
    let import = b"\x08host-api\x0ahost_field\x00";
    assert!(obj.windows(import.len()).any(|bytes| bytes == import));
    let symbol = b"\x00\x50\x00\x0blinked_name"; // function, undefined + explicit name, index 0
    assert!(obj.windows(symbol.len()).any(|bytes| bytes == symbol));
    // No atomics in the code: the object disallows shared memory. It never
    // disallows `atomics` itself (LLVM does not either), so it links with
    // objects that use them.
    let features = validate_wasm_object(&obj).features;
    assert_eq!(features, [
        "-shared-mem",
        "+bulk-memory",
        "+call-indirect-overlong",
        "+mutable-globals",
        "+nontrapping-fptoint",
        "+reference-types",
        "+sign-ext",
    ]);
}

#[test]
fn target_features_are_the_union_of_what_the_functions_use() {
    use forge_codegen::UnwindInfo;
    use forge_ir::WasmFeatures;
    let ir = r#"
ptr32
func @scalar(i32) -> i32 export {
block0(x: i32):
  return x
}

func @vector(i32) -> v128 export {
block0(p: i32):
  v = load.v128 p
  return v
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let backend = isa(triple.clone());
    let mut ctx = CodegenContext::new();
    let compile = |name: &str, ctx: &mut CodegenContext| {
        let id = m.decls.func_by_name(name).unwrap();
        (id, backend.compile_function(&m.decls, m.body(id).unwrap(), ctx).unwrap())
    };
    let used = |cf: &forge_codegen::CompiledFunction| match cf.unwind {
        UnwindInfo::Wasm { features_used, .. } => features_used,
        _ => panic!("not a wasm function"),
    };
    let features = |funcs: &[(forge_ir::FuncId, forge_codegen::CompiledFunction)]| {
        validate_wasm_object(&object::write(&triple, &m.decls, funcs, None).unwrap()).features
    };
    const BASE: [&str; 6] =
        ["+bulk-memory", "+call-indirect-overlong", "+mutable-globals", "+nontrapping-fptoint", "+reference-types", "+sign-ext"];
    let expect = |optional: &[&str]| {
        let mut all: Vec<String> = BASE.iter().map(|f| f.to_string()).collect();
        all.extend(optional.iter().map(|f| f.to_string()));
        all
    };

    // What the lowering records: `simd128` for vector code, nothing else.
    let scalar = compile("scalar", &mut ctx);
    let vector = compile("vector", &mut ctx);
    assert_eq!(used(&scalar.1), 0);
    assert_eq!(used(&vector.1), WasmFeatures::SIMD128.bits());
    let with_shared_mem = |optional: &[&str]| {
        let mut all = vec!["-shared-mem".to_string()];
        all.extend(expect(optional));
        all
    };
    assert_eq!(features(std::slice::from_ref(&scalar)), with_shared_mem(&[]));
    assert_eq!(features(std::slice::from_ref(&vector)), with_shared_mem(&["+simd128"]));
    assert_eq!(features(&[scalar.clone(), vector.clone()]), with_shared_mem(&["+simd128"]));

    // Each optional feature a function reports is declared, whichever
    // function reports it; `atomics` also lifts the ban on shared memory.
    let with_used = |(id, cf): &(forge_ir::FuncId, forge_codegen::CompiledFunction), bits: WasmFeatures| {
        let mut cf = cf.clone();
        let UnwindInfo::Wasm { features_used, .. } = &mut cf.unwind else { panic!("not a wasm function") };
        *features_used |= bits.bits();
        (*id, cf)
    };
    for (feature, name, _) in WasmFeatures::ALL {
        let got = features(&[scalar.clone(), with_used(&scalar, feature)]);
        let plus = format!("+{name}");
        if feature == WasmFeatures::ATOMICS {
            assert_eq!(got, expect(&[&plus]), "{name}");
        } else {
            assert_eq!(got, with_shared_mem(&[&plus]), "{name}");
        }
        assert!(got.iter().all(|f| f != "-atomics"), "{name}");
    }
    let got = features(&[
        with_used(&scalar, WasmFeatures::TAIL_CALL | WasmFeatures::EXCEPTION_HANDLING),
        with_used(&vector, WasmFeatures::RELAXED_SIMD),
        with_used(&scalar, WasmFeatures::ATOMICS),
    ]);
    assert_eq!(got, expect(&["+simd128", "+relaxed-simd", "+tail-call", "+atomics", "+exception-handling"]));

    // Bits no feature owns are a broken function, not a silent default.
    let mut bad = scalar.clone();
    let UnwindInfo::Wasm { features_used, .. } = &mut bad.1.unwind else { panic!("not a wasm function") };
    *features_used = 0x80;
    assert!(object::write(&triple, &m.decls, &[bad], None).unwrap_err().contains("feature bits 0x80"));
}

#[test]
fn wasm_rejects_function_pointer_data_relocs_with_addends() {
    let m = forge_ir::parse::parse_module(r#"
ptr32
decl @target() import
data @ptr export rodata align 4 = "\00\00\00\00" reloc 0 @target+1
"#).unwrap();
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let error = object::write(&triple, &m.decls, &[], None).unwrap_err();
    assert!(error.contains("function-pointer relocation") && error.contains("nonzero addend 1"), "{error}");
}

#[test]
fn wasm_rejects_mismatched_pointer_widths() {
    let mut m = forge_ir::parse::parse_module("ptr32\nfunc @f() export {\nblock0:\n  return\n}\n").unwrap();
    let mut f = m.bodies[0].take().unwrap();
    f.ptr_32 = false;
    assert!(crate::lower::compile_function(&m.decls, &f).unwrap_err().to_string().contains("32-bit pointers"));
    f.ptr_32 = true;
    m.decls.ptr_32 = false;
    assert!(crate::lower::compile_function(&m.decls, &f).unwrap_err().to_string().contains("32-bit pointers"));
}

#[test]
fn wasm_checks_stack_frame_size_and_alignment() {
    let ir = "ptr32\nfunc @f() -> i32 export {\n  ss0 = slot SIZE align ALIGN\nblock0:\n  p = stack_addr ss0\n  return p\n}\n";
    for (size, align, error) in [
        ("0", "16", None),
        ("0", "32", Some("alignment 32")),
        ("4294967295", "16", Some("stack frame exceeds")),
    ] {
        let m = forge_ir::parse::parse_module(&ir.replace("SIZE", size).replace("ALIGN", align)).unwrap();
        let result = crate::lower::compile_function(&m.decls, m.bodies[0].as_ref().unwrap());
        if let Some(error) = error {
            let actual = result.unwrap_err().to_string();
            assert!(actual.contains(error), "{actual}");
        } else {
            assert!(matches!(result.unwrap().unwind, forge_codegen::UnwindInfo::Wasm { uses_stack_pointer: true, .. }));
        }
    }
}

#[test]
fn wasm_rejects_byval_calls_and_f16_comparisons() {
    let ir = r#"
ptr32
decl @write(i32 byval 4 4) import
func @f(i32) export {
block0(p: i32):
  call @write(p)
  return
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    let error = crate::lower::compile_function(&m.decls, m.bodies[1].as_ref().unwrap()).unwrap_err().to_string();
    assert!(error.contains("ByVal"), "{error}");

    for cc in ["ord", "uno"] {
        let ir = format!("ptr32\nfunc @f(f16, f16) -> i8 export {{\nblock0(a: f16, b: f16):\n  r = fcmp {cc} a, b\n  return r\n}}\n");
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let error = crate::lower::compile_function(&m.decls, m.bodies[0].as_ref().unwrap()).unwrap_err().to_string();
        assert!(error.contains("fcmp") && error.contains("f16"), "{error}");
    }
}

fn sparse_switch_chain_ir() -> String {
    use std::fmt::Write as _;
    let mut ir = String::from("func @switch_chain(i32) -> i32 export {\nblock0(x: i32):\n");
    for i in 0..10 {
        if i > 0 {
            writeln!(ir, "block{i}:").unwrap();
        }
        let next = i + 1;
        writeln!(ir, "  switch x, block{next} [1000: block11, 2000: block11, 3000: block11, 4000: block11, \
            5000: block11, 6000: block11, 7000: block11, 8000: block11]").unwrap();
    }
    ir.push_str("block10:\n  miss = iconst.i32 -1\n  return miss\nblock11:\n  hit = iconst.i32 1\n  return hit\n}\n");
    ir
}

#[test]
fn sparse_switch_chain_has_linear_code_size() {
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{}", sparse_switch_chain_ir())).unwrap();
    let f = m.bodies[0].as_ref().unwrap();
    let compiled = crate::lower::compile_function(&m.decls, f).unwrap();
    assert!(compiled.code.len() < 2048, "{} bytes", compiled.code.len());
}

#[test]
fn runtime_wrapping_offsets_switch_keys_host_import_and_simd_minmax() {
    use std::fmt::Write as _;
    use std::process::Command;

    let mut ir = String::from(r#"
ptr32
decl @host_symbol(i32) -> i32 import wasmimport "host" "increment"
func @wrapped_store(i32, i32) export {
block0(p: i32, x: i32):
  store x, p+8
  return
}
func @wrapped_load(i32) -> i32 export {
block0(p: i32):
  r = load.i32 p+8
  return r
}
func @wide_key(i32) -> i32 export {
block0(x: i32):
  switch x, block1 [4294967296: block2, 4294967295: block2]
block1:
  miss = iconst.i32 0
  return miss
block2:
  hit = iconst.i32 1
  return hit
}
func @host_call(i32) -> i32 export {
block0(x: i32):
  r = call @host_symbol(x)
  return r
}
"#);
    ir.push_str(&sparse_switch_chain_ir());
    for (shape, ty) in [("f32x4", "f32"), ("f64x2", "f64")] {
        for op in ["fmin", "fmax"] {
            writeln!(ir, r#"
func @{op}_{ty}({ty}, {ty}, i8) -> {ty} export {{
block0(a: {ty}, b: {ty}, lane: i8):
  va = splat.{shape} a
  vb = splat.{shape} b
  mixed_a = insertlane.{shape} va, b, 1
  mixed_b = insertlane.{shape} vb, a, 1
  result = v{op}.{shape} mixed_a, mixed_b
  lo = extractlane.{shape} result, 0
  hi = extractlane.{shape} result, 1
  r = select lane, hi, lo
  return r
}}
"#).unwrap();
        }
    }
    let m = forge_ir::parse::parse_module(&ir).unwrap();
    let obj = compile_wasm_module(&m);

    let Some(lld) = runtime_linker() else { return };
    let tmp = std::env::temp_dir().join(format!("forge-wasm-regressions-{}", std::process::id()));
    std::fs::create_dir(&tmp).unwrap();
    let obj_path = tmp.join("module.o");
    let wasm_path = tmp.join("module.wasm");
    std::fs::write(&obj_path, obj).unwrap();
    let link = Command::new(lld).args(["-flavor", "wasm", "--no-entry", "--export-all", "--export-memory"])
        .arg(&obj_path).arg("-o").arg(&wasm_path).output().unwrap();
    if !link.status.success() {
        std::fs::remove_dir_all(&tmp).unwrap();
        panic!("rust-lld failed: {}", String::from_utf8_lossy(&link.stderr));
    }
    let js = r#"
        const assert = require("node:assert/strict");
        const bytes = require("node:fs").readFileSync(process.argv[1]);
        const mod = new WebAssembly.Module(bytes);
        assert.deepEqual(WebAssembly.Module.imports(mod), [
            { module: "host", name: "increment", kind: "function" }
        ]);
        const e = new WebAssembly.Instance(mod, { host: { increment: x => x + 1 } }).exports;
        const memory = new DataView(e.memory.buffer);
        e.wrapped_store(-4, 17);
        assert.equal(memory.getInt32(4, true), 17);
        memory.setInt32(4, 42, true);
        assert.equal(e.wrapped_load(-4), 42);
        assert.equal(e.wide_key(0), 0);
        assert.equal(e.wide_key(-1), 1);
        assert.equal(e.switch_chain(0), -1);
        assert.equal(e.switch_chain(6000), 1);
        assert.equal(e.host_call(41), 42);
        for (const ty of ["f32", "f64"]) {
            const min = e["fmin_" + ty];
            const max = e["fmax_" + ty];
            for (const lane of [0, 1]) {
                assert.equal(min(NaN, 3, lane), 3);
                assert.equal(max(NaN, 3, lane), 3);
                assert.equal(min(7, 3, lane), 3);
                assert.equal(max(7, 3, lane), 7);
                assert.equal(min(0, -0, lane), -0);
                assert.equal(max(0, -0, lane), 0);
                assert.ok(Number.isNaN(min(NaN, NaN, lane)));
                assert.ok(Number.isNaN(max(NaN, NaN, lane)));
            }
        }
    "#;
    let run = Command::new("node").args(["-e", js]).arg(&wasm_path).output().unwrap();
    std::fs::remove_dir_all(&tmp).unwrap();
    assert!(run.status.success(), "node failed: {}", String::from_utf8_lossy(&run.stderr));
}

// ------------------------------------------------------------------ code shape

/// The code of the first function of `ir`: local declarations, then body.
fn lowered(ir: &str) -> forge_codegen::CompiledFunction {
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
    forge_ir::verify::verify_module(&m).expect("IR verification failed");
    crate::lower::compile_function(&m.decls, m.bodies.iter().flatten().next().unwrap()).unwrap()
}

/// The number of locals the body declares after its parameters.
fn declared_locals(code: &[u8]) -> u32 {
    let mut i = 0;
    (0..read_uleb(code, &mut i)).map(|_| {
        let n = read_uleb(code, &mut i);
        i += 1;
        n
    }).sum()
}

fn contains(code: &[u8], pat: &[u8]) -> bool {
    code.windows(pat.len()).any(|w| w == pat)
}

#[test]
fn single_use_values_stay_on_the_operand_stack() {
    // No local at all: `local.get 0; local.get 1; i32.add; end`.
    let add = lowered("func @add(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  r = iadd a, b\n  return r\n}\n");
    assert_eq!(add.code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x6A, 0x0B]);

    // A value read twice is written with `local.tee`, here to the local of
    // `a`, dead by then: `local.get 0; local.get 1; i32.add; local.tee 0;
    // local.get 0; i32.mul; end`.
    let square = lowered("func @sq(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  x = iadd a, b\n  y = imul x, x\n  return y\n}\n");
    assert_eq!(square.code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x6A, 0x22, 0x00, 0x20, 0x00, 0x6C, 0x0B]);

    // A result nobody reads is dropped, and its local is not declared.
    let unused = lowered("decl @g() -> i32 import\nfunc @f() export {\nblock0:\n  r = call @g()\n  return\n}\n");
    assert_eq!(declared_locals(&unused.code), 0);
    assert_eq!(unused.code[unused.code.len() - 2..], [0x1A, 0x0B]);
}

#[test]
fn locals_of_values_that_are_never_live_together_are_shared() {
    use std::fmt::Write as _;
    // Twenty values read twice each, one dead before the next is written.
    let mut ir = String::from("func @chain(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  u0 = iadd a, b\n");
    for i in 0..20 {
        writeln!(ir, "  t{i} = imul u{i}, b\n  u{} = iadd t{i}, t{i}", i + 1).unwrap();
    }
    ir.push_str("  return u20\n}\n");
    // All in the local of `a`, dead after the first addition.
    assert_eq!(declared_locals(&lowered(&ir).code), 0);
}

#[test]
fn constant_offsets_fold_only_where_the_address_cannot_wrap() {
    // A frame access: the offsets of `stack_addr` and of the access go in
    // the memarg (`i32.store offset=12`, `i32.load offset=12`).
    let frame = lowered(
        "func @frame(i32) -> i32 export {\n  ss0 = slot 16 align 4\nblock0(a: i32):\n  p = stack_addr ss0+4\n  store a, p+8\n  r = load.i32 p+8\n  return r\n}\n",
    );
    assert!(contains(&frame.code, &[0x36, 0x00, 0x0C]), "{:02x?}", frame.code);
    assert!(contains(&frame.code, &[0x28, 0x00, 0x0C]), "{:02x?}", frame.code);

    // A symbol: the offset goes in the relocation addend.
    let sym = lowered(
        "data @table export rodata align 4 = \"\\01\\00\\00\\00\\02\\00\\00\\00\\03\\00\\00\\00\"\n\
         func @third() -> i32 export {\nblock0:\n  base = symbol_addr @table\n  r = load.i32 base+8\n  return r\n}\n",
    );
    assert_eq!(sym.relocs.len(), 1);
    assert_eq!(sym.relocs[0].addend, 8);
    assert!(contains(&sym.code, &[0x28, 0x00, 0x00]), "{:02x?}", sym.code);
    assert!(!contains(&sym.code, &[0x6A]), "{:02x?}", sym.code);

    // Any other base: IR addresses wrap at 32 bits and a memarg offset does
    // not, so the addition stays (`local.get 0; i32.const 8; i32.add;
    // local.get 1; i32.store offset=0`).
    let wrapping = lowered("func @store(i32, i32) export {\nblock0(p: i32, x: i32):\n  store x, p+8\n  return\n}\n");
    assert_eq!(wrapping.code, [0x00, 0x20, 0x00, 0x41, 0x08, 0x6A, 0x20, 0x01, 0x36, 0x00, 0x00, 0x0B]);

    // Unless the access cannot fault: its address is in an object, and a
    // small offset goes in the memarg (`local.get 0; local.get 1;
    // i32.store offset=8`).
    let notrap = lowered("func @store(i32, i32) export {\nblock0(p: i32, x: i32):\n  store notrap x, p+8\n  return\n}\n");
    assert_eq!(notrap.code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x36, 0x00, 0x08, 0x0B]);

    // So do the constants added to the base on the way, and the addition
    // then goes (`local.get 0; i32.load offset=20`).
    let chain = lowered("func @load(i32) -> i32 export {\nblock0(p: i32):\n  k = iconst.i32 16\n  q = iadd p, k\n  r = load.i32 notrap q+4\n  return r\n}\n");
    assert_eq!(chain.code, [0x00, 0x20, 0x00, 0x28, 0x00, 0x14, 0x0B]);

    // A large or negative offset keeps the addition.
    for off in ["4096", "-4"] {
        let far = lowered(&format!("func @load(i32) -> i32 export {{\nblock0(p: i32):\n  r = load.i32 notrap p+{off}\n  return r\n}}\n").replace("+-", "-"));
        assert!(contains(&far.code, &[0x6A, 0x28, 0x00, 0x00]), "{off}: {:02x?}", far.code);
    }
}

#[test]
fn dense_switches_are_one_br_table_of_the_targets_labels() {
    // Three keys and a default, every target a join: `br_table` branches to
    // the labels of the joins themselves, without a block per case and
    // without comparisons.
    let ir = "func @class(i32, i32) -> i32 export {\nblock0(x: i32, y: i32):\n  switch x, block4 [0: block1, 1: block2, 3: block1]\n\
              block1:\n  jump block3\nblock2:\n  jump block3\nblock4:\n  jump block3\nblock3:\n  return y\n}\n";
    let code = lowered(ir).code;
    assert!(contains(&code, &[0x0E]), "{code:02x?}");
    assert!(!contains(&code, &[0x46]), "{code:02x?}");
}

#[test]
fn block_arguments_share_the_locals_of_their_parameters() {
    // A counted loop: `i` and `acc` and their next values take two locals,
    // and the jump back copies nothing (no `local.get; local.set` pair).
    let ir = "func @sum(i32) -> i32 export {\nblock0(n: i32):\n  zero = iconst.i32 0\n  jump block1(zero, zero)\n\
              block1(i: i32, acc: i32):\n  done = icmp eq i, n\n  brif done, block3, block2\n\
              block2:\n  one = iconst.i32 1\n  i2 = iadd i, one\n  acc2 = iadd acc, i\n  jump block1(i2, acc2)\nblock3:\n  return acc\n}\n";
    let code = lowered(ir).code;
    assert_eq!(declared_locals(&code), 2, "{code:02x?}");
    assert!(!code.windows(4).any(|w| w[0] == 0x20 && w[2] == 0x21 && w[1] != w[3]), "{code:02x?}");
}

#[test]
fn block_parameters_of_flags_take_no_mask() {
    // `c` is 0 or 1 on both edges: branching on it reads it as it is.
    let ir = "func @f(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  lt = icmp slt a, b\n  eq = icmp eq a, b\n  brif lt, block1(lt), block1(eq)\n\
              block1(c: i8):\n  brif c, block2, block3\nblock2:\n  return a\nblock3:\n  return b\n}\n";
    let code = lowered(ir).code;
    assert!(!contains(&code, &[0x41, 0xFF, 0x01, 0x71]), "{code:02x?}");
}

#[test]
fn runtime_block_arguments_read_their_operands_before_the_copies() {
    // `acc2` is computed where it is copied, from `i`, which the copy of
    // `i2` overwrites: it must be computed first.
    let ir = "func @tri(i32) -> i32 export {\nblock0(n: i32):\n  zero = iconst.i32 0\n  jump block1(zero, zero)\n\
              block1(i: i32, acc: i32):\n  done = icmp eq i, n\n  brif done, block3, block2\n\
              block2:\n  one = iconst.i32 1\n  i2 = iadd i, one\n  acc2 = iadd acc, i\n  jump block1(i2, acc2)\nblock3:\n  return acc\n}\n\
              func @swap(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  three = iconst.i32 3\n  jump block1(a, b, three)\n\
              block1(x: i32, y: i32, k: i32):\n  one = iconst.i32 1\n  k2 = isub k, one\n  zero = iconst.i32 0\n  done = icmp eq k, zero\n  brif done, block3, block2\n\
              block2:\n  ten = iconst.i32 10\n  y2 = imul y, ten\n  jump block1(y2, x, k2)\nblock3:\n  r = isub x, y\n  return r\n}\n";
    run_in_node("parallel-copy", ir, r#"
        assert.equal(e.tri(5), 10);
        assert.equal(e.tri(100), 4950);
        assert.equal(e.swap(1, 2), 190);
    "#);
}

#[test]
fn branches_on_comparisons_take_no_mask_and_no_wrapper() {
    // The i8 flag of a comparison is 0 or 1, so no `i32.const 255; i32.and`,
    // and an arm that returns needs no `else`: `local.get 0; local.get 1;
    // i32.lt_s; if; local.get 0; return; end; local.get 1; end`.
    let pick = lowered(
        "func @pick(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  c = icmp slt a, b\n  brif c, block1, block2\nblock1:\n  return a\nblock2:\n  return b\n}\n",
    );
    assert_eq!(pick.code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x48, 0x04, 0x40, 0x20, 0x00, 0x0F, 0x0B, 0x20, 0x01, 0x0B]);

    // An arm that is only a branch is a `br_if`, and the jump to the block
    // that follows falls through: `block; local.get 1; i32.const 0; i32.lt_s;
    // br_if 0; local.get 0; local.get 1; i32.store; end; local.get 1; end`.
    let skip = lowered(
        "func @skip(i32, i32) -> i32 export {\nblock0(p: i32, x: i32):\n  zero = iconst.i32 0\n  neg = icmp slt x, zero\n  brif neg, block2, block1\nblock1:\n  store x, p\n  jump block2\nblock2:\n  return x\n}\n",
    );
    assert_eq!(skip.code, [
        0x00, 0x02, 0x40, 0x20, 0x01, 0x41, 0x00, 0x48, 0x0D, 0x00, 0x20, 0x00, 0x20, 0x01, 0x36, 0x00, 0x00, 0x0B, 0x20, 0x01, 0x0B,
    ]);
}

/// Links `ir` with `rust-lld` and runs `js` on the exports (`e`) and the
/// memory (`memory`, a `DataView`) in `node`, when both tools are installed.
fn run_in_node(name: &str, ir: &str, js: &str) {
    use std::process::Command;

    let m = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
    let obj = compile_wasm_module(&m);
    validate_wasm_object(&obj);
    let Some(lld) = runtime_linker() else { return };
    let tmp = std::env::temp_dir().join(format!("forge-wasm-{name}-{}", std::process::id()));
    std::fs::create_dir(&tmp).unwrap();
    let obj_path = tmp.join("module.o");
    let wasm_path = tmp.join("module.wasm");
    std::fs::write(&obj_path, obj).unwrap();
    let link = Command::new(lld).args(["-flavor", "wasm", "--no-entry", "--export-all", "--export-memory", "--export-table"])
        .arg(&obj_path).arg("-o").arg(&wasm_path).output().unwrap();
    if !link.status.success() {
        std::fs::remove_dir_all(&tmp).unwrap();
        panic!("rust-lld failed: {}", String::from_utf8_lossy(&link.stderr));
    }
    let js = format!(
        r#"const assert = require("node:assert/strict");
        const mod = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
        const e = new WebAssembly.Instance(mod, {{}}).exports;
        const memory = new DataView(e.memory.buffer);
        {js}"#
    );
    let run = Command::new("node").args(["-e", &js]).arg(&wasm_path).output().unwrap();
    std::fs::remove_dir_all(&tmp).unwrap();
    assert!(run.status.success(), "node failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn runtime_deferred_loads_keep_their_place() {
    // A load whose only use comes later is emitted at that use, unless
    // something in between may write memory.
    let ir = r#"
data @table export rodata align 4 = "\01\00\00\00\02\00\00\00\03\00\00\00\04\00\00\00\05\00\00\00"
func @poke(i32) export {
block0(p: i32):
  k = iconst.i32 99
  store k, p
  return
}
func @load_then_store(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  old = load.i32 p
  store x, p
  return old
}
func @load_chain_then_store(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  old = load.i32 p
  sum = iadd old, x
  twice = iadd sum, sum
  store x, p
  return twice
}
func @load_then_call(i32) -> i32 export {
block0(p: i32):
  old = load.i32 p
  call @poke(p)
  return old
}
func @load_then_memset(i32) -> i32 export {
block0(p: i32):
  old = load.i32 p
  fill = iconst.i8 7
  len = iconst.i32 4
  memset p, fill, len
  return old
}
func @frame(i32, i32) -> i32 export {
  ss0 = slot 16 align 4
  ss1 = slot 8 align 8
block0(a: i32, b: i32):
  p = stack_addr ss0+4
  q = stack_addr ss1
  store a, p+8
  store b, q+4
  x = load.i32 p+8
  store b, p+8
  y = load.i32 q+4
  r = isub x, y
  return r
}
func @sym_index(i32) -> i32 export {
block0(i: i32):
  base = symbol_addr @table+4
  four = iconst.i32 4
  off = imul i, four
  p = iadd base, off
  r = load.i32 p+4
  return r
}
func @sym_fixed() -> i32 export {
block0:
  base = symbol_addr @table+4
  r = load.i32 base+12
  return r
}
"#;
    run_in_node("deferred", ir, r#"
        const at = 1024 * 60;
        const set = v => memory.setInt32(at, v, true);
        set(5); assert.equal(e.load_then_store(at, 9), 5); assert.equal(memory.getInt32(at, true), 9);
        set(5); assert.equal(e.load_chain_then_store(at, 9), 28); assert.equal(memory.getInt32(at, true), 9);
        set(5); assert.equal(e.load_then_call(at), 5); assert.equal(memory.getInt32(at, true), 99);
        set(5); assert.equal(e.load_then_memset(at), 5); assert.equal(memory.getInt32(at, true), 0x07070707);
        assert.equal(e.frame(50, 8), 42);
        assert.equal(e.sym_index(0), 3);
        assert.equal(e.sym_index(2), 5);
        assert.equal(e.sym_index(-2), 1);
        assert.equal(e.sym_fixed(), 5);
    "#);
}

#[test]
fn runtime_branches_division_traps_indirect_calls_and_stack_alignment() {
    use std::fmt::Write as _;

    let mut ir = String::from(r#"
func @sum_odd(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  more = icmp slt i, n
  brif more, block2, block4
block2:
  one = iconst.i32 1
  bit = band i, one
  next = iadd i, one
  brif bit, block3, block1(next, acc)
block3:
  acc2 = iadd acc, i
  jump block1(next, acc2)
block4:
  return acc
}
func @narrow_cond(i32) -> i32 export {
block0(x: i32):
  c = trunc.i8 x
  brif c, block1, block2
block1:
  one = iconst.i32 1
  return one
block2:
  zero = iconst.i32 0
  return zero
}
func @narrow_not(i32, i32) -> i32 export {
block0(x: i32, y: i32):
  c = trunc.i8 x
  brif c, block1, block2(y)
block1:
  seven = iconst.i32 7
  jump block2(seven)
block2(r: i32):
  return r
}
func @inc(i32) -> i32 export {
block0(x: i32):
  one = iconst.i32 1
  r = iadd x, one
  return r
}
func @wide(i64) -> i64 export {
block0(x: i64):
  return x
}
func @via32(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
block0(sel: i32, x: i32):
  a = symbol_addr @inc
  b = symbol_addr @wide
  f = select sel, b, a
  r = call_indirect sig0, f(x)
  return r
}
func @aligned(i32) -> i32 export {
  ss0 = slot 24 align 16
block0(n: i32):
  p = stack_addr ss0
  store n, p+16
  zero = iconst.i32 0
  stop = icmp eq n, zero
  brif stop, block1, block2
block1:
  return p
block2:
  one = iconst.i32 1
  m = isub n, one
  q = call @aligned(m)
  back = load.i32 p+16
  diff = bxor back, n
  both = bor q, p
  fifteen = iconst.i32 15
  low = band both, fifteen
  r = bor low, diff
  return r
}
func @wide_math(i64, i64, i64, i64) -> i64 export {
block0(al: i64, ah: i64, bl: i64, bh: i64):
  s = iconst.i128 64
  a0 = uext.i128 al
  a1 = uext.i128 ah
  a1s = ishl a1, s
  a = bor a0, a1s
  b0 = uext.i128 bl
  b1 = uext.i128 bh
  b1s = ishl b1, s
  b = bor b0, b1s
  sum = iadd a, b
  prod = imul sum, b
  diff = isub prod, a
  hi = ushr diff, s
  h = trunc.i64 hi
  l = trunc.i64 diff
  r = bxor h, l
  return r
}
"#);
    for (ty, bits) in [("i8", 8), ("i16", 16), ("i32", 32), ("i64", 64)] {
        for op in ["sdiv", "udiv", "srem", "urem"] {
            writeln!(ir, "func @{op}{bits}({ty}, {ty}) -> {ty} export {{\nblock0(a: {ty}, b: {ty}):\n  r = {op} a, b\n  return r\n}}").unwrap();
        }
    }
    run_in_node("hardening", &ir, r#"
        assert.equal(e.sum_odd(10), 25);
        assert.equal(e.sum_odd(0), 0);
        assert.equal(e.narrow_cond(1), 1);
        assert.equal(e.narrow_cond(256), 0);
        assert.equal(e.narrow_not(256, 3), 3);
        assert.equal(e.narrow_not(257, 3), 7);

        assert.equal(e.via32(0, 41), 42);
        assert.throws(() => e.via32(1, 41), WebAssembly.RuntimeError);

        const top = e.aligned(0);
        assert.equal(top % 16, 0);
        assert.equal(e.aligned(0), top);
        assert.equal(e.aligned(9), 0);
        assert.equal(e.aligned(0), top);

        const M = (1n << 128n) - 1n;
        const wide = (a, b) => {
            const d = ((((a + b) & M) * b) - a) & M;
            return BigInt.asIntN(64, (d >> 64n) ^ (d & 0xFFFFFFFFFFFFFFFFn));
        };
        const half = v => [BigInt.asIntN(64, v), BigInt.asIntN(64, v >> 64n)];
        for (const [a, b] of [[1n, 1n], [M, 2n], [0xFFFFFFFFFFFFFFFFn, 0xFFFFFFFFFFFFFFFFn],
                              [0x123456789ABCDEF0FEDCBA9876543210n, 0x0FEDCBA987654321123456789ABCDEFn], [1n << 127n, M]]) {
            assert.equal(e.wide_math(...half(a), ...half(b)), wide(a, b));
        }

        // Division: wasm traps on a zero divisor and on `MIN / -1`, and
        // `MIN % -1` is 0.
        const s = (v, bits) => bits === 64 ? BigInt.asIntN(64, BigInt(v)) : (Number(v) << (32 - bits)) >> (32 - bits);
        const u = (v, bits) => bits === 64 ? BigInt.asUintN(64, BigInt(v)) : Number(BigInt.asUintN(bits, BigInt(v)));
        const arg = (v, bits) => bits === 64 ? BigInt(v) : Number(v);
        for (const bits of [8, 16, 32, 64]) {
            const [sdiv, udiv, srem, urem] = ["sdiv", "udiv", "srem", "urem"].map(n => e[n + bits]);
            const min = -(1n << BigInt(bits - 1));
            for (const f of [sdiv, udiv, srem, urem]) {
                assert.throws(() => f(arg(7, bits), arg(0, bits)), WebAssembly.RuntimeError);
            }
            assert.equal(s(sdiv(arg(-7, bits), arg(2, bits)), bits), s(-3, bits));
            assert.equal(s(srem(arg(-7, bits), arg(2, bits)), bits), s(-1, bits));
            assert.equal(s(sdiv(arg(min, bits), arg(1, bits)), bits), s(min, bits));
            assert.equal(u(udiv(arg(-1, bits), arg(2, bits)), bits), u((1n << BigInt(bits - 1)) - 1n, bits));
            assert.equal(u(urem(arg(-1, bits), arg(16, bits)), bits), u(15, bits));
            assert.equal(s(srem(arg(min, bits), arg(-1, bits)), bits), s(0, bits));
            if (bits >= 32) {
                assert.throws(() => sdiv(arg(min, bits), arg(-1, bits)), WebAssembly.RuntimeError);
            }
        }
    "#);
}

#[test]
fn runtime_br_table_arms_block_arguments_and_i64_key_range() {
    // Dense switches are `br_table`s: arms that pass block arguments, edges
    // shared by several keys (one arm), the same block with other arguments
    // (another arm), and i64 keys out of the table on both sides, including
    // keys whose low 32 bits are in it.
    let ir = r#"
func @arms(i32, i32, i32) -> i32 export {
block0(k: i32, x: i32, y: i32):
  switch k, block9(y) [0: block1(x), 1: block2(y), 2: block1(x), 3: block3, 4: block2(x), 5: block3, 6: block1(y)]
block1(a: i32):
  one = iconst.i32 1
  r1 = iadd a, one
  return r1
block2(b: i32):
  two = iconst.i32 2
  r2 = imul b, two
  return r2
block3:
  c = iconst.i32 77
  return c
block9(d: i32):
  m = iconst.i32 1
  r9 = isub d, m
  return r9
}
func @wide(i64) -> i32 export {
block0(k: i64):
  switch k, block9 [100: block1, 101: block2, 102: block1, 103: block3, 105: block2, 106: block3]
block1:
  r1 = iconst.i32 1
  return r1
block2:
  r2 = iconst.i32 2
  return r2
block3:
  r3 = iconst.i32 3
  return r3
block9:
  r9 = iconst.i32 9
  return r9
}
func @low(i64) -> i32 export {
block0(k: i64):
  switch k, block9 [0: block1, 1: block2, 2: block1, 3: block2]
block1:
  r1 = iconst.i32 1
  return r1
block2:
  r2 = iconst.i32 2
  return r2
block9:
  r9 = iconst.i32 9
  return r9
}
func @count(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  done = icmp eq i, n
  brif done, block5, block2
block2:
  three = iconst.i32 3
  r = urem i, three
  one = iconst.i32 1
  i2 = iadd i, one
  switch r, block1(i2, acc) [0: block3(i2, acc), 1: block1(i2, i2), 2: block4(i2)]
block3(j: i32, a: i32):
  ten = iconst.i32 10
  a2 = iadd a, ten
  jump block1(j, a2)
block4(j4: i32):
  jump block1(j4, acc)
block5:
  return acc
}
"#;
    run_in_node("br-table", ir, r#"
        const arms = [[0, 11], [1, 40], [2, 11], [3, 77], [4, 20], [5, 77], [6, 21], [7, 19], [-1, 19], [1000, 19]];
        for (const [k, want] of arms) assert.equal(e.arms(k, 10, 20), want, `arms(${k})`);
        const wide = [[100n, 1], [101n, 2], [102n, 1], [103n, 3], [104n, 9], [105n, 2], [106n, 3],
            [99n, 9], [0n, 9], [-1n, 9], [107n, 9], [1000n, 9], [-9223372036854775808n, 9], [9223372036854775807n, 9],
            [(1n << 32n) + 100n, 9], [(1n << 32n) + 101n, 9], [-(1n << 32n) + 103n, 9], [(1n << 63n) + 100n - (1n << 64n), 9]];
        for (const [k, want] of wide) assert.equal(e.wide(k), want, `wide(${k})`);
        const low = [[0n, 1], [1n, 2], [2n, 1], [3n, 2], [4n, 9], [-1n, 9], [(1n << 32n), 9], [(1n << 32n) + 1n, 9]];
        for (const [k, want] of low) assert.equal(e.low(k), want, `low(${k})`);
        // i % 3: 0 adds 10 (at i = 0, 3, ...), 1 sets acc to i + 1, 2 keeps it.
        const count = n => { let acc = 0; for (let i = 0; i < n; i++) { if (i % 3 === 0) acc += 10; else if (i % 3 === 1) acc = i + 1; } return acc; };
        for (const n of [0, 1, 2, 3, 4, 7, 10, 31]) assert.equal(e.count(n), count(n), `count(${n})`);
    "#);
}

#[test]
fn runtime_i64_pairs_load_store_and_forward_their_halves() {
    // An i64 only read as halves is loaded as i32s (at the uses when no
    // write comes in between, else where the IR loads it); a packed one is
    // stored as two i32s and its halves are read from their sources.
    let ir = r#"
func @halves_at_use(i32) -> i32 export {
block0(p: i32):
  w = load.i64 p+8
  lo = trunc.i32 w
  k = iconst.i64 32
  s = ushr w, k
  hi = trunc.i32 s
  r = isub lo, hi
  return r
}
func @halves_before_store(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  w = load.i64 p
  store x, p
  store x, p+4
  lo = trunc.i32 w
  k = iconst.i64 32
  s = sshr w, k
  hi = trunc.i32 s
  r = isub lo, hi
  return r
}
func @halves_in_other_blocks(i32, i32) -> i32 export {
block0(p: i32, c: i32):
  w = load.i64 p
  store c, p
  brif c, block1, block2
block1:
  lo = trunc.i32 w
  return lo
block2:
  k = iconst.i64 32
  s = ushr w, k
  hi = trunc.i32 s
  return hi
}
func @pack_store(i32, i32, i32) export {
block0(p: i32, a: i32, b: i32):
  wa = uext.i64 a
  wb = uext.i64 b
  k = iconst.i64 32
  sb = ishl wb, k
  w = bor sb, wa
  store w, p+4
  return
}
func @pack_const_store(i32, i32) export {
block0(p: i32, a: i32):
  wa = uext.i64 a
  hi = iconst.i64 30064771072
  w = bor wa, hi
  store w, p
  return
}
func @pack_forward(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  wa = uext.i64 a
  wb = uext.i64 b
  k = iconst.i64 32
  sb = ishl wb, k
  w = bor wa, sb
  lo = trunc.i32 w
  s = ushr w, k
  hi = trunc.i32 s
  r = isub lo, hi
  return r
}
func @pack_kept(i32, i32) -> i64 export {
block0(a: i32, b: i32):
  wa = uext.i64 a
  wb = uext.i64 b
  k = iconst.i64 32
  sb = ishl wb, k
  w = bor wa, sb
  lo = trunc.i32 w
  wl = uext.i64 lo
  r = iadd w, wl
  return r
}
func @multi_use_load_then_store(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  old = load.i32 p
  two = iadd old, old
  store x, p
  r = iadd two, old
  return r
}
"#;
    run_in_node("pairs", ir, r#"
        const at = 1024 * 60;
        memory.setInt32(at + 8, 50, true); memory.setInt32(at + 12, 8, true);
        assert.equal(e.halves_at_use(at), 42);
        memory.setInt32(at, 50, true); memory.setInt32(at + 4, -8, true);
        assert.equal(e.halves_before_store(at, 1), 58);
        assert.equal(memory.getInt32(at, true), 1); assert.equal(memory.getInt32(at + 4, true), 1);
        memory.setInt32(at, 5, true); memory.setInt32(at + 4, 6, true);
        assert.equal(e.halves_in_other_blocks(at, 1), 5);
        memory.setInt32(at, 5, true); memory.setInt32(at + 4, 6, true);
        assert.equal(e.halves_in_other_blocks(at, 0), 6);
        e.pack_store(at, 0x11223344, -2);
        assert.equal(memory.getInt32(at + 4, true), 0x11223344); assert.equal(memory.getInt32(at + 8, true), -2);
        e.pack_const_store(at, -5);
        assert.equal(memory.getInt32(at, true), -5); assert.equal(memory.getInt32(at + 4, true), 7);
        assert.equal(e.pack_forward(50, 8), 42);
        assert.equal(e.pack_kept(3, 1), (1n << 32n) + 6n);
        memory.setInt32(at, 5, true);
        assert.equal(e.multi_use_load_then_store(at, 9), 15); assert.equal(memory.getInt32(at, true), 9);
    "#);
}

#[test]
fn i64_pairs_never_build_the_i64() {
    // `local.get 0; i32.const 8; i32.add; i32.load; local.get 0;
    // i32.const 8; i32.add; i32.load offset=4; i32.sub; end`: no
    // `i64.load`, `i64.shr_u` nor `i32.wrap_i64` (the IR's offset wraps,
    // the 4 to the high half traps where the `i64` access would).
    let halves = lowered(
        "func @f(i32) -> i32 export {\nblock0(p: i32):\n  w = load.i64 p+8\n  lo = trunc.i32 w\n  k = iconst.i64 32\n  s = ushr w, k\n  hi = trunc.i32 s\n  r = isub lo, hi\n  return r\n}\n",
    );
    assert_eq!(
        halves.code,
        [0x00, 0x20, 0x00, 0x41, 0x08, 0x6A, 0x28, 0x00, 0x00, 0x20, 0x00, 0x41, 0x08, 0x6A, 0x28, 0x00, 0x04, 0x6B, 0x0B],
        "{:02x?}",
        halves.code
    );

    // `p[0] = a; p[1] = b` for `store (zext a | zext b << 32), p`.
    let pack = lowered(
        "func @f(i32, i32, i32) export {\nblock0(p: i32, a: i32, b: i32):\n  wa = uext.i64 a\n  wb = uext.i64 b\n  k = iconst.i64 32\n  sb = ishl wb, k\n  w = bor sb, wa\n  store w, p\n  return\n}\n",
    );
    assert_eq!(pack.code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x36, 0x00, 0x00, 0x20, 0x00, 0x20, 0x02, 0x36, 0x00, 0x04, 0x0B], "{:02x?}", pack.code);
}

#[test]
fn loop_back_edges_take_the_inverted_exit_test() {
    // `i + 1` is computed after the load that reads `i`, so the block
    // argument shares its local, and the loop's last test branches back:
    // no `br` in the loop.
    let sum = lowered(
        "func @f(i32, i32) -> i32 export {\nblock0(p: i32, n: i32):\n  zero = iconst.i32 0\n  jump block1(zero, zero)\n\
         block1(i: i32, acc: i32):\n  four = iconst.i32 4\n  off = imul i, four\n  a = iadd p, off\n  x = load.i32 a\n  one = iconst.i32 1\n  i2 = iadd i, one\n  acc2 = iadd acc, x\n  done = icmp eq i2, n\n  brif done, block2, block1(i2, acc2)\n\
         block2:\n  return acc2\n}\n",
    );
    let code = &sum.code;
    assert!(!code.contains(&0x0C), "a `br` is left: {code:02x?}");
    assert!(contains(code, &[0x47, 0x0D, 0x00]), "no `i32.ne; br_if 0`: {code:02x?}");
}

#[test]
fn runtime_rotated_loops() {
    // Loops whose header is only their test run it again at each back
    // edge (`br_if` to the body); two back edges, a test on a loaded value,
    // an exit on `false`, and loops that run zero times.
    let ir = r#"
func @sum(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  one = iconst.i32 1
  i2 = iadd i, one
  acc2 = iadd acc, i
  jump block1(i2, acc2)
block3:
  return acc
}
func @two_latches(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  done = icmp eq i, n
  brif done, block5, block2
block2:
  one = iconst.i32 1
  i2 = iadd i, one
  two = iconst.i32 2
  r = urem i, two
  brif r, block3, block4
block3:
  acc3 = iadd acc, i
  jump block1(i2, acc3)
block4:
  ten = iconst.i32 10
  acc4 = iadd acc, ten
  jump block1(i2, acc4)
block5:
  return acc
}
func @strlen(i32) -> i32 export {
block0(p: i32):
  jump block1(p)
block1(q: i32):
  c = load.i8 q
  brif c, block2, block3
block2:
  one = iconst.i32 1
  q2 = iadd q, one
  jump block1(q2)
block3:
  r = isub q, p
  return r
}
"#;
    run_in_node("rotated", ir, r#"
        for (const n of [0, 1, 2, 10, 100]) assert.equal(e.sum(n), n ? n * (n - 1) / 2 : 0, `sum(${n})`);
        const two = n => { let acc = 0; for (let i = 0; i < n; i++) acc += i % 2 ? i : 10; return acc; };
        for (const n of [0, 1, 2, 7, 30]) assert.equal(e.two_latches(n), two(n), `two_latches(${n})`);
        const at = 1024 * 60;
        for (const s of ["", "a", "hello"]) {
            for (let k = 0; k < s.length; k++) memory.setUint8(at + k, s.charCodeAt(k));
            memory.setUint8(at + s.length, 0);
            assert.equal(e.strlen(at), s.length, `strlen(${s})`);
        }
    "#);
    // `sum`: the test is a guard `block` + `br_if` and a `br_if` back: no `br`.
    let sum = lowered(
        "func @sum(i32) -> i32 export {\nblock0(n: i32):\n  zero = iconst.i32 0\n  jump block1(zero, zero)\n\
         block1(i: i32, acc: i32):\n  more = icmp ult i, n\n  brif more, block2, block3\n\
         block2:\n  one = iconst.i32 1\n  i2 = iadd i, one\n  acc2 = iadd acc, i\n  jump block1(i2, acc2)\nblock3:\n  return acc\n}\n",
    );
    assert!(!sum.code.contains(&0x0C) && contains(&sum.code, &[0x49, 0x0D, 0x00]), "{:02x?}", sum.code);
}

#[test]
fn runtime_defer_and_pack_soundness() {
    let ir = r#"
func @load_fed_multi_use(i32, i32, i32) -> i32 export {
block0(p: i32, x: i32, q: i32):
  old = load.i32 p
  one = iconst.i32 1
  t = iadd old, one
  store x, p
  store t, q
  return t
}
func @half_load_fed_multi_use(i32, i32, i32) -> i32 export {
block0(p: i32, x: i32, q: i32):
  w = load.i64 p
  lo = trunc.i32 w
  one = iconst.i32 1
  t = iadd lo, one
  store x, p
  store t, q
  return t
}
func @pack_large_offset(i32, i32, i32) export {
block0(base: i32, a: i32, b: i32):
  s = iconst.i64 32
  a64 = uext.i64 a
  b64 = uext.i64 b
  bhi = ishl b64, s
  w = bor a64, bhi
  store w, base+2147483646
  return
}
func @pack_shifted_halves(i32, i32, i32, i32) export {
block0(p: i32, a: i32, b: i32, n: i32):
  s = iconst.i64 32
  la = ishl a, n
  lb = ishl b, n
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  store w, p
  return
}
func @pack_stored_twice(i32, i32, i32) export {
block0(p: i32, a: i32, n: i32):
  la = ishl a, n
  lb = ushr a, n
  s = iconst.i64 32
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  store w, p
  one = iconst.i32 1
  store one, p+16
  store w, p+8
  return
}
func @pack_stored_in_a_branch(i32, i32, i32, i32) export {
block0(p: i32, a: i32, n: i32, c: i32):
  la = ishl a, n
  lb = ushr a, n
  s = iconst.i64 32
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  brif c, block1, block2
block1:
  store w, p
  return
block2:
  store w, p+8
  return
}
func @pack_halves_read_in_a_branch(i32, i32, i32, i32) -> i32 export {
block0(p: i32, a: i32, n: i32, c: i32):
  s = iconst.i64 32
  la = ishl a, n
  lb = ushr a, n
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  store w, p
  brif c, block1, block2
block1:
  lo = trunc.i32 w
  return lo
block2:
  t = ushr w, s
  hi = trunc.i32 t
  return hi
}
func @pack_in_a_loop(i32, i32, i32) export {
block0(p: i32, a: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  s = iconst.i64 32
  la = ishl a, i
  lb = iadd a, i
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  eight = iconst.i32 8
  off = imul i, eight
  q = iadd p, off
  store w, q
  one = iconst.i32 1
  i2 = iadd i, one
  done = icmp eq i2, n
  brif done, block2, block1(i2)
block2:
  return
}
func @pack_shifted_lanes(i32, i32, i32) export {
block0(p: i32, q: i32, n: i32):
  v = load.v128 p
  a = extractlane.i32x4 v, 0
  b = extractlane.i32x4 v, 1
  la = ishl a, n
  lb = sshr b, n
  s = iconst.i64 32
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  store w, q
  return
}
"#;
    run_in_node("defer_and_pack_soundness", ir, r#"
        const p = 1024 * 60;
        const q = p + 16;
        memory.setInt32(p, 5, true);
        assert.equal(e.load_fed_multi_use(p, 9, q), 6);
        assert.equal(memory.getInt32(p, true), 9);
        assert.equal(memory.getInt32(q, true), 6);

        memory.setBigInt64(p, 0x1122334400000005n, true);
        assert.equal(e.half_load_fed_multi_use(p, 9, q), 6);
        assert.equal(memory.getInt32(q, true), 6);

        // base + 2147483646 wraps in i32 to p (e.g. p - 2147483646 mod 2^32).
        const base = (p - 2147483646) | 0;
        memory.setBigInt64(p, 0n, true);
        e.pack_large_offset(base, 0x12345678, 0x9abcdef0 | 0);
        assert.equal(memory.getUint32(p, true), 0x12345678);
        assert.equal(memory.getUint32(p + 4, true), 0x9abcdef0);

        e.pack_shifted_halves(p, -2, 1, 3);
        assert.equal(memory.getInt32(p, true), -16);
        assert.equal(memory.getInt32(p + 4, true), 8);

        e.pack_stored_twice(p, -2, 3);
        for (const o of [0, 8]) {
            assert.equal(memory.getInt32(p + o, true), -16);
            assert.equal(memory.getInt32(p + o + 4, true), 0x1fffffff);
        }

        for (const c of [1, 0]) {
            const at = c ? p : p + 8;
            memory.setBigInt64(at, 0n, true);
            e.pack_stored_in_a_branch(p, -2, 3, c);
            assert.equal(memory.getInt32(at, true), -16);
            assert.equal(memory.getInt32(at + 4, true), 0x1fffffff);
        }

        assert.equal(e.pack_halves_read_in_a_branch(p, 0x81, 4, 1), 0x810);
        assert.equal(e.pack_halves_read_in_a_branch(p, 0x81, 4, 0), 0x8);
        assert.equal(memory.getInt32(p, true), 0x810);
        assert.equal(memory.getInt32(p + 4, true), 0x8);

        e.pack_in_a_loop(p, 3, 3);
        for (let i = 0; i < 3; i++) {
            assert.equal(memory.getInt32(p + 8 * i, true), 3 << i);
            assert.equal(memory.getInt32(p + 8 * i + 4, true), 3 + i);
        }

        memory.setInt32(p, -2, true);
        memory.setInt32(p + 4, -64, true);
        e.pack_shifted_lanes(p, q, 3);
        assert.equal(memory.getInt32(q, true), -16);
        assert.equal(memory.getInt32(q + 4, true), -8);
    "#);
    // Volatile store of a packed i64 must stay a single `i64.store` (0x37),
    // never split into two `i32.store`s.
    let vol = lowered(
        "func @vol_pack(i32, i32, i32) export {\nblock0(p: i32, a: i32, b: i32):\n  s = iconst.i64 32\n  a64 = uext.i64 a\n  b64 = uext.i64 b\n  bhi = ishl b64, s\n  w = bor a64, bhi\n  store volatile w, p\n  return\n}\n",
    );
    assert!(vol.code.contains(&0x37), "expected i64.store for volatile pack: {:02x?}", vol.code);
    assert!(!vol.code.contains(&0x36), "unexpected i32.store for volatile pack: {:02x?}", vol.code);
}

#[test]
fn narrow_loads_extend_and_truncations_store_in_one_access() {
    // `load8; extend8_s` is `i32.load8_s`.
    let s8 = lowered("func @f(i32) -> i32 export {\nblock0(p: i32):\n  x = load.i8 p\n  y = sext.i32 x\n  return y\n}\n");
    assert!(contains(&s8.code, &[0x2C, 0x00, 0x00]) && !s8.code.contains(&0xC0), "{:02x?}", s8.code);
    // `load; i64.extend_i32_u` is `i64.load32_u`, `load16; extend` `i64.load16_s`.
    let u32_64 = lowered("func @f(i32) -> i64 export {\nblock0(p: i32):\n  x = load.i32 p\n  y = uext.i64 x\n  return y\n}\n");
    assert!(contains(&u32_64.code, &[0x35, 0x00, 0x00]) && !u32_64.code.contains(&0xAD), "{:02x?}", u32_64.code);
    let s16_64 = lowered("func @f(i32) -> i64 export {\nblock0(p: i32):\n  x = load.i16 p\n  y = sext.i64 x\n  return y\n}\n");
    assert!(contains(&s16_64.code, &[0x32, 0x00, 0x00]) && !s16_64.code.contains(&0xAC), "{:02x?}", s16_64.code);
    // `i32.wrap_i64; i32.store8` is `i64.store8`.
    let st = lowered("func @f(i32, i64) export {\nblock0(p: i32, x: i64):\n  t = trunc.i8 x\n  store t, p\n  return\n}\n");
    assert!(contains(&st.code, &[0x3C, 0x00, 0x00]) && !st.code.contains(&0xA7), "{:02x?}", st.code);
}

#[test]
fn runtime_extending_loads_and_truncating_stores() {
    let ir = r#"
func @s8(i32) -> i32 export {
block0(p: i32):
  x = load.i8 p
  y = sext.i32 x
  return y
}
func @s8cmp(i32, i32) -> i32 export {
block0(p: i32, q: i32):
  x = load.i8 p
  y = load.i8 q
  c = icmp slt x, y
  r = uext.i32 c
  return r
}
func @u16_64(i32) -> i64 export {
block0(p: i32):
  x = load.i16 p
  y = uext.i64 x
  return y
}
func @s16_64(i32) -> i64 export {
block0(p: i32):
  x = load.i16 p
  y = sext.i64 x
  return y
}
func @s32_64(i32) -> i64 export {
block0(p: i32):
  x = load.i32 p
  y = sext.i64 x
  return y
}
func @u32_64(i32) -> i64 export {
block0(p: i32):
  x = load.i32 p
  y = uext.i64 x
  return y
}
func @s8_f64(i32) -> f64 export {
block0(p: i32):
  x = load.i8 p
  y = stof.f64 x
  return y
}
func @pack(i32) -> i64 export {
block0(p: i32):
  x = load.i32 p
  lo = uext.i64 x
  s = iconst.i64 32
  hi = ishl lo, s
  r = bor lo, hi
  return r
}
func @st8(i32, i64) export {
block0(p: i32, x: i64):
  t = trunc.i8 x
  store t, p
  return
}
func @st16(i32, i64) export {
block0(p: i32, x: i64):
  t = trunc.i16 x
  store t, p+2
  return
}
func @st32(i32, i64) export {
block0(p: i32, x: i64):
  t = trunc.i32 x
  store t, p+4
  return
}
"#;
    run_in_node("extload", ir, r#"
        const at = 1024 * 60;
        memory.setBigInt64(at, 0x80F1_7FFE_8000_00FFn, true);
        assert.equal(e.s8(at), -1);
        assert.equal(e.s8(at + 1), 0);
        assert.equal(e.s8cmp(at, at + 1), 1);
        assert.equal(e.s8cmp(at + 1, at), 0);
        assert.equal(e.u16_64(at + 4), 0x7FFEn);
        assert.equal(e.s16_64(at + 6), BigInt.asIntN(16, 0x80F1n));
        assert.equal(e.s32_64(at + 4), BigInt.asIntN(32, 0x80F1_7FFEn));
        assert.equal(e.u32_64(at + 4), 0x80F1_7FFEn);
        assert.equal(e.s8_f64(at), -1);
        assert.equal(e.pack(at + 4), BigInt.asIntN(64, 0x80F1_7FFE_80F1_7FFEn));
        memory.setBigInt64(at, 0n, true);
        e.st8(at, 0x1234_5678_9ABC_DEF0n);
        e.st16(at, -2n);
        e.st32(at, 0x7777_8888_9999_AAAAn);
        assert.equal(memory.getBigInt64(at, true), BigInt.asIntN(64, 0x9999_AAAA_FFFE_00F0n));
    "#);
}

#[test]
fn packed_widening_keeps_an_eight_byte_memory_access() {
    let ir = r#"
func @f(i32) -> i64 export {
block0(p: i32):
  raw = load.i64 p
  packed = splat.i64x2 raw
  zero = vconst 0, 0
  wide = shuffle packed, zero, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19]
  squares = vimul.i64x2 wide, wide
  totals = viadd.i64x2 squares, wide
  sum = vreduce_iadd.i64x2 totals
  return sum
}
"#;
    let code = lowered(ir).code;
    assert!(contains(&code, &[0xfd, 0x0a, 0, 0]), "{code:02x?}");
    assert!(contains(&code, &[0xfd, 0xc9, 0x01]), "{code:02x?}");
    assert!(contains(&code, &[0xfd, 0xde, 0x01]), "{code:02x?}");
    run_in_node("packed-dwords", ir, r#"
        for (const at of [memory.byteLength - 9, memory.byteLength - 8]) {
            memory.setUint32(at, 0xffffffff, true);
            memory.setUint32(at + 4, 0x80000001, true);
            assert.equal(e.f(at), BigInt.asIntN(64, 0xffffffffn ** 2n + 0x80000001n ** 2n + 0x17fffffffn + 1n));
        }
    "#);
}

#[test]
fn zero_tests_invert_onto_loop_back_edges() {
    // `x != 0` closing a loop: `br_if 0` on `x` itself, no `eqz` nor `br`.
    let count = lowered(
        "func @f(i32) -> i32 export {\nblock0(n: i32):\n  zero = iconst.i32 0\n  jump block1(n, zero)\n\
         block1(i: i32, acc: i32):\n  one = iconst.i32 1\n  i2 = isub i, one\n  acc2 = iadd acc, i\n  done = icmp eq i2, zero\n  brif done, block2, block1(i2, acc2)\n\
         block2:\n  return acc2\n}\n",
    );
    let code = &count.code;
    assert!(!code.contains(&0x0C), "a `br` is left: {code:02x?}");
    assert!(!contains(code, &[0x45, 0x0D]), "an `i32.eqz; br_if` is left: {code:02x?}");
}

#[test]
fn local_functions_return_several_values_on_the_operand_stack() {
    let ir = "ptr32\nfunc @pair(i32) -> i32, i64 local {\nblock0(x: i32):\n  y = uext.i64 x\n  return x, y\n}\n\
              func @f(i32) -> i64 export {\nblock0(x: i32):\n  a, b = call @pair(x)\n  c = uext.i64 a\n  r = iadd b, c\n  return r\n}\n";
    let m = forge_ir::parse::parse_module(ir).unwrap();
    let obj = compile_wasm_module(&m);
    let parsed = validate_wasm_object(&obj);
    assert!(parsed.features.iter().any(|f| f == "+multivalue"), "{:?}", parsed.features);
    // Neither function needs a shadow-stack frame.
    assert!(!contains(&obj, b"__stack_pointer"));
}

#[test]
fn runtime_multivalue_returns_and_their_sret_thunks() {
    let ir = r#"
func @divmod(i32, i32) -> i32, i32 local {
block0(a: i32, b: i32):
  q = udiv a, b
  r = urem a, b
  return q, r
}
func @wide(i64, i64) -> i128, i8 local {
block0(lo: i64, hi: i64):
  a = uext.i128 lo
  b = uext.i128 hi
  s = iconst.i128 64
  c = ishl b, s
  w = bor a, c
  k = iconst.i8 -3
  return w, k
}
func @mix(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  q, r = call @divmod(a, b)
  t = iconst.i32 1000
  u = imul q, t
  v = iadd u, r
  return v
}
func @wide_hi(i64, i64) -> i64 export {
block0(lo: i64, hi: i64):
  w, k = call @wide(lo, hi)
  s = iconst.i128 64
  h = ushr w, s
  t = trunc.i64 h
  x = sext.i64 k
  r = iadd t, x
  return r
}
func @via_table(i32, i32) -> i32 export {
  sig0 = (i32, i32) -> i32, i32
block0(a: i32, b: i32):
  f = symbol_addr @divmod
  q, r = call_indirect sig0, f(a, b)
  t = iconst.i32 1000
  u = imul q, t
  v = iadd u, r
  return v
}
"#;
    run_in_node("multivalue", ir, r#"
        assert.equal(e.mix(47, 5), 9002);
        assert.equal(e.via_table(47, 5), 9002);
        assert.equal(e.via_table(1000, 7), 142006);
        assert.equal(e.wide_hi(1n, 5n), 2n);
        assert.throws(() => e.mix(1, 0), WebAssembly.RuntimeError);
    "#);
}

#[test]
fn runtime_values_read_twice_in_one_expression_tree() {
    // `dx*dx + dy*dy`: each difference is computed where the tree first
    // reads it and kept for its second read.
    let ir = r#"
func @dist2(f64, f64, f64, f64) -> f64 export {
block0(x0: f64, y0: f64, x1: f64, y1: f64):
  dx = fsub x1, x0
  dy = fsub y1, y0
  a = fmul dx, dx
  b = fmul dy, dy
  r = fadd a, b
  return r
}
func @mixed(i32, i32, i32) -> i32 export {
block0(p: i32, a: i32, b: i32):
  x = load.i32 p
  s = iadd x, a
  t = isub x, b
  u = imul s, t
  y = iadd u, x
  store y, p
  return y
}
"#;
    run_in_node("tree_multi_use", ir, r#"
        assert.equal(e.dist2(1, 2, 4, 6), 25);
        const at = 1024 * 60;
        memory.setInt32(at, 7, true);
        assert.equal(e.mixed(at, 3, 2), (7 + 3) * (7 - 2) + 7);
        assert.equal(memory.getInt32(at, true), 57);
    "#);
    let code = lowered("func @dist2(f64, f64, f64, f64) -> f64 export {\nblock0(x0: f64, y0: f64, x1: f64, y1: f64):\n  dx = fsub x1, x0\n  dy = fsub y1, y0\n  a = fmul dx, dx\n  b = fmul dy, dy\n  r = fadd a, b\n  return r\n}\n").code;
    // `local.get; local.get; f64.sub; local.tee; local.get; f64.mul` twice:
    // no `local.set` at all.
    assert!(!code.contains(&0x21), "{code:02x?}");
}

#[test]
fn func_type_tags_distinguish_multivalue_sret_layouts() {
    let ir = r#"
func @a(i8, i8) -> i8, i8 local {
block0(x: i8, y: i8):
  return x, y
}
func @b(i32, i32) -> i32, i32 local {
block0(x: i32, y: i32):
  return x, y
}
"#;
    let mut m = forge_ir::parse::parse_module(ir).unwrap();
    m.decls.ptr_32 = true;
    let isa = crate::isa(Triple::parse("wasm32-unknown-unknown").unwrap());
    let mut cx = CodegenContext::default();
    let funcs: Vec<_> = m
        .decls
        .funcs
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let fid = forge_ir::FuncId::new(i);
            let f = m.bodies[i].as_mut().unwrap();
            f.ptr_32 = true;
            (fid, isa.compile_function(&m.decls, f, &mut cx).unwrap())
        })
        .collect();
    let tags = crate::object::func_type_tags(&m.decls, &funcs).unwrap();
    assert_eq!(tags.len(), 2);
    assert_ne!(tags[0], tags[1], "different sret layouts must never share an ICF tag");
}

#[test]
fn runtime_folded_addr_multi_use_not_deferred_into_child_arm() {
    // Regression tests for two P0 miscompiles where `next = base + 12` was
    // folded into `load notrap next - 8` / `next - 12` (so `push_mem_base`
    // never emitted `local.get next`). Because `plan_values` still counted
    // those folded loads as `first_user[next]`, `next` stayed `Pending` past
    // the block's terminator and was emitted only inside the first child arm,
    // leaving sibling arms reading an unset local (0):
    //   1. `scan_loop`: loop cursor `next = ptr + 12` read on the non-matching
    //      else arm became 0, causing an infinite loop.
    //   2. `multi_arm_copy`: `next = cur + 12` was emitted only inside the
    //      `memcpy` arm (`len > 16`), so smaller-copy sibling arms saw 0.
    //   3. `tree_folded_load` and `brif_cond_folded_load`: folded load inside
    //      an expression tree or `brif` condition must likewise not count as
    //      the defining read of `next`.
    //   4. `frame_folded_multi_use`: stack-frame folding (`stack_addr + 4`
    //      folded into `fp + off`) with sibling-arm uses.
    //   5. `self_store_folded`: `store v, v-8` folds `addr` but still reads
    //      `value`, and `degenerate_switch` / `const_query` never leave a
    //      deferred value unconsumed.
    let ir = r#"
decl @__forge_is_constant_i32(i32) -> i32 import

func @scan_loop(i32, i32) -> i32 export {
block0(start: i32, end: i32):
  z = iconst.i32 0
  c0 = icmp ne start, end
  brif c0, block1(start, z), block4(z)
block1(ptr: i32, hits: i32):
  k12 = iconst.i32 12
  next = iadd ptr, k12
  val = load.i32 notrap next-12
  len = load.i32 notrap next-8
  k11 = iconst.i32 11
  is11 = icmp eq len, k11
  brif is11, block2, block3
block2:
  hits2 = iadd hits, val
  c2 = icmp ne next, end
  brif c2, block1(next, hits2), block4(hits2)
block3:
  c3 = icmp ne next, end
  brif c3, block1(next, hits), block4(hits)
block4(res: i32):
  return res
}

func @multi_arm_copy(i32, i32) -> i32 export {
block0(cur: i32, dst: i32):
  k12 = iconst.i32 12
  next = iadd cur, k12
  src = load.i32 notrap next-8
  len = load.i32 notrap next-4
  k16 = iconst.i32 16
  big = icmp ugt len, k16
  brif big, block1, block2
block1:
  memcpy dst, src, len
  jump block5(next)
block2:
  k8 = iconst.i32 8
  med = icmp uge len, k8
  brif med, block3, block4
block3:
  w = load.i64 src
  store w, dst
  jump block5(next)
block4:
  b = load.i8 src
  store b, dst
  jump block5(next)
block5(out: i32):
  return out
}

func @tree_folded_load(i32, i32) -> i32 export {
block0(p: i32, flag: i32):
  k12 = iconst.i32 12
  next = iadd p, k12
  x = load.i32 notrap next-8
  y = iadd x, flag
  k1 = iconst.i32 1
  cond = icmp eq y, k1
  brif cond, block1, block2
block1:
  k100 = iconst.i32 100
  r1 = iadd next, k100
  return r1
block2:
  k200 = iconst.i32 200
  r2 = iadd next, k200
  return r2
}

func @brif_cond_folded_load(i32) -> i32 export {
block0(p: i32):
  k12 = iconst.i32 12
  next = iadd p, k12
  tag = load.i32 notrap next-8
  brif tag, block1, block2
block1:
  k1 = iconst.i32 1
  r1 = iadd next, k1
  return r1
block2:
  k2 = iconst.i32 2
  r2 = iadd next, k2
  return r2
}

func @frame_folded_multi_use(i32, i32) -> i32 export {
  ss0 = slot 16 align 4
block0(val: i32, flag: i32):
  base = stack_addr ss0
  k4 = iconst.i32 4
  addr = iadd base, k4
  store notrap val, addr
  got = load.i32 notrap addr
  brif flag, block1, block2
block1:
  x = load.i32 addr
  r1 = iadd x, got
  return r1
block2:
  y = load.i32 addr
  k10 = iconst.i32 10
  r2 = iadd y, k10
  return r2
}

func @self_store_and_misc(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  k8 = iconst.i32 8
  v = iadd p, k8
  store notrap v, v-8
  c = iadd x, k8
  _q = call @__forge_is_constant_i32(c)
  k1 = iconst.i32 1
  d = iadd x, k1
  switch d, block1(v) [0: block1(v), 1: block1(v)]
block1(out: i32):
  return out
}
"#;
    run_in_node("folded_addr_defer", ir, r#"
        // 1. scan_loop: 3 records of 12 bytes at base; only record 1 has len == 11.
        // Record 0 has len == 6 (takes else arm on first iteration -> hung before fix).
        const base = 1024 * 48;
        memory.setInt32(base + 0, 10, true);
        memory.setInt32(base + 4, 6, true);
        memory.setInt32(base + 12, 42, true);
        memory.setInt32(base + 16, 11, true);
        memory.setInt32(base + 24, 99, true);
        memory.setInt32(base + 28, 3, true);
        assert.equal(e.scan_loop(base, base + 36), 42);
        // No matching len == 11 at all (every iteration takes else arm).
        memory.setInt32(base + 16, 5, true);
        assert.equal(e.scan_loop(base, base + 36), 0);

        // 2. multi_arm_copy: exercise len > 16 (memcpy), 8 <= len <= 16, and len < 8.
        const rec = 1024 * 50;
        const src = 1024 * 52;
        const dst = 1024 * 54;
        for (let i = 0; i < 24; i++) memory.setUint8(src + i, 0x30 + i);
        memory.setInt32(rec + 4, src, true);
        for (const len of [20, 8, 3]) {
            memory.setInt32(rec + 8, len, true);
            assert.equal(e.multi_arm_copy(rec, dst), rec + 12);
            assert.equal(memory.getUint8(dst), 0x30);
        }

        // 3. tree_folded_load and brif_cond_folded_load: both branches must see p + 12.
        const p = 1024 * 56;
        memory.setInt32(p + 4, 0, true);
        assert.equal(e.tree_folded_load(p, 1), p + 12 + 100);
        assert.equal(e.tree_folded_load(p, 0), p + 12 + 200);
        assert.equal(e.brif_cond_folded_load(p), p + 12 + 2);
        memory.setInt32(p + 4, 1, true);
        assert.equal(e.brif_cond_folded_load(p), p + 12 + 1);

        // 4. frame_folded_multi_use: both branches must read stored value via addr.
        assert.equal(e.frame_folded_multi_use(7, 1), 14);
        assert.equal(e.frame_folded_multi_use(7, 0), 17);

        // 5. self_store_and_misc: stores p + 8 at memory[p] and returns p + 8.
        const q = 1024 * 58;
        assert.equal(e.self_store_and_misc(q, 5), q + 8);
        assert.equal(memory.getInt32(q, true), q + 8);
    "#);
}

#[test]
fn runtime_memory_size_and_grow_imports_are_the_instructions() {
    let ir = r#"
decl @__forge_wasm_memory_size() -> i32 import
decl @__forge_wasm_memory_grow(i32) -> i32 import

func @size() -> i32 export {
block0:
  n = call @__forge_wasm_memory_size()
  return n
}

func @grow_then_size(i32) -> i32 export {
block0(d: i32):
  old = call @__forge_wasm_memory_grow(d)
  now = call @__forge_wasm_memory_size()
  k16 = iconst.i32 16
  hi = ishl old, k16
  r = bor hi, now
  return r
}
"#;
    run_in_node("memory_grow", ir, r#"
        const before = e.size();
        assert.ok(before > 0);
        assert.equal(e.grow_then_size(2), (before << 16) | (before + 2));
        assert.equal(e.size(), before + 2);
        // A request the engine refuses: -1, nothing grows.
        assert.equal(e.grow_then_size(70000), (-1 << 16) | (before + 2));
    "#);
}

#[test]
fn simd128_imports_are_the_instructions() {
    use crate::encode::op;
    use forge_codegen::UnwindInfo;
    use forge_ir::WasmFeatures;
    use forge_ir::wasm_intrinsic::{WASM_INTRINSIC_PREFIX, WASM_INTRINSICS, WasmIntrinsicKind, lookup};

    let table: [(&str, u32, &[u8], usize, bool); 16] = [
        ("v128_any_true", op::FD_V128_ANY_TRUE, &[0xFD, 0x53], 1, true),
        ("i8x16_all_true", op::FD_I8X16_ALL_TRUE, &[0xFD, 0x63], 1, true),
        ("i8x16_avgr_u", op::FD_I8X16_AVGR_U, &[0xFD, 0x7B], 2, false),
        ("i16x8_extadd_pairwise_i8x16_s", op::FD_I16X8_EXTADD_PAIRWISE_I8X16_S, &[0xFD, 0x7C], 1, false),
        ("i16x8_extadd_pairwise_i8x16_u", op::FD_I16X8_EXTADD_PAIRWISE_I8X16_U, &[0xFD, 0x7D], 1, false),
        ("i32x4_extadd_pairwise_i16x8_s", op::FD_I32X4_EXTADD_PAIRWISE_I16X8_S, &[0xFD, 0x7E], 1, false),
        ("i32x4_extadd_pairwise_i16x8_u", op::FD_I32X4_EXTADD_PAIRWISE_I16X8_U, &[0xFD, 0x7F], 1, false),
        ("i16x8_all_true", op::FD_I16X8_ALL_TRUE, &[0xFD, 0x83, 0x01], 1, true),
        ("i16x8_avgr_u", op::FD_I16X8_AVGR_U, &[0xFD, 0x9B, 0x01], 2, false),
        ("i32x4_all_true", op::FD_I32X4_ALL_TRUE, &[0xFD, 0xA3, 0x01], 1, true),
        ("i32x4_dot_i16x8_s", op::FD_I32X4_DOT_I16X8_S, &[0xFD, 0xBA, 0x01], 2, false),
        ("i64x2_all_true", op::FD_I64X2_ALL_TRUE, &[0xFD, 0xC3, 0x01], 1, true),
        ("f32x4_min", op::FD_F32X4_MIN, &[0xFD, 0xE8, 0x01], 2, false),
        ("f32x4_max", op::FD_F32X4_MAX, &[0xFD, 0xE9, 0x01], 2, false),
        ("f64x2_min", op::FD_F64X2_MIN, &[0xFD, 0xF4, 0x01], 2, false),
        ("f64x2_max", op::FD_F64X2_MAX, &[0xFD, 0xF5, 0x01], 2, false),
    ];
    let registered = WASM_INTRINSICS.iter().filter(|i| matches!(i.kind, WasmIntrinsicKind::Simd128 { .. })).count();
    assert_eq!(registered, table.len());

    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    for (name, opcode, bytes, arity, ret_i32) in table {
        let symbol = format!("{WASM_INTRINSIC_PREFIX}{name}");
        assert_eq!(
            lookup(&symbol).unwrap().kind,
            WasmIntrinsicKind::Simd128 { opcode, arity: arity as u8, ret_i32 },
            "{name}",
        );
        let ret = if ret_i32 { "i32" } else { "v128" };
        let tys = vec!["v128"; arity].join(", ");
        let params: Vec<String> = (0..arity).map(|k| format!("a{k}: v128")).collect();
        let args: Vec<String> = (0..arity).map(|k| format!("a{k}")).collect();
        let ir = format!(
            "ptr32\ndecl @{symbol}({tys}) -> {ret} import\nfunc @f({tys}) -> {ret} export {{\nblock0({}):\n  r = call @{symbol}({})\n  return r\n}}\n",
            params.join(", "),
            args.join(", "),
        );
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cf = crate::lower::compile_function(&m.decls, m.body(id).unwrap()).unwrap();

        let mut expected = vec![0x00];
        for k in 0..arity {
            expected.extend([0x20, k as u8]);
        }
        expected.extend_from_slice(bytes);
        expected.push(0x0B);
        assert_eq!(cf.code, expected, "{name}");
        assert!(cf.relocs.is_empty(), "{name}");

        let UnwindInfo::Wasm { features_used, .. } = cf.unwind else { panic!("not a wasm function") };
        assert_eq!(features_used, WasmFeatures::SIMD128.bits(), "{name}");
        let obj = object::write(&triple, &m.decls, &[(id, cf)], None).unwrap();
        let parsed = validate_wasm_object(&obj);
        assert_eq!(parsed.features.iter().filter(|f| *f == "+simd128").count(), 1, "{name}");
        assert!(!parsed.features.iter().any(|f| f == "+relaxed-simd"), "{name}");
        assert!(!contains(&obj, symbol.as_bytes()), "{name}");
    }
}

/// The relaxed SIMD pseudo-ops (`__forge_wasm_<name>`): the instruction of
/// each, its encoding spelled out and its number of `v128` operands.
const RELAXED_SIMD: [(&str, u32, [u8; 3], usize); 20] = {
    use crate::encode::op;
    [
        ("relaxed_swizzle", op::FD_I8X16_RELAXED_SWIZZLE, [0xFD, 0x80, 0x02], 2),
        ("relaxed_trunc_f32x4_s", op::FD_I32X4_RELAXED_TRUNC_F32X4_S, [0xFD, 0x81, 0x02], 1),
        ("relaxed_trunc_f32x4_u", op::FD_I32X4_RELAXED_TRUNC_F32X4_U, [0xFD, 0x82, 0x02], 1),
        ("relaxed_trunc_f64x2_s_zero", op::FD_I32X4_RELAXED_TRUNC_F64X2_S_ZERO, [0xFD, 0x83, 0x02], 1),
        ("relaxed_trunc_f64x2_u_zero", op::FD_I32X4_RELAXED_TRUNC_F64X2_U_ZERO, [0xFD, 0x84, 0x02], 1),
        ("relaxed_madd_f32x4", op::FD_F32X4_RELAXED_MADD, [0xFD, 0x85, 0x02], 3),
        ("relaxed_nmadd_f32x4", op::FD_F32X4_RELAXED_NMADD, [0xFD, 0x86, 0x02], 3),
        ("relaxed_madd_f64x2", op::FD_F64X2_RELAXED_MADD, [0xFD, 0x87, 0x02], 3),
        ("relaxed_nmadd_f64x2", op::FD_F64X2_RELAXED_NMADD, [0xFD, 0x88, 0x02], 3),
        ("relaxed_laneselect_i8x16", op::FD_I8X16_RELAXED_LANESELECT, [0xFD, 0x89, 0x02], 3),
        ("relaxed_laneselect_i16x8", op::FD_I16X8_RELAXED_LANESELECT, [0xFD, 0x8A, 0x02], 3),
        ("relaxed_laneselect_i32x4", op::FD_I32X4_RELAXED_LANESELECT, [0xFD, 0x8B, 0x02], 3),
        ("relaxed_laneselect_i64x2", op::FD_I64X2_RELAXED_LANESELECT, [0xFD, 0x8C, 0x02], 3),
        ("relaxed_min_f32x4", op::FD_F32X4_RELAXED_MIN, [0xFD, 0x8D, 0x02], 2),
        ("relaxed_max_f32x4", op::FD_F32X4_RELAXED_MAX, [0xFD, 0x8E, 0x02], 2),
        ("relaxed_min_f64x2", op::FD_F64X2_RELAXED_MIN, [0xFD, 0x8F, 0x02], 2),
        ("relaxed_max_f64x2", op::FD_F64X2_RELAXED_MAX, [0xFD, 0x90, 0x02], 2),
        ("relaxed_q15mulr_s", op::FD_I16X8_RELAXED_Q15MULR_S, [0xFD, 0x91, 0x02], 2),
        ("relaxed_dot_i8x16_i7x16_s", op::FD_I16X8_RELAXED_DOT_I8X16_I7X16_S, [0xFD, 0x92, 0x02], 2),
        ("relaxed_dot_i8x16_i7x16_add_s", op::FD_I32X4_RELAXED_DOT_I8X16_I7X16_ADD_S, [0xFD, 0x93, 0x02], 3),
    ]
};

#[test]
fn relaxed_simd_imports_are_the_instructions() {
    use forge_codegen::UnwindInfo;
    use forge_ir::WasmFeatures;
    use forge_ir::wasm_intrinsic::{WASM_INTRINSIC_PREFIX, WASM_INTRINSICS, WasmIntrinsicKind, lookup};

    // Every relaxed SIMD pseudo-op of the registry is in the table.
    let registered = WASM_INTRINSICS.iter().filter(|i| matches!(i.kind, WasmIntrinsicKind::RelaxedSimd { .. })).count();
    assert_eq!(registered, RELAXED_SIMD.len());

    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    for (i, (name, opcode, bytes, arity)) in RELAXED_SIMD.into_iter().enumerate() {
        // The registry, the opcode constant and the bytes agree: opcode
        // `0x100 + i`, a two-byte ULEB after the `0xFD` prefix.
        let symbol = format!("{WASM_INTRINSIC_PREFIX}{name}");
        assert_eq!(opcode, 0x100 + i as u32, "{name}");
        assert_eq!(lookup(&symbol).unwrap().kind, WasmIntrinsicKind::RelaxedSimd { opcode, arity: arity as u8 }, "{name}");
        let mut encoded = vec![0xFD];
        uleb32(&mut encoded, opcode);
        assert_eq!(encoded, bytes, "{name}");

        let tys = vec!["v128"; arity].join(", ");
        let params: Vec<String> = (0..arity).map(|k| format!("a{k}: v128")).collect();
        let args: Vec<String> = (0..arity).map(|k| format!("a{k}")).collect();
        let ir = format!(
            "ptr32\ndecl @{symbol}({tys}) -> v128 import\nfunc @f({tys}) -> v128 export {{\nblock0({}):\n  r = call @{symbol}({})\n  return r\n}}\n",
            params.join(", "),
            args.join(", "),
        );
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cf = crate::lower::compile_function(&m.decls, m.body(id).unwrap()).unwrap();

        // No local and no call: the operands in order, the instruction, `end`.
        let mut expected = vec![0x00];
        for k in 0..arity {
            expected.extend([0x20, k as u8]);
        }
        expected.extend(bytes);
        expected.push(0x0B);
        assert_eq!(cf.code, expected, "{name}");
        assert!(cf.relocs.is_empty(), "{name}");

        // The function reports `relaxed-simd` and the `simd128` it implies,
        // and the object declares both.
        let UnwindInfo::Wasm { features_used, .. } = cf.unwind else { panic!("not a wasm function") };
        assert_eq!(features_used, (WasmFeatures::SIMD128 | WasmFeatures::RELAXED_SIMD).bits(), "{name}");
        let obj = object::write(&triple, &m.decls, &[(id, cf)], None).unwrap();
        let parsed = validate_wasm_object(&obj);
        for feature in ["+simd128", "+relaxed-simd"] {
            assert_eq!(parsed.features.iter().filter(|f| *f == feature).count(), 1, "{name}: {feature}");
        }
        assert!(parsed.code_relocs.is_empty(), "{name}");
        assert!(!contains(&obj, symbol.as_bytes()), "{name}: the pseudo-op is not an import of the object");
    }
}

#[test]
fn relaxed_simd_operands_keep_their_order_and_shape() {
    use forge_codegen::UnwindInfo;
    use forge_ir::WasmFeatures;

    // `madd(c, a, b)`: `local.get 2; local.get 0; local.get 1;
    // f32x4.relaxed_madd`, then an ordinary SIMD128 instruction on the result.
    let cf = lowered(
        "decl @__forge_wasm_relaxed_madd_f32x4(v128, v128, v128) -> v128 import\n\
         func @f(v128, v128, v128) -> v128 export {\nblock0(a: v128, b: v128, c: v128):\n  \
         m = call @__forge_wasm_relaxed_madd_f32x4(c, a, b)\n  r = vbxor.i8x16 m, a\n  return r\n}\n",
    );
    assert!(contains(&cf.code, &[0x20, 0x02, 0x20, 0x00, 0x20, 0x01, 0xFD, 0x85, 0x02]), "{:02x?}", cf.code);
    let UnwindInfo::Wasm { features_used, .. } = cf.unwind else { panic!("not a wasm function") };
    assert_eq!(features_used, (WasmFeatures::SIMD128 | WasmFeatures::RELAXED_SIMD).bits());

    // SIMD128 code without a relaxed instruction does not report the feature.
    let plain = lowered("func @f(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  r = vbxor.i8x16 a, b\n  return r\n}\n");
    let UnwindInfo::Wasm { features_used, .. } = plain.unwind else { panic!("not a wasm function") };
    assert_eq!(features_used, WasmFeatures::SIMD128.bits());

    // A declaration that is not the instruction's `(v128, ...) -> v128`
    // is an error, not an invalid module.
    for decl in [
        "decl @__forge_wasm_relaxed_madd_f32x4(v128, v128) -> v128 import\nfunc @f(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  r = call @__forge_wasm_relaxed_madd_f32x4(a, b)\n  return r\n}\n",
        "decl @__forge_wasm_relaxed_trunc_f32x4_s(i64) -> v128 import\nfunc @f(i64) -> v128 export {\nblock0(a: i64):\n  r = call @__forge_wasm_relaxed_trunc_f32x4_s(a)\n  return r\n}\n",
        "decl @__forge_wasm_relaxed_trunc_f32x4_s(v128) -> i64 import\nfunc @f(v128) -> i64 export {\nblock0(a: v128):\n  r = call @__forge_wasm_relaxed_trunc_f32x4_s(a)\n  return r\n}\n",
        "decl @__forge_wasm_relaxed_trunc_f32x4_s(v128) import\nfunc @f(v128) export {\nblock0(a: v128):\n  call @__forge_wasm_relaxed_trunc_f32x4_s(a)\n  return\n}\n",
    ] {
        let m = forge_ir::parse::parse_module(&format!("ptr32\n{decl}")).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let err = crate::lower::compile_function(&m.decls, m.bodies.iter().flatten().next().unwrap()).unwrap_err();
        assert!(err.to_string().contains("relaxed SIMD instruction 0xFD 0x10"), "{err}");
    }
}

/// Every relaxed SIMD instruction executed on inputs for which the
/// specification leaves engines no choice (indices below 16, in-range
/// conversions, exact products and sums, no NaN and no signed zero, whole
/// lane masks, 7-bit second dot operands).
#[test]
fn runtime_relaxed_simd() {
    use std::fmt::Write;

    // One export per instruction: operands at `p`, `p+16`, `p+32`, result
    // at `p+48`.
    let mut ir = String::new();
    for (name, _, _, arity) in RELAXED_SIMD {
        let tys = vec!["v128"; arity].join(", ");
        writeln!(ir, "decl @__forge_wasm_{name}({tys}) -> v128 import").unwrap();
        writeln!(ir, "func @{name}(i32) export {{\nblock0(p: i32):").unwrap();
        for k in 0..arity {
            writeln!(ir, "  a{k} = load.v128 p+{}", 16 * k).unwrap();
        }
        let args: Vec<String> = (0..arity).map(|k| format!("a{k}")).collect();
        writeln!(ir, "  r = call @__forge_wasm_{name}({})\n  store r, p+48\n  return\n}}", args.join(", ")).unwrap();
    }
    run_in_node("relaxed-simd", &ir, r#"
        const P = 1024 * 40;
        const bytes = new Uint8Array(e.memory.buffer);
        const call = (name, ...operands) => {
            operands.forEach((o, k) => bytes.set(new Uint8Array(o.buffer), P + 16 * k));
            e[name](P);
            return bytes.slice(P + 48, P + 64).buffer;
        };
        const check = (name, operands, expected) =>
            assert.deepEqual(new expected.constructor(call(name, ...operands)), expected, name);
        const i8 = (...v) => Int8Array.from(v), i16 = (...v) => Int16Array.from(v), i32 = (...v) => Int32Array.from(v);
        const u32 = (...v) => Uint32Array.from(v), i64 = (...v) => BigInt64Array.from(v);
        const f32 = (...v) => Float32Array.from(v), f64 = (...v) => Float64Array.from(v);

        const a8 = i8(16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
        const s8 = i8(3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 15);
        check("relaxed_swizzle", [a8, s8], s8.map(k => a8[k]));

        check("relaxed_trunc_f32x4_s", [f32(-1.5, 2.75, -100000.5, 16777216)], i32(-1, 2, -100000, 16777216));
        check("relaxed_trunc_f32x4_u", [f32(0.5, 1.99, 3000000000, 255.5)], u32(0, 1, 3000000000, 255));
        check("relaxed_trunc_f64x2_s_zero", [f64(-123456.789, 2147483647)], i32(-123456, 2147483647, 0, 0));
        check("relaxed_trunc_f64x2_u_zero", [f64(4000000000.75, 7.9)], u32(4000000000, 7, 0, 0));

        // a * b + c and -(a * b) + c, exact whether fused or not.
        const [fa, fb, fc] = [f32(1.5, -2, 0.25, 3), f32(4, 8, -16, 0.5), f32(0.125, 1, 2, -1)];
        check("relaxed_madd_f32x4", [fa, fb, fc], f32(6.125, -15, -2, 0.5));
        check("relaxed_nmadd_f32x4", [fa, fb, fc], f32(-5.875, 17, 6, -2.5));
        const [da, db, dc] = [f64(1.5, -3), f64(2.25, 7), f64(10, 0.5)];
        check("relaxed_madd_f64x2", [da, db, dc], f64(13.375, -20.5));
        check("relaxed_nmadd_f64x2", [da, db, dc], f64(6.625, 21.5));

        // (a, b, mask): a where the mask is set.
        const b8 = a8.map(x => x + 100);
        check("relaxed_laneselect_i8x16", [a8, b8, i8(-1, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, -1, -1, 0, -1, 0)],
            i8(16, 117, 118, 19, 20, 21, 122, 123, 124, 25, 126, 27, 28, 129, 30, 131));
        check("relaxed_laneselect_i16x8", [i16(1, 2, 3, 4, 5, 6, 7, 8), i16(-1, -2, -3, -4, -5, -6, -7, -8), i16(-1, 0, 0, -1, 0, -1, -1, 0)],
            i16(1, -2, -3, 4, -5, 6, 7, -8));
        check("relaxed_laneselect_i32x4", [i32(10, 20, 30, 40), i32(-10, -20, -30, -40), i32(0, -1, -1, 0)], i32(-10, 20, 30, -40));
        check("relaxed_laneselect_i64x2", [i64(1n, 2n), i64(-1n, -2n), i64(0n, -1n)], i64(-1n, 2n));

        const [ma, mb] = [f32(1, -2, 3.5, -0.5), f32(2, -3, 3.25, 0.5)];
        check("relaxed_min_f32x4", [ma, mb], f32(1, -3, 3.25, -0.5));
        check("relaxed_max_f32x4", [ma, mb], f32(2, -2, 3.5, 0.5));
        check("relaxed_min_f64x2", [f64(1.5, -7), f64(-1.5, 9)], f64(-1.5, -7));
        check("relaxed_max_f64x2", [f64(1.5, -7), f64(-1.5, 9)], f64(1.5, 9));

        const [qa, qb] = [i16(16384, -16384, 32767, 1000, -32768, 12345, -1, 0), i16(16384, 8192, 32767, -2000, 32767, -23456, 1, 77)];
        check("relaxed_q15mulr_s", [qa, qb], qa.map((x, k) => (x * qb[k] + 0x4000) >> 15));

        // The second operand of a dot product holds 7-bit lanes.
        const x8 = i8(-128, 127, -1, 5, 100, -100, 64, 3, 0, -7, 127, 127, -128, -128, 9, -9);
        const y8 = i8(127, 127, 1, 0, 99, 98, 2, 126, 55, 11, 127, 126, 127, 1, 7, 8);
        const pairs = Array.from({ length: 8 }, (_, k) => x8[2 * k] * y8[2 * k] + x8[2 * k + 1] * y8[2 * k + 1]);
        check("relaxed_dot_i8x16_i7x16_s", [x8, y8], Int16Array.from(pairs));
        const acc = i32(1000000, -1, 2147483647, -2147483648);
        check("relaxed_dot_i8x16_i7x16_add_s", [x8, y8, acc], acc.map((c, k) => pairs[2 * k] + pairs[2 * k + 1] + c));
    "#);
}

#[test]
fn runtime_folded_addr_base_not_deferred_into_sibling_arm() {
    let ir = r#"
func @hidden_base(i32, i32, i32) -> i32 export {
block0(p: i32, q: i32, c: i32):
  x = iadd p, q
  k8 = iconst.i32 8
  v = iadd x, k8
  brif c, block1(v), block2
block1(out: i32):
  return out
block2:
  l = load.i32 notrap v
  return l
}
"#;
    run_in_node("hidden_base", ir, r#"
        const p = 1024 * 50;
        const q = 16;
        memory.setInt32(p + q + 8, 777, true);
        assert.equal(e.hidden_base(p, q, 1), p + q + 8);
        assert.equal(e.hidden_base(p, q, 0), 777);
    "#);
}

#[test]
fn zero_extended_multi_value_results_take_no_mask() {
    // A tag returned beside its payload (`sret_promote`), zero-extended by
    // the signature: testing it reads it as it is.
    let ir = "func @f(i32) -> i32 export {\nblock0(a: i32):\n  t, v = call @g(a)\n  brif t, block1, block2\nblock1:\n  return v\nblock2:\n  return a\n}\n\
              func @g(i32) -> i8 zext, i32 local noinline {\nblock0(a: i32):\n  z = iconst.i32 0\n  c = icmp eq a, z\n  return c, a\n}\n";
    let code = lowered(ir).code;
    assert!(!contains(&code, &[0x41, 0xFF, 0x01, 0x71]), "{code:02x?}");
    // Without `zext` the tag is masked.
    let code = lowered(&ir.replace("i8 zext", "i8")).code;
    assert!(contains(&code, &[0x41, 0xFF, 0x01, 0x71]), "{code:02x?}");
}

#[test]
fn merges_with_one_param_take_their_argument_on_the_stack() {
    // Both edges compute their argument at the branch: the merge's `block`
    // has a result (`block (result i32)`) and no `local.set` carries it.
    let ir = "func @pick(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  c = icmp slt a, b\n  brif c, block1, block2\n\
              block1:\n  k = iconst.i32 7\n  jump block3(k)\nblock2:\n  x = iadd a, b\n  jump block3(x)\n\
              block3(r: i32):\n  y = imul r, a\n  return y\n}\n";
    let code = lowered(ir).code;
    assert!(contains(&code, &[0x02, 0x7F]), "{code:02x?}");
    assert!(!code.contains(&0x21), "{code:02x?}");
    assert_eq!(declared_locals(&code), 0, "{code:02x?}");

    // An argument already in a local (a parameter) would cost a `local.get`
    // where the copy coalesces away: the block stays untyped.
    let ir = "func @pass(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  brif a, block1, block2\n\
              block1:\n  jump block3(b)\nblock2:\n  x = iadd a, b\n  store x, a\n  jump block3(b)\n\
              block3(r: i32):\n  return r\n}\n";
    let code = lowered(ir).code;
    assert!(!contains(&code, &[0x02, 0x7F]), "{code:02x?}");
}

#[test]
fn runtime_typed_merges() {
    // `@nested`: the edges into block5 leave from inside an `if` whose
    // arms both branch out, so the `end` of the typed block follows a void
    // `if` (an `unreachable` keeps it valid). `@wide`: i64, f64 and a
    // switch into one merge.
    let ir = r#"
func @nested(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  brif a, block1, block4
block1:
  brif b, block2, block3
block2:
  k = iconst.i32 10
  s = iadd a, k
  jump block5(s)
block3:
  m = imul a, b
  t = iconst.i32 3
  u = iadd m, t
  jump block5(u)
block4:
  z = iconst.i32 99
  jump block5(z)
block5(r: i32):
  q = imul r, r
  return q
}
func @wide(i32, i64) -> f64 export {
block0(sel: i32, x: i64):
  switch sel, block4 [0: block1, 1: block2, 2: block3]
block1:
  c1 = iconst.i64 5
  y1 = iadd x, c1
  jump block5(y1)
block2:
  c2 = iconst.i64 3
  y2 = imul x, c2
  jump block5(y2)
block3:
  y3 = iconst.i64 -1
  jump block5(y3)
block4:
  y4 = iconst.i64 1000
  jump block5(y4)
block5(v: i64):
  f = stof.f64 v
  h = fconst.f64 0x3FE0000000000000
  g = fmul f, h
  return g
}
"#;
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
    forge_ir::verify::verify_module(&m).expect("IR verification failed");
    run_in_node("typed-merges", ir, r#"
        assert.equal(e.nested(5, 1), 225);
        assert.equal(e.nested(5, 0), 9);
        assert.equal(e.nested(4, 2), 196);
        assert.equal(e.nested(0, 7), 9801);
        assert.equal(e.wide(0, 7n), 6);
        assert.equal(e.wide(1, 7n), 10.5);
        assert.equal(e.wide(2, 7n), -0.5);
        assert.equal(e.wide(9, 7n), 500);
    "#);
}

/// The shadow stack frame of `@slow` and `@exit`, used past their early
/// return only.
const DEFERRED_FRAME_IR: &str = r#"
decl @fill(i32, i32) import
func @slow(i32) -> i32 export {
  ss0 = slot 64 align 8
block0(n: i32):
  zero = iconst.i32 0
  small = icmp slt n, zero
  brif small, block1, block2
block1:
  return n
block2:
  p = stack_addr ss0
  call @fill(p, n)
  r = load.i32 p+12
  return r
}
func @exit(i32) -> i32 export {
  ss0 = slot 16 align 4
block0(n: i32):
  zero = iconst.i32 0
  small = icmp slt n, zero
  brif small, block3(n), block2
block2:
  p = stack_addr ss0
  call @fill(p, n)
  r = load.i32 p+12
  jump block3(r)
block3(v: i32):
  one = iconst.i32 1
  w = iadd v, one
  return w
}
"#;

#[test]
fn shadow_stack_frames_are_allocated_where_first_used() {
    let f = lowered(DEFERRED_FRAME_IR);
    // Past the local declarations, the body does not start with
    // `global.get $__stack_pointer`: the early return takes no frame.
    let mut i = 0;
    for _ in 0..read_uleb(&f.code, &mut i) {
        read_uleb(&f.code, &mut i);
        i += 1;
    }
    assert_ne!(f.code[i], 0x23, "{:02x?}", f.code);
    // One prologue (`global.set` after `local.tee`) and one epilogue.
    assert_eq!(f.code.windows(2).filter(|w| w[1] == 0x24 && w[0] != 0x41).count(), 2, "{:02x?}", f.code);
}

#[test]
fn runtime_deferred_shadow_stack_frames() {
    // `@fill` writes the frame, so a frame freed early or never restored
    // shows: the stack pointer must be back where it was after each call,
    // early return or not, also when leaving through `@exit`'s shared block.
    let ir = format!(
        "{}\nfunc @fill(i32, i32) export {{\nblock0(p: i32, n: i32):\n  store n, p+12\n  return\n}}\n",
        DEFERRED_FRAME_IR.replace("decl @fill(i32, i32) import\n", "")
    );
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
    forge_ir::verify::verify_module(&m).expect("IR verification failed");
    run_in_node("deferred-frame", &ir, r#"
        for (let i = 0; i < 10000; i++) {
            assert.equal(e.slow(-3), -3);
            assert.equal(e.slow(i), i);
            assert.equal(e.exit(-5), -4);
            assert.equal(e.exit(i), i + 1);
        }
        const sp = e.__stack_pointer.value;
        e.slow(1); e.slow(-1); e.exit(1); e.exit(-1);
        assert.equal(e.__stack_pointer.value, sp);
    "#);
}

#[test]
fn locals_start_at_zero() {
    // `acc` starts at 0: the local already holds it.
    let ir = "func @sum(i32) -> i32 export {\nblock0(n: i32):\n  zero = iconst.i32 0\n  one = iconst.i32 1\n  jump block1(one, zero)\n\
              block1(i: i32, acc: i32):\n  done = icmp ugt i, n\n  brif done, block3, block2\n\
              block2:\n  i2 = iadd i, one\n  acc2 = iadd acc, i\n  jump block1(i2, acc2)\nblock3:\n  return acc\n}\n";
    let code = lowered(ir).code;
    assert!(!contains(&code, &[0x41, 0x00, 0x21]), "{code:02x?}");
}

#[test]
fn runtime_zero_initializations_inside_loops_stay() {
    // The inner sum starts again at 0 on each outer iteration: that write
    // is not the local's first, a later one in the loop reaches it.
    let ir = r#"
func @tri_sums(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  one = iconst.i32 1
  jump block1(zero, zero)
block1(i: i32, total: i32):
  done = icmp eq i, n
  brif done, block5, block2
block2:
  jump block3(zero, zero)
block3(j: i32, s: i32):
  inner_done = icmp ugt j, i
  brif inner_done, block4, block6
block6:
  j2 = iadd j, one
  s2 = iadd s, j
  jump block3(j2, s2)
block4:
  i2 = iadd i, one
  t2 = iadd total, s
  jump block1(i2, t2)
block5:
  return total
}
"#;
    run_in_node("zero-init", ir, r#"
        assert.equal(e.tri_sums(0), 0);
        assert.equal(e.tri_sums(1), 0);
        assert.equal(e.tri_sums(4), 0 + 1 + 3 + 6);
        assert.equal(e.tri_sums(10), 165);
    "#);
}

#[test]
fn verbatim_x01_symbols_strip_prefix_on_wasm() {
    let mut m = new_ptr32_module();
    let imp_fn = m.declare_func("\x01_ZN7SkPaint8setColorEj", Signature::new(&[], &[]), Linkage::Import);
    let exp_fn = m.declare_func("\x01_ZN4Demo3runEv", Signature::new(&[], &[]), Linkage::Export);
    let exp_data = m.declare_data("\x01_ZN4Demo5valueE", Linkage::Export, DataKind::ReadOnly);
    m.decls.datas[exp_data.index()].bytes = vec![1, 2, 3, 4];
    m.decls.datas[exp_data.index()].align = 4;

    let mut f = Function::new_with_ptr("\x01_ZN4Demo3runEv", Signature::new(&[], &[]), true);
    let mut ssa = SsaState::default();
    {
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        b.call(imp_fn, &[], &[]);
        b.ret(&[]);
    }
    m.define_func(exp_fn, f);

    let bytes = compile_wasm_module(&m);
    let _ = validate_wasm_object(&bytes);
    assert!(bytes.windows(b"_ZN7SkPaint8setColorEj".len()).any(|w| w == b"_ZN7SkPaint8setColorEj"));
    assert!(bytes.windows(b"_ZN4Demo3runEv".len()).any(|w| w == b"_ZN4Demo3runEv"));
    assert!(bytes.windows(b"_ZN4Demo5valueE".len()).any(|w| w == b"_ZN4Demo5valueE"));
    assert!(!bytes.windows(b"\x01_ZN".len()).any(|w| w == b"\x01_ZN"));
}

/// Equal switch cases: the first one wins, as in the other backends, the
/// interpreter and `cfg_simplify`. Also when the first goes to the default.
#[test]
fn runtime_switch_first_equal_case_wins() {
    let Some(rust_lld) = runtime_linker() else { return };
    let ir = r#"
ptr32
func @pick(i32) -> i32 export {
block0(x: i32):
  switch x, block3 [1: block1, 1: block2, 2: block2, 3: block1, 5: block3, 5: block1]
block1:
  a = iconst.i32 10
  return a
block2:
  b = iconst.i32 20
  return b
block3:
  c = iconst.i32 30
  return c
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    let obj = compile_wasm_module(&m);
    let tmp = std::env::temp_dir().join(format!("forge-wasm-switch-dup-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let (obj_path, wasm_path) = (tmp.join("pick.o"), tmp.join("pick.wasm"));
    std::fs::write(&obj_path, &obj).unwrap();
    let link = std::process::Command::new(&rust_lld)
        .args(["-flavor", "wasm", "--no-entry", "--export=pick"])
        .arg(&obj_path)
        .arg("-o")
        .arg(&wasm_path)
        .output()
        .expect("failed to run rust-lld");
    assert!(link.status.success(), "rust-lld failed: {}", String::from_utf8_lossy(&link.stderr));
    let js = format!(
        r#"
        const m = new WebAssembly.Module(require("fs").readFileSync({:?}));
        const pick = new WebAssembly.Instance(m).exports.pick;
        const got = [1, 2, 3, 5, 0].map(pick);
        if (got.join() !== "10,20,10,30,30") {{ console.error("got " + got.join()); process.exit(1); }}
        "#,
        wasm_path.to_string_lossy()
    );
    let run = std::process::Command::new("node").args(["-e", &js]).output().expect("failed to run node");
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
}

/// A value read only by the dropped case of a duplicate switch key is not
/// deferred into it: `emit_switch` emits the first equal key only, so the
/// argument of the later case would never be read.
#[test]
fn runtime_switch_duplicate_case_args_are_not_deferred() {
    let ir = r#"
func @f(i32, i64) -> i64 export {
block0(a: i32, c: i64):
  x = ushr c, c
  switch a, block1(c) [0: block2(c), 0: block3(x)]
block1(q1: i64):
  return q1
block2(q2: i64):
  return q2
block3(q3: i64):
  return q3
}
"#;
    run_in_node(
        "switch-dup-defer",
        ir,
        r#"
        assert.equal(e.f(0, 7n), 7n);
        assert.equal(e.f(1, 7n), 7n);
        "#,
    );
}

#[test]
fn compacts_more_than_128_simultaneously_live_locals() {
    use std::fmt::Write as _;
    let mut ir = String::from("ptr32\ndecl @src() -> i32 import\nfunc @f(i32) -> i32 export {\nblock0(p: i32):\n");
    writeln!(ir, "  v0 = call @src()").unwrap();
    for i in 1..=130 {
        writeln!(ir, "  v{i} = call @src()").unwrap();
    }
    writeln!(ir, "  acc0 = iadd p, v0\n  acc1 = iadd acc0, v0").unwrap();
    for i in 1..=130 {
        writeln!(ir, "  t{i}a = iadd acc{i}, v{i}\n  t{i}b = iadd t{i}a, v{i}\n  acc{} = iadd t{i}b, v{i}", i + 1).unwrap();
    }
    writeln!(ir, "  z = iconst.i32 0\n  cond = icmp eq acc131, z\n  brif cond, block2, block1").unwrap();
    writeln!(ir, "block1:\n  _d = call @src()\n  jump block2").unwrap();
    writeln!(ir, "block2:\n  return acc131\n}}").unwrap();
    let m = forge_ir::parse::parse_module(&ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let compiled = crate::lower::compile_function(&m.decls, m.bodies.iter().flatten().next().unwrap()).unwrap();
    assert!(declared_locals(&compiled.code) >= 131);
    let _ = validate_wasm_object(&compile_wasm_module(&m));
}

#[test]
fn const_i128_shifts_avoid_branches_and_match_runtime() {
    // Constant i128 shifts (0, 1..63, 64, 65..127) must emit branchless sequences.
    for (op, amt) in [
        ("ishl", 0),
        ("ishl", 1),
        ("ishl", 17),
        ("ishl", 63),
        ("ishl", 64),
        ("ishl", 65),
        ("ishl", 100),
        ("ishl", 127),
        ("ushr", 0),
        ("ushr", 17),
        ("ushr", 64),
        ("ushr", 100),
        ("sshr", 0),
        ("sshr", 17),
        ("sshr", 64),
        ("sshr", 100),
        ("sshr", 127),
    ] {
        let ir = format!(
            "func @f(i128) -> i128 export {{\nblock0(x: i128):\n  k = iconst.i128 {amt}\n  r = {op} x, k\n  return r\n}}\n"
        );
        let code = lowered(&ir).code;
        assert!(!code.contains(&0x04), "{op} {amt} emitted an `if`: {code:02x?}");
        assert!(!code.contains(&0x0C), "{op} {amt} emitted a `br`: {code:02x?}");
    }

    // Verify exact runtime values for every shift regime (using i64 lo/hi unpacking).
    let ir = r#"
func @shl_lo(i64, i64, i32) -> i64 export {
block0(lo: i64, hi: i64, which: i32):
  wlo = uext.i128 lo
  whi = uext.i128 hi
  c64 = iconst.i128 64
  sh = ishl whi, c64
  x = bor wlo, sh
  switch which, block5 [0: block1, 1: block2, 2: block3, 3: block4]
block1:
  k0 = iconst.i128 0
  r0 = ishl x, k0
  jump block6(r0)
block2:
  k17 = iconst.i128 17
  r1 = ishl x, k17
  jump block6(r1)
block3:
  k64 = iconst.i128 64
  r2 = ishl x, k64
  jump block6(r2)
block4:
  k99 = iconst.i128 99
  r3 = ishl x, k99
  jump block6(r3)
block5:
  k127 = iconst.i128 127
  r4 = ishl x, k127
  jump block6(r4)
block6(v: i128):
  out = trunc.i64 v
  return out
}
func @shl_hi(i64, i64, i32) -> i64 export {
block0(lo: i64, hi: i64, which: i32):
  wlo = uext.i128 lo
  whi = uext.i128 hi
  c64 = iconst.i128 64
  sh = ishl whi, c64
  x = bor wlo, sh
  switch which, block5 [0: block1, 1: block2, 2: block3, 3: block4]
block1:
  k0 = iconst.i128 0
  r0 = ishl x, k0
  jump block6(r0)
block2:
  k17 = iconst.i128 17
  r1 = ishl x, k17
  jump block6(r1)
block3:
  k64 = iconst.i128 64
  r2 = ishl x, k64
  jump block6(r2)
block4:
  k99 = iconst.i128 99
  r3 = ishl x, k99
  jump block6(r3)
block5:
  k127 = iconst.i128 127
  r4 = ishl x, k127
  jump block6(r4)
block6(v: i128):
  shifted = ushr v, c64
  out = trunc.i64 shifted
  return out
}
func @sshr_lo(i64, i64, i32) -> i64 export {
block0(lo: i64, hi: i64, which: i32):
  wlo = uext.i128 lo
  whi = uext.i128 hi
  c64 = iconst.i128 64
  sh = ishl whi, c64
  x = bor wlo, sh
  switch which, block5 [0: block1, 1: block2, 2: block3, 3: block4]
block1:
  k0 = iconst.i128 0
  r0 = sshr x, k0
  jump block6(r0)
block2:
  k17 = iconst.i128 17
  r1 = sshr x, k17
  jump block6(r1)
block3:
  k64 = iconst.i128 64
  r2 = sshr x, k64
  jump block6(r2)
block4:
  k99 = iconst.i128 99
  r3 = sshr x, k99
  jump block6(r3)
block5:
  k127 = iconst.i128 127
  r4 = sshr x, k127
  jump block6(r4)
block6(v: i128):
  out = trunc.i64 v
  return out
}
func @sshr_hi(i64, i64, i32) -> i64 export {
block0(lo: i64, hi: i64, which: i32):
  wlo = uext.i128 lo
  whi = uext.i128 hi
  c64 = iconst.i128 64
  sh = ishl whi, c64
  x = bor wlo, sh
  switch which, block5 [0: block1, 1: block2, 2: block3, 3: block4]
block1:
  k0 = iconst.i128 0
  r0 = sshr x, k0
  jump block6(r0)
block2:
  k17 = iconst.i128 17
  r1 = sshr x, k17
  jump block6(r1)
block3:
  k64 = iconst.i128 64
  r2 = sshr x, k64
  jump block6(r2)
block4:
  k99 = iconst.i128 99
  r3 = sshr x, k99
  jump block6(r3)
block5:
  k127 = iconst.i128 127
  r4 = sshr x, k127
  jump block6(r4)
block6(v: i128):
  shifted = ushr v, c64
  out = trunc.i64 shifted
  return out
}
func @ushr_lo(i64, i64, i32) -> i64 export {
block0(lo: i64, hi: i64, which: i32):
  wlo = uext.i128 lo
  whi = uext.i128 hi
  c64 = iconst.i128 64
  sh = ishl whi, c64
  x = bor wlo, sh
  switch which, block4 [0: block1, 1: block2, 2: block3]
block1:
  k17 = iconst.i128 17
  r1 = ushr x, k17
  jump block5(r1)
block2:
  k64 = iconst.i128 64
  r2 = ushr x, k64
  jump block5(r2)
block3:
  k99 = iconst.i128 99
  r3 = ushr x, k99
  jump block5(r3)
block4:
  k127 = iconst.i128 127
  r4 = ushr x, k127
  jump block5(r4)
block5(v: i128):
  out = trunc.i64 v
  return out
}
"#;
    run_in_node("const-i128-shifts", ir, r#"
        const mask64 = (1n << 64n) - 1n;
        const mask128 = (1n << 128n) - 1n;
        const toI64 = (x) => BigInt.asIntN(64, x);
        const cases = [
            [0x0123456789abcdefbn ?? 0x0123456789abcdefn, -0x0fedcba987654321n],
            [0x123456789abcdef1n, 0x0fedcba987654321n],
            [-1n, -1n],
            [1n, 0n],
        ];
        // Normalize first entry (avoid any typo).
        cases[0] = [0x0123456789abcdefn, -0x0fedcba987654321n];
        const amts = [0n, 17n, 64n, 99n, 127n];
        for (const [lo, hi] of cases) {
            const u128 = ((hi & mask64) << 64n) | (lo & mask64);
            const s128 = BigInt.asIntN(128, u128);
            for (let i = 0; i < amts.length; i++) {
                const k = amts[i];
                const shl = (u128 << k) & mask128;
                assert.equal(e.shl_lo(lo, hi, i), toI64(shl));
                assert.equal(e.shl_hi(lo, hi, i), toI64(shl >> 64n));
                const sshr = (s128 >> k) & mask128;
                assert.equal(e.sshr_lo(lo, hi, i), toI64(sshr));
                assert.equal(e.sshr_hi(lo, hi, i), toI64(sshr >> 64n));
            }
            for (let i = 0; i < 4; i++) {
                const k = [17n, 64n, 99n, 127n][i];
                const ushr = u128 >> k;
                assert.equal(e.ushr_lo(lo, hi, i), toI64(ushr));
            }
        }
    "#);
}

#[test]
fn commutative_reordering_and_direct_call_deferral() {
    // Commutative operand reordering cancels `local.set; local.get` when the
    // RHS was just produced, including `icmp slt` flipped to `icmp sgt`.
    let cmp_ir = r#"
func @lt_rhs(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  one = iconst.i32 1
  b2 = iadd b, one
  c = icmp slt a, b2
  r = uext.i32 c
  return r
}
func @add_rhs(i32, i32, i32) -> i32 export {
block0(a: i32, b: i32, p: i32):
  store a, p
  one = iconst.i32 1
  b2 = iadd b, one
  r = iadd a, b2
  return r
}
"#;
    let cmp_code = lowered(cmp_ir).code;
    // Zero non-param locals needed for `@lt_rhs`: `b + 1` stays on the stack and
    // is compared with `a` using `i32.gt_s` (`0x4a`).
    assert_eq!(declared_locals(&cmp_code), 0, "expected 0 locals: {cmp_code:02x?}");

    // Direct scalar call deferral into `store` and `return`, plus a negative
    // case where a `load` precedes the call result so the call MUST run first.
    let call_ir = r#"
func @bump(i32) -> i32 export {
block0(p: i32):
  v = load.i32 p
  one = iconst.i32 1
  v2 = iadd v, one
  store v2, p
  return v2
}
func @defer_into_store(i32, i32) export {
block0(p: i32, out: i32):
  r = call @bump(p)
  store r, out
  return
}
func @no_defer_across_load(i32) -> i32 export {
block0(p: i32):
  r = call @bump(p)
  after = load.i32 p
  ten = iconst.i32 10
  s = imul after, ten
  ans = iadd s, r
  return ans
}
"#;
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{call_ir}")).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let defer_fn = m.bodies.iter().flatten().find(|f| f.name == "defer_into_store").unwrap();
    let compiled = crate::lower::compile_function(&m.decls, defer_fn).unwrap();
    assert_eq!(declared_locals(&compiled.code), 0, "deferred call into store should need 0 locals: {:02x?}", compiled.code);

    run_in_node("commute-and-call-defer", &format!("{cmp_ir}\n{call_ir}"), r#"
        assert.equal(e.lt_rhs(5, 5), 1);
        assert.equal(e.lt_rhs(6, 5), 0);
        assert.equal(e.lt_rhs(-10, -11), 0);
        assert.equal(e.lt_rhs(-11, -11), 1);
        const at = 1024 * 60;
        assert.equal(e.add_rhs(7, 3, at), 11);
        assert.equal(memory.getInt32(at, true), 7);
        memory.setInt32(at, 41, true);
        e.defer_into_store(at, at + 4);
        assert.equal(memory.getInt32(at, true), 42);
        assert.equal(memory.getInt32(at + 4, true), 42);
        // `bump` increments *p from 42 -> 43 and returns 43; `after` must load 43, not 42!
        assert.equal(e.no_defer_across_load(at), 43 * 10 + 43);
    "#);
}

#[test]
fn shared_edge_stubs_fold_ifs_and_narrow_signed_immediates() {
    // 1. Narrow i8 add with 255 uses 1-byte SLEB `i32.const -1` (`0x41 0x7f`).
    let narrow = lowered(
        "func @dec_u8(i8) -> i8 export {\nblock0(x: i8):\n  c = iconst.i8 255\n  r = iadd x, c\n  return r\n}\n",
    );
    assert!(contains(&narrow.code, &[0x41, 0x7F, 0x6A]), "expected i32.const -1; i32.add: {:02x?}", narrow.code);

    // 2. Shared edge-copy stubs: 3 forward edges to an untyped multi-param merge
    // pass the same (10, 20) pair, so they share one stub block inside the merge.
    let stubs_ir = r#"
func @stub_merge(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  c0 = iconst.i32 0
  c1 = iconst.i32 1
  c2 = iconst.i32 2
  c10 = iconst.i32 10
  c20 = iconst.i32 20
  t0 = icmp eq a, c0
  brif t0, block3(c10, c20), block1
block1:
  t1 = icmp eq a, c1
  brif t1, block3(c10, c20), block2
block2:
  t2 = icmp eq a, c2
  brif t2, block3(c10, c20), block4
block4:
  x = iadd a, b
  jump block3(x, b)
block3(p: i32, q: i32):
  s = iadd p, q
  return s
}
func @fold_if_guard(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  zero = iconst.i32 0
  one = iconst.i32 1
  two = iconst.i32 2
  c1 = icmp eq a, zero
  brif c1, block1, block2
block1:
  c2 = icmp eq b, zero
  brif c2, block3(one), block4
block2:
  c3 = icmp eq b, one
  brif c3, block3(two), block4
block4:
  s = iadd a, b
  jump block3(s)
block3(v: i32):
  return v
}
"#;
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{stubs_ir}")).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let stub_fn = m.bodies.iter().flatten().find(|f| f.name == "stub_merge").unwrap();
    let stub_code = crate::lower::compile_function(&m.decls, stub_fn).unwrap().code;
    // Constant 10 (`0x41 0x0a`) should only be materialized once (in the shared stub).
    assert_eq!(stub_code.windows(2).filter(|w| *w == [0x41, 0x0A]).count(), 1, "expected shared stub for (10, 20): {stub_code:02x?}");

    run_in_node("stubs-and-narrow", &format!("{stubs_ir}\nfunc @dec_u8(i8) -> i8 export {{\nblock0(x: i8):\n  c = iconst.i8 255\n  r = iadd x, c\n  return r\n}}\n"), r#"
        assert.equal(e.stub_merge(0, 99), 30);
        assert.equal(e.stub_merge(1, 99), 30);
        assert.equal(e.stub_merge(2, 99), 30);
        assert.equal(e.stub_merge(5, 7), 19);
        assert.equal(e.fold_if_guard(0, 0), 1);
        assert.equal(e.fold_if_guard(0, 5), 5);
        assert.equal(e.fold_if_guard(3, 1), 2);
        assert.equal(e.fold_if_guard(3, 4), 7);
        assert.equal(e.dec_u8(0) & 0xff, 255);
        assert.equal(e.dec_u8(42) & 0xff, 41);
    "#);
}

fn custom_section_payloads(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
    assert_eq!(&bytes[0..8], b"\0asm\x01\x00\x00\x00");
    let mut i = 8;
    let mut out = Vec::new();
    while i < bytes.len() {
        let sid = bytes[i];
        i += 1;
        let slen = read_uleb(bytes, &mut i) as usize;
        let end = i + slen;
        if sid == 0 {
            let mut j = i;
            let nlen = read_uleb(bytes, &mut j) as usize;
            let name = std::str::from_utf8(&bytes[j..j + nlen]).unwrap().to_string();
            j += nlen;
            out.push((name, bytes[j..end].to_vec()));
        }
        i = end;
    }
    out
}

fn linking_data_symbols_and_segments(bytes: &[u8]) -> (Vec<(String, u32)>, Vec<String>) {
    let mut syms = Vec::new();
    let mut segs = Vec::new();
    let (_, linking) = custom_section_payloads(bytes)
        .into_iter()
        .find(|(name, _)| name == "linking")
        .expect("missing linking section");
    let mut j = 0;
    assert_eq!(read_uleb(&linking, &mut j), 2);
    while j < linking.len() {
        let sub = linking[j];
        j += 1;
        let sublen = read_uleb(&linking, &mut j) as usize;
        let subend = j + sublen;
        if sub == 8 {
            let count = read_uleb(&linking, &mut j);
            for _ in 0..count {
                let kind = linking[j];
                j += 1;
                let flags = read_uleb(&linking, &mut j);
                match kind {
                    0 | 2 | 5 => {
                        let _idx = read_uleb(&linking, &mut j);
                        let is_undef = (flags & 0x10) != 0;
                        let explicit = (flags & 0x40) != 0;
                        if !is_undef || explicit {
                            let nlen = read_uleb(&linking, &mut j) as usize;
                            j += nlen;
                        }
                    }
                    1 => {
                        let nlen = read_uleb(&linking, &mut j) as usize;
                        let name = std::str::from_utf8(&linking[j..j + nlen]).unwrap().to_string();
                        j += nlen;
                        if (flags & 0x10) == 0 {
                            let _seg = read_uleb(&linking, &mut j);
                            let _off = read_uleb(&linking, &mut j);
                            let _size = read_uleb(&linking, &mut j);
                        }
                        syms.push((name, flags));
                    }
                    other => panic!("unexpected symtab kind {other}"),
                }
            }
        } else if sub == 5 {
            let count = read_uleb(&linking, &mut j);
            for _ in 0..count {
                let nlen = read_uleb(&linking, &mut j) as usize;
                let name = std::str::from_utf8(&linking[j..j + nlen]).unwrap().to_string();
                j += nlen;
                let _p2align = read_uleb(&linking, &mut j);
                let _flags = read_uleb(&linking, &mut j);
                segs.push(name);
            }
        }
        j = subend;
    }
    (syms, segs)
}

#[test]
fn link_section_emits_custom_sections_and_preserves_reloc_indices() {
    let ir = r#"ptr32
data @wb1 local rodata align 4 = "HELLO" section "__wasm_bindgen_unstable"
data @wb2 local rodata align 4 = "XYZ" section "__wasm_bindgen_unstable"
data @zero_cs local bss align 4 zero 4 section "zero_custom"
data @empty_cs local rodata align 1 = "" section "empty_custom"
data @custom_ref local rodata align 1 = "REFD" section "custom_ref"
data @my_ro local rodata align 1 = "RODA" section ".rodata.my_ro"
data @custom_used local rodata align 1 = "\01\02\03\04" used section "custom_used"
data @plain_used local rodata align 1 = "USED" used
data @init_fn local rodata align 4 = "\00\00\00\00" reloc 0 @init_target used section ".init_array"

func @init_target() local {
block0:
  return
}

func @read_ref() -> i32 export {
block0:
  p1 = symbol_addr @custom_ref
  a = load.i8 p1
  p2 = symbol_addr @my_ro
  b = load.i8 p2
  a32 = uext.i32 a
  b32 = uext.i32 b
  s = iadd a32, b32
  return s
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    let obj = compile_wasm_module(&m);
    let parsed = validate_wasm_object(&obj);

    // Relocation sections must still reference the exact CODE and DATA section indices.
    assert!(!parsed.code_relocs.is_empty());
    assert!(!parsed.data_relocs.is_empty());

    // User custom sections must appear before `linking`.
    let linking_pos = parsed.custom_names.iter().position(|n| n == "linking").unwrap();
    let wb_pos = parsed.custom_names.iter().position(|n| n == "__wasm_bindgen_unstable").unwrap();
    assert!(wb_pos < linking_pos, "user custom sections must precede linking: {:?}", parsed.custom_names);
    assert!(!parsed.custom_names.iter().any(|n| n == ".init_array"), ".init_array must not be a custom section");

    let sections: std::collections::HashMap<String, Vec<u8>> = custom_section_payloads(&obj).into_iter().collect();
    // Tightly concatenated with no alignment padding despite align 4 on both statics.
    assert_eq!(sections["__wasm_bindgen_unstable"], b"HELLOXYZ");
    assert_eq!(sections["zero_custom"], &[0, 0, 0, 0]);
    assert_eq!(sections["empty_custom"], &[]);
    assert_eq!(sections["custom_ref"], b"REFD");
    assert_eq!(sections[".rodata.my_ro"], b"RODA");
    assert_eq!(sections["custom_used"], &[1, 2, 3, 4]);

    let (data_syms, segs) = linking_data_symbols_and_segments(&obj);
    // Unreferenced local custom-section statics are omitted from linear memory DATA segments.
    assert!(!segs.iter().any(|s| s == "__wasm_bindgen_unstable"));
    assert!(!segs.iter().any(|s| s == "zero_custom"));
    assert!(!segs.iter().any(|s| s == "empty_custom"));
    // Referenced, #[used], and .init_array statics stay in DATA with their section names.
    assert!(segs.iter().any(|s| s == "custom_ref"));
    assert!(segs.iter().any(|s| s == ".rodata.my_ro"));
    assert!(segs.iter().any(|s| s == "custom_used"));
    assert!(segs.iter().any(|s| s == ".init_array"));
    assert!(segs.iter().any(|s| s == ".rodata.plain_used"));

    // #[used] statics set WASM_SYM_NO_STRIP (0x80) in WASM_SYMBOL_TABLE.
    let sym_flags = |name: &str| data_syms.iter().find(|(n, _)| n == name).map(|&(_, f)| f);
    assert_eq!(sym_flags("custom_used").unwrap() & 0x80, 0x80);
    assert_eq!(sym_flags("plain_used").unwrap() & 0x80, 0x80);
    assert_eq!(sym_flags("init_fn").unwrap() & 0x80, 0x80);
    assert_eq!(sym_flags("custom_ref").unwrap() & 0x80, 0);
}

#[test]
fn used_data_segment_is_retained_through_gc_sections() {
    use std::process::Command;

    // A `#[used]` static has no IR reference, so only the object's segment
    // metadata can keep it: `wasm-ld --gc-sections` drops an unreferenced
    // data segment unless WASM_SEGMENT_INFO flags it WASM_SEG_FLAG_RETAIN
    // (LLVM sets it for SHF_GNU_RETAIN sections).
    let ir = r#"ptr32
data @kept local rodata align 1 = "USEDMARKER" used
data @dropped local rodata align 1 = "DROPMARKER"
func @entry() -> i32 export {
block0:
  v = iconst.i32 0
  return v
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    let obj = compile_wasm_module(&m);

    // WASM_SEGMENT_INFO lists the used segment with RETAIN, the other with no flags.
    let (_, linking) = custom_section_payloads(&obj).into_iter().find(|(name, _)| name == "linking").unwrap();
    let mut j = 0;
    assert_eq!(read_uleb(&linking, &mut j), 2);
    let mut seg_flags = Vec::new();
    while j < linking.len() {
        let sub = linking[j];
        j += 1;
        let sublen = read_uleb(&linking, &mut j) as usize;
        let subend = j + sublen;
        if sub == 5 {
            let count = read_uleb(&linking, &mut j);
            for _ in 0..count {
                let nlen = read_uleb(&linking, &mut j) as usize;
                let name = std::str::from_utf8(&linking[j..j + nlen]).unwrap().to_string();
                j += nlen;
                let _p2align = read_uleb(&linking, &mut j);
                let flags = read_uleb(&linking, &mut j);
                seg_flags.push((name, flags));
            }
        }
        j = subend;
    }
    let flags_of = |want: &str| seg_flags.iter().find(|(n, _)| n == want).map(|&(_, f)| f);
    assert_eq!(flags_of(".rodata.kept"), Some(4), "used segment must be retained: {seg_flags:?}");
    assert_eq!(flags_of(".rodata.dropped"), Some(0), "unused segment must carry no flags: {seg_flags:?}");

    // The linked module keeps the used bytes and drops the unused ones.
    let Some(rust_lld) = runtime_linker() else { return };
    let tmp = std::env::temp_dir().join(format!("forge-wasm-used-gc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let obj_path = tmp.join("module.o");
    let wasm_path = tmp.join("module.wasm");
    std::fs::write(&obj_path, obj).unwrap();
    let link = Command::new(rust_lld)
        .args(["-flavor", "wasm", "--no-entry", "--export=entry", "--gc-sections"])
        .arg(&obj_path)
        .arg("-o")
        .arg(&wasm_path)
        .output()
        .unwrap();
    assert!(link.status.success(), "rust-lld failed: {}", String::from_utf8_lossy(&link.stderr));
    let linked = std::fs::read(&wasm_path).unwrap();
    std::fs::remove_dir_all(&tmp).unwrap();
    let contains = |needle: &str| linked.windows(needle.len()).any(|w| w == needle.as_bytes());
    assert!(contains("USEDMARKER"), "a #[used] static was dropped by --gc-sections");
    assert!(!contains("DROPMARKER"), "an unused static was kept by --gc-sections");
}

#[test]
fn link_section_rejects_relocs_reserved_names_and_tls() {
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();

    // 1. Custom section with relocations is rejected cleanly.
    let ir_reloc = r#"ptr32
data @target local rodata align 4 = "\01\00\00\00"
data @bad local rodata align 4 = "\00\00\00\00" reloc 0 @target section "__wasm_bindgen_unstable"
"#;
    let m = forge_ir::parse::parse_module(ir_reloc).unwrap();
    let err = object::write(&triple, &m.decls, &[], None).unwrap_err();
    assert!(err.contains("link_section") && err.contains("relocations"), "unexpected error: {err}");

    // 2. Reserved object-format custom section names are rejected cleanly.
    for reserved in ["linking", "name", "producers", "target_features", "dylink", "dylink.0", "reloc.CODE", "reloc.DATA"] {
        let ir = format!("ptr32\ndata @bad local rodata align 1 = \"x\" section \"{reserved}\"\n");
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let err = object::write(&triple, &m.decls, &[], None).unwrap_err();
        assert!(err.contains("link_section") && err.contains(reserved), "unexpected error for {reserved}: {err}");
    }

    // 3. Thread-local static with link_section is rejected cleanly.
    let ir_tls = "ptr32\ndata @bad local tls align 4 = \"\\00\\00\\00\\00\" section \"custom_tls\"\n";
    let m = forge_ir::parse::parse_module(ir_tls).unwrap();
    let err = object::write(&triple, &m.decls, &[], None).unwrap_err();
    assert!(err.contains("link_section") && err.contains("thread-local"), "unexpected error: {err}");
}

#[test]
fn link_section_survives_wire_merge_and_multi_object_gc_link() {
    let Some(rust_lld) = runtime_linker() else { return };

    let ir_a = r#"ptr32
data @__wb_meta local rodata align 1 = "PART_A:" section "__wasm_bindgen_unstable"
data @ro_a local rodata align 1 = "A" section ".rodata.ro_a"
func @helper(i32) -> i32 export {
block0(x: i32):
  p = symbol_addr @ro_a
  c = load.i8 p
  c32 = uext.i32 c
  r = iadd x, c32
  return r
}
"#;
    let ir_b = r#"ptr32
data @__wb_meta local rodata align 1 = "PART_B" section "__wasm_bindgen_unstable"
decl @helper(i32) -> i32 import
func @entry(i32) -> i32 export {
block0(x: i32):
  r = call @helper(x)
  return r
}
"#;

    let ma = forge_ir::parse::parse_module(ir_a).unwrap();
    let mb = forge_ir::parse::parse_module(ir_b).unwrap();

    // Path 1: separate compilation + `rust-lld -flavor wasm --gc-sections`.
    let obj_a = compile_wasm_module(&ma);
    let obj_b = compile_wasm_module(&mb);

    // Path 2: wire sidecar round-trip + `try_merge_modules` (LTO) with colliding local static names.
    let wire_a = forge_ir::sidecar::encode_wire_module(&ma).unwrap();
    let wire_b = forge_ir::sidecar::encode_wire_module(&mb).unwrap();
    let dec_a = forge_ir::sidecar::decode_wire_module(&wire_a).unwrap();
    let dec_b = forge_ir::sidecar::decode_wire_module(&wire_b).unwrap();
    let merged = forge_ir::try_merge_modules(vec![dec_a, dec_b]).unwrap();
    let obj_lto = compile_wasm_module(&merged);

    let tmp = std::env::temp_dir().join(format!("forge-wasm-custom-sec-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let oa = tmp.join("a.o");
    let ob = tmp.join("b.o");
    let olto = tmp.join("lto.o");
    let wasm_sep = tmp.join("sep.wasm");
    let wasm_lto = tmp.join("lto.wasm");
    std::fs::write(&oa, &obj_a).unwrap();
    std::fs::write(&ob, &obj_b).unwrap();
    std::fs::write(&olto, &obj_lto).unwrap();

    for (objs, out_wasm) in [(&[&oa, &ob][..], &wasm_sep), (&[&olto][..], &wasm_lto)] {
        let mut cmd = std::process::Command::new(&rust_lld);
        cmd.args(["-flavor", "wasm", "--gc-sections", "--no-entry", "--export=entry"]);
        for o in objs {
            cmd.arg(o);
        }
        cmd.arg("-o").arg(out_wasm);
        let res = cmd.output().expect("failed to run rust-lld");
        assert!(res.status.success(), "rust-lld failed: {}", String::from_utf8_lossy(&res.stderr));

        // Verify post-link `shrink_wasm` + `check_shrunk` preserve custom sections verbatim.
        let linked = std::fs::read(out_wasm).unwrap();
        let shrunk = crate::shrink::shrink_wasm(&linked).unwrap();
        crate::shrink::check_shrunk(&linked, &shrunk).unwrap();
        std::fs::write(out_wasm, &shrunk).unwrap();
    }

    let js = format!(
        r#"
        const fs = require("fs");
        const assert = require("assert");
        for (const path of [{:?}, {:?}]) {{
            const mod = new WebAssembly.Module(fs.readFileSync(path));
            const secs = WebAssembly.Module.customSections(mod, "__wasm_bindgen_unstable");
            assert.strictEqual(secs.length, 1);
            const text = Buffer.from(secs[0]).toString("utf8");
            assert.strictEqual(text, "PART_A:PART_B");
            const roSecs = WebAssembly.Module.customSections(mod, ".rodata.ro_a");
            assert.strictEqual(roSecs.length, 1);
            assert.strictEqual(Buffer.from(roSecs[0]).toString("utf8"), "A");
            const inst = new WebAssembly.Instance(mod, {{}});
            assert.strictEqual(inst.exports.entry(1), 66);
        }}
        "#,
        wasm_sep, wasm_lto
    );
    let out = std::process::Command::new("node").args(["-e", &js]).output().expect("failed to run node");
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        out.status.success(),
        "node verification failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Parse `(name, flags, params, results)` for every defined function symbol in
/// a relocatable WebAssembly object file.
fn linking_func_symbols_with_types(obj: &[u8]) -> Vec<(String, u32, Vec<u8>, Vec<u8>)> {
    assert_eq!(&obj[..8], b"\0asm\x01\x00\x00\x00");
    let mut i = 8usize;
    let mut types: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut func_types: Vec<u32> = Vec::new();
    let mut linking = Vec::new();
    while i < obj.len() {
        let id = obj[i];
        i += 1;
        let len = read_uleb(obj, &mut i) as usize;
        let payload = &obj[i..i + len];
        i += len;
        let mut p = 0;
        match id {
            1 => {
                let n = read_uleb(payload, &mut p);
                for _ in 0..n {
                    assert_eq!(payload[p], 0x60);
                    p += 1;
                    let np = read_uleb(payload, &mut p) as usize;
                    let params = payload[p..p + np].to_vec();
                    p += np;
                    let nr = read_uleb(payload, &mut p) as usize;
                    let results = payload[p..p + nr].to_vec();
                    p += nr;
                    types.push((params, results));
                }
            }
            2 => {
                let n = read_uleb(payload, &mut p);
                for _ in 0..n {
                    let mlen = read_uleb(payload, &mut p) as usize;
                    p += mlen;
                    let nlen = read_uleb(payload, &mut p) as usize;
                    p += nlen;
                    let kind = payload[p];
                    p += 1;
                    match kind {
                        0 => func_types.push(read_uleb(payload, &mut p)),
                        1 => {
                            p += 1;
                            let flags = read_uleb(payload, &mut p);
                            let _ = read_uleb(payload, &mut p);
                            if (flags & 1) != 0 {
                                let _ = read_uleb(payload, &mut p);
                            }
                        }
                        2 => {
                            let flags = read_uleb(payload, &mut p);
                            let _ = read_uleb(payload, &mut p);
                            if (flags & 1) != 0 {
                                let _ = read_uleb(payload, &mut p);
                            }
                        }
                        3 => p += 2,
                        other => panic!("unexpected import kind {other}"),
                    }
                }
            }
            3 => {
                let n = read_uleb(payload, &mut p);
                for _ in 0..n {
                    func_types.push(read_uleb(payload, &mut p));
                }
            }
            0 => {
                let nlen = read_uleb(payload, &mut p) as usize;
                if &payload[p..p + nlen] == b"linking" {
                    linking = payload[p + nlen..].to_vec();
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    let mut j = 0;
    assert_eq!(read_uleb(&linking, &mut j), 2);
    while j < linking.len() {
        let sub = linking[j];
        j += 1;
        let sublen = read_uleb(&linking, &mut j) as usize;
        let subend = j + sublen;
        if sub == 8 {
            let count = read_uleb(&linking, &mut j);
            for _ in 0..count {
                let kind = linking[j];
                j += 1;
                let flags = read_uleb(&linking, &mut j);
                match kind {
                    0 => {
                        let widx = read_uleb(&linking, &mut j) as usize;
                        let is_undef = (flags & 0x10) != 0;
                        let explicit = (flags & 0x40) != 0;
                        if !is_undef || explicit {
                            let nlen = read_uleb(&linking, &mut j) as usize;
                            let name = std::str::from_utf8(&linking[j..j + nlen]).unwrap().to_string();
                            j += nlen;
                            if !is_undef {
                                let (params, results) = types[func_types[widx] as usize].clone();
                                out.push((name, flags, params, results));
                            }
                        }
                    }
                    2 | 5 => {
                        let _ = read_uleb(&linking, &mut j);
                        let is_undef = (flags & 0x10) != 0;
                        let explicit = (flags & 0x40) != 0;
                        if !is_undef || explicit {
                            let nlen = read_uleb(&linking, &mut j) as usize;
                            j += nlen;
                        }
                    }
                    1 => {
                        let nlen = read_uleb(&linking, &mut j) as usize;
                        j += nlen;
                        if (flags & 0x10) == 0 {
                            let _ = read_uleb(&linking, &mut j);
                            let _ = read_uleb(&linking, &mut j);
                            let _ = read_uleb(&linking, &mut j);
                        }
                    }
                    other => panic!("unexpected symtab kind {other}"),
                }
            }
        }
        j = subend;
    }
    out
}

/// Look up the `(params, results)` WebAssembly valtype signature of an exported
/// function in a linked `.wasm` module.
fn linked_export_func_type(wasm: &[u8], target: &str) -> Option<(Vec<u8>, Vec<u8>)> {
    assert_eq!(&wasm[..8], b"\0asm\x01\x00\x00\x00");
    let mut i = 8usize;
    let mut types: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut func_types: Vec<u32> = Vec::new();
    let mut exports: Vec<(String, u8, u32)> = Vec::new();
    while i < wasm.len() {
        let id = wasm[i];
        i += 1;
        let len = read_uleb(wasm, &mut i) as usize;
        let payload = &wasm[i..i + len];
        i += len;
        let mut p = 0;
        match id {
            1 => {
                let n = read_uleb(payload, &mut p);
                for _ in 0..n {
                    assert_eq!(payload[p], 0x60);
                    p += 1;
                    let np = read_uleb(payload, &mut p) as usize;
                    let params = payload[p..p + np].to_vec();
                    p += np;
                    let nr = read_uleb(payload, &mut p) as usize;
                    let results = payload[p..p + nr].to_vec();
                    p += nr;
                    types.push((params, results));
                }
            }
            2 => {
                let n = read_uleb(payload, &mut p);
                for _ in 0..n {
                    let mlen = read_uleb(payload, &mut p) as usize;
                    p += mlen;
                    let nlen = read_uleb(payload, &mut p) as usize;
                    p += nlen;
                    let kind = payload[p];
                    p += 1;
                    match kind {
                        0 => func_types.push(read_uleb(payload, &mut p)),
                        1 => {
                            p += 1;
                            let flags = read_uleb(payload, &mut p);
                            let _ = read_uleb(payload, &mut p);
                            if (flags & 1) != 0 {
                                let _ = read_uleb(payload, &mut p);
                            }
                        }
                        2 => {
                            let flags = read_uleb(payload, &mut p);
                            let _ = read_uleb(payload, &mut p);
                            if (flags & 1) != 0 {
                                let _ = read_uleb(payload, &mut p);
                            }
                        }
                        3 => p += 2,
                        other => panic!("unexpected import kind {other}"),
                    }
                }
            }
            3 => {
                let n = read_uleb(payload, &mut p);
                for _ in 0..n {
                    func_types.push(read_uleb(payload, &mut p));
                }
            }
            7 => {
                let n = read_uleb(payload, &mut p);
                for _ in 0..n {
                    let nlen = read_uleb(payload, &mut p) as usize;
                    let name = std::str::from_utf8(&payload[p..p + nlen]).unwrap().to_string();
                    p += nlen;
                    let kind = payload[p];
                    p += 1;
                    let idx = read_uleb(payload, &mut p);
                    exports.push((name, kind, idx));
                }
            }
            _ => {}
        }
    }
    exports
        .into_iter()
        .find(|(n, kind, _)| *kind == 0 && n == target)
        .map(|(_, _, idx)| types[func_types[idx as usize] as usize].clone())
}

#[test]
fn void_main_gets_argc_argv_wrapper_matching_llvm() {
    const I32: u8 = 0x7F;
    const I64: u8 = 0x7E;

    // 1. Linkage preservation across export, hidden, local, and weak `main() -> i32`.
    for (linkage, want_flags) in [("export", 0x00u32), ("hidden", 0x04), ("local", 0x02), ("weak", 0x01)] {
        let ir = format!(
            "ptr32\nfunc @main() -> i32 {linkage} {{\nblock0:\n  v = iconst.i32 7\n  return v\n}}\n"
        );
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let obj = compile_wasm_module(&m);
        let _ = validate_wasm_object(&obj);
        let syms = linking_func_symbols_with_types(&obj);
        let orig = syms.iter().find(|s| s.0 == "__original_main").expect("missing __original_main");
        let main = syms.iter().find(|s| s.0 == "main").expect("missing main wrapper");
        assert_eq!(orig.1, want_flags, "{linkage} __original_main flags");
        assert_eq!((&orig.2[..], &orig.3[..]), (&[][..], &[I32][..]));
        assert_eq!(main.1, want_flags, "{linkage} main flags");
        assert_eq!((&main.2[..], &main.3[..]), (&[I32, I32][..], &[I32][..]));
    }

    // 2. Collision avoidance when `__original_main` already exists.
    let ir_collision = r#"ptr32
func @__original_main() -> i32 export {
block0:
  v = iconst.i32 1
  return v
}
func @main() -> i32 export {
block0:
  v = iconst.i32 2
  return v
}
"#;
    let m = forge_ir::parse::parse_module(ir_collision).unwrap();
    let obj = compile_wasm_module(&m);
    let _ = validate_wasm_object(&obj);
    let syms = linking_func_symbols_with_types(&obj);
    assert!(syms.iter().any(|s| s.0 == "__original_main" && s.2.is_empty() && s.3 == [I32]));
    assert!(syms.iter().any(|s| s.0 == "__original_main.1" && s.2.is_empty() && s.3 == [I32]));
    assert!(syms.iter().any(|s| s.0 == "main" && s.2 == [I32, I32] && s.3 == [I32]));

    // 3. Non-matching signatures and WASI's `__main_void` are never wrapped.
    let untouched = [
        (
            "ptr32\nfunc @main(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  s = iadd a, b\n  return s\n}\n",
            "main",
            vec![I32, I32],
            vec![I32],
        ),
        ("ptr32\nfunc @main() export {\nblock0:\n  return\n}\n", "main", vec![], vec![]),
        (
            "ptr32\nfunc @main() -> i64 export {\nblock0:\n  v = iconst.i64 0\n  return v\n}\n",
            "main",
            vec![],
            vec![I64],
        ),
        (
            "ptr32\nfunc @main() -> i8 export {\nblock0:\n  v = iconst.i8 0\n  return v\n}\n",
            "main",
            vec![],
            vec![I32],
        ),
        (
            "ptr32\nfunc @main(i32) -> i32 export {\nblock0(x: i32):\n  return x\n}\n",
            "main",
            vec![I32],
            vec![I32],
        ),
        (
            "ptr32\nfunc @__main_void() -> i32 export {\nblock0:\n  v = iconst.i32 0\n  return v\n}\n",
            "__main_void",
            vec![],
            vec![I32],
        ),
    ];
    for (ir, name, want_params, want_results) in untouched {
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let obj = compile_wasm_module(&m);
        let _ = validate_wasm_object(&obj);
        let syms = linking_func_symbols_with_types(&obj);
        assert!(syms.iter().all(|s| s.0 != "__original_main"), "unexpected wrapper for {ir}");
        let entry = syms.iter().find(|s| s.0 == name).unwrap();
        assert_eq!((entry.2.clone(), entry.3.clone()), (want_params, want_results));
    }

    // 4. Undefined `main() -> i32` with an explicit `wasmimport` keeps its
    //    explicit import `(module, name)` untouched.
    let ir_explicit_import = r#"ptr32
decl @main() -> i32 import wasmimport "host" "main"
func @call_host_main() -> i32 export {
block0:
  r = call @main()
  return r
}
"#;
    let m = forge_ir::parse::parse_module(ir_explicit_import).unwrap();
    let obj = compile_wasm_module(&m);
    let _ = validate_wasm_object(&obj);
    let host_import = b"\x04host\x04main\x00";
    assert!(obj.windows(host_import.len()).any(|w| w == host_import));
    assert!(!obj.windows(b"__original_main".len()).any(|w| w == b"__original_main"));
}

#[test]
fn void_main_links_across_objects_without_signature_mismatch() {
    const I32: u8 = 0x7F;
    let Some(rust_lld) = runtime_linker() else { return };

    // Object A defines `main() -> i32` (renamed to `__original_main` behind
    // the synthesized `main(i32, i32) -> i32` wrapper).
    let ir_a = r#"ptr32
func @main() -> i32 export {
block0:
  v = iconst.i32 42
  return v
}
"#;
    // Object B declares undefined `main() -> i32` (e.g. another CGU or
    // `extern "C" { fn main() -> i32; }`) and calls it from `call_main()`.
    let ir_b = r#"ptr32
decl @main() -> i32 import
func @call_main() -> i32 export {
block0:
  r = call @main()
  return r
}
"#;
    let obj_a = compile_wasm_module(&forge_ir::parse::parse_module(ir_a).unwrap());
    let obj_b = compile_wasm_module(&forge_ir::parse::parse_module(ir_b).unwrap());
    let _ = validate_wasm_object(&obj_a);
    let _ = validate_wasm_object(&obj_b);
    let orig_import = b"\x03env\x0f__original_main\x00";
    assert!(obj_b.windows(orig_import.len()).any(|w| w == orig_import));

    let tmp = std::env::temp_dir().join(format!("forge-wasm-void-main-two-obj-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let path_a = tmp.join("a.o");
    let path_b = tmp.join("b.o");
    let wasm_path = tmp.join("linked.wasm");
    std::fs::write(&path_a, &obj_a).unwrap();
    std::fs::write(&path_b, &obj_b).unwrap();

    let res = std::process::Command::new(&rust_lld)
        .args([
            "-flavor",
            "wasm",
            "--gc-sections",
            "--no-entry",
            "--export=main",
            "--export=call_main",
        ])
        .arg(&path_a)
        .arg(&path_b)
        .arg("-o")
        .arg(&wasm_path)
        .output()
        .expect("failed to run rust-lld");
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(res.status.success(), "rust-lld failed: {stderr}");
    assert!(
        stderr.trim().is_empty(),
        "expected zero linker warnings (no signature mismatch), got: {stderr}"
    );

    let linked = std::fs::read(&wasm_path).unwrap();
    assert_eq!(linked_export_func_type(&linked, "main"), Some((vec![I32, I32], vec![I32])));
    assert_eq!(linked_export_func_type(&linked, "call_main"), Some((vec![], vec![I32])));

    let js = format!(
        r#"
        const fs = require("fs");
        const assert = require("assert");
        const mod = new WebAssembly.Module(fs.readFileSync({:?}));
        const inst = new WebAssembly.Instance(mod, {{}});
        assert.strictEqual(inst.exports.main(0, 0), 42);
        assert.strictEqual(inst.exports.call_main(), 42);
        "#,
        wasm_path
    );
    let out = std::process::Command::new("node").args(["-e", &js]).output().expect("failed to run node");
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        out.status.success(),
        "node verification failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn void_main_links_shrinks_folds_and_runs_with_argc_argv_signature() {
    const I32: u8 = 0x7F;
    let Some(rust_lld) = runtime_linker() else { return };

    // Case 1: `main() -> i32` called directly and via function pointer inside the same module.
    let ir_calls = r#"ptr32
func @main() -> i32 export {
block0:
  v = iconst.i32 42
  return v
}
func @call_direct() -> i32 export {
block0:
  r = call @main()
  return r
}
func @call_indirect() -> i32 export {
  sig0 = () -> i32
block0:
  p = symbol_addr @main
  r = call_indirect sig0, p()
  return r
}
"#;
    let m_calls = forge_ir::parse::parse_module(ir_calls).unwrap();
    let obj_calls = compile_wasm_module(&m_calls);
    let _ = validate_wasm_object(&obj_calls);

    // Case 2: `main() -> i32` folded into an identical `helper() -> i32` via ICF `Folding`.
    let ir_fold = r#"ptr32
func @helper() -> i32 export {
block0:
  v = iconst.i32 99
  return v
}
func @main() -> i32 export {
block0:
  v = iconst.i32 99
  return v
}
"#;
    let m_fold = forge_ir::parse::parse_module(ir_fold).unwrap();
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let isa = crate::isa(triple.clone());
    let mut ctx = forge_codegen::CodegenContext::default();
    let mut compiled = Vec::new();
    for (idx, body) in m_fold.bodies.iter().enumerate() {
        if let Some(f) = body {
            compiled.push((forge_ir::FuncId::new(idx), isa.compile_function(&m_fold.decls, f, &mut ctx).unwrap()));
        }
    }
    let fcanon = [0u32, 0u32];
    let dcanon: Vec<u32> = Vec::new();
    let obj_fold = object::write(
        &triple,
        &m_fold.decls,
        &compiled,
        Some(object::Folding { funcs: &fcanon, datas: &dcanon }),
    )
    .unwrap();
    let _ = validate_wasm_object(&obj_fold);
    let fold_syms = linking_func_symbols_with_types(&obj_fold);
    let fold_main = fold_syms.iter().find(|s| s.0 == "main").expect("missing folded main wrapper");
    assert_eq!((&fold_main.2[..], &fold_main.3[..]), (&[I32, I32][..], &[I32][..]));

    let tmp = std::env::temp_dir().join(format!("forge-wasm-void-main-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let o_calls = tmp.join("calls.o");
    let o_fold = tmp.join("fold.o");
    let w_calls = tmp.join("calls.wasm");
    let w_fold = tmp.join("fold.wasm");
    std::fs::write(&o_calls, &obj_calls).unwrap();
    std::fs::write(&o_fold, &obj_fold).unwrap();

    for (obj_path, wasm_path, exports) in [
        (&o_calls, &w_calls, &["--export=main", "--export=call_direct", "--export=call_indirect"][..]),
        (&o_fold, &w_fold, &["--export=main", "--export=helper"][..]),
    ] {
        let mut cmd = std::process::Command::new(&rust_lld);
        cmd.args(["-flavor", "wasm", "--gc-sections", "--no-entry"]);
        cmd.args(exports);
        cmd.arg(obj_path).arg("-o").arg(wasm_path);
        let res = cmd.output().expect("failed to run rust-lld");
        assert!(res.status.success(), "rust-lld failed: {}", String::from_utf8_lossy(&res.stderr));

        let linked = std::fs::read(wasm_path).unwrap();
        assert_eq!(linked_export_func_type(&linked, "main"), Some((vec![I32, I32], vec![I32])));
        let shrunk = crate::shrink::shrink_wasm(&linked).unwrap();
        crate::shrink::check_shrunk(&linked, &shrunk).unwrap();
        assert_eq!(linked_export_func_type(&shrunk, "main"), Some((vec![I32, I32], vec![I32])));
        std::fs::write(wasm_path, &shrunk).unwrap();
    }

    let js = format!(
        r#"
        const fs = require("fs");
        const assert = require("assert");
        {{
            const mod = new WebAssembly.Module(fs.readFileSync({:?}));
            const inst = new WebAssembly.Instance(mod, {{}});
            assert.strictEqual(inst.exports.main(0, 0), 42);
            assert.strictEqual(inst.exports.call_direct(), 42);
            assert.strictEqual(inst.exports.call_indirect(), 42);
        }}
        {{
            const mod = new WebAssembly.Module(fs.readFileSync({:?}));
            const inst = new WebAssembly.Instance(mod, {{}});
            assert.strictEqual(inst.exports.main(0, 0), 99);
            assert.strictEqual(inst.exports.helper(), 99);
        }}
        "#,
        w_calls, w_fold
    );
    let out = std::process::Command::new("node").args(["-e", &js]).output().expect("failed to run node");
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        out.status.success(),
        "node verification failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn no_branches_target_if_labels() {
    // 1. Sanity-check the structural verifier itself against direct `br`, `br_if`,
    // `br_table`, and nested `br` targeting `if`, as well as valid `block` targets.
    assert!(crate::shrink::check_no_branch_to_if(&[0x00, 0x41, 0x01, 0x04, 0x40, 0x0C, 0x00, 0x0B, 0x0B]).is_err());
    assert!(crate::shrink::check_no_branch_to_if(&[0x00, 0x41, 0x01, 0x04, 0x40, 0x41, 0x01, 0x0D, 0x00, 0x0B, 0x0B]).is_err());
    assert!(crate::shrink::check_no_branch_to_if(&[0x00, 0x41, 0x01, 0x04, 0x40, 0x41, 0x00, 0x0E, 0x00, 0x00, 0x0B, 0x0B]).is_err());
    assert!(crate::shrink::check_no_branch_to_if(&[0x00, 0x41, 0x01, 0x04, 0x40, 0x03, 0x40, 0x0C, 0x01, 0x0B, 0x0B, 0x0B]).is_err());
    assert!(crate::shrink::check_no_branch_to_if(&[0x00, 0x02, 0x40, 0x41, 0x00, 0x0D, 0x00, 0x03, 0x40, 0x0C, 0x01, 0x0B, 0x0B, 0x0B]).is_ok());

    // 2. End-to-end IR cases covering rotated loops and nested `if`/`else`
    //    guards (the first three previously emitted branches targeting `if`):
    //    - `rot_two_latches_true`: rotated loop (`stays = true`) with 2 latches;
    //    - `rot_nested_single_latch`: rotated loop (`stays = false`) with 1 latch inside an `if`
    //      and an early return in the other arm;
    //    - `nested_rot_loops`: nested rotated loops (outer 1-latch, inner 2-latch);
    //    - `nested_if_else_guard`: `if ... else ...` whose `else` arm ends with
    //      `cmp; if { <body>; br $merge } end` right before the enclosing `if`'s `end`.
    let ir = r#"
func @rot_two_latches_true(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  more = icmp ult i, n
  brif more, block2, block5
block2:
  one = iconst.i32 1
  i2 = iadd i, one
  mask = band i, one
  brif mask, block3, block4
block3:
  acc3 = iadd acc, i
  jump block1(i2, acc3)
block4:
  three = iconst.i32 3
  acc4 = iadd acc, three
  jump block1(i2, acc4)
block5:
  return acc
}

func @rot_nested_single_latch(i32, i32) -> i32 export {
block0(n: i32, stop: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  done = icmp eq i, n
  brif done, block5, block2
block2:
  hit = icmp eq i, stop
  brif hit, block3, block4
block3:
  one = iconst.i32 1
  i2 = iadd i, one
  acc2 = iadd acc, i
  jump block1(i2, acc2)
block4:
  ten = iconst.i32 10
  r = iadd acc, ten
  return r
block5:
  return acc
}

func @nested_rot_loops(i32, i32) -> i32 export {
block0(n: i32, m: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  outer_ok = icmp ult i, n
  brif outer_ok, block2, block7
block2:
  jump block3(zero, acc)
block3(j: i32, inner_acc: i32):
  inner_ok = icmp ult j, m
  brif inner_ok, block4, block6
block4:
  one = iconst.i32 1
  j2 = iadd j, one
  odd = band j, one
  brif odd, block4a, block4b
block4a:
  a1 = iadd inner_acc, j
  jump block3(j2, a1)
block4b:
  a2 = iadd inner_acc, i
  jump block3(j2, a2)
block6:
  one2 = iconst.i32 1
  i2 = iadd i, one2
  jump block1(i2, inner_acc)
block7:
  return acc
}

func @nested_if_else_guard(i32, i32, i32) -> i32 export {
block0(a: i32, b: i32, c: i32):
  zero = iconst.i32 0
  one = iconst.i32 1
  c1 = icmp eq a, zero
  brif c1, block1, block2
block1:
  x1 = iadd b, c
  c2 = icmp eq b, one
  brif c2, block5(x1), block4
block2:
  x2 = imul b, c
  c3 = icmp eq c, one
  brif c3, block5(x2), block4
block4:
  y = isub b, c
  jump block5(y)
block5(res: i32):
  return res
}
"#;
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    for f in m.bodies.iter().flatten() {
        let cf = crate::lower::compile_function(&m.decls, f).unwrap();
        crate::shrink::check_no_branch_to_if(&cf.code)
            .unwrap_or_else(|e| panic!("function `{}` failed check_no_branch_to_if: {e}", f.name));
    }

    run_in_node("no-branch-to-if", ir, r#"
        const rotTwo = n => { let a = 0; for (let i = 0; i < n; i++) a += (i & 1) ? i : 3; return a; };
        for (const n of [0, 1, 2, 5, 11]) assert.equal(e.rot_two_latches_true(n), rotTwo(n));
        assert.equal(e.rot_nested_single_latch(0, 0), 0);
        assert.equal(e.rot_nested_single_latch(5, 0), 10);
        assert.equal(e.rot_nested_single_latch(1, 0), 0);
        const nested = (n, m) => {
            let a = 0;
            for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) a += (j & 1) ? j : i;
            return a;
        };
        for (const [n, m] of [[0, 0], [0, 4], [3, 0], [4, 5]]) assert.equal(e.nested_rot_loops(n, m), nested(n, m));
        assert.equal(e.nested_if_else_guard(0, 1, 7), 8);
        assert.equal(e.nested_if_else_guard(0, 5, 7), -2);
        assert.equal(e.nested_if_else_guard(1, 5, 1), 5);
        assert.equal(e.nested_if_else_guard(1, 5, 3), 2);
    "#);
}

#[test]
fn v256_functions_return_unsupported() {
    let srcs = [
        "ptr32\nfunc @v256_param(v256) -> v256 export {\nblock0(v0: v256):\n  return v0\n}\n",
        "ptr32\nfunc @v256_concat(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
        "ptr32\nfunc @v256_wide_op(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x8 v0\n  v2 = viadd.i32x8 v1, v1\n  v3 = extractlane.i32x8 v2, 7\n  return v3\n}\n",
        "ptr32\nfunc @v256_mem(i32) export {\nblock0(p: i32):\n  v0 = load.v256 p\n  store v0, p\n  return\n}\n",
    ];
    let target = isa(Triple::parse("wasm32-unknown-unknown").unwrap());
    let mut ctx = CodegenContext::default();
    for src in srcs {
        let m = forge_ir::parse::parse_module(src).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let err = target.compile_function(&m.decls, f, &mut ctx).unwrap_err();
        assert!(matches!(err, forge_codegen::CodegenError::Unsupported(_)), "expected Unsupported, got {err:?}");
    }
    let err = lower_sig(&Signature::new(&[Type::V256], &[])).unwrap_err();
    assert!(matches!(err, forge_codegen::CodegenError::Unsupported(_)));
}

#[test]
fn v512_functions_return_unsupported() {
    let srcs = [
        "ptr32\nfunc @v512_param(v512) -> v512 export {\nblock0(v0: v512):\n  return v0\n}\n",
        "ptr32\nfunc @v512_concat(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
        "ptr32\nfunc @v512_wide_op(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x16 v0\n  v2 = viadd.i32x16 v1, v1\n  v3 = extractlane.i32x16 v2, 15\n  return v3\n}\n",
        "ptr32\nfunc @v512_mask(i8) -> i64 export {\nblock0(v0: i8):\n  v1 = splat.i8x64 v0\n  v2 = vbitmask.i8x64 v1\n  return v2\n}\n",
        "ptr32\nfunc @v512_mem(i32) export {\nblock0(p: i32):\n  v0 = load.v512 p\n  store v0, p\n  return\n}\n",
    ];
    let target = isa(Triple::parse("wasm32-unknown-unknown").unwrap());
    let mut ctx = CodegenContext::default();
    for src in srcs {
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        match target.compile_function(&m.decls, f, &mut ctx) {
            Err(forge_codegen::CodegenError::Unsupported(why)) => assert!(why.contains("v512"), "{why}"),
            other => panic!("expected Unsupported, got {other:?}\n{src}"),
        }
    }
    for sig in [Signature::new(&[Type::V512], &[]), Signature::new(&[], &[Type::V512])] {
        let err = lower_sig(&sig).unwrap_err();
        assert!(matches!(err, forge_codegen::CodegenError::Unsupported(_)));
    }
}

/// `(priority, function name)` of every WASM_INIT_FUNCS entry of an object.
fn linking_init_funcs(bytes: &[u8]) -> Vec<(u32, String)> {
    // Function symbol names by symbol index (empty for other symbols).
    let mut funcs: Vec<Option<String>> = Vec::new();
    let mut inits: Vec<(u32, u32)> = Vec::new();
    let (_, linking) = custom_section_payloads(bytes)
        .into_iter()
        .find(|(name, _)| name == "linking")
        .expect("missing linking section");
    let mut j = 0;
    assert_eq!(read_uleb(&linking, &mut j), 2);
    while j < linking.len() {
        let sub = linking[j];
        j += 1;
        let sublen = read_uleb(&linking, &mut j) as usize;
        let subend = j + sublen;
        if sub == 8 {
            let count = read_uleb(&linking, &mut j);
            for _ in 0..count {
                let kind = linking[j];
                j += 1;
                let flags = read_uleb(&linking, &mut j);
                match kind {
                    0 | 2 | 5 => {
                        let _idx = read_uleb(&linking, &mut j);
                        let is_undef = (flags & 0x10) != 0;
                        let explicit = (flags & 0x40) != 0;
                        let name = if !is_undef || explicit {
                            let nlen = read_uleb(&linking, &mut j) as usize;
                            let name = std::str::from_utf8(&linking[j..j + nlen]).unwrap().to_string();
                            j += nlen;
                            Some(name)
                        } else {
                            None
                        };
                        funcs.push(if kind == 0 { name } else { None });
                    }
                    1 => {
                        let nlen = read_uleb(&linking, &mut j) as usize;
                        j += nlen;
                        if (flags & 0x10) == 0 {
                            let _seg = read_uleb(&linking, &mut j);
                            let _off = read_uleb(&linking, &mut j);
                            let _size = read_uleb(&linking, &mut j);
                        }
                        funcs.push(None);
                    }
                    other => panic!("unexpected symtab kind {other}"),
                }
            }
        } else if sub == 6 {
            let count = read_uleb(&linking, &mut j);
            for _ in 0..count {
                let priority = read_uleb(&linking, &mut j);
                let sym = read_uleb(&linking, &mut j);
                inits.push((priority, sym));
            }
        }
        j = subend;
    }
    inits
        .into_iter()
        .map(|(priority, sym)| {
            let name = funcs[sym as usize].clone().expect("init func is not a named function symbol");
            (priority, name)
        })
        .collect()
}

#[test]
fn init_array_entries_are_recorded_as_init_funcs() {
    // `wasm-ld` builds `__wasm_call_ctors` from WASM_INIT_FUNCS, not from the
    // `.init_array` data, so every entry must be listed with its priority.
    let ir = r#"ptr32
data @ia0 local rodata align 4 = "\00\00\00\00" reloc 0 @first used section ".init_array"
data @ia1 local rodata align 4 = "\00\00\00\00" reloc 0 @second used section ".init_array.200"
func @first() -> i32 export {
block0:
  a = iconst.i32 1
  return a
}
func @second() -> i32 export {
block0:
  b = iconst.i32 2
  return b
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    let obj = compile_wasm_module(&m);
    assert_eq!(linking_init_funcs(&obj), vec![(65535, "first".to_string()), (200, "second".to_string())]);
}

#[test]
fn runtime_init_array_entries_run_from_call_ctors() {
    let ir = r#"
data @init_fn local rodata align 4 = "\00\00\00\00" reloc 0 @set_it used section ".init_array"
data @flag local data align 4 = "\00\00\00\00"
func @set_it() local {
block0:
  one = iconst.i32 7
  p = symbol_addr @flag
  store one, p
  return
}
func @flag_addr() -> i32 export {
block0:
  p = symbol_addr @flag
  return p
}
"#;
    run_in_node(
        "init-array",
        ir,
        r#"
        assert.equal(typeof e.__wasm_call_ctors, "function");
        const at = e.flag_addr();
        assert.equal(memory.getInt32(at, true), 0);
        e.__wasm_call_ctors();
        assert.equal(memory.getInt32(at, true), 7);
    "#,
    );
}

// ------------------------------------------------------------------ atomics, shared memory and thread-locals

/// One entry of the `linking` section's symbol table.
#[derive(Clone, Debug, PartialEq, Eq)]
enum LinkSym {
    Func,
    /// `(name, flags)`.
    Data(String, u32),
    /// `(flags, global index)`.
    Global(u32, u32),
    Table,
}

/// The symbol table, in order (a relocation names a symbol by its index),
/// and the segments as `(name, log2 alignment, flags)`.
fn linking_symbols_and_segments(bytes: &[u8]) -> (Vec<LinkSym>, Vec<(String, u32, u32)>) {
    let mut syms = Vec::new();
    let mut segs = Vec::new();
    let (_, linking) = custom_section_payloads(bytes).into_iter().find(|(name, _)| name == "linking").expect("missing linking section");
    let mut j = 0;
    assert_eq!(read_uleb(&linking, &mut j), 2);
    let string = |j: &mut usize| {
        let n = read_uleb(&linking, j) as usize;
        *j += n;
        std::str::from_utf8(&linking[*j - n..*j]).unwrap().to_string()
    };
    while j < linking.len() {
        let sub = linking[j];
        j += 1;
        let sublen = read_uleb(&linking, &mut j) as usize;
        let subend = j + sublen;
        if sub == 8 {
            for _ in 0..read_uleb(&linking, &mut j) {
                let kind = linking[j];
                j += 1;
                let flags = read_uleb(&linking, &mut j);
                match kind {
                    0 | 2 | 5 => {
                        let index = read_uleb(&linking, &mut j);
                        if (flags & 0x10) == 0 || (flags & 0x40) != 0 {
                            string(&mut j);
                        }
                        syms.push(match kind {
                            0 => LinkSym::Func,
                            2 => LinkSym::Global(flags, index),
                            _ => LinkSym::Table,
                        });
                    }
                    1 => {
                        let name = string(&mut j);
                        if (flags & 0x10) == 0 {
                            for _ in 0..3 {
                                read_uleb(&linking, &mut j);
                            }
                        }
                        syms.push(LinkSym::Data(name, flags));
                    }
                    other => panic!("unexpected symtab kind {other}"),
                }
            }
        } else if sub == 5 {
            for _ in 0..read_uleb(&linking, &mut j) {
                let name = string(&mut j);
                let p2align = read_uleb(&linking, &mut j);
                let flags = read_uleb(&linking, &mut j);
                segs.push((name, p2align, flags));
            }
        }
        assert!(j <= subend);
        j = subend;
    }
    (syms, segs)
}

/// The imports as `(module, name, description)`: a global's description is
/// `global <valtype byte> <mutability>`.
fn object_imports(bytes: &[u8]) -> Vec<(String, String, String)> {
    let mut i = 8;
    while i < bytes.len() {
        let sid = bytes[i];
        i += 1;
        let slen = read_uleb(bytes, &mut i) as usize;
        if sid != 2 {
            i += slen;
            continue;
        }
        let string = |i: &mut usize| {
            let n = read_uleb(bytes, i) as usize;
            *i += n;
            std::str::from_utf8(&bytes[*i - n..*i]).unwrap().to_string()
        };
        let limits = |i: &mut usize| {
            let flags = bytes[*i];
            *i += 1;
            let min = read_uleb(bytes, i);
            let max = (flags & 1 != 0).then(|| read_uleb(bytes, i));
            format!("flags {flags:#04x} min {min} max {max:?}")
        };
        let mut out = Vec::new();
        for _ in 0..read_uleb(bytes, &mut i) {
            let (module, name) = (string(&mut i), string(&mut i));
            let kind = bytes[i];
            i += 1;
            let what = match kind {
                0 => format!("func {}", read_uleb(bytes, &mut i)),
                1 => {
                    i += 1;
                    format!("table {}", limits(&mut i))
                }
                2 => format!("memory {}", limits(&mut i)),
                3 => {
                    i += 2;
                    format!("global {:#04x} {}", bytes[i - 2], if bytes[i - 1] == 1 { "mut" } else { "const" })
                }
                other => panic!("unexpected import kind {other}"),
            };
            out.push((module, name, what));
        }
        return out;
    }
    Vec::new()
}

/// The relocations of the code as `(type, symbol index, addend)`.
fn code_reloc_addends(bytes: &[u8]) -> Vec<(u8, u32, Option<i32>)> {
    let Some((_, body)) = custom_section_payloads(bytes).into_iter().find(|(name, _)| name == "reloc.CODE") else { return Vec::new() };
    let mut j = 0;
    let _section = read_uleb(&body, &mut j);
    (0..read_uleb(&body, &mut j))
        .map(|_| {
            let kind = body[j];
            j += 1;
            let _offset = read_uleb(&body, &mut j);
            let index = read_uleb(&body, &mut j);
            (kind, index, matches!(kind, 3..=5 | 21).then(|| read_sleb32(&body, &mut j)))
        })
        .collect()
}

/// How many times the threads-proposal instruction `subop` with this
/// memarg is in `code` (`0xFE subop align offset`).
fn count_atomic(code: &[u8], subop: u8, align: u8) -> usize {
    code.windows(4).filter(|w| *w == [0xFE, subop, align, 0x00]).count()
}

fn lowered_with(prefix: &str, ir: &str) -> Result<forge_codegen::CompiledFunction, forge_codegen::CodegenError> {
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{prefix}{ir}")).unwrap();
    forge_ir::verify::verify_module(&m).expect("IR verification failed");
    crate::lower::compile_function(&m.decls, m.bodies.iter().flatten().next().unwrap())
}

fn features_used(cf: &forge_codegen::CompiledFunction) -> forge_ir::WasmFeatures {
    match cf.unwind {
        forge_codegen::UnwindInfo::Wasm { features_used, .. } => forge_ir::WasmFeatures::from_bits(features_used).unwrap(),
        _ => panic!("not a wasm function"),
    }
}

/// `(IR type, distance from the family's i32 instruction, log2 size)`: the
/// table of section 6.2 of the WebAssembly threads proposal.
const ATOMIC_FORMS: [(&str, u8, u8); 4] = [("i32", 0, 2), ("i64", 1, 3), ("i8", 2, 0), ("i16", 3, 1)];
const ORDERINGS: [&str; 5] = ["relaxed", "acquire", "release", "acqrel", "seqcst"];

#[test]
fn atomics_are_the_threads_instructions_with_natural_alignment() {
    use forge_ir::WasmFeatures;
    for (ty, k, align) in ATOMIC_FORMS {
        // Every ordering is the same instruction.
        for order in ORDERINGS {
            let load = lowered_with("wasm_atomics\n", &format!("func @f(i32) -> {ty} export {{\nblock0(p: i32):\n  v = atomic_load.{ty} {order} p\n  return v\n}}\n")).unwrap();
            // No locals: the address, the load, the result returned.
            assert_eq!(load.code, [0x00, 0x20, 0x00, 0xFE, 0x10 + k, align, 0x00, 0x0B], "atomic_load.{ty} {order}");
            assert_eq!(features_used(&load), WasmFeatures::ATOMICS);

            let store = lowered_with("wasm_atomics\n", &format!("func @f(i32, {ty}) export {{\nblock0(p: i32, x: {ty}):\n  atomic_store {order} x, p\n  return\n}}\n")).unwrap();
            assert_eq!(store.code, [0x00, 0x20, 0x00, 0x20, 0x01, 0xFE, 0x17 + k, align, 0x00, 0x0B], "atomic_store.{ty} {order}");
            assert_eq!(features_used(&store), WasmFeatures::ATOMICS);

            let cas = lowered_with(
                "wasm_atomics\n",
                &format!("func @f(i32, {ty}, {ty}) -> {ty} export {{\nblock0(p: i32, e: {ty}, r: {ty}):\n  v = atomic_cas.{ty} {order} p, e, r\n  return v\n}}\n"),
            )
            .unwrap();
            // The expected value goes in unmasked: a narrow `cmpxchg` wraps it.
            assert_eq!(cas.code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0xFE, 0x48 + k, align, 0x00, 0x0B], "atomic_cas.{ty} {order}");
            assert_eq!(features_used(&cas), WasmFeatures::ATOMICS);
        }
        for (rmw, family) in [("add", 0x1E), ("sub", 0x25), ("and", 0x2C), ("or", 0x33), ("xor", 0x3A), ("xchg", 0x41)] {
            let cf = lowered_with(
                "wasm_atomics\n",
                &format!("func @f(i32, {ty}) -> {ty} export {{\nblock0(p: i32, x: {ty}):\n  v = atomic_rmw.{ty} {rmw} seqcst p, x\n  return v\n}}\n"),
            )
            .unwrap();
            assert_eq!(cf.code, [0x00, 0x20, 0x00, 0x20, 0x01, 0xFE, family + k, align, 0x00, 0x0B], "atomic_rmw.{ty} {rmw}");
            assert_eq!(features_used(&cf), WasmFeatures::ATOMICS);
        }
    }
    // `atomic.fence`, for every ordering: never dropped.
    for order in ORDERINGS {
        let fence = lowered_with("wasm_atomics\n", &format!("func @f() export {{\nblock0:\n  fence {order}\n  return\n}}\n")).unwrap();
        assert_eq!(fence.code, [0x00, 0xFE, 0x03, 0x00, 0x0B], "fence {order}");
        assert_eq!(features_used(&fence), WasmFeatures::ATOMICS);
    }
}

#[test]
fn atomic_results_of_narrow_types_take_no_mask() {
    // `i32.atomic.load8_u` and the narrow read-modify-writes zero-extend:
    // widening their result is the local itself.
    for ir in [
        "func @f(i32) -> i32 export {\nblock0(p: i32):\n  v = atomic_load.i8 seqcst p\n  w = uext.i32 v\n  return w\n}\n",
        "func @f(i32, i8) -> i32 export {\nblock0(p: i32, x: i8):\n  v = atomic_rmw.i8 add seqcst p, x\n  w = uext.i32 v\n  return w\n}\n",
        "func @f(i32, i8) -> i32 export {\nblock0(p: i32, x: i8):\n  v = atomic_cas.i8 seqcst p, x, x\n  w = uext.i32 v\n  return w\n}\n",
    ] {
        let cf = lowered_with("wasm_atomics\n", ir).unwrap();
        assert!(!contains(&cf.code, &[0x41, 0xFF, 0x01, 0x71]), "{ir}: masked ({:02x?})", cf.code);
    }
    // In a compare-exchange loop the one mask is the operand's, for the
    // comparison: the value loaded and the value the exchange saw take none.
    let umax = lowered_with("wasm_atomics\n", "func @f(i32, i8) -> i32 export {\nblock0(p: i32, x: i8):\n  v = atomic_rmw.i8 umax seqcst p, x\n  w = uext.i32 v\n  return w\n}\n").unwrap();
    assert_eq!(umax.code.windows(4).filter(|w| *w == [0x41, 0xFF, 0x01, 0x71]).count(), 1, "{:02x?}", umax.code);
    // Without the feature nothing changes: the widening masks, as before.
    let plain = lowered_with("", "func @f(i32) -> i32 export {\nblock0(p: i32):\n  v = atomic_load.i8 seqcst p\n  w = uext.i32 v\n  return w\n}\n").unwrap();
    assert!(contains(&plain.code, &[0x41, 0xFF, 0x01, 0x71]), "{:02x?}", plain.code);
}

#[test]
fn atomic_rmw_without_an_instruction_is_a_compare_exchange_loop() {
    use forge_ir::WasmFeatures;
    for (ty, k, align) in ATOMIC_FORMS {
        for rmw in ["nand", "smin", "smax", "umin", "umax"] {
            let ir = format!("func @f(i32, {ty}) -> {ty} export {{\nblock0(p: i32, x: {ty}):\n  v = atomic_rmw.{ty} {rmw} seqcst p, x\n  return v\n}}\n");
            let cf = lowered_with("wasm_atomics\n", &ir).unwrap();
            let what = format!("atomic_rmw.{ty} {rmw}: {:02x?}", cf.code);
            // One atomic load before the loop, one `cmpxchg` inside, and
            // no other instruction of the threads proposal.
            assert_eq!(count_atomic(&cf.code, 0x10 + k, align), 1, "{what}");
            assert_eq!(count_atomic(&cf.code, 0x48 + k, align), 1, "{what}");
            assert_eq!(cf.code.iter().filter(|&&b| b == 0xFE).count(), 2, "{what}");
            // `loop` ... `br_if 0` `end`: the retry, then the function's `end`.
            let at = |pat: &[u8]| cf.code.windows(pat.len()).position(|w| w == pat).unwrap_or_else(|| panic!("no {pat:02x?} in {what}"));
            let (load, start, cmpxchg) = (at(&[0xFE, 0x10 + k, align, 0x00]), at(&[0x03, 0x40]), at(&[0xFE, 0x48 + k, align, 0x00]));
            assert!(load < start && start < cmpxchg, "{what}");
            assert_eq!(cf.code[cf.code.len() - 6..cf.code.len() - 3], [0x0D, 0x00, 0x0B], "{what}");
            // The comparison with the value the exchange saw.
            let ne = if ty == "i64" { 0x52 } else { 0x47 };
            assert!(cf.code[cmpxchg..].contains(&ne), "{what}");
            assert_eq!(features_used(&cf), WasmFeatures::ATOMICS);
            // The body is well formed (blocks balanced, no branch to an `if`).
            crate::shrink::check_no_branch_to_if(&cf.code).unwrap();
        }
    }
}

#[test]
fn atomic_loops_keep_the_label_stack_balanced() {
    // A compare-exchange loop inside a loop of the function, between a
    // branch out of it and the back edge, and one in each arm of a branch:
    // the labels around them are the ones the branches count.
    let ir = r#"
func @f(i32, i32, i32) -> i32 export {
block0(p: i32, n: i32, x: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  done = icmp eq i, n
  brif done, block4, block2
block2:
  a = atomic_rmw.i32 nand seqcst p, x
  odd = band a, x
  brif odd, block3(a), block5
block5:
  b = atomic_rmw.i32 smax seqcst p, i
  jump block3(b)
block3(seen: i32):
  c = atomic_rmw.i32 umin seqcst p, seen
  one = iconst.i32 1
  i2 = iadd i, one
  acc2 = iadd acc, c
  jump block1(i2, acc2)
block4:
  return acc
}
"#;
    let cf = lowered_with("wasm_atomics\n", ir).unwrap();
    assert_eq!(count_atomic(&cf.code, 0x48, 2), 3, "{:02x?}", cf.code);
    crate::shrink::check_no_branch_to_if(&cf.code).unwrap();
}

#[test]
fn wide_and_float_atomics_are_unsupported_with_atomics_only() {
    let cases = [
        "func @f(i32) -> i128 export {\nblock0(p: i32):\n  v = atomic_load.i128 seqcst p\n  return v\n}\n",
        "func @f(i32, i128) export {\nblock0(p: i32, x: i128):\n  atomic_store seqcst x, p\n  return\n}\n",
        "func @f(i32, i128) -> i128 export {\nblock0(p: i32, x: i128):\n  v = atomic_rmw.i128 add seqcst p, x\n  return v\n}\n",
        "func @f(i32, i128) -> i128 export {\nblock0(p: i32, x: i128):\n  v = atomic_rmw.i128 umax seqcst p, x\n  return v\n}\n",
        "func @f(i32, i128, i128) -> i128 export {\nblock0(p: i32, e: i128, r: i128):\n  v = atomic_cas.i128 seqcst p, e, r\n  return v\n}\n",
    ];
    for ir in cases {
        // Without the feature: the plain accesses of one thread, as before.
        let plain = lowered_with("", ir).unwrap();
        assert!(features_used(&plain).is_empty(), "{ir}");
        match lowered_with("wasm_atomics\n", ir) {
            Err(forge_codegen::CodegenError::Unsupported(why)) => {
                assert!(why.contains("i128") && why.contains("max-atomic-width"), "{why}");
            }
            other => panic!("{ir}: {other:?}"),
        }
    }
}

#[test]
fn without_atomics_the_lowering_is_the_single_threaded_one() {
    // The exact bytes of each form, as they were before the `atomics`
    // feature existed: a plain load and store, nothing for a fence, a
    // thread-local at its link-time address.
    let cases: [(&str, &[u8]); 7] = [
        ("func @f(i32) -> i32 export {\nblock0(p: i32):\n  v = atomic_load.i32 seqcst p\n  return v\n}\n", &[0x00, 0x20, 0x00, 0x28, 0x02, 0x00, 0x0B]),
        ("func @f(i32) -> i64 export {\nblock0(p: i32):\n  v = atomic_load.i64 seqcst p\n  return v\n}\n", &[0x00, 0x20, 0x00, 0x29, 0x03, 0x00, 0x0B]),
        ("func @f(i32, i32) export {\nblock0(p: i32, x: i32):\n  atomic_store seqcst x, p\n  return\n}\n", &[0x00, 0x20, 0x00, 0x20, 0x01, 0x36, 0x02, 0x00, 0x0B]),
        ("func @f(i32, i8) export {\nblock0(p: i32, x: i8):\n  atomic_store seqcst x, p\n  return\n}\n", &[0x00, 0x20, 0x00, 0x20, 0x01, 0x3A, 0x00, 0x00, 0x0B]),
        ("func @f() export {\nblock0:\n  fence seqcst\n  return\n}\n", &[0x00, 0x0B]),
        (
            "func @f(i32, i32) -> i32 export {\nblock0(p: i32, x: i32):\n  v = atomic_rmw.i32 add seqcst p, x\n  return v\n}\n",
            // old = load p; x = old + x; store x, p; old
            &[0x01, 0x01, 0x7F, 0x20, 0x00, 0x28, 0x02, 0x00, 0x22, 0x02, 0x20, 0x01, 0x6A, 0x21, 0x01, 0x20, 0x00, 0x20, 0x01, 0x36, 0x02, 0x00, 0x20, 0x02, 0x0B],
        ),
        (
            "data @t local tls align 4 = \"\\2a\\00\\00\\00\"\nfunc @f() -> i32 export {\nblock0:\n  p = tls_addr @t\n  return p\n}\n",
            &[0x00, 0x41, 0x80, 0x80, 0x80, 0x80, 0x00, 0x0B],
        ),
    ];
    for (ir, want) in cases {
        let cf = lowered_with("", ir).unwrap();
        assert_eq!(cf.code, want, "{ir}");
        assert!(features_used(&cf).is_empty(), "{ir}");
        assert!(!cf.code.contains(&0xFE), "{ir}");
    }
    // Compare-exchange and the read-modify-writes without an instruction:
    // load, compare or compute, store. No loop, no `0xFE`.
    for ir in [
        "func @f(i32, i32, i32) -> i32 export {\nblock0(p: i32, e: i32, r: i32):\n  v = atomic_cas.i32 seqcst p, e, r\n  return v\n}\n",
        "func @f(i32, i32) -> i32 export {\nblock0(p: i32, x: i32):\n  v = atomic_rmw.i32 nand seqcst p, x\n  return v\n}\n",
        "func @f(i32, i16) -> i16 export {\nblock0(p: i32, x: i16):\n  v = atomic_rmw.i16 smax seqcst p, x\n  return v\n}\n",
        "func @f(i32, i64) -> i64 export {\nblock0(p: i32, x: i64):\n  v = atomic_rmw.i64 umin seqcst p, x\n  return v\n}\n",
    ] {
        let cf = lowered_with("", ir).unwrap();
        assert!(features_used(&cf).is_empty(), "{ir}");
        assert!(!cf.code.contains(&0xFE) && !contains(&cf.code, &[0x03, 0x40]), "{ir}: {:02x?}", cf.code);
    }
    // The thread-local's relocation is the plain data address.
    let tls = lowered_with("", "data @t local tls align 4 = \"\\2a\\00\\00\\00\"\nfunc @f() -> i32 export {\nblock0:\n  p = tls_addr @t\n  return p\n}\n").unwrap();
    assert_eq!(tls.relocs.len(), 1);
    assert_eq!(tls.relocs[0].kind, forge_codegen::RelocKind::WasmMemoryAddrSleb);
}

const TLS_MODULE: &str = r#"
data @counter export tls align 4 = "\2a\00\00\00"
data @scratch local tls align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00"
data @shared export data align 4 = "\01\00\00\00"
data @quiet local bss align 4 zero 4
data @elsewhere import tls align 4 = ""

func @counter_addr() -> i32 export {
block0:
  p = tls_addr @counter
  return p
}

func @scratch_high() -> i64 export {
block0:
  p = tls_addr @scratch
  v = load.i64 p+8
  return v
}

func @elsewhere_addr() -> i32 export {
block0:
  p = tls_addr @elsewhere
  return p
}

func @shared_addr() -> i32 export {
block0:
  p = symbol_addr @shared
  q = symbol_addr @quiet
  r = iadd p, q
  return r
}
"#;

#[test]
fn thread_locals_go_through_tls_base_with_atomics() {
    use forge_codegen::{RelocKind, RelocTarget};
    let m = forge_ir::parse::parse_module(&format!("ptr32\nwasm_atomics\n{TLS_MODULE}")).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let body = |name: &str| crate::lower::compile_function(&m.decls, m.body(m.decls.func_by_name(name).unwrap()).unwrap()).unwrap();

    // `global.get __tls_base; i32.const <offset>; i32.add`, the two
    // immediates padded to five bytes for the linker.
    let addr = body("counter_addr");
    assert_eq!(addr.code, [0x00, 0x23, 0x80, 0x80, 0x80, 0x80, 0x00, 0x41, 0x80, 0x80, 0x80, 0x80, 0x00, 0x6A, 0x0B]);
    let counter = m.decls.data_by_name("counter").unwrap();
    assert_eq!(addr.relocs.len(), 2);
    assert_eq!((addr.relocs[0].offset, addr.relocs[0].kind, addr.relocs[0].target), (2, RelocKind::WasmGlobalIndexLeb, RelocTarget::WasmTlsBase));
    assert_eq!(
        (addr.relocs[1].offset, addr.relocs[1].kind, addr.relocs[1].target, addr.relocs[1].addend),
        (8, RelocKind::WasmMemoryAddrTlsSleb, RelocTarget::Data(counter), 0)
    );
    // The object does not use an instruction of the threads proposal here:
    // the module's feature alone makes the thread-local one.
    assert!(features_used(&addr).is_empty());
    // An access at an offset: the offset is the relocation's addend.
    let high = body("scratch_high");
    let tls: Vec<_> = high.relocs.iter().filter(|r| r.kind == RelocKind::WasmMemoryAddrTlsSleb).collect();
    assert_eq!(tls.len(), 1);
    assert_eq!((tls[0].target, tls[0].addend), (RelocTarget::Data(m.decls.data_by_name("scratch").unwrap()), 8));
    assert!(high.relocs.iter().any(|r| r.target == RelocTarget::WasmTlsBase));
    // Plain data keeps its address.
    let shared = body("shared_addr");
    assert!(shared.relocs.iter().all(|r| r.kind == RelocKind::WasmMemoryAddrSleb));

    let obj = compile_wasm_module(&m);
    let parsed = validate_wasm_object(&obj);
    let (syms, segs) = linking_symbols_and_segments(&obj);
    // Segments: `.tdata.` / `.tbss.` with `WASM_SEG_FLAG_TLS`, the rest as before.
    assert_eq!(
        segs,
        [
            (".tdata.counter".to_string(), 2, 2),
            (".tbss.scratch".to_string(), 3, 2),
            (".data.shared".to_string(), 2, 0),
            (".bss.quiet".to_string(), 2, 0),
        ]
    );
    // Data symbols: `WASM_SYM_TLS` (0x100) on the thread-locals, defined
    // or not (`UNDEFINED` is 0x10, `BINDING_LOCAL` 0x02).
    let data: Vec<(&str, u32)> = syms.iter().filter_map(|s| if let LinkSym::Data(n, f) = s { Some((n.as_str(), *f)) } else { None }).collect();
    assert_eq!(data, [("counter", 0x100), ("scratch", 0x102), ("shared", 0), ("quiet", 0x02), ("elsewhere", 0x110)]);
    // The segments are active and their bytes are in the Data section,
    // the zeros of `.tbss.` included: `wasm-ld` makes them passive.
    assert!(contains(&obj, &[0x00, 0x41, 0x00, 0x0B, 0x04, 0x2A, 0x00, 0x00, 0x00]));
    assert!(contains(&obj, &[0x00, 0x41, 0x08, 0x0B, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
    // `env.__tls_base`: an imported mutable `i32` global, the only one
    // here (no function has a shadow stack frame).
    let imports = object_imports(&obj);
    assert_eq!(imports.iter().filter(|(_, n, _)| n == "__tls_base").collect::<Vec<_>>(), [&("env".to_string(), "__tls_base".to_string(), "global 0x7f mut".to_string())]);
    assert!(imports.iter().all(|(_, n, _)| n != "__stack_pointer"));
    // The memory import is unchanged: not shared in the object.
    assert!(imports.contains(&("env".to_string(), "__linear_memory".to_string(), "memory flags 0x00 min 0 max None".to_string())));
    let globals: Vec<_> = syms.iter().filter(|s| matches!(s, LinkSym::Global(..))).collect();
    assert_eq!(globals, [&LinkSym::Global(0x10, 0)]);
    // Relocations: `R_WASM_GLOBAL_INDEX_LEB` (7) against that global and
    // `R_WASM_MEMORY_ADDR_TLS_SLEB` (21) against each thread-local, with
    // its addend; `R_WASM_MEMORY_ADDR_SLEB` (4) for the plain data.
    let relocs = code_reloc_addends(&obj);
    let sym_at = |index: u32| &syms[index as usize];
    let tls: Vec<(&LinkSym, i32)> = relocs.iter().filter(|r| r.0 == 21).map(|r| (sym_at(r.1), r.2.unwrap())).collect();
    assert_eq!(
        tls,
        [
            (&LinkSym::Data("counter".into(), 0x100), 0),
            (&LinkSym::Data("scratch".into(), 0x102), 8),
            (&LinkSym::Data("elsewhere".into(), 0x110), 0),
        ]
    );
    let bases: Vec<&LinkSym> = relocs.iter().filter(|r| r.0 == 7).map(|r| sym_at(r.1)).collect();
    assert_eq!(bases, [&LinkSym::Global(0x10, 0); 3]);
    let plain: Vec<&LinkSym> = relocs.iter().filter(|r| r.0 == 4).map(|r| sym_at(r.1)).collect();
    assert_eq!(plain, [&LinkSym::Data("shared".into(), 0), &LinkSym::Data("quiet".into(), 0x02)]);
    assert_eq!(parsed.code_relocs.iter().filter(|r| r.0 == 21).count(), 3);
    // Thread-safe: `+atomics`, and no ban on shared memory.
    assert!(parsed.features.contains(&"+atomics".to_string()), "{:?}", parsed.features);
    assert!(parsed.features.iter().all(|f| f != "-shared-mem" && f != "-atomics"), "{:?}", parsed.features);
}

#[test]
fn tls_base_follows_the_stack_pointer_in_the_imports() {
    // A function with a shadow stack frame and a thread-local: two
    // imported globals, `__stack_pointer` first.
    let ir = r#"ptr32
wasm_atomics
data @t local tls align 4 = "\07\00\00\00"
decl @sink(i32) import
func @f() -> i32 export {
  ss0 = slot 16 align 4
block0:
  s = stack_addr ss0
  call @sink(s)
  p = tls_addr @t
  v = load.i32 p
  return v
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    let obj = compile_wasm_module(&m);
    validate_wasm_object(&obj);
    let globals: Vec<(String, String)> =
        object_imports(&obj).into_iter().filter(|(_, _, what)| what.starts_with("global")).map(|(_, name, what)| (name, what)).collect();
    assert_eq!(globals, [("__stack_pointer".to_string(), "global 0x7f mut".to_string()), ("__tls_base".to_string(), "global 0x7f mut".to_string())]);
    let (syms, _) = linking_symbols_and_segments(&obj);
    let global_syms: Vec<_> = syms.iter().filter(|s| matches!(s, LinkSym::Global(..))).cloned().collect();
    assert_eq!(global_syms, [LinkSym::Global(0x10, 0), LinkSym::Global(0x10, 1)]);
    // Each `global.get` / `global.set` names its own global.
    let relocs = code_reloc_addends(&obj);
    let named: Vec<&LinkSym> = relocs.iter().filter(|r| r.0 == 7).map(|r| &syms[r.1 as usize]).collect();
    assert!(named.contains(&&LinkSym::Global(0x10, 0)) && named.contains(&&LinkSym::Global(0x10, 1)), "{named:?}");
    assert_eq!(named.iter().filter(|s| ***s == LinkSym::Global(0x10, 1)).count(), 1);
    // The index written in the code is the global's: `global.get 1` for
    // `__tls_base`, padded.
    assert!(contains(&obj, &[0x23, 0x81, 0x80, 0x80, 0x80, 0x00, 0x41]));
}

#[test]
fn without_atomics_thread_locals_are_plain_data() {
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{TLS_MODULE}")).unwrap();
    let obj = compile_wasm_module(&m);
    let parsed = validate_wasm_object(&obj);
    let (syms, segs) = linking_symbols_and_segments(&obj);
    assert_eq!(
        segs,
        [
            (".data.counter".to_string(), 2, 0),
            (".data.scratch".to_string(), 3, 0),
            (".data.shared".to_string(), 2, 0),
            (".bss.quiet".to_string(), 2, 0),
        ]
    );
    let data: Vec<(&str, u32)> = syms.iter().filter_map(|s| if let LinkSym::Data(n, f) = s { Some((n.as_str(), *f)) } else { None }).collect();
    assert_eq!(data, [("counter", 0), ("scratch", 0x02), ("shared", 0), ("quiet", 0x02), ("elsewhere", 0x10)]);
    assert!(syms.iter().all(|s| !matches!(s, LinkSym::Global(..))));
    assert!(object_imports(&obj).iter().all(|(_, name, _)| name != "__tls_base"));
    assert!(parsed.code_relocs.iter().all(|r| r.0 != 21 && r.0 != 7), "{:?}", parsed.code_relocs);
    assert_eq!(parsed.features[0], "-shared-mem");
    assert!(parsed.features.iter().all(|f| f != "+atomics"));
}

#[test]
fn an_atomics_module_declares_the_feature_whatever_its_code_holds() {
    use forge_ir::WasmFeatures;
    const BASE: [&str; 6] =
        ["+bulk-memory", "+call-indirect-overlong", "+mutable-globals", "+nontrapping-fptoint", "+reference-types", "+sign-ext"];
    let with_atomics: Vec<String> = BASE.iter().chain(&["+atomics"]).map(|f| f.to_string()).collect();
    let without: Vec<String> = ["-shared-mem"].iter().chain(&BASE).map(|f| f.to_string()).collect();
    // No atomic instruction anywhere, only data, or nothing at all: the
    // object of an `atomics` module still declares `+atomics` and never
    // `-shared-mem` (`wasm-ld --shared-memory` refuses one such object).
    for body in [
        "func @id(i32) -> i32 export {\nblock0(x: i32):\n  return x\n}\n",
        "func @sum(i32, i32) -> i32 export {\nblock0(p: i32, n: i32):\n  v = load.i32 p\n  r = iadd v, n\n  store r, p\n  return r\n}\n",
        "data @table export rodata align 4 = \"\\01\\00\\00\\00\"\n",
        "",
    ] {
        let m = forge_ir::parse::parse_module(&format!("ptr32\nwasm_atomics\n{body}")).unwrap();
        // Nothing the functions report: the module decides.
        let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
        let backend = isa(triple.clone());
        let mut ctx = CodegenContext::new();
        let compiled: Vec<_> = m.defined_funcs().map(|(id, f)| (id, backend.compile_function(&m.decls, f, &mut ctx).unwrap())).collect();
        assert!(compiled.iter().all(|(_, cf)| features_used(cf).is_empty() && !cf.code.contains(&0xFE)), "{body}");
        let features = validate_wasm_object(&object::write(&triple, &m.decls, &compiled, None).unwrap()).features;
        assert_eq!(features, with_atomics, "{body}");

        // The same module without the feature: `-shared-mem`, no `+atomics`.
        let plain = forge_ir::parse::parse_module(&format!("ptr32\n{body}")).unwrap();
        assert_eq!(validate_wasm_object(&compile_wasm_module(&plain)).features, without, "{body}");
    }
    // With other features: in the order of `WasmFeatures::ALL`.
    let m = forge_ir::parse::parse_module("ptr32\nwasm_simd\nwasm_atomics\nfunc @v(i32) -> v128 export {\nblock0(p: i32):\n  v = load.v128 p\n  return v\n}\n").unwrap();
    assert_eq!(m.decls.wasm_features, WasmFeatures::SIMD128 | WasmFeatures::ATOMICS);
    let features = validate_wasm_object(&compile_wasm_module(&m)).features;
    assert_eq!(features[BASE.len()..], ["+simd128", "+atomics"]);
    assert!(features.iter().all(|f| f != "-shared-mem"));
}

#[test]
fn wait_and_notify_pseudo_ops_are_the_instructions() {
    use forge_ir::WasmFeatures;
    const DECLS: &str = "decl @__forge_wasm_memory_atomic_wait32(i32, i32, i64) -> i32 import\n\
                         decl @__forge_wasm_memory_atomic_wait64(i32, i64, i64) -> i32 import\n\
                         decl @__forge_wasm_memory_atomic_notify(i32, i32) -> i32 import\n";
    let cases: [(&str, &[u8]); 3] = [
        (
            "func @f(i32, i32, i64) -> i32 export {\nblock0(p: i32, e: i32, t: i64):\n  r = call @__forge_wasm_memory_atomic_wait32(p, e, t)\n  return r\n}\n",
            &[0x00, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0xFE, 0x01, 0x02, 0x00, 0x0B],
        ),
        (
            "func @f(i32, i64, i64) -> i32 export {\nblock0(p: i32, e: i64, t: i64):\n  r = call @__forge_wasm_memory_atomic_wait64(p, e, t)\n  return r\n}\n",
            &[0x00, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0xFE, 0x02, 0x03, 0x00, 0x0B],
        ),
        (
            "func @f(i32, i32) -> i32 export {\nblock0(p: i32, n: i32):\n  r = call @__forge_wasm_memory_atomic_notify(p, n)\n  return r\n}\n",
            &[0x00, 0x20, 0x00, 0x20, 0x01, 0xFE, 0x00, 0x02, 0x00, 0x0B],
        ),
    ];
    for (ir, want) in cases {
        let cf = lowered_with(&format!("wasm_atomics\n{DECLS}"), ir).unwrap();
        assert_eq!(cf.code, want, "{ir}");
        // The instruction, not a call of an import.
        assert!(cf.relocs.is_empty(), "{ir}");
        assert_eq!(features_used(&cf), WasmFeatures::ATOMICS);
        // Without the feature the object would be half thread-safe: refused.
        match lowered_with(DECLS, ir) {
            Err(forge_codegen::CodegenError::Unsupported(why)) => assert!(why.contains("`atomics`"), "{why}"),
            other => panic!("{ir}: {other:?}"),
        }
    }
    // The object imports none of them.
    let m = forge_ir::parse::parse_module(&format!("ptr32\nwasm_atomics\n{DECLS}{}", cases[0].0)).unwrap();
    let obj = compile_wasm_module(&m);
    assert!(object_imports(&obj).iter().all(|(_, name, _)| !name.starts_with("__forge_wasm")));
    // A declaration with another signature is not lowered blindly.
    let bad = "decl @__forge_wasm_memory_atomic_notify(i32, i64) -> i32 import\n\
               func @f(i32, i64) -> i32 export {\nblock0(p: i32, n: i64):\n  r = call @__forge_wasm_memory_atomic_notify(p, n)\n  return r\n}\n";
    assert!(matches!(lowered_with("wasm_atomics\n", bad), Err(forge_codegen::CodegenError::Invalid(_))));
}

#[test]
fn data_cannot_hold_the_address_of_a_thread_local_with_atomics() {
    let ir = "data @t local tls align 4 = \"\\00\\00\\00\\00\"\n\
              data @holder export data align 4 = \"\\00\\00\\00\\00\" reloc 0 @t\n";
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let threaded = forge_ir::parse::parse_module(&format!("ptr32\nwasm_atomics\n{ir}")).unwrap();
    let err = object::write(&triple, &threaded.decls, &[], None).unwrap_err();
    assert!(err.contains("thread-local `t`") && err.contains("holder"), "{err}");
    // One thread: the thread-local is plain data with a plain address.
    let plain = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
    let obj = object::write(&triple, &plain.decls, &[], None).unwrap();
    assert_eq!(validate_wasm_object(&obj).data_relocs.len(), 1);
}

/// Links `ir`, compiled with the `atomics` feature, for a shared memory
/// (`wasm-ld --shared-memory --import-memory`) and runs `js` in `node`,
/// when both tools are installed.
///
/// `js` is the body of an async function with: `mod` (the module), `memory`
/// (the shared `WebAssembly.Memory`), `view` (a `DataView` of it), `e` (the
/// exports of an instance on the main thread) and `spawn(body, data)`,
/// which runs the function body `body` (its parameters: `e`, the exports
/// of its own instance, `view`, `memory`, `data`) on a new thread, an
/// instance with its own thread-local block, and resolves to what it
/// returns.
fn run_threads_in_node(name: &str, ir: &str, js: &str) {
    use std::process::Command;

    let m = forge_ir::parse::parse_module(&format!("ptr32\nwasm_atomics\n{ir}")).unwrap();
    let obj = compile_wasm_module(&m);
    let parsed = validate_wasm_object(&obj);
    assert!(parsed.features.contains(&"+atomics".to_string()) && !parsed.features.contains(&"-shared-mem".to_string()));
    let Some(lld) = runtime_linker() else { return };
    let tmp = std::env::temp_dir().join(format!("forge-wasm-{name}-{}", std::process::id()));
    std::fs::create_dir(&tmp).unwrap();
    let obj_path = tmp.join("module.o");
    let wasm_path = tmp.join("module.wasm");
    std::fs::write(&obj_path, obj).unwrap();
    let link = Command::new(lld)
        .args(["-flavor", "wasm", "--no-entry", "--export-all", "--shared-memory", "--import-memory"])
        .args(["--initial-memory=1048576", "--max-memory=2097152"])
        .args(["--export=__wasm_init_tls", "--export=__tls_size", "--export=__tls_align", "--export=__tls_base", "--export=__heap_base"])
        .arg(&obj_path)
        .arg("-o")
        .arg(&wasm_path)
        .output()
        .unwrap();
    if !link.status.success() {
        std::fs::remove_dir_all(&tmp).unwrap();
        panic!("rust-lld --shared-memory failed: {}", String::from_utf8_lossy(&link.stderr));
    }
    let js = format!(
        r#"const assert = require("node:assert/strict");
        const {{ Worker }} = require("node:worker_threads");
        const mod = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
        // The module imports a shared memory: an unshared one is refused.
        assert.throws(() => new WebAssembly.Instance(mod, {{ env: {{ memory: new WebAssembly.Memory({{ initial: 16, maximum: 32 }}) }} }}), WebAssembly.LinkError);
        const memory = new WebAssembly.Memory({{ initial: 16, maximum: 32, shared: true }});
        const view = new DataView(memory.buffer);
        const e = new WebAssembly.Instance(mod, {{ env: {{ memory }} }}).exports;
        // Thread-local blocks above the heap base, one per thread.
        const tlsStep = (e.__tls_size.value + e.__tls_align.value + 63) & ~63;
        const tlsArea = (e.__heap_base.value + 63) & ~63;
        let threads = 0;
        const WORKER = `
            const {{ workerData, parentPort }} = require("node:worker_threads");
            const {{ mod, memory, tls, body, data }} = workerData;
            const e = new WebAssembly.Instance(mod, {{ env: {{ memory }} }}).exports;
            e.__wasm_init_tls(tls);
            const run = new Function("e", "view", "memory", "data", body);
            parentPort.postMessage(run(e, new DataView(memory.buffer), memory, data));
        `;
        const spawn = (body, data) => new Promise((resolve, reject) => {{
            const tls = tlsArea + tlsStep * threads++;
            const w = new Worker(WORKER, {{ eval: true, workerData: {{ mod, memory, tls, body, data }} }});
            w.once("message", resolve);
            w.once("error", reject);
        }});
        // Shared cells well above the thread-local blocks.
        const cells = tlsArea + 65536;
        (async () => {{
            {js}
        }})().then(() => process.exit(0), err => {{ console.error(err); process.exit(1); }});"#
    );
    let run = Command::new("node").args(["-e", &js]).arg(&wasm_path).output().unwrap();
    std::fs::remove_dir_all(&tmp).unwrap();
    assert!(run.status.success(), "node failed: {}{}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
}

/// One exported function per atomic operation and width. A narrow operand
/// is an `i32` parameter truncated (its high bits arrive dirty) and a
/// narrow result is widened to `i32`.
fn atomic_ops_ir() -> String {
    let mut ir = String::new();
    for ty in ["i8", "i16", "i32", "i64"] {
        let abi = if ty == "i64" { "i64" } else { "i32" };
        let narrow = matches!(ty, "i8" | "i16");
        let arg = |raw: &str, name: &str| if narrow { format!("  {name} = trunc.{ty} {raw}\n") } else { String::new() };
        let val = |raw: &'static str, name: &'static str| if narrow { name } else { raw };
        let ret = if narrow { "  w = uext.i32 v\n  return w\n" } else { "  return v\n" };
        ir.push_str(&format!("func @load_{ty}(i32) -> {abi} export {{\nblock0(p: i32):\n  v = atomic_load.{ty} seqcst p\n{ret}}}\n"));
        ir.push_str(&format!(
            "func @store_{ty}(i32, {abi}) export {{\nblock0(p: i32, a: {abi}):\n{}  atomic_store seqcst {}, p\n  return\n}}\n",
            arg("a", "x"),
            val("a", "x")
        ));
        for rmw in ["xchg", "add", "sub", "and", "nand", "or", "xor", "smin", "smax", "umin", "umax"] {
            ir.push_str(&format!(
                "func @{rmw}_{ty}(i32, {abi}) -> {abi} export {{\nblock0(p: i32, a: {abi}):\n{}  v = atomic_rmw.{ty} {rmw} seqcst p, {}\n{ret}}}\n",
                arg("a", "x"),
                val("a", "x")
            ));
        }
        ir.push_str(&format!(
            "func @cas_{ty}(i32, {abi}, {abi}) -> {abi} export {{\nblock0(p: i32, a: {abi}, b: {abi}):\n{}{}  v = atomic_cas.{ty} seqcst p, {}, {}\n{ret}}}\n",
            arg("a", "x"),
            arg("b", "y"),
            val("a", "x"),
            val("b", "y")
        ));
    }
    ir.push_str("func @fence() export {\nblock0:\n  fence seqcst\n  return\n}\n");
    ir
}

const WAIT_NOTIFY_IR: &str = r#"
decl @__forge_wasm_memory_atomic_wait32(i32, i32, i64) -> i32 import
decl @__forge_wasm_memory_atomic_wait64(i32, i64, i64) -> i32 import
decl @__forge_wasm_memory_atomic_notify(i32, i32) -> i32 import
func @wait32(i32, i32, i64) -> i32 export {
block0(p: i32, e: i32, t: i64):
  r = call @__forge_wasm_memory_atomic_wait32(p, e, t)
  return r
}
func @wait64(i32, i64, i64) -> i32 export {
block0(p: i32, e: i64, t: i64):
  r = call @__forge_wasm_memory_atomic_wait64(p, e, t)
  return r
}
func @notify(i32, i32) -> i32 export {
block0(p: i32, n: i32):
  r = call @__forge_wasm_memory_atomic_notify(p, n)
  return r
}
"#;

#[test]
fn runtime_shared_memory_atomics_compute_what_the_ir_says() {
    let ir = format!("{}{WAIT_NOTIFY_IR}", atomic_ops_ir());
    run_threads_in_node(
        "atomic-ops",
        &ir,
        r#"
        const P = cells;
        const GUARD = 0xA5C3_5A3C_96E1_1E69n;
        const model = {
            xchg: (o, v) => v, add: (o, v) => o + v, sub: (o, v) => o - v, and: (o, v) => o & v, nand: (o, v) => ~(o & v),
            or: (o, v) => o | v, xor: (o, v) => o ^ v,
        };
        for (const bits of [8, 16, 32, 64]) {
            const ty = `i${bits}`;
            const mask = (1n << BigInt(bits)) - 1n;
            const u = x => BigInt.asUintN(bits, BigInt(x));
            const s = x => BigInt.asIntN(bits, BigInt(x));
            const sign = 1n << BigInt(bits - 1);
            const values = [0n, 1n, 2n, mask, mask - 1n, sign, sign - 1n, sign + 1n, 0x5Bn & mask, 0xC3A5_96E1_0F1E_2D3Cn & mask];
            // A narrow operand arrives with dirty high bits; a 32-bit one as
            // a signed number; a 64-bit one as a BigInt.
            const arg = x => bits === 64 ? s(x) : bits === 32 ? Number(s(x)) : Number(BigInt.asIntN(32, x | (0x5A5A_0000n & ~mask) | 0x8000_0000n));
            // The cell holds `o` and the bytes around it a guard no access
            // of this width may touch.
            const set = o => view.setBigUint64(P, (GUARD & ~mask) | o, true);
            const get = () => view.getBigUint64(P, true);
            const check = (what, got, want, cell) => {
                assert.equal(u(got), want, `${what}: result`);
                assert.equal(get(), (GUARD & ~mask) | cell, `${what}: memory`);
            };
            for (const o of values) {
                set(o);
                check(`load_${ty}(${o})`, e[`load_${ty}`](P), o, o);
                for (const v of values) {
                    set(o);
                    e[`store_${ty}`](P, arg(v));
                    assert.equal(get(), (GUARD & ~mask) | v, `store_${ty}(${v})`);
                    for (const [op, f] of Object.entries(model)) {
                        set(o);
                        check(`${op}_${ty}(${o}, ${v})`, e[`${op}_${ty}`](P, arg(v)), o, u(f(o, v)));
                    }
                    const minmax = {
                        smin: s(o) < s(v) ? o : v, smax: s(o) > s(v) ? o : v,
                        umin: o < v ? o : v, umax: o > v ? o : v,
                    };
                    for (const [op, want] of Object.entries(minmax)) {
                        set(o);
                        check(`${op}_${ty}(${o}, ${v})`, e[`${op}_${ty}`](P, arg(v)), o, want);
                    }
                    // Compare-exchange: stores only when the cell holds the
                    // expected value, and returns what it held either way.
                    for (const r of [0n, mask, 0x77n & mask]) {
                        set(o);
                        check(`cas_${ty}(${o}, ${v}, ${r})`, e[`cas_${ty}`](P, arg(v), arg(r)), o, o === v ? r : o);
                    }
                }
            }
        }
        e.fence();
        // An unaligned atomic access traps (a plain one would not).
        assert.throws(() => e.load_i32(P + 1), WebAssembly.RuntimeError);
        assert.throws(() => e.add_i64(P + 4, 1n), WebAssembly.RuntimeError);
        assert.throws(() => e.cas_i16(P + 1, 0, 0), WebAssembly.RuntimeError);
        e.load_i8(P + 3);

        // wait / notify on one thread: nobody to wake, a value that is not
        // the expected one, a timeout.
        const answers = await spawn(`
            const P = data;
            view.setBigUint64(P, 0n, true);
            const out = [e.notify(P, 1), e.wait32(P, 1, -1n), e.wait64(P, 1n, -1n)];
            const before = Date.now();
            out.push(e.wait32(P, 0, 30_000_000n), e.wait64(P, 0n, 30_000_000n));
            out.push(Date.now() - before >= 50);
            return out;
        `, P + 64);
        assert.deepEqual(answers, [0, 1, 1, 2, 2, true]);
        "#,
    );
}

#[test]
fn runtime_threads_contend_on_atomics_wake_each_other_and_keep_their_thread_locals() {
    let ir = format!(
        r#"{WAIT_NOTIFY_IR}
data @hits export tls align 4 = "\2a\00\00\00"
data @mine local tls align 8 = "\00\00\00\00\00\00\00\00"
data @everyone export data align 4 = "\00\00\00\00"

func @bump(i32, i32) export {{
block0(p: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  one = iconst.i32 1
  old = atomic_rmw.i32 add seqcst p, one
  t = tls_addr @hits
  h = load.i32 t
  h2 = iadd h, one
  store h2, t
  i2 = iadd i, one
  jump block1(i2)
block3:
  return
}}

func @bump_cas(i32, i32) export {{
block0(p: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block4, block2
block2:
  old = atomic_load.i32 seqcst p
  one = iconst.i32 1
  new = iadd old, one
  seen = atomic_cas.i32 seqcst p, old, new
  ok = icmp eq seen, old
  brif ok, block3, block2
block3:
  k = iconst.i32 1
  i2 = iadd i, k
  jump block1(i2)
block4:
  return
}}

func @bump64(i32, i32) export {{
block0(p: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  both = iconst.i64 4294967297
  old = atomic_rmw.i64 add seqcst p, both
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  return
}}

func @flip(i32, i32) export {{
block0(p: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  ones = iconst.i8 -1
  old = atomic_rmw.i8 nand seqcst p, ones
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  return
}}

func @raise(i32, i32, i32) export {{
block0(p: i32, from: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  v = iadd from, i
  old = atomic_rmw.i32 umax seqcst p, v
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  return
}}

func @lower(i32, i32, i32) export {{
block0(p: i32, from: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  w = isub from, i
  v = trunc.i16 w
  old = atomic_rmw.i16 smin seqcst p, v
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  return
}}

func @hits_now() -> i32 export {{
block0:
  t = tls_addr @hits
  h = load.i32 t
  return h
}}

func @hits_addr() -> i32 export {{
block0:
  t = tls_addr @hits
  return t
}}

func @mine_swap(i64) -> i64 export {{
block0(v: i64):
  t = tls_addr @mine
  old = load.i64 t
  store v, t
  return old
}}

func @everyone_addr() -> i32 export {{
block0:
  p = symbol_addr @everyone
  return p
}}
"#
    );
    run_threads_in_node(
        "threads",
        &ir,
        r#"
        // The linker's view of the thread-local block: an `i32` and an
        // `i64`, as LLVM's object gives for the same statics.
        assert.equal(e.__tls_size.value, 16);
        assert.equal(e.__tls_align.value, 8);
        const THREADS = 4, N = 100_000;
        const [A, B, C, D, E, F, W] = [0, 8, 16, 24, 32, 40, 48].map(o => cells + o);
        view.setInt16(F, 0x7FFF, true);
        const results = await Promise.all(Array.from({ length: THREADS }, (_, t) => spawn(`
            const { t, N, A, B, C, D, E, F } = data;
            const out = { t, before: e.hits_now(), at: e.hits_addr(), first: e.mine_swap(BigInt(t) + 1000n) };
            e.bump(A, N);
            e.bump_cas(B, N);
            e.bump64(C, N);
            e.flip(D, N);
            e.raise(E, 1000 * t, N);
            e.lower(F, -100 * t, 1000);
            out.after = e.hits_now();
            out.mine = e.mine_swap(0n);
            out.shared = e.everyone_addr();
            return out;
        `, { t, N, A, B, C, D, E, F })));
        // Contention: every increment counted, on each width.
        assert.equal(view.getUint32(A, true), THREADS * N);
        assert.equal(view.getUint32(B, true), THREADS * N);
        assert.equal(view.getBigUint64(C, true), BigInt(THREADS * N) * 4294967297n);
        // An even number of toggles in all.
        assert.equal(view.getUint8(D), 0);
        assert.equal(view.getUint32(E, true), 1000 * (THREADS - 1) + N - 1);
        assert.equal(view.getInt16(F, true), -100 * (THREADS - 1) - 999);
        // Thread-locals: each thread starts from the initial values and
        // only ever sees its own writes, at its own address.
        for (const r of results) {
            assert.equal(r.before, 42, `thread ${r.t}`);
            assert.equal(r.after, 42 + N, `thread ${r.t}`);
            assert.equal(r.first, 0n, `thread ${r.t}`);
            assert.equal(r.mine, BigInt(r.t) + 1000n, `thread ${r.t}`);
        }
        assert.equal(new Set(results.map(r => r.at)).size, THREADS);
        // Plain data is the same for everyone.
        assert.equal(new Set(results.map(r => r.shared)).size, 1);

        // wait / notify between threads: three threads sleep on a cell that
        // stays 0, and are woken (0), not timed out (2) nor refused (1).
        const sleepers = Array.from({ length: 3 }, () => spawn(`return e.wait32(data, 0, -1n);`, W));
        let woken = 0;
        while (woken < 3) {
            woken += e.notify(W, 3);
            await new Promise(resolve => setTimeout(resolve, 5));
        }
        assert.deepEqual(await Promise.all(sleepers), [0, 0, 0]);
        assert.equal(woken, 3);
        assert.equal(e.notify(W, 3), 0);
        "#,
    );
}

// ------------------------------------------------------------------ tail calls

/// What the calls of a compiled function are, by the opcode before each
/// relocated index: `(call, return_call, call_indirect, return_call_indirect)`.
fn call_ops(cf: &forge_codegen::CompiledFunction) -> (usize, usize, usize, usize) {
    use forge_codegen::RelocKind;
    let mut n = (0, 0, 0, 0);
    for r in &cf.relocs {
        let opcode = cf.code[r.offset as usize - 1];
        match (r.kind, opcode) {
            (RelocKind::WasmFunctionIndexLeb, 0x10) => n.0 += 1,
            (RelocKind::WasmFunctionIndexLeb, 0x12) => n.1 += 1,
            (RelocKind::WasmTypeIndexLeb, 0x11) => n.2 += 1,
            (RelocKind::WasmTypeIndexLeb, 0x13) => n.3 += 1,
            (RelocKind::WasmFunctionIndexLeb | RelocKind::WasmTypeIndexLeb, other) => panic!("index after opcode {other:#04x}"),
            _ => {}
        }
    }
    n
}

fn uses_tail_call(cf: &forge_codegen::CompiledFunction) -> bool {
    let forge_codegen::UnwindInfo::Wasm { features_used, .. } = cf.unwind else { panic!("not a wasm function") };
    features_used & forge_ir::WasmFeatures::TAIL_CALL.bits() != 0
}

fn uses_stack_pointer(cf: &forge_codegen::CompiledFunction) -> bool {
    let forge_codegen::UnwindInfo::Wasm { uses_stack_pointer, .. } = cf.unwind else { panic!("not a wasm function") };
    uses_stack_pointer
}

/// The function `name` of `ir`, compiled with (`tail`) or without the
/// module's `tail-call` feature.
fn tail_compiled(ir: &str, name: &str, tail: bool) -> Result<forge_codegen::CompiledFunction, forge_codegen::CodegenError> {
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{}{ir}", if tail { "wasm_tail_call\n" } else { "" })).unwrap();
    forge_ir::verify::verify_module(&m).expect("IR verification failed");
    assert_eq!(m.decls.wasm_features.contains(forge_ir::WasmFeatures::TAIL_CALL), tail);
    crate::lower::compile_function(&m.decls, m.body(m.decls.func_by_name(name).unwrap()).unwrap())
}

/// Every row of the ABI table of `LowerCx::tail_target`, for the calls in
/// tail position that nothing marks.
const TAIL_ABI_IR: &str = r#"
decl @g(i32) -> i32 import
decl @g8(i32) -> i8 import
decl @sink(i32) import
decl @wide(i64) -> i128 import
decl @ext_pair(i32) -> i32, i64 import
decl @printf(i32, ...) -> i32 import
decl @host(i32) -> i32 import wasmimport "env" "host"
decl @__forge_wasm_memory_grow(i32) -> i32 import
func @pair(i32) -> i32, i64 local {
block0(x: i32):
  y = uext.i64 x
  return x, y
}
func @direct(i32) -> i32 export {
block0(x: i32):
  r = call @g(x)
  return r
}
func @void(i32) export {
block0(x: i32):
  call @sink(x)
  return
}
func @sret(i64) -> i128 export {
block0(x: i64):
  r = call @wide(x)
  return r
}
func @multi(i32) -> i32, i64 local {
block0(x: i32):
  a, b = call @pair(x)
  return a, b
}
func @sret_to_multi(i32) -> i32, i64 export {
block0(x: i32):
  a, b = call @pair(x)
  return a, b
}
func @multi_to_sret(i32) -> i32, i64 local {
block0(x: i32):
  a, b = call @ext_pair(x)
  return a, b
}
func @variadic(i32) -> i32 export {
block0(x: i32):
  r = call @printf(x)
  return r
}
func @swapped(i32) -> i64, i32 local {
block0(x: i32):
  a, b = call @pair(x)
  return b, a
}
func @not_returned(i32) -> i32 export {
block0(x: i32):
  r = call @g(x)
  return x
}
func @used_after(i32) -> i32 export {
block0(x: i32):
  r = call @g(x)
  one = iconst.i32 1
  s = iadd r, one
  return s
}
func @narrow(i32) -> i8 sext export {
block0(x: i32):
  r = call @g8(x)
  return r
}
func @import_by_name(i32) -> i32 export {
block0(x: i32):
  r = call @host(x)
  return r
}
func @pseudo_op(i32) -> i32 export {
block0(x: i32):
  r = call @__forge_wasm_memory_grow(x)
  return r
}
func @through_table(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
block0(f: i32, x: i32):
  r = call_indirect sig0, f(x)
  return r
}
func @through_join(i32) -> i32 export {
block0(x: i32):
  brif x, block1, block2
block1:
  a = call @g(x)
  jump block3(a)
block2:
  b = call @direct(x)
  jump block3(b)
block3(r: i32):
  return r
}
func @framed(i32) -> i32 export {
  ss0 = slot 16 align 4
block0(x: i32):
  p = stack_addr ss0
  store x, p
  r = call @g(p)
  return r
}
func @framed_wide(i64) -> i64 export {
block0(x: i64):
  w = call @wide(x)
  lo = trunc.i64 w
  r = call @g64(lo)
  return r
}
decl @g64(i64) -> i64 import
"#;

#[test]
fn calls_in_tail_position_are_return_calls_where_the_abi_allows() {
    let ops = |name: &str| {
        let cf = tail_compiled(TAIL_ABI_IR, name, true).unwrap();
        // `+tail-call` is recorded exactly when a `return_call` is emitted.
        let n = call_ops(&cf);
        assert_eq!(uses_tail_call(&cf), n.1 + n.3 != 0, "{name}");
        // Without the feature nothing changes.
        let plain = tail_compiled(TAIL_ABI_IR, name, false).unwrap();
        let p = call_ops(&plain);
        assert_eq!((p.1, p.3, uses_tail_call(&plain)), (0, 0, false), "{name}");
        assert_eq!(p.0 + p.2, n.0 + n.1 + n.2 + n.3, "{name}");
        (n, cf)
    };
    // result -> result, no result -> no result.
    assert_eq!(ops("direct").0, (0, 1, 0, 0));
    assert_eq!(ops("void").0, (0, 1, 0, 0));
    // sret -> sret: the caller's own hidden pointer is the callee's, and
    // the scratch a plain call would return into is not allocated.
    let (n, sret) = ops("sret");
    assert_eq!(n, (0, 1, 0, 0));
    assert!(!uses_stack_pointer(&sret));
    assert!(uses_stack_pointer(&tail_compiled(TAIL_ABI_IR, "sret", false).unwrap()));
    assert!(contains(&sret.code, &[0x20, 0x00, 0x20, 0x01, 0x12]), "{:02x?}", sret.code);
    // operand stack -> operand stack.
    assert_eq!(ops("multi").0, (0, 1, 0, 0));
    // sret -> operand stack: the callee's sret thunk, by its table slot.
    let (n, thunk) = ops("sret_to_multi");
    assert_eq!(n, (0, 0, 0, 1));
    assert!(thunk.relocs.iter().any(|r| r.kind == forge_codegen::RelocKind::WasmTableIndexSleb));
    // operand stack -> sret, C-variadic callee: plain calls.
    assert_eq!(ops("multi_to_sret").0, (1, 0, 0, 0));
    assert_eq!(ops("variadic").0, (1, 0, 0, 0));
    // Not the `return` of exactly the call's results.
    assert_eq!(ops("swapped").0, (1, 0, 0, 0));
    assert_eq!(ops("not_returned").0, (1, 0, 0, 0));
    assert_eq!(ops("used_after").0, (1, 0, 0, 0));
    // The caller extends its narrow result, the callee does not.
    assert_eq!(ops("narrow").0, (1, 0, 0, 0));
    // An import by its WebAssembly name and a pseudo-op are not candidates.
    assert_eq!(ops("import_by_name").0, (1, 0, 0, 0));
    assert_eq!(ops("pseudo_op").0, (0, 0, 0, 0));
    assert_eq!(ops("through_table").0, (0, 0, 0, 1));
    // The results reach the `return` through a jump to a block that only
    // returns them.
    assert_eq!(ops("through_join").0, (0, 2, 0, 0));
    // A frame (a slot, the scratch of another call): plain calls, and the
    // frame is freed after them.
    let (n, framed) = ops("framed");
    assert_eq!(n, (1, 0, 0, 0));
    assert!(uses_stack_pointer(&framed));
    assert_eq!(ops("framed_wide").0, (2, 0, 0, 0));
}

/// `become` as the frontend writes it: the marker returns the address of
/// the callee, which the call in tail position goes through.
const MUSTTAIL_IR: &str = r#"
decl @__forge_wasm_musttail(i32) -> i32 import nounwind
decl @g(i32) -> i32 import
decl @wide(i64) -> i128 import
decl @ext_pair(i32) -> i32, i64 import
decl @printf(i32, ...) -> i32 import
decl @host(i32) -> i32 import wasmimport "env" "host"
decl @__forge_wasm_memory_grow(i32) -> i32 import
func @pair(i32) -> i32, i64 local {
block0(x: i32):
  y = uext.i64 x
  return x, y
}
func @direct(i32) -> i32 export {
  sig0 = (i32) -> i32
block0(x: i32):
  a = symbol_addr @g
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(x)
  return r
}
func @framed(i32) -> i32 export {
  sig0 = (i32) -> i32
  ss0 = slot 64 align 8
block0(x: i32):
  s = stack_addr ss0
  store x, s
  y = call @g(s)
  a = symbol_addr @g
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(y)
  return r
}
func @sret(i64) -> i128 export {
  sig0 = (i64) -> i128
block0(x: i64):
  a = symbol_addr @wide
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(x)
  return r
}
func @multi(i32) -> i32, i64 local {
  sig0 = (i32) -> i32, i64
block0(x: i32):
  a = symbol_addr @pair
  p = call @__forge_wasm_musttail(a)
  u, v = call_indirect sig0, p(x)
  return u, v
}
func @sret_to_multi(i32) -> i32, i64 export {
  sig0 = (i32) -> i32, i64
block0(x: i32):
  a = symbol_addr @pair
  p = call @__forge_wasm_musttail(a)
  u, v = call_indirect sig0, p(x)
  return u, v
}
func @through_table(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
block0(f: i32, x: i32):
  p = call @__forge_wasm_musttail(f)
  r = call_indirect sig0, p(x)
  return r
}
func @loaded(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
block0(t: i32, x: i32):
  f = load.i32 t
  p = call @__forge_wasm_musttail(f)
  store x, t
  r = call_indirect sig0, p(x)
  return r
}
func @other_signature(i32) -> i32 export {
  sig0 = (i32, i32) -> i32
block0(x: i32):
  a = symbol_addr @g
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(x, x)
  return r
}
func @import_by_name(i32) -> i32 export {
  sig0 = (i32) -> i32
block0(x: i32):
  a = symbol_addr @host
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(x)
  return r
}
func @through_join(i32) -> i32 export {
  sig0 = (i32) -> i32
block0(x: i32):
  brif x, block1, block2
block1:
  a = symbol_addr @g
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(x)
  jump block3(r)
block2:
  jump block3(x)
block3(v: i32):
  return v
}
func @unread(i32) -> i32 export {
block0(x: i32):
  a = symbol_addr @g
  p = call @__forge_wasm_musttail(a)
  r = call @g(x)
  return r
}
"#;

#[test]
fn marked_tail_calls_are_guaranteed_return_calls() {
    for tail in [false, true] {
        let ops = |name: &str| {
            let cf = tail_compiled(MUSTTAIL_IR, name, tail).unwrap();
            let n = call_ops(&cf);
            assert_eq!(uses_tail_call(&cf), n.1 + n.3 != 0, "{name}");
            (n, cf)
        };
        let table_slots = |cf: &forge_codegen::CompiledFunction| {
            cf.relocs.iter().filter(|r| r.kind == forge_codegen::RelocKind::WasmTableIndexSleb).count()
        };
        // The marker is honored whatever the module's features (it is
        // only written where `tail-call` is enabled): a `return_call` of
        // the function the address names, whose address is never taken.
        let (n, direct) = ops("direct");
        assert_eq!(n, (0, 1, 0, 0));
        assert_eq!(table_slots(&direct), 0);
        // With a frame: freed (`global.set`) right before the `return_call`,
        // the arguments on the operand stack.
        let (n, framed) = ops("framed");
        assert_eq!(n, (1, 1, 0, 0));
        let at = framed.code.iter().position(|&b| b == 0x12).unwrap();
        assert_eq!(framed.code[at - 6], 0x24, "{:02x?}", framed.code);
        assert_eq!(framed.code.windows(2).filter(|w| w[1] == 0x24 && w[0] != 0x41).count(), 2, "{:02x?}", framed.code);
        // sret -> sret, operand stack -> operand stack.
        let (n, sret) = ops("sret");
        assert_eq!(n, (0, 1, 0, 0));
        assert!(!uses_stack_pointer(&sret));
        assert_eq!(ops("multi").0, (0, 1, 0, 0));
        // sret -> operand stack: the sret thunk in the callee's table slot.
        let (n, thunk) = ops("sret_to_multi");
        assert_eq!(n, (0, 0, 0, 1));
        assert_eq!(table_slots(&thunk), 1);
        // An address that names no function: `return_call_indirect`.
        assert_eq!(ops("through_table").0, (0, 0, 0, 1));
        // The address is read where the marker is, before the store.
        let (n, loaded) = ops("loaded");
        assert_eq!(n, (0, 0, 0, 1));
        let (load, store) = (loaded.code.iter().position(|&b| b == 0x28).unwrap(), loaded.code.iter().position(|&b| b == 0x36).unwrap());
        assert!(load < store, "{:02x?}", loaded.code);
        // Called with another signature than its declaration: by its address.
        let (n, other) = ops("other_signature");
        assert_eq!(n, (0, 0, 0, 1));
        assert_eq!(table_slots(&other), 1);
        // An import by its WebAssembly name is a function like another.
        assert_eq!(ops("import_by_name").0, (0, 1, 0, 0));
        assert_eq!(ops("through_join").0, (0, 1, 0, 0));
        // A marker nothing reads marks no call: the call after it is an
        // ordinary one (a tail call only with the feature).
        let (n, unread) = ops("unread");
        assert_eq!(n, if tail { (0, 1, 0, 0) } else { (1, 0, 0, 0) });
        assert_eq!(table_slots(&unread), 1);
    }
}

#[test]
fn a_marked_tail_call_that_cannot_be_one_is_an_error() {
    let refused = |body: &str, decl: &str, why: &str| {
        let ir = format!(
            "decl @__forge_wasm_musttail(i32) -> i32 import nounwind\n\
             decl @g(i32) -> i32 import\n\
             decl @ext_pair(i32) -> i32, i64 import\n\
             decl @printf(i32, ...) -> i32 import\n\
             decl @__forge_wasm_memory_grow(i32) -> i32 import\n\
             func @f{decl} {{\n{body}}}\n"
        );
        for tail in [false, true] {
            match tail_compiled(&ir, "f", tail) {
                Err(forge_codegen::CodegenError::Unsupported(e)) => {
                    assert!(e.starts_with("f: guaranteed tail call could not be honored: "), "{e}");
                    assert!(e.contains(why), "{e}");
                }
                other => panic!("{body}: {:?}", other.map(|cf| cf.code)),
            }
        }
    };
    let marked = "  a = symbol_addr @g\n  p = call @__forge_wasm_musttail(a)\n";
    // The call is not followed by the `return` of exactly its results.
    for tail in [
        "  r = call_indirect sig0, p(x)\n  one = iconst.i32 1\n  s = iadd r, one\n  return s\n",
        "  r = call_indirect sig0, p(x)\n  return x\n",
        "  r = call_indirect sig0, p(x)\n  s = call @g(r)\n  return s\n",
        "  r = call_indirect sig0, p(x)\n  jump block1(r)\nblock1(v: i32):\n  s = call @g(v)\n  return s\n",
        "  r = call_indirect sig0, p(x)\n  jump block1\nblock1:\n  return r\n",
    ] {
        refused(&format!("  sig0 = (i32) -> i32\nblock0(x: i32):\n{marked}{tail}"), "(i32) -> i32 export", "not followed by the return of its results");
    }
    // The address goes elsewhere than to its call.
    for tail in [
        "  r = call @g(p)\n  return r\n",
        "  r = call_indirect sig0, p(p)\n  return r\n",
        "  jump block1(p)\nblock1(q: i32):\n  r = call_indirect sig0, q(x)\n  return r\n",
    ] {
        refused(&format!("  sig0 = (i32) -> i32\nblock0(x: i32):\n{marked}{tail}"), "(i32) -> i32 export", "read by more than its call");
    }
    // operand stack -> sret.
    refused(
        "  sig0 = (i32) -> i32, i64\nblock0(x: i32):\n  a = symbol_addr @ext_pair\n  p = call @__forge_wasm_musttail(a)\n  u, v = call_indirect sig0, p(x)\n  return u, v\n",
        "(i32) -> i32, i64 local",
        "through a hidden pointer",
    );
    refused(
        "  sig0 = (i32) -> i32, i64\nblock0(f: i32, x: i32):\n  p = call @__forge_wasm_musttail(f)\n  u, v = call_indirect sig0, p(x)\n  return u, v\n",
        "(i32, i32) -> i32, i64 local",
        "through a hidden pointer",
    );
    // A C-variadic callee, a C-variadic caller.
    refused(
        "  sig0 = (i32, ...) -> i32\nblock0(x: i32):\n  a = symbol_addr @printf\n  p = call @__forge_wasm_musttail(a)\n  r = call_indirect sig0, p(x, x)\n  return r\n",
        "(i32) -> i32 export",
        "C-variadic",
    );
    refused(
        &format!("  sig0 = (i32) -> i32\nblock0(x: i32):\n{marked}  r = call_indirect sig0, p(x)\n  return r\n"),
        "(i32, ...) -> i32 export",
        "C-variadic",
    );
    // Results the caller does not return as they are.
    refused(
        &format!("  sig0 = (i32) -> i8\nblock0(x: i32):\n{marked}  r = call_indirect sig0, p(x)\n  return r\n"),
        "(i32) -> i8 sext export",
        "does not return what the caller returns",
    );
    // A pseudo-op is no function.
    refused(
        "  sig0 = (i32) -> i32\nblock0(x: i32):\n  a = symbol_addr @__forge_wasm_memory_grow\n  p = call @__forge_wasm_musttail(a)\n  r = call_indirect sig0, p(x)\n  return r\n",
        "(i32) -> i32 export",
        "pseudo-op",
    );
    // The marker itself is `(ptr) -> ptr`.
    let bad = "decl @__forge_wasm_musttail() import nounwind\nfunc @f() export {\nblock0:\n  call @__forge_wasm_musttail()\n  return\n}\n";
    assert!(matches!(tail_compiled(bad, "f", true), Err(forge_codegen::CodegenError::Invalid(_))));
}

#[test]
fn tail_call_is_a_target_feature_only_of_objects_that_hold_one() {
    let features = |ir: &str| {
        let m = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
        validate_wasm_object(&compile_wasm_module(&m)).features
    };
    let has = |f: &[String]| f.iter().any(|f| f == "+tail-call");
    let plain = "decl @g(i32) -> i32 import\nfunc @f(i32) -> i32 export {\nblock0(x: i32):\n  r = call @g(x)\n  return r\n}\n";
    let no_tail = "decl @g(i32) -> i32 import\nfunc @f(i32) -> i32 export {\nblock0(x: i32):\n  r = call @g(x)\n  return x\n}\n";
    assert!(!has(&features(plain)));
    assert!(has(&features(&format!("wasm_tail_call\n{plain}"))));
    // Enabled, but no call is in tail position: not declared.
    assert!(!has(&features(&format!("wasm_tail_call\n{no_tail}"))));
    // A marked call in a module without the feature (merged from one with
    // it): declared, since the `return_call` is there.
    let marked = "decl @__forge_wasm_musttail(i32) -> i32 import nounwind\ndecl @g(i32) -> i32 import\n\
                  func @f(i32) -> i32 export {\n  sig0 = (i32) -> i32\nblock0(x: i32):\n  a = symbol_addr @g\n  p = call @__forge_wasm_musttail(a)\n  r = call_indirect sig0, p(x)\n  return r\n}\n";
    let f = features(marked);
    assert!(has(&f), "{f:?}");
    // The marker is no import of the object.
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{marked}")).unwrap();
    assert!(!contains(&compile_wasm_module(&m), b"__forge_wasm_musttail"));
}

#[test]
fn an_invoking_call_is_never_a_tail_call() {
    let ir = "decl @g(i32) -> i32 import\n\
              func @f(i32) -> i32 export {\nblock0(x: i32):\n  r = call @g(x)\n  invoke block1(r), unwind block2\nblock1(v: i32):\n  return v\nblock2:\n  e = landingpad\n  trap 1\n}\n";
    let cf = tail_compiled(ir, "f", true).unwrap();
    assert_eq!(call_ops(&cf), (1, 0, 0, 0));
    assert!(!uses_tail_call(&cf));
}

#[test]
fn runtime_tail_calls_keep_the_stack_flat() {
    // Mutual recursion ten million deep: each `return_call` replaces its
    // caller, with or without a frame, through a function, a table slot or
    // an sret thunk. `__stack_pointer` is back where it was after each.
    let ir = r#"
wasm_tail_call
decl @__forge_wasm_musttail(i32) -> i32 import nounwind
func @even(i32) -> i32 export {
  sig0 = (i32) -> i32
block0(n: i32):
  brif n, block1, block2
block1:
  one = iconst.i32 1
  m = isub n, one
  a = symbol_addr @odd
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(m)
  return r
block2:
  t = iconst.i32 1
  return t
}
func @odd(i32) -> i32 local {
  sig0 = (i32) -> i32
  ss0 = slot 64 align 8
block0(n: i32):
  brif n, block1, block2
block1:
  s = stack_addr ss0
  store n, s+60
  k = call @touch(s)
  one = iconst.i32 1
  m = isub k, one
  a = symbol_addr @even
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(m)
  return r
block2:
  f = iconst.i32 0
  return f
}
func @touch(i32) -> i32 local noinline {
block0(s: i32):
  n = load.i32 s+60
  return n
}
func @count(i32, i64) -> i64 export {
block0(n: i32, acc: i64):
  brif n, block1, block2
block1:
  one = iconst.i32 1
  m = isub n, one
  w = uext.i64 n
  sum = iadd acc, w
  r = call @count(m, sum)
  return r
block2:
  return acc
}
func @pair(i32, i64) -> i64, i64 local {
block0(n: i32, acc: i64):
  brif n, block1, block2
block1:
  one = iconst.i32 1
  m = isub n, one
  w = uext.i64 n
  sum = iadd acc, w
  a, b = call @pair(m, sum)
  return a, b
block2:
  z = iconst.i64 7
  return acc, z
}
func @pair_sum(i32) -> i64, i64 export {
block0(n: i32):
  z = iconst.i64 0
  a, b = call @pair(n, z)
  return a, b
}
func @via_slot(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
block0(f: i32, n: i32):
  p = call @__forge_wasm_musttail(f)
  r = call_indirect sig0, p(n)
  return r
}
func @even_addr() -> i32 export {
block0:
  a = symbol_addr @even
  return a
}
"#;
    run_in_node(
        "tail-calls",
        ir,
        r#"
        const sp = e.__stack_pointer.value;
        assert.equal(e.even(10000000), 1);
        assert.equal(e.even(10000001), 0);
        assert.equal(e.__stack_pointer.value, sp);
        assert.equal(e.count(10000001, 0n), 50000015000001n);
        const out = sp - 64;
        e.pair_sum(out, 3000000);
        assert.equal(memory.getBigInt64(out, true), 4500001500000n);
        assert.equal(memory.getBigInt64(out + 8, true), 7n);
        assert.equal(e.via_slot(e.even_addr(), 9000001), 0);
        assert.equal(e.__stack_pointer.value, sp);
    "#,
    );
}

#[test]
fn runtime_vector_minmax_quiets_a_signaling_nan() {
    // Both operands NaN: the result is a NaN with the quiet bit set (the
    // reference `float_minmax_bits` quiets the first NaN), never the
    // signaling input as it was.
    let ir = r#"
func @min_f32() -> i32 export {
block0:
  x = iconst.i32 2139095041
  a = bitcast.f32 x
  y = iconst.i32 2143289346
  b = bitcast.f32 y
  va = splat.f32x4 a
  vb = splat.f32x4 b
  m = vfmin.f32x4 va, vb
  lane = extractlane.f32x4 m, 0
  bits = bitcast.i32 lane
  return bits
}
func @max_f64() -> i64 export {
block0:
  x = iconst.i64 9218868437227405313
  a = bitcast.f64 x
  y = iconst.i64 9221120237041090562
  b = bitcast.f64 y
  va = splat.f64x2 a
  vb = splat.f64x2 b
  m = vfmax.f64x2 va, vb
  lane = extractlane.f64x2 m, 0
  bits = bitcast.i64 lane
  return bits
}
"#;
    run_in_node("v128-minmax-snan", ir, r#"
        const r32 = e.min_f32();
        assert.equal(r32 & 0x7fc00000, 0x7fc00000);
        const r64 = e.max_f64();
        assert.equal(r64 & 0x7ff8000000000000n, 0x7ff8000000000000n);
    "#);
}

#[test]
fn runtime_scalar_minmax_quiets_a_signaling_nan() {
    // The scalar form of the vector test above: the selects keep the first of
    // two NaNs, and it must come back quiet, as `float_minmax_bits` has it.
    let ir = r#"
func @min_f32() -> i32 export {
block0:
  x = iconst.i32 2139095041
  a = bitcast.f32 x
  y = iconst.i32 2143289346
  b = bitcast.f32 y
  m = fmin a, b
  bits = bitcast.i32 m
  return bits
}
func @max_f64() -> i64 export {
block0:
  x = iconst.i64 9218868437227405313
  a = bitcast.f64 x
  y = iconst.i64 9221120237041090562
  b = bitcast.f64 y
  m = fmax a, b
  bits = bitcast.i64 m
  return bits
}
"#;
    run_in_node("scalar-minmax-snan", ir, r#"
        const r32 = e.min_f32();
        assert.equal(r32 & 0x7fc00000, 0x7fc00000);
        const r64 = e.max_f64();
        assert.equal(r64 & 0x7ff8000000000000n, 0x7ff8000000000000n);
    "#);
}

// ------------------------------------------------------------------ unwinding

/// The object of `ir` compiled for unwinding with `exception-handling`
/// (other module flags, as `wasm_tail_call`, start `ir`).
fn unwinding_object(ir: &str) -> Vec<u8> {
    let m = forge_ir::parse::parse_module(&format!("ptr32\nunwind\nwasm_exception_handling\n{ir}")).unwrap();
    let obj = compile_wasm_module(&m);
    validate_wasm_object(&obj);
    obj
}

/// The flags `node` needs to run `try_table` and `exnref`: none since V8
/// enables them, `--experimental-wasm-exnref` before. `None` when this
/// `node` has neither (older than Node 22): the runtime tests are skipped.
fn node_exnref_flags() -> Option<&'static [&'static str]> {
    // One function: `block (try_table (catch_all 0))`.
    const PROBE: &str = "process.exit(WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,4,1,96,0,0,3,2,1,0,10,13,1,11,0,2,64,31,64,1,2,0,11,11,11]))?0:1)";
    const FLAGS: [&[&str]; 2] = [&[], &["--experimental-wasm-exnref"]];
    static FOUND: std::sync::OnceLock<Option<&'static [&'static str]>> = std::sync::OnceLock::new();
    *FOUND.get_or_init(|| {
        FLAGS.into_iter().find(|flags| {
            std::process::Command::new("node").args(*flags).args(["-e", PROBE]).output().is_ok_and(|run| run.status.success())
        })
    })
}

/// [`run_in_node`] for a module compiled for unwinding: the
/// `__cpp_exception` tag is the import `env.__cpp_exception`, which `js`
/// reaches as `tag` (to throw and to read what the module throws), and
/// `__stack_pointer` is exported as `e.__stack_pointer`.
fn run_unwinding_in_node(name: &str, ir: &str, js: &str) {
    use std::process::Command;

    let obj = unwinding_object(ir);
    let Some(lld) = runtime_linker() else { return };
    let Some(node_flags) = node_exnref_flags() else { return };
    let tmp = std::env::temp_dir().join(format!("forge-wasm-{name}-{}", std::process::id()));
    std::fs::create_dir(&tmp).unwrap();
    let obj_path = tmp.join("module.o");
    let wasm_path = tmp.join("module.wasm");
    std::fs::write(&obj_path, obj).unwrap();
    let link = Command::new(lld)
        .args(["-flavor", "wasm", "--no-entry", "--export-all", "--export-memory", "--export-table", "--allow-undefined", "--export=__stack_pointer"])
        .arg(&obj_path)
        .arg("-o")
        .arg(&wasm_path)
        .output()
        .unwrap();
    if !link.status.success() {
        std::fs::remove_dir_all(&tmp).unwrap();
        panic!("rust-lld failed: {}", String::from_utf8_lossy(&link.stderr));
    }
    let js = format!(
        r#"const assert = require("node:assert/strict");
        const mod = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
        const tag = new WebAssembly.Tag({{ parameters: ["i32"] }});
        const host = {{}};
        const e = new WebAssembly.Instance(mod, {{ env: new Proxy({{ __cpp_exception: tag }}, {{
            get: (env, name) => env[name] ?? ((...args) => host[name](...args)),
        }}) }}).exports;
        const memory = new DataView(e.memory.buffer);
        const sp = () => e.__stack_pointer.value;
        {js}"#
    );
    let run = Command::new("node").args(node_flags).args(["-e", &js]).arg(&wasm_path).output().unwrap();
    if std::env::var_os("FORGE_KEEP_WASM").is_none() {
        std::fs::remove_dir_all(&tmp).unwrap();
    }
    assert!(run.status.success(), "node failed ({}): {}", wasm_path.display(), String::from_utf8_lossy(&run.stderr));
}

#[test]
fn runtime_cleanups_run_and_catches_stop_the_unwinding() {
    run_unwinding_in_node(
        "unwind-basic",
        r#"
decl @__forge_wasm_throw(i32, i32) import
decl @_Unwind_Resume(i32) import
data @log export bss align 4 zero 4
func @thrower(i32) export {
block0(x: i32):
  brif x, block1, block2
block1:
  z = iconst.i32 0
  call @__forge_wasm_throw(z, x)
  trap 1
block2:
  return
}
func @cleanup(i32) -> i32 export {
block0(x: i32):
  call @thrower(x)
  invoke block1, unwind block2
block1:
  one = iconst.i32 1
  return one
block2:
  e = landingpad
  p = symbol_addr @log
  old = load.i32 p
  ten = iconst.i32 10
  new = iadd old, ten
  store new, p
  call @_Unwind_Resume(e)
  trap 1
}
func @catcher(i32) -> i32 export {
block0(x: i32):
  r = call @cleanup(x)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  return e
}
"#,
        r#"
        const log = () => memory.getInt32(e.log.value, true);
        const base = sp();
        assert.equal(e.catcher(0), 1);
        assert.equal(log(), 0);
        assert.equal(e.catcher(77), 77);
        assert.equal(log(), 10);
        assert.equal(sp(), base);
        assert.throws(() => e.cleanup(5), err => err instanceof WebAssembly.Exception && err.is(tag) && err.getArg(tag, 0) === 5);
        assert.equal(log(), 20);
        "#,
    );
}

/// What every unwinding test throws with: `@thrower(x)` throws the address
/// `x` unless it is 0, `@host(x)` is the embedder's.
const THROWER_IR: &str = r#"
decl @__forge_wasm_throw(i32, i32) import
decl @_Unwind_Resume(i32) import
decl @host(i32) import
data @log export bss align 4 zero 4
func @thrower(i32) export {
block0(x: i32):
  brif x, block1, block2
block1:
  z = iconst.i32 0
  call @__forge_wasm_throw(z, x)
  trap 1
block2:
  return
}
func @note(i32) local {
block0(x: i32):
  p = symbol_addr @log
  old = load.i32 p
  ten = iconst.i32 10
  shifted = imul old, ten
  new = iadd shifted, x
  store new, p
  return
}
"#;

/// A landing pad starts with the frame of its function: whatever the
/// frames the exception unwound, with a frame of its own or without.
#[test]
fn runtime_landing_pads_restore_the_stack_pointer() {
    run_unwinding_in_node(
        "unwind-sp",
        &format!(
            r#"{THROWER_IR}
func @deep(i32, i32) -> i32 export {{
  ss0 = slot 256 align 16
block0(x: i32, depth: i32):
  s = stack_addr ss0
  store depth, s
  brif depth, block1, block2
block1:
  m = iconst.i32 -1
  d = iadd depth, m
  r = call @deep(x, d)
  v = load.i32 s
  r2 = iadd r, v
  return r2
block2:
  call @thrower(x)
  z = iconst.i32 0
  return z
}}
func @frameless(i32, i32) -> i32 export {{
block0(x: i32, depth: i32):
  r = call @deep(x, depth)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  return e
}}
func @framed(i32, i32) -> i32 export {{
  ss0 = slot 64 align 8
block0(x: i32, depth: i32):
  s = stack_addr ss0
  store x, s
  r = call @deep(x, depth)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  s2 = stack_addr ss0
  kept = load.i32 s2
  both = iadd e, kept
  return both
}}
func @cleans(i32, i32) -> i32 export {{
  ss0 = slot 48 align 8
block0(x: i32, depth: i32):
  s = stack_addr ss0
  store depth, s
  r = call @deep(x, depth)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  s2 = stack_addr ss0
  kept = load.i32 s2
  call @note(kept)
  call @_Unwind_Resume(e)
  trap 1
}}
func @outer(i32, i32) -> i32 export {{
block0(x: i32, depth: i32):
  r = call @cleans(x, depth)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  return e
}}
"#
        ),
        r#"
        const log = () => memory.getInt32(e.log.value, true);
        const base = sp();
        assert.equal(e.frameless(0, 10), 55);
        assert.equal(e.framed(0, 10), 55);
        for (let i = 0; i < 2000; i++) {
            assert.equal(e.frameless(7, 100), 7);
            assert.equal(sp(), base);
            assert.equal(e.framed(9, 100), 18);
            assert.equal(sp(), base);
        }
        // The cleanup reads its own frame, then the exception goes on.
        assert.equal(e.outer(3, 4), 3);
        assert.equal(log(), 4);
        assert.equal(sp(), base);
        assert.equal(e.outer(0, 4), 10);
        assert.equal(sp(), base);
        "#,
    );
}

/// An exception that is not of the `__cpp_exception` tag (the embedder's)
/// runs the cleanups and passes the catches, which only take the tag; a pad
/// that reads the address and may resume does both.
#[test]
fn runtime_foreign_exceptions_run_cleanups_and_pass_catches() {
    run_unwinding_in_node(
        "unwind-foreign",
        &format!(
            r#"{THROWER_IR}
func @cleanup(i32) -> i32 export {{
block0(x: i32):
  call @host(x)
  invoke block1, unwind block2
block1:
  one = iconst.i32 1
  return one
block2:
  e = landingpad
  seven = iconst.i32 7
  call @note(seven)
  call @_Unwind_Resume(e)
  trap 1
}}
func @catches(i32) -> i32 export {{
block0(x: i32):
  r = call @cleanup(x)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  return e
}}
func @opaque(i32) -> i32 export {{
block0(x: i32):
  call @host(x)
  invoke block1, unwind block2
block1:
  one = iconst.i32 1
  return one
block2:
  e = landingpad
  two = iconst.i32 2
  return two
}}
func @either(i32, i32) -> i32 export {{
block0(x: i32, foreign: i32):
  brif foreign, block1, block2
block1:
  call @host(x)
  invoke block3, unwind block4
block2:
  call @thrower(x)
  invoke block3, unwind block5
block3:
  z = iconst.i32 0
  return z
block4:
  e1 = landingpad
  jump block6(e1)
block5:
  e2 = landingpad
  jump block6(e2)
block6(e: i32):
  five = iconst.i32 5
  same = icmp eq e, five
  brif same, block7, block8
block7:
  return e
block8:
  three = iconst.i32 3
  call @note(three)
  call @_Unwind_Resume(e)
  trap 1
}}
func @resumes_into_a_catch(i32) -> i32 export {{
block0(x: i32):
  call @thrower(x)
  invoke block1, unwind block2
block1:
  z = iconst.i32 0
  return z
block2:
  e = landingpad
  nine = iconst.i32 9
  call @note(nine)
  call @_Unwind_Resume(e)
  invoke block3, unwind block4
block3:
  trap 1
block4:
  caught = landingpad
  return caught
}}
"#
        ),
        r#"
        const log = () => memory.getInt32(e.log.value, true);
        const thrown = new Error("the embedder's");
        host.host = x => { if (x) throw thrown; };
        const base = sp();
        assert.equal(e.cleanup(0), 1);
        assert.throws(() => e.cleanup(1), err => err === thrown);
        assert.equal(log(), 7);
        // `catch $__cpp_exception` does not take it.
        assert.throws(() => e.catches(1), err => err === thrown);
        assert.equal(log(), 77);
        // A pad that does not look at the exception takes any.
        assert.equal(e.opaque(1), 2);
        assert.equal(e.opaque(0), 1);
        // The address of one of the tag, read and returned or thrown again.
        assert.equal(e.either(0, 0), 0);
        assert.equal(e.either(5, 0), 5);
        assert.equal(log(), 77);
        assert.throws(() => e.either(6, 0), err => err instanceof WebAssembly.Exception && err.is(tag) && err.getArg(tag, 0) === 6);
        assert.equal(log(), 773);
        // One with no address goes on, as LLVM's `catch` of the tag lets it.
        assert.throws(() => e.either(1, 1), err => err === thrown);
        assert.equal(e.either(0, 1), 0);
        // A cleanup inlined under a catch resumes into it.
        assert.equal(e.resumes_into_a_catch(0), 0);
        assert.equal(e.resumes_into_a_catch(8), 8);
        assert.equal(log(), 7739);
        assert.equal(e.__stack_pointer.value, base);
        "#,
    );
}

/// A pad that catches with the `__forge_wasm_catch` pseudo-op takes the
/// exceptions of the tag and throws the others again: to the cleanup its
/// call unwinds to, then out of the function, unchanged.
#[test]
fn runtime_catches_leave_foreign_exceptions_to_the_cleanups_around_them() {
    run_unwinding_in_node(
        "unwind-catch",
        &format!(
            r#"{THROWER_IR}
decl @__forge_wasm_catch(i32) -> i32 import
func @throws(i32, i32) local {{
block0(x: i32, foreign: i32):
  brif foreign, block1, block2
block1:
  call @host(x)
  return
block2:
  call @thrower(x)
  return
}}
func @catches(i32, i32) -> i32 export {{
block0(x: i32, foreign: i32):
  call @throws(x, foreign)
  invoke block1, catch block2
block1:
  z = iconst.i32 0
  return z
block2:
  e = landingpad
  a = call @__forge_wasm_catch(e)
  return a
}}
func @catches_under_a_cleanup(i32, i32) -> i32 export {{
block0(x: i32, foreign: i32):
  call @throws(x, foreign)
  invoke block1, catch block2
block1:
  z = iconst.i32 0
  return z
block2:
  e = landingpad
  a = call @__forge_wasm_catch(e)
  invoke block3, unwind block4
block3:
  return a
block4:
  outer = landingpad
  four = iconst.i32 4
  call @note(four)
  call @_Unwind_Resume(outer)
  trap 1
}}
func @cleanup_then_catch(i32, i32) -> i32 export {{
block0(x: i32, foreign: i32):
  call @throws(x, foreign)
  invoke block1, catch block2
block1:
  z = iconst.i32 0
  return z
block2:
  inner = landingpad
  six = iconst.i32 6
  call @note(six)
  call @_Unwind_Resume(inner)
  invoke block3, catch block4
block3:
  trap 1
block4:
  e = landingpad
  a = call @__forge_wasm_catch(e)
  return a
}}
func @chained(i32, i32) -> i32 export {{
block0(x: i32, foreign: i32):
  brif foreign, block1, block2
block1:
  call @host(x)
  invoke block3, catch block4
block2:
  call @thrower(x)
  invoke block3, catch block5
block3:
  z = iconst.i32 0
  return z
block4:
  e1 = landingpad
  two = iconst.i32 2
  call @note(two)
  jump block6(e1)
block5:
  e2 = landingpad
  jump block6(e2)
block6(e: i32):
  a = call @__forge_wasm_catch(e)
  return a
}}
"#
        ),
        r#"
        const log = () => memory.getInt32(e.log.value, true);
        const thrown = new Error("the embedder's");
        const other = new WebAssembly.Exception(new WebAssembly.Tag({ parameters: ["i32"] }), [5]);
        let next = thrown;
        host.host = x => { if (x) throw next; };
        const base = sp();
        for (const f of [e.catches, e.catches_under_a_cleanup, e.cleanup_then_catch, e.chained]) {
            assert.equal(f(0, 0), 0);
            assert.equal(f(0, 1), 0);
            assert.equal(f(9, 0), 9);
        }
        assert.equal(log(), 6);
        assert.equal(e.__stack_pointer.value, base);
        for (next of [thrown, other]) {
            memory.setInt32(e.log.value, 0, true);
            // Nothing around the catch: out of the function.
            assert.throws(() => e.catches(1, 1), err => err === next);
            assert.equal(log(), 0);
            // The cleanup around the catch runs.
            assert.throws(() => e.catches_under_a_cleanup(1, 1), err => err === next);
            assert.equal(log(), 4);
            // So does the one that resumes into the catch.
            assert.throws(() => e.cleanup_then_catch(1, 1), err => err === next);
            assert.equal(log(), 46);
            // And the one that continues in it.
            assert.throws(() => e.chained(1, 1), err => err === next);
            assert.equal(log(), 462);
        }
        "#,
    );
}

/// Values that live across an invoke in a loop reach the pad and the
/// normal path, and an irreducible loop unwinds as a reducible one.
#[test]
fn runtime_invokes_in_loops_keep_their_values() {
    run_unwinding_in_node(
        "unwind-loops",
        &format!(
            r#"{THROWER_IR}
func @looped(i32) -> i32 export {{
block0(n: i32):
  z = iconst.i32 0
  jump block1(z, z)
block1(i: i32, acc: i32):
  more = icmp ult i, n
  brif more, block2, block6
block2:
  one = iconst.i32 1
  odd = band i, one
  payload = imul odd, i
  call @thrower(payload)
  invoke block3, unwind block4
block3:
  one2 = iconst.i32 1
  acc2 = iadd acc, one2
  jump block5(acc2)
block4:
  e = landingpad
  hundred = iconst.i32 100
  scaled = imul e, hundred
  acc3 = iadd acc, scaled
  jump block5(acc3)
block5(next: i32):
  one3 = iconst.i32 1
  i2 = iadd i, one3
  jump block1(i2, next)
block6:
  return acc
}}
func @throw3(i32) local {{
block0(a: i32):
  three = iconst.i32 3
  is3 = icmp eq a, three
  brif is3, block1, block2
block1:
  z = iconst.i32 0
  call @__forge_wasm_throw(z, a)
  trap 1
block2:
  return
}}
func @irreducible(i32, i32) -> i32 export {{
block0(x: i32, k: i32):
  brif x, block1(k), block2(k)
block1(a: i32):
  call @throw3(a)
  invoke block3, unwind block5
block3:
  brif a, block4, block6(a)
block4:
  m = iconst.i32 -1
  b = iadd a, m
  jump block2(b)
block2(b0: i32):
  brif b0, block7, block6(b0)
block7:
  m2 = iconst.i32 -1
  a2 = iadd b0, m2
  jump block1(a2)
block5:
  e = landingpad
  thousand = iconst.i32 1000
  r = iadd e, thousand
  r2 = iadd r, a
  return r2
block6(v: i32):
  return v
}}
"#
        ),
        r#"
        const base = sp();
        assert.equal(e.looped(0), 0);
        assert.equal(e.looped(1), 1);
        assert.equal(e.looped(6), 903);
        assert.equal(e.looped(1001), 501 + 100 * 500 * 500);
        assert.equal(e.irreducible(1, 10), 0);
        assert.equal(e.irreducible(1, 3), 1006);
        assert.equal(e.irreducible(0, 4), 1006);
        assert.equal(e.irreducible(0, 3), 0);
        assert.equal(e.irreducible(0, 1000), 1006);
        assert.equal(sp(), base);
        "#,
    );
}

/// A function with landing pads leaves through a tail call, from its
/// normal path and from a pad, with its frame released.
#[test]
fn runtime_tail_calls_leave_functions_with_landing_pads() {
    run_unwinding_in_node(
        "unwind-tail",
        &format!(
            r#"wasm_tail_call
decl @__forge_wasm_musttail(i32) -> i32 import nounwind
{THROWER_IR}
func @count(i32) -> i32 local {{
  sig0 = (i32) -> i32
block0(n: i32):
  brif n, block1, block2
block1:
  m = iconst.i32 -1
  d = iadd n, m
  a = symbol_addr @count
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(d)
  return r
block2:
  forty = iconst.i32 40
  return forty
}}
func @catch_then_tail(i32, i32) -> i32 export {{
  sig0 = (i32) -> i32
  ss0 = slot 32 align 8
block0(x: i32, n: i32):
  s = stack_addr ss0
  store n, s
  call @thrower(x)
  invoke block1, unwind block2
block1:
  kept = load.i32 s
  a = symbol_addr @count
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(kept)
  return r
block2:
  e = landingpad
  a2 = symbol_addr @count
  p2 = call @__forge_wasm_musttail(a2)
  r2 = call_indirect sig0, p2(e)
  return r2
}}
"#
        ),
        r#"
        const base = sp();
        assert.equal(e.catch_then_tail(0, 3), 40);
        assert.equal(sp(), base);
        assert.equal(e.catch_then_tail(5, 3), 40);
        assert.equal(sp(), base);
        // Deeper than the engine's stack: the calls are `return_call`s.
        assert.equal(e.catch_then_tail(0, 3000000), 40);
        assert.equal(e.catch_then_tail(3000000, 1), 40);
        assert.equal(sp(), base);
        "#,
    );
}

/// The object of a module that unwinds names the `__cpp_exception` tag as
/// LLVM's objects do: an import of `env`, kind tag (4), attribute 0, of
/// type `(i32)`; an undefined tag symbol (kind 4, flags 0x10, index 0);
/// `R_WASM_TAG_INDEX_LEB` (10) at every use; and the `exception-handling`
/// target feature. A pad that takes any exception needs no tag, and a
/// module that does not unwind holds none of it.
#[test]
fn unwinding_objects_import_the_tag_as_llvm_objects_do() {
    const TAG_INDEX_LEB: u8 = 10;
    let catcher = r#"
decl @may_throw(i32) import
func @catcher(i32) -> i32 export {
block0(x: i32):
  call @may_throw(x)
  invoke block1, unwind block2
block1:
  return x
block2:
  e = landingpad
  return e
}
"#;
    let import = b"\x03env\x0f__cpp_exception\x04\x00";
    let find = |bytes: &[u8], what: &[u8]| bytes.windows(what.len()).position(|w| w == what);
    let obj = unwinding_object(catcher);
    let parsed = validate_wasm_object(&obj);
    assert!(parsed.features.iter().any(|f| f == "+exception-handling"), "{:?}", parsed.features);
    // The import, and its type: one `i32`, no result.
    let at = find(&obj, import).expect("no tag import") + import.len();
    let ty = obj[at] as usize;
    assert!(find(&obj, b"\x60\x01\x7f\x00").is_some(), "no (i32) -> () type for type {ty}");
    // One relocation, at the tag of `catch`: the padded index, and before
    // it the clause and the `try_table` that holds it.
    let tags: Vec<_> = parsed.code_relocs.iter().filter(|r| r.0 == TAG_INDEX_LEB).collect();
    assert_eq!(tags.len(), 1, "{:?}", parsed.code_relocs);
    let code = obj.iter().enumerate().position(|(i, &b)| b == 10 && parsed.section_ids.contains(&10) && section_starts(&obj).contains(&i)).unwrap();
    let mut body = code + 1;
    read_uleb(&obj, &mut body);
    let site = body + tags[0].1 as usize;
    assert_eq!(obj[site..site + 5], [0x80, 0x80, 0x80, 0x80, 0x00]);
    assert_eq!(obj[site - 4..site], [0x1F, 0x40, 0x01, 0x00], "try_table with one `catch` clause");
    // Its symbol: a tag, undefined, index 0, named by its import.
    let symbol = tags[0].2 as usize;
    assert_eq!(symbol + 1, parsed.sym_count, "the tag symbol is the last");
    assert!(find(&obj, &[0x04, 0x10, 0x00]).is_some(), "no undefined tag symbol");

    // A pad that does not look at the exception is `catch_all`: no tag.
    let opaque = unwinding_object(&catcher.replace("return e", "return x"));
    let parsed = validate_wasm_object(&opaque);
    assert!(find(&opaque, b"__cpp_exception").is_none());
    assert!(parsed.code_relocs.iter().all(|r| r.0 != TAG_INDEX_LEB));
    assert!(parsed.features.iter().any(|f| f == "+exception-handling"));
    assert!(find(&opaque, &[0x1F, 0x40, 0x01, 0x02, 0x00]).is_some(), "try_table with one `catch_all` clause");

    // Without unwinding an invoke is its call: nothing of exceptions.
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{catcher}")).unwrap();
    let plain = compile_wasm_module(&m);
    let parsed = validate_wasm_object(&plain);
    assert!(find(&plain, b"__cpp_exception").is_none());
    assert!(parsed.code_relocs.iter().all(|r| r.0 != TAG_INDEX_LEB));
    assert!(parsed.features.iter().all(|f| f != "+exception-handling"), "{:?}", parsed.features);
    assert!(!plain.contains(&0x1F));
}

/// The offsets at which the sections of a wasm binary start (their ids).
fn section_starts(bytes: &[u8]) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut i = 8;
    while i < bytes.len() {
        starts.push(i);
        i += 1;
        let len = read_uleb(bytes, &mut i) as usize;
        i += len;
    }
    starts
}

/// Unwinding needs the feature: a module that asks to unwind without it is
/// refused, as is a `throw`.
#[test]
fn unwinding_without_the_feature_is_refused() {
    let ir = "decl @may_throw(i32) import\nfunc @f(i32) -> i32 export {\nblock0(x: i32):\n  call @may_throw(x)\n  invoke block1, unwind block2\nblock1:\n  return x\nblock2:\n  e = landingpad\n  return e\n}\n";
    let error = lowered_with("unwind\n", ir).unwrap_err();
    assert!(error.to_string().contains("exception-handling"), "{error}");
    assert!(lowered_with("unwind\nwasm_exception_handling\n", ir).is_ok());
    let throw = "decl @__forge_wasm_throw(i32, i32) import\nfunc @f(i32) export {\nblock0(x: i32):\n  z = iconst.i32 0\n  call @__forge_wasm_throw(z, x)\n  trap 1\n}\n";
    let error = lowered_with("", throw).unwrap_err();
    assert!(error.to_string().contains("exception-handling"), "{error}");
    let cf = lowered_with("wasm_exception_handling\n", throw).unwrap();
    assert_eq!(features_used(&cf), forge_ir::WasmFeatures::EXCEPTION_HANDLING);
    // `throw` of tag 0 with a relocation for the index.
    assert!(cf.code.windows(6).any(|w| w == [0x08, 0x80, 0x80, 0x80, 0x80, 0x00]));
}

/// Cleanups of a module with `atomics` use the threads instructions, and
/// its object declares both features.
#[test]
fn unwinding_and_atomics_share_a_module() {
    let obj = unwinding_object(
        r#"wasm_atomics
decl @may_throw(i32) import
decl @_Unwind_Resume(i32) import
data @count export bss align 4 zero 4
func @counts(i32) -> i32 export {
block0(x: i32):
  call @may_throw(x)
  invoke block1, unwind block2
block1:
  return x
block2:
  e = landingpad
  p = symbol_addr @count
  one = iconst.i32 1
  old = atomic_rmw.i32 add seqcst p, one
  call @_Unwind_Resume(e)
  trap 1
}
"#,
    );
    let parsed = validate_wasm_object(&obj);
    for feature in ["+atomics", "+exception-handling"] {
        assert!(parsed.features.iter().any(|f| f == feature), "{feature}: {:?}", parsed.features);
    }
    // `try_table` with one `catch_all_ref`, `i32.atomic.rmw.add`, `throw_ref`.
    assert!(obj.windows(5).any(|w| w == [0x1F, 0x40, 0x01, 0x03, 0x00]));
    assert!(obj.windows(2).any(|w| w == [0xFE, 0x1E]));
    assert!(obj.contains(&0x0A));
}

// ------------------------------------------------------------------ tags defined in assembly

/// std's `unwind`: the tag of every Rust panic.
const CPP_EXCEPTION_ASM: &str = ".globl __cpp_exception\n.tagtype __cpp_exception i32\n__cpp_exception:\n";

/// What an object of [`crate::tag_asm::assemble`] holds: the parameters of
/// its types, the type of each tag, and the symbols (flags, tag, name).
#[derive(Debug, PartialEq)]
struct TagObject {
    types: Vec<Vec<u8>>,
    tags: Vec<u32>,
    symbols: Vec<(u32, u32, String)>,
}

fn tag_object(text: &str) -> TagObject {
    let obj = crate::tag_asm::assemble(text).unwrap_or_else(|| panic!("not the assembly of tags: {text:?}"));
    let parsed = validate_wasm_object(&obj);
    // Types, the memory import, tags, then the two custom sections.
    assert_eq!(parsed.section_ids, [1, 2, 13, 0, 0], "{text:?}");
    assert_eq!(parsed.custom_names, ["linking", "target_features"], "{text:?}");
    assert_eq!(parsed.features, ["+exception-handling"], "{text:?}");
    let mut found = TagObject { types: Vec::new(), tags: Vec::new(), symbols: Vec::new() };
    let mut i = 8;
    while i < obj.len() {
        let id = obj[i];
        i += 1;
        let size = read_uleb(&obj, &mut i) as usize;
        let end = i + size;
        match id {
            1 => {
                for _ in 0..read_uleb(&obj, &mut i) {
                    assert_eq!(obj[i], 0x60);
                    i += 1;
                    let params = read_uleb(&obj, &mut i) as usize;
                    found.types.push(obj[i..i + params].to_vec());
                    i += params;
                    assert_eq!(obj[i], 0, "a tag type has no result");
                    i += 1;
                }
            }
            2 => {
                assert_eq!(&obj[i..end], b"\x01\x03env\x0f__linear_memory\x02\x00\x00");
                i = end;
            }
            13 => {
                for _ in 0..read_uleb(&obj, &mut i) {
                    assert_eq!(obj[i], 0, "the attribute of an exception");
                    i += 1;
                    found.tags.push(read_uleb(&obj, &mut i));
                }
            }
            0 if obj[i..].starts_with(b"\x07linking") => {
                // The version, then one subsection: the symbol table.
                i += 8;
                assert_eq!(obj[i..i + 2], [2, 8]);
                i += 2;
                let size = read_uleb(&obj, &mut i) as usize;
                assert_eq!(i + size, end);
                for _ in 0..read_uleb(&obj, &mut i) {
                    assert_eq!(obj[i], 4, "SYMTAB_TAG");
                    i += 1;
                    let flags = read_uleb(&obj, &mut i);
                    let tag = read_uleb(&obj, &mut i);
                    let name = read_uleb(&obj, &mut i) as usize;
                    found.symbols.push((flags, tag, String::from_utf8(obj[i..i + name].to_vec()).unwrap()));
                    i += name;
                }
            }
            _ => i = end,
        }
        assert_eq!(i, end, "section {id} of {text:?}");
    }
    assert_eq!(found.tags.len(), found.symbols.len());
    found
}

/// The sizes of `obj` (of its sections, and of the subsections of
/// `linking`) in as few bytes as they take: LLVM pads each to five.
fn unpadded_sizes(obj: &[u8]) -> Vec<u8> {
    let mut out = obj[..8].to_vec();
    let mut i = 8;
    while i < obj.len() {
        let id = obj[i];
        i += 1;
        let size = read_uleb(obj, &mut i) as usize;
        let mut payload = obj[i..i + size].to_vec();
        if id == 0 && payload.starts_with(b"\x07linking") {
            payload.truncate(9);
            let mut j = i + 9;
            while j < i + size {
                payload.push(obj[j]);
                j += 1;
                let sub = read_uleb(obj, &mut j) as usize;
                uleb32(&mut payload, sub as u32);
                payload.extend_from_slice(&obj[j..j + sub]);
                j += sub;
            }
        }
        i += size;
        out.push(id);
        uleb32(&mut out, payload.len() as u32);
        out.extend_from_slice(&payload);
    }
    out
}

/// The tag of std's `unwind` is assembled as LLVM assembles it.
#[test]
fn tag_assembly_is_the_object_llvm_assembles() {
    // `clang -target wasm32-unknown-unknown -c` (LLVM 21) of the same text.
    let llvm: &[u8] = b"\0asm\x01\0\0\0\
        \x01\x85\x80\x80\x80\0\x01\x60\x01\x7f\0\
        \x02\x98\x80\x80\x80\0\x01\x03env\x0f__linear_memory\x02\0\0\
        \x0d\x83\x80\x80\x80\0\x01\0\0\
        \0\xa3\x80\x80\x80\0\x07linking\x02\x08\x94\x80\x80\x80\0\x01\x04\0\0\x0f__cpp_exception";
    let obj = crate::tag_asm::assemble(CPP_EXCEPTION_ASM).unwrap();
    let mut want = unpadded_sizes(llvm);
    // What LLVM's assembler leaves out: a tag section is exception handling.
    want.extend_from_slice(b"\0\x25\x0ftarget_features\x01+\x12exception-handling");
    assert_eq!(obj, want);

    // One tag of type `(i32)`, and its symbol: defined (its name follows,
    // no `WASM_SYM_UNDEFINED`) and global.
    assert_eq!(
        tag_object(CPP_EXCEPTION_ASM),
        TagObject { types: vec![vec![0x7F]], tags: vec![0], symbols: vec![(0, 0, "__cpp_exception".to_string())] }
    );
    // As `global_asm!` joins its lines, and as the driver joins the blocks.
    assert_eq!(crate::tag_asm::assemble(&format!("{CPP_EXCEPTION_ASM}\n\n")).unwrap(), obj);
}

/// The binding and the visibility of a tag are the flags LLVM gives it.
#[test]
fn tag_assembly_symbol_flags() {
    const WEAK: u32 = 1;
    const LOCAL: u32 = 2;
    const HIDDEN: u32 = 4;
    for (directives, flags) in [
        (".globl t", 0),
        (".global t", 0),
        ("", LOCAL),
        (".weak t", WEAK),
        (".globl t\n.weak t", WEAK),
        (".globl t\n.hidden t", HIDDEN),
        (".hidden t", LOCAL | HIDDEN),
        (".weak t\n.hidden t", WEAK | HIDDEN),
    ] {
        let found = tag_object(&format!("{directives}\n.tagtype t i32\nt:\n"));
        assert_eq!(found.symbols, [(flags, 0, "t".to_string())], "{directives:?}");
        // Whatever the order of the statements.
        assert_eq!(tag_object(&format!("t:\n.tagtype t i32\n{directives}\n")), found, "{directives:?}");
    }
}

#[test]
fn tag_assembly_of_several_tags_and_types() {
    // A type is written once; a tag may have any number of parameters.
    let found = tag_object(
        ".globl a\n.tagtype a i32, i64\na:\n.globl b\n.tagtype b f32,f64,v128\nb:\n.tagtype c i32, i64\nc:\n.tagtype d\nd:\n",
    );
    assert_eq!(found.types, [vec![0x7F, 0x7E], vec![0x7D, 0x7C, 0x7B], vec![]]);
    assert_eq!(found.tags, [0, 1, 0, 2]);
    assert_eq!(
        found.symbols,
        [(0, 0, "a".to_string()), (0, 1, "b".to_string()), (2, 2, "c".to_string()), (2, 3, "d".to_string())]
    );

    // A symbol is numbered where it is first bound or defined, not where
    // its type is given.
    let found = tag_object(".tagtype b i64\n.tagtype a i32\na:\nb:\n");
    assert_eq!(found.types, [vec![0x7F], vec![0x7E]]);
    assert_eq!(found.symbols, [(2, 0, "a".to_string()), (2, 1, "b".to_string())]);
    let found = tag_object(".globl b, a\n.tagtype a i32\na:\n.tagtype b i32\nb:\n");
    assert_eq!((found.types, found.tags), (vec![vec![0x7F]], vec![0, 0]));
    assert_eq!(found.symbols, [(0, 0, "b".to_string()), (0, 1, "a".to_string())]);

    // Reference types, and the last `.tagtype` of a name.
    assert_eq!(tag_object(".tagtype r externref, funcref, exnref\nr:\n").types, [vec![0x6F, 0x70, 0x69]]);
    assert_eq!(tag_object(".tagtype a i32\n.tagtype a i64\na:\n").types, [vec![0x7E]]);
}

#[test]
fn tag_assembly_comments_and_layout() {
    let obj = crate::tag_asm::assemble(".globl a\n.tagtype a i32, i64\na:\n").unwrap();
    for text in [
        "# c\n  .globl a # x\n// y\n\n.tagtype a i32, i64 // z\na: # w\n",
        "\t.globl\ta\r\n\t.tagtype\ta\ti32 ,\ti64\r\na :\r\n",
        ".globl a; .tagtype a i32,i64; a:",
        ".tagtype a i32,i64\na: .globl a\n",
        ".text\n.globl a\n.tagtype a i32, i64\na:\n",
        ".section .text.a,\"\",@\n.globl a\n.tagtype a i32, i64\na:\n",
        ".section\t.text, \"\", @\n.globl a\n.tagtype a i32, i64\na:\n",
    ] {
        assert_eq!(crate::tag_asm::assemble(text).as_ref(), Some(&obj), "{text:?}");
    }
}

/// Anything but the definition of tags is left to an assembler.
#[test]
fn tag_assembly_leaves_everything_else_to_the_assembler() {
    for text in [
        "",
        "# nothing\n",
        // A function, data, an instruction.
        ".globl f\n.type f,@function\nf:\n.functype f () -> ()\nend_function\n",
        ".globl a\n.tagtype a i32\na:\nnop\n",
        ".globl a\n.tagtype a i32\na:\n.int32 0\n",
        ".globl a\n.tagtype a i32\na:\n.globl d\nd:\n",
        ".globl a\n.tagtype a i32\na:\n.size a, 4\n",
        ".globl a\n.type a,@object\n.tagtype a i32\na:\n",
        ".section .data.a,\"\",@\n.globl a\n.tagtype a i32\na:\n",
        ".section .custom_section.x,\"\",@\n.globl a\n.tagtype a i32\na:\n",
        ".section .text.a,\"G\",@,a,comdat\n.globl a\n.tagtype a i32\na:\n",
        ".file \"a.rs\"\n.globl a\n.tagtype a i32\na:\n",
        "\t.intel_syntax noprefix\n.globl a\n.tagtype a i32\na:\n",
        // A tag of another object: a type or a binding, and no label.
        ".globl a\n.tagtype a i32\n",
        ".tagtype a i32\n",
        ".globl a\n.tagtype a i32\na:\n.globl b\n",
        ".globl a\n.tagtype a i32\na:\n.tagtype b i32\n",
        // What an assembler refuses, or reads otherwise.
        ".globl a\n.tagtype a i32\na:\na:\n",
        ".globl a\n.tagtype a i31\na:\n",
        ".globl a\n.tagtype a i32 i64\na:\n",
        ".globl a\n.tagtype a i32,\na:\n",
        ".globl a\n.tagtype a, i32\na:\n",
        ".globl a\n.tagtype\na:\n",
        ".globl\n.tagtype a i32\na:\n",
        ".globl a,\n.tagtype a i32\na:\n",
        ".globl a /* b */\n.tagtype a i32\na:\n",
        ".globl \"a\"\n.tagtype \"a\" i32\n\"a\":\n",
        ".globl .La\n.tagtype .La i32\n.La:\n",
        ".globl a@b\n.tagtype a@b i32\na@b:\n",
        ".globl a\n.tagtype a i32\na = 1\n",
        ".GLOBL a\n.tagtype a i32\na:\n",
    ] {
        assert!(crate::tag_asm::assemble(text).is_none(), "{text:?}");
    }
}

/// `rust-lld` resolves the tag a Forge object imports with the one the
/// assembly defines, and the module exports it.
#[test]
fn runtime_linked_tag_is_the_tag_of_the_assembly() {
    use std::process::Command;

    let module = unwinding_object(
        r#"
decl @__forge_wasm_throw(i32, i32) import
func @thrower(i32) export {
block0(x: i32):
  z = iconst.i32 0
  call @__forge_wasm_throw(z, x)
  trap 1
}
func @catcher(i32) -> i32 export {
block0(x: i32):
  call @thrower(x)
  invoke block1, unwind block2
block1:
  return x
block2:
  e = landingpad
  return e
}
"#,
    );
    let tag = crate::tag_asm::assemble(CPP_EXCEPTION_ASM).unwrap();
    let Some(lld) = runtime_linker() else { return };
    let Some(node_flags) = node_exnref_flags() else { return };
    let tmp = std::env::temp_dir().join(format!("forge-wasm-tag-asm-{}", std::process::id()));
    std::fs::create_dir(&tmp).unwrap();
    let wasm_path = tmp.join("module.wasm");
    std::fs::write(tmp.join("module.o"), module).unwrap();
    std::fs::write(tmp.join("tag.o"), tag).unwrap();
    // No `--allow-undefined`: the tag must come from `tag.o`.
    let link = Command::new(lld)
        .args(["-flavor", "wasm", "--no-entry", "--export=thrower", "--export=catcher", "--export=__cpp_exception"])
        .arg(tmp.join("module.o"))
        .arg(tmp.join("tag.o"))
        .arg("-o")
        .arg(&wasm_path)
        .output()
        .unwrap();
    if !link.status.success() {
        std::fs::remove_dir_all(&tmp).unwrap();
        panic!("rust-lld failed: {}", String::from_utf8_lossy(&link.stderr));
    }
    let js = r#"const assert = require("node:assert/strict");
        const mod = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
        assert.deepEqual(WebAssembly.Module.imports(mod), []);
        const e = new WebAssembly.Instance(mod, {}).exports;
        const tag = e.__cpp_exception;
        assert.ok(tag instanceof WebAssembly.Tag);
        assert.equal(e.catcher(41), 41);
        assert.throws(() => e.thrower(7), err => err instanceof WebAssembly.Exception && err.is(tag) && err.getArg(tag, 0) === 7);"#;
    let run = Command::new("node").args(node_flags).args(["-e", js]).arg(&wasm_path).output().unwrap();
    std::fs::remove_dir_all(&tmp).unwrap();
    assert!(run.status.success(), "node failed: {}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn immutable_entry_param_offsets_rematerialize_across_calls_without_locals() {
    let count_non_param_locals = |code: &[u8]| -> u32 {
        // Wasm function body starts with LEB128 group count, then (count, valtype) pairs.
        let mut p = 0;
        let groups = code[p] as usize;
        p += 1;
        let mut total = 0u32;
        for _ in 0..groups {
            total += code[p] as u32;
            p += 2;
        }
        total
    };

    let ir = r#"
ptr32
decl @sink(i32) -> i32 import
func @f(i32) -> i32 export {
block0(base: i32):
  c4 = iconst.i32 4
  c8 = iconst.i32 8
  c12 = iconst.i32 12
  p1 = iadd base, c4
  p2 = iadd base, c8
  p3 = iadd base, c12
  r1 = call @sink(p1)
  r2 = call @sink(p2)
  r3 = call @sink(p3)
  s1 = iadd r1, r2
  s2 = iadd s1, r3
  return s2
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    let compiled = crate::lower::compile_function(&m.decls, f).unwrap();
    // Only the two intermediate call results (`r1`, `r2`) need locals — none for `p1`/`p2`/`p3`.
    let non_param_locals = count_non_param_locals(&compiled.code);
    assert!(non_param_locals <= 2, "expected <= 2 locals for call results, got {non_param_locals}");

    // When `block0` is a loop header (has a back-edge modifying `base`), `base + 4` must NOT
    // rematerialize after `base` is updated on the back-edge.
    let loop_ir = r#"
ptr32
decl @sink(i32) -> i32 import
func @g(i32) -> i32 export {
block0(base: i32):
  c4 = iconst.i32 4
  p = iadd base, c4
  r = call @sink(p)
  z = iconst.i32 0
  done = icmp eq r, z
  brif done, block1, block0(r)
block1:
  return p
}
"#;
    let m2 = forge_ir::parse::parse_module(loop_ir).unwrap();
    let f2 = m2.body(m2.decls.func_by_name("g").unwrap()).unwrap();
    let compiled2 = crate::lower::compile_function(&m2.decls, f2).unwrap();
    let non_param_locals2 = count_non_param_locals(&compiled2.code);
    assert!(non_param_locals2 >= 1, "looping entry param offset must keep a local");

    // A hoisted `base + 4` in the entry block used inside a deeper loop must NOT
    // rematerialize (would execute `local.get; i32.const; i32.add` every iteration).
    let hoisted_ir = r#"
ptr32
decl @sink(i32) -> i32 import
func @h(i32, i32) -> i32 export {
block0(base: i32, n: i32):
  c4 = iconst.i32 4
  p = iadd base, c4
  jump block1(n)
block1(i: i32):
  r = call @sink(p)
  one = iconst.i32 1
  next = isub i, one
  z = iconst.i32 0
  more = icmp ne next, z
  brif more, block1(next), block2(r)
block2(res: i32):
  return res
}
"#;
    let m3 = forge_ir::parse::parse_module(hoisted_ir).unwrap();
    let f3 = m3.body(m3.decls.func_by_name("h").unwrap()).unwrap();
    let compiled3 = crate::lower::compile_function(&m3.decls, f3).unwrap();
    let non_param_locals3 = count_non_param_locals(&compiled3.code);
    assert!(non_param_locals3 >= 1, "hoisted entry param offset used in a loop must keep a local");
    // Also verify the loop body contains no `i32.add` (0x6a) after `loop` (0x03).
    let loop_pos = compiled3.code.iter().position(|&b| b == 0x03).expect("expected wasm loop");
    assert!(!compiled3.code[loop_pos..].contains(&0x6a), "hoisted i32.add must not sink into loop");
}

#[test]
fn wave29_wasm_vreduce_umin_umax_and_all_true_any_true() {
    let ir = r#"
ptr32
wasm_simd
func @num_umin_i8(i32) -> i32 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umin.i8x16 v
  ru = uext.i32 r
  return ru
}
func @num_umax_i8(i32) -> i32 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umax.i8x16 v
  ru = uext.i32 r
  return ru
}
func @num_umin_i16(i32) -> i32 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umin.i16x8 v
  ru = uext.i32 r
  return ru
}
func @num_umax_i32(i32) -> i32 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umax.i32x4 v
  return r
}
func @num_umin_i64(i32) -> i64 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umin.i64x2 v
  return r
}
func @num_umax_i64(i32) -> i64 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umax.i64x2 v
  return r
}
func @brif_all_i8(i32) -> i32 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umin.i8x16 v
  brif r, block1, block2
block1:
  c1 = iconst.i32 1
  return c1
block2:
  c0 = iconst.i32 0
  return c0
}
func @icmp_eq_zero_i8(i32) -> i32 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umin.i8x16 v
  z = iconst.i8 0
  c = icmp eq z, r
  cu = uext.i32 c
  return cu
}
func @icmp_ne_zero_i64_all(i32) -> i32 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umin.i64x2 v
  z = iconst.i64 0
  c = icmp ne r, z
  cu = uext.i32 c
  return cu
}
func @icmp_eq_zero_i64_any(i32) -> i32 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umax.i64x2 v
  z = iconst.i64 0
  c = icmp eq r, z
  cu = uext.i32 c
  return cu
}
func @multi_use_umin(i32) -> i32 export {
block0(p: i32):
  v = load.v128 p
  r = vreduce_umin.i8x16 v
  ru = uext.i32 r
  brif r, block1, block2
block1:
  c100 = iconst.i32 100
  out = iadd ru, c100
  return out
block2:
  return ru
}
"#;
    // Verify fused bytecode emits native `i8x16.all_true` (FD 63), `i64x2.all_true` (FD C3 01), `v128.any_true` (FD 53).
    let m = forge_ir::parse::parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let code_of = |name: &str| {
        crate::lower::compile_function(&m.decls, m.body(m.decls.func_by_name(name).unwrap()).unwrap())
            .unwrap()
            .code
    };
    assert!(code_of("brif_all_i8").windows(2).any(|w| w == [0xFD, 0x63]), "expected i8x16.all_true");
    assert!(code_of("icmp_eq_zero_i8").windows(2).any(|w| w == [0xFD, 0x63]), "expected i8x16.all_true");
    assert!(code_of("icmp_ne_zero_i64_all").windows(3).any(|w| w == [0xFD, 0xC3, 0x01]), "expected i64x2.all_true");
    assert!(code_of("icmp_eq_zero_i64_any").windows(2).any(|w| w == [0xFD, 0x53]), "expected v128.any_true");

    // Execute all numerical & fused functions in Node's WebAssembly runtime!
    run_in_node("wave29-vreduce", ir, r#"
        const P = 1024 * 40;
        const mem = new Uint8Array(e.memory.buffer);
        const setBytes = (arr) => mem.set(new Uint8Array(arr.buffer), P);

        // Numerical u8 min/max (high bit >= 0x80 verifies unsigned comparison!)
        setBytes(Uint8Array.from([200, 130, 255, 128, 129, 250, 140, 150, 160, 170, 180, 190, 210, 220, 230, 240]));
        assert.strictEqual(e.num_umin_i8(P), 128);
        assert.strictEqual(e.num_umax_i8(P), 255);
        assert.strictEqual(e.brif_all_i8(P), 1);
        assert.strictEqual(e.icmp_eq_zero_i8(P), 0);
        assert.strictEqual(e.multi_use_umin(P), 228);

        // Single zero in last lane (lane 15)
        setBytes(Uint8Array.from([2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0]));
        assert.strictEqual(e.num_umin_i8(P), 0);
        assert.strictEqual(e.num_umax_i8(P), 2);
        assert.strictEqual(e.brif_all_i8(P), 0);
        assert.strictEqual(e.icmp_eq_zero_i8(P), 1);
        assert.strictEqual(e.multi_use_umin(P), 0);

        // Numerical u16 / u32 / u64 unsigned boundary checks
        setBytes(Uint16Array.from([0xFFFF, 0x8001, 0x8000, 0x9000, 0xA000, 0xB000, 0xC000, 0xD000]));
        assert.strictEqual(e.num_umin_i16(P), 0x8000);
        setBytes(Uint32Array.from([1, 0x80000000, 5, 0x7FFFFFFF]));
        assert.strictEqual(e.num_umax_i32(P) >>> 0, 0x80000000);

        setBytes(BigUint64Array.from([0x8000000000000000n, 0xFFFFFFFFFFFFFFFFn]));
        assert.strictEqual(BigInt.asUintN(64, e.num_umin_i64(P)), 0x8000000000000000n);
        assert.strictEqual(BigInt.asUintN(64, e.num_umax_i64(P)), 0xFFFFFFFFFFFFFFFFn);
        assert.strictEqual(e.icmp_ne_zero_i64_all(P), 1);
        assert.strictEqual(e.icmp_eq_zero_i64_any(P), 0);

        setBytes(BigUint64Array.from([0x8000000000000000n, 0n]));
        assert.strictEqual(e.icmp_ne_zero_i64_all(P), 0);
        assert.strictEqual(e.icmp_eq_zero_i64_any(P), 0);

        setBytes(BigUint64Array.from([0n, 0n]));
        assert.strictEqual(e.icmp_ne_zero_i64_all(P), 0);
        assert.strictEqual(e.icmp_eq_zero_i64_any(P), 1);
    "#);
}

#[test]
fn deep_reducible_brif_chain_does_not_stack_overflow() {
    use std::fmt::Write as _;
    const N: usize = 4000;
    let mut ir = String::from("ptr32\nfunc @deep_brif_chain(i32) -> i32 export {\nblock0(v0: i32):\n");
    for i in 0..N {
        let next = i + 1;
        let trap_b = 2 * i + 1;
        let next_b = 2 * i + 2;
        let _ = writeln!(
            ir,
            "  c{i} = iconst.i32 1\n  v{next} = iadd v{i}, c{i}\n  z{i} = iconst.i32 0\n  k{i} = icmp eq v{next}, z{i}\n  brif k{i}, block{trap_b}, block{next_b}\nblock{trap_b}:\n  trap 1\nblock{next_b}:"
        );
    }
    let _ = writeln!(ir, "  return v{N}\n}}");
    let m = forge_ir::parse::parse_module(&ir).unwrap();
    let f = m.body(m.decls.func_by_name("deep_brif_chain").unwrap()).unwrap();
    let decls = m.decls.clone();
    let f = f.clone();
    let compiled = std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(move || crate::lower::compile_function(&decls, &f).unwrap())
        .unwrap()
        .join()
        .unwrap();
    assert!(!compiled.code.is_empty());
}

#[test]
fn deep_reducible_merge_chain_does_not_stack_overflow() {
    use std::fmt::Write as _;
    const N: usize = 4000;
    let mut ir = String::from("ptr32\nfunc @deep_merge_chain(i32) -> i32 export {\nblock0(v0: i32):\n");
    for i in 0..N {
        let next = i + 1;
        let imm = i & 1;
        let then_b = 3 * i + 1;
        let else_b = 3 * i + 2;
        let merge_b = 3 * i + 3;
        let _ = writeln!(
            ir,
            "  c{i} = iconst.i32 {imm}\n  k{i} = icmp eq v{i}, c{i}\n  brif k{i}, block{then_b}, block{else_b}\nblock{then_b}:\n  o{i} = iconst.i32 1\n  tv{i} = iadd v{i}, o{i}\n  jump block{merge_b}(tv{i})\nblock{else_b}:\n  w{i} = iconst.i32 2\n  ev{i} = iadd v{i}, w{i}\n  jump block{merge_b}(ev{i})\nblock{merge_b}(v{next}: i32):"
        );
    }
    let _ = writeln!(ir, "  return v{N}\n}}");
    let m = forge_ir::parse::parse_module(&ir).unwrap();
    let f = m.body(m.decls.func_by_name("deep_merge_chain").unwrap()).unwrap();
    let decls = m.decls.clone();
    let f = f.clone();
    let compiled = std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(move || crate::lower::compile_function(&decls, &f).unwrap())
        .unwrap()
        .join()
        .unwrap();
    assert!(!compiled.code.is_empty());
}
