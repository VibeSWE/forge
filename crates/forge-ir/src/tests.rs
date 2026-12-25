use crate::builder::*;
use crate::parse::parse_module;
use crate::print::module_to_string;
use crate::verify::verify_module;
use crate::*;

const SAMPLE: &str = r#"
decl @ext(i64, i32 sext) -> i64 import
data @tbl local rodata align 8 = "\00\00\00\00\00\00\00\00abc" reloc 0 @ext+4
func @sum(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v0
  brif v5, block2, block3
block2:
  v6 = iadd v4, v3
  v7 = iconst.i64 1
  v8 = iadd v3, v7
  store aligned v6, v1+8
  v9 = load.i64 notrap aligned v1-8
  jump block1(v8, v6)
block3:
  v10 = stack_addr ss0+8
  v11 = symbol_addr @tbl
  v12 = trunc.i32 v4
  v13 = call @ext(v4, v12)
  v14, v15 = uadd_overflow v13, v4
  switch v15, block4 [0: block5, 1: block4]
block4:
  return v14
block5: cold
  trap 3
}
"#;

#[test]
fn parse_print_roundtrip() {
    let m = parse_module(SAMPLE).unwrap();
    verify_module(&m).unwrap();
    let s1 = module_to_string(&m);
    let m2 = parse_module(&s1).unwrap_or_else(|e| panic!("{e}\n{s1}"));
    verify_module(&m2).unwrap();
    let s2 = module_to_string(&m2);
    assert_eq!(s1, s2);
}

#[test]
fn vbitrev_requires_i8x16_shape_and_matching_types() {
    let good = "func @ok(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vbitrev.i8x16 v0\n  return v1\n}\n";
    let m = parse_module(good).unwrap();
    verify_module(&m).unwrap();
    let text = module_to_string(&m);
    assert!(text.contains("vbitrev.i8x16"), "{text}");
    let reparsed = parse_module(&text).unwrap();
    verify_module(&reparsed).unwrap();
    assert_eq!(module_to_string(&reparsed), text);
    let wire = crate::sidecar::encode_wire_module(&m).unwrap();
    let decoded = crate::sidecar::decode_wire_module(&wire).unwrap();
    verify_module(&decoded).unwrap();
    assert_eq!(module_to_string(&decoded), text);

    for shape in ["i16x8", "i32x4", "i64x2", "f32x4", "f64x2"] {
        let src = format!(
            "func @f(v128) -> v128 export {{\nblock0(v0: v128):\n  v1 = vbitrev.{shape} v0\n  return v1\n}}\n"
        );
        let m = parse_module(&src).unwrap();
        let err = verify_module(&m).unwrap_err();
        assert!(err.msg.contains("invalid"), "{shape}: {}", err.msg);
    }
    let wide = "func @f(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vbitrev.i8x32 v0\n  return v1\n}\n";
    let err = verify_module(&parse_module(wide).unwrap()).unwrap_err();
    assert!(err.msg.contains("invalid"), "{wide}: {}", err.msg);

    // Operand and result must both be v128 for the i8x16 shape.
    let bad_operand = "func @f(v256) -> v128 export {\nblock0(v0: v256):\n  v1 = vbitrev.i8x16 v0\n  return v1\n}\n";
    let err = verify_module(&parse_module(bad_operand).unwrap()).unwrap_err();
    assert!(err.msg.contains("operand/result must be v128"), "{}", err.msg);

    let mut f = Function::new("bad", Signature::new(&[Type::V128], &[Type::V256]));
    let b = f.append_block();
    let p = f.append_block_param(b, Type::V128);
    let v = f.make_inst(InstData::VUnary { op: UnaryOp::Bitrev, shape: VecShape::I8x16, arg: p }, &[Type::V256]);
    f.append_inst(b, v);
    let r = f.first_result(v);
    let args = f.make_list(&[r]);
    let ret = f.make_inst(InstData::Return { args }, &[]);
    f.append_inst(b, ret);
    let err = crate::verify::verify_function(&f, None).unwrap_err();
    assert!(err.msg.contains("expected v128"), "{}", err.msg);
}

/// The example at the top of [`crate::print`] is the text format users
/// copy: it must parse, verify, and be what the printer writes. Read from
/// the source so it cannot go stale.
#[test]
fn the_documented_text_example_is_valid_ir() {
    let source = include_str!("print.rs");
    let mut example = String::new();
    let mut inside = false;
    for line in source.lines() {
        let Some(doc) = line.strip_prefix("//!") else { continue };
        if doc.trim_start().starts_with("```") {
            if inside {
                break;
            }
            inside = true;
            continue;
        }
        if inside {
            example.push_str(doc.strip_prefix(' ').unwrap_or(doc));
            example.push('\n');
        }
    }
    let m = parse_module(&example).unwrap_or_else(|e| panic!("the documented example does not parse: {e}\n{example}"));
    verify_module(&m).unwrap();
    assert_eq!(module_to_string(&m), example);
}

#[test]
fn ssa_builder_loop() {
    // sum = 0; i = 0; while i < n { sum += i; i += 1 } return sum
    let mut f = Function::new("loop", Signature::new(&[Type::I64], &[Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    let header = b.create_block();
    let body = b.create_block();
    let exit = b.create_block();
    let n = b.append_block_param(entry, Type::I64);
    let sum = b.declare_var(Type::I64);
    let i = b.declare_var(Type::I64);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let z = b.iconst(Type::I64, 0);
    b.def_var(sum, z);
    b.def_var(i, z);
    b.jump(header, &[]);
    b.switch_to_block(header);
    let iv = b.use_var(i);
    let c = b.icmp(IntCC::Ult, iv, n);
    b.brif(c, body, &[], exit, &[]);
    b.switch_to_block(body);
    b.seal_block(body);
    let s = b.use_var(sum);
    let iv = b.use_var(i);
    let s2 = b.iadd(s, iv);
    let one = b.iconst(Type::I64, 1);
    let i2 = b.iadd(iv, one);
    b.def_var(sum, s2);
    b.def_var(i, i2);
    b.jump(header, &[]);
    b.seal_block(header);
    b.switch_to_block(exit);
    b.seal_block(exit);
    let s = b.use_var(sum);
    b.ret(&[s]);
    b.finalize();
    crate::verify::verify_function(&f, None).unwrap_or_else(|e| panic!("{e}\n{f}"));
    // header gets exactly two params (sum, i)
    assert_eq!(f.block_params(header).len(), 2, "{f}");
}

#[test]
fn repeated_switch_edges_keep_their_own_ssa_arguments() {
    let mut f = Function::new("switch_args", Signature::new(&[Type::I64], &[Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let [entry, switch, other, join, single] = std::array::from_fn(|_| b.create_block());
    let input = b.append_block_param(entry, Type::I64);
    let common = b.declare_var(Type::I64);
    let varying = b.declare_var(Type::I64);
    b.switch_to_block(entry);
    b.def_var(common, input);
    b.brif(input, switch, &[], other, &[]);
    b.switch_to_block(switch);
    b.seal_block(switch);
    let first = b.iconst(Type::I64, 7);
    b.def_var(varying, first);
    let cases: Vec<_> = (0..128).map(|i| (i, if i % 2 == 0 { join } else { single })).collect();
    b.switch(input, &cases, join);
    b.switch_to_block(other);
    b.seal_block(other);
    let second = b.iconst(Type::I64, 11);
    b.def_var(varying, second);
    b.jump(join, &[]);
    b.switch_to_block(single);
    b.seal_block(single);
    assert_eq!(b.use_var(varying), first);
    b.ret(&[first]);
    b.switch_to_block(join);
    let x = b.use_var(common);
    let y = b.use_var(varying);
    let sum = b.iadd(x, y);
    b.ret(&[sum]);
    b.finalize();

    assert_eq!(f.block_params(join), &[y]);
    f.for_each_dest(f.terminator(switch).unwrap(), |edge| {
        assert_eq!(f.list(edge.args), if edge.block == join { std::slice::from_ref(&first) } else { &[] });
    });
    f.for_each_dest(f.terminator(other).unwrap(), |edge| assert_eq!(f.list(edge.args), &[second]));
    crate::verify::verify_function(&f, None).unwrap();
}

#[test]
fn alias_chains_rewrite_fixed_and_pooled_operands_without_changing_definitions() {
    let mut f = Function::default();
    let chain: Vec<_> = (0..4096).map(|i| {
        let inst = f.make_inst(InstData::Iconst { ty: Type::I64, imm: i }, &[Type::I64]);
        f.first_result(inst)
    }).collect();
    for pair in chain.windows(2) {
        f.replace_uses(pair[0], pair[1]);
    }
    let args = f.make_list(&[chain[1], chain[0]]);
    let call = f.make_inst(InstData::CallIndirect { sig: SigRef(0), callee: chain[0], args }, &[]);
    let dest = BlockCall { block: Block(0), args };
    let branch = f.make_inst(InstData::Brif { cond: chain[2], then_dest: dest, else_dest: dest }, &[]);
    f.resolve_all_aliases();
    let root = *chain.last().unwrap();
    assert_eq!(f.inst_args(call).as_slice(), &[root; 3]);
    assert_eq!(f.inst_args(branch).as_slice(), &[root; 5]);
    assert_eq!(f.values[chain[0].index()].def, ValueDef::Alias(chain[1]));
}

#[test]
fn dominators_and_loops() {
    let m = parse_module(SAMPLE).unwrap();
    let f = m.defined_funcs().next().unwrap().1;
    let cfg = analysis::Cfg::compute(f);
    let dt = analysis::DomTree::compute(f, &cfg);
    let li = analysis::LoopInfo::compute(f, &cfg, &dt);
    assert_eq!(li.loops.len(), 1);
    assert_eq!(li.loops[0].blocks.len(), 2);
    let b = |n| f.layout[n];
    assert!(dt.dominates(b(0), b(3)));
    assert!(dt.dominates(b(1), b(2)));
    assert!(!dt.dominates(b(2), b(3)));
}

#[test]
fn parse_errors_keep_source_lines_and_literals_across_chunks() {
    let prefix = format!(";{}\n", "x".repeat(2 << 20));
    let bad = format!("{prefix}func @f() export {{\nblock0:\n  trap 0 42\n}}\n");
    let err = parse_module(&bad).err().unwrap();
    assert_eq!((err.line, err.msg.as_str()), (4, "trailing tokens after trap: Some(Int(42))"));
    let err = parse_module("func @f() export {\nblock0:\n  trap 0\n").err().unwrap();
    assert_eq!((err.line, err.msg.as_str()), (0, "unterminated function"));
}

#[test]
fn quoted_data_reports_missing_end_and_counts_lines() {
    let src = "data @s local rodata align 1 = \"first\nsecond";
    let err = parse_module(src).unwrap_err();
    assert_eq!((err.line, err.msg.as_str()), (2, "unterminated string"));
    let err = parse_module(&format!("{src}\"\nunknown")).unwrap_err();
    assert_eq!(err.line, 3);
}

#[test]
fn parse_forward_reference_types() {
    // v9 is used (in block1) before it is defined (in block2): the inferred
    // result types must still come from the real operand types.
    let src = r#"
func @f(i32) -> i32 export {
block0(v0: i32):
  jump block2
block1:
  v5 = iadd v9, v9
  v6 = select v0, v9, v5
  return v6
block2:
  v9 = iconst.i32 -1
  jump block1
}
"#;
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    let f = m.defined_funcs().next().unwrap().1;
    assert!(f.insts.iter().any(|i| matches!(i, InstData::Iconst { ty: Type::I32, imm: 0xffff_ffff })));
}

#[test]
fn numbered_ssa_names_remain_distinct_from_sparse_and_named_values() {
    let src = "func @f(i64, i64) -> i64 export {\nblock0(v1: i64, v01: i64):\n  v999999999999999999999 = isub v1, v01\n  return v999999999999999999999\n}\n";
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let printed = m.to_string();
    assert!(printed.contains("isub v0, v1"));
    assert!(parse_module(&src.replace("v01: i64", "v1: i64")).unwrap_err().msg.contains("defined twice"));
}

#[test]
fn merge_modules_links_like_a_linker() {
    use crate::parse::parse_module;
    let a = parse_module(
        r#"
decl @g(i64) -> i64 import
data @k local rodata align 1 = "a"
func @h(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @_Rdup(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = call @g(v0)
  v2 = call @h(v1)
  v3 = call @_Rdup(v2)
  v4 = symbol_addr @k
  return v3
}
"#,
    )
    .unwrap();
    let b = parse_module(
        r#"
data @k local rodata align 1 = "b"
func @h(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 1
  v2 = iadd v0, v1
  return v2
}
func @_Rdup(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @g(i64) -> i64 hidden {
block0(v0: i64):
  v1 = call @h(v0)
  v2 = call @_Rdup(v1)
  v3 = symbol_addr @k
  return v2
}
"#,
    )
    .unwrap();
    let m = crate::merge_modules(vec![a, b]);
    crate::verify::verify_module(&m).unwrap();
    let defined: Vec<&str> = m.defined_funcs().map(|(id, _)| m.decls.func(id).name.as_str()).collect();
    // One `g` (import resolved), two distinct `h`, one `_Rdup`.
    assert_eq!(defined.iter().filter(|n| **n == "g").count(), 1, "{defined:?}");
    assert_eq!(defined.iter().filter(|n| n.starts_with("h")).count(), 2, "{defined:?}");
    assert_eq!(defined.iter().filter(|n| n.starts_with("_Rdup")).count(), 1, "{defined:?}");
    assert_eq!(m.decls.func(m.decls.func_by_name("g").unwrap()).linkage, Linkage::Hidden);
    assert_eq!(m.decls.datas.len(), 2);
    let text = m.to_string();
    // `g` calls its own module's `h` (the renamed one), `f` the first one.
    let g = &text[text.find("func @g").unwrap()..];
    assert!(g.contains("call @h.m1"), "{text}");
    assert!(g.contains("symbol_addr @k.m1"), "{text}");
}

#[test]
fn merge_identical_consts_keeps_one_copy() {
    use crate::parse::parse_module;
    // Three codegen units with their own copies of a table of slices, as the
    // frontend emits them.
    let unit = |f: &str, other: &str| {
        parse_module(&format!(
            r#"
data @__forge_alloc.0 local rodata align 4 = "abcd"
data @__forge_alloc.1 local rodata align 4 = "{other}"
data @__forge_alloc.2 local rodata align 8 = "\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 0 @__forge_alloc.0 reloc 16 @__forge_alloc.1+2
data @__forge_alloc.3 local data align 4 = "abcd"
data @named.{f} local rodata align 4 = "abcd"
func @{f}(i64) -> i64 export {{
block0(v0: i64):
  v1 = symbol_addr @__forge_alloc.2
  v2 = symbol_addr @__forge_alloc.3
  v3 = symbol_addr @named.{f}
  v4 = symbol_addr @__forge_alloc.1
  return v1
}}
"#
        ))
        .unwrap()
    };
    let mut m = crate::merge_modules(vec![unit("f", "wxyz"), unit("g", "wxyz"), unit("h", "wxyZ")]);
    assert_eq!(m.decls.datas.len(), 15);
    // `f` and `g`: the slices merge, then the tables. `h`: its second slice
    // differs, so only its first slice merges. Writable and named data stay.
    assert_eq!(crate::merge_identical_consts(&mut m), 4);
    crate::verify::verify_module(&m).unwrap();
    assert_eq!(m.decls.datas.len(), 11);
    assert_eq!(crate::merge_identical_consts(&mut m), 0);
    let text = m.to_string();
    let body = |n: &str| {
        let s = &text[text.find(&format!("func @{n}(")).unwrap()..];
        s[..s.find("\n}").unwrap()].to_string()
    };
    assert!(body("f").contains("v1 = symbol_addr @__forge_alloc.2\n"), "{text}");
    assert!(body("g").contains("v1 = symbol_addr @__forge_alloc.2\n"), "{text}");
    assert!(body("g").contains("v4 = symbol_addr @__forge_alloc.1\n"), "{text}");
    assert!(body("g").contains("v2 = symbol_addr @__forge_alloc.3.m1\n"), "{text}");
    assert!(body("g").contains("v3 = symbol_addr @named.g\n"), "{text}");
    assert!(body("h").contains("v1 = symbol_addr @__forge_alloc.2.m2\n"), "{text}");
    assert!(body("h").contains("v4 = symbol_addr @__forge_alloc.1.m2\n"), "{text}");
    // The table of `h` points to the shared first slice and its own second.
    let t = m.decls.data_by_name("__forge_alloc.2.m2").unwrap();
    let d = &m.decls.datas[t.index()];
    assert_eq!(d.relocs[0].target, Symbol::Data(m.decls.data_by_name("__forge_alloc.0").unwrap()));
    assert_eq!(d.relocs[1].target, Symbol::Data(m.decls.data_by_name("__forge_alloc.1.m2").unwrap()));
    assert_eq!(d.relocs[1].addend, 2);
}

#[test]
fn merge_identical_consts_keeps_used_roots() {
    let mut m = parse_module(
        r#"
data @__forge_alloc.0 local rodata align 4 = "abcd"
data @__forge_alloc.1 local rodata align 4 = "abcd" used
data @__forge_alloc.2 local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @__forge_alloc.0
data @__forge_alloc.3 local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @__forge_alloc.1 used
"#,
    )
    .unwrap();
    // The plain copies merge first, making the tables identical in turn.
    // Both survivors inherit the retention request of their removed copy.
    assert_eq!(crate::merge_identical_consts(&mut m), 2);
    assert_eq!(m.decls.datas.len(), 2);
    assert!(m.decls.datas.iter().all(|d| d.used && d.is_root()), "{m}");
}

/// Debug info goes through the text (a library's module for the
/// whole-program mode) and through `merge_modules`: one table of files
/// (the ones kept functions name), locations renumbered.
#[test]
fn debug_info_round_trip_and_merge() {
    let unit = |dir: &str, f: &str, files: &[&str], file: u32| {
        let dfiles: String = files.iter().map(|n| format!("dfile \"{n}\"\n")).collect();
        let (l1, l2) = (format!("{file} 7 5"), format!("{file} 9 0"));
        format!(
            "debug \"forge\" \"{f}\" \"{dir}\"\n{dfiles}dfunc @{f} \"m::{f}\" {file} 6\ndfunc @dead_{f} \"m::dead\" 0 1\n\
             decl @dead_{f}(i64) -> i64 import\n\n\
             func @{f}(i64) -> i64 export {{\nblock0(v0: i64):\n  loc {l1}\n  v1 = iconst.i64 1\n  v2 = iadd v0, v1\n  loc {l2}\n  return v2\n}}\n"
        )
    };
    let ta = unit("/a", "f", &["unused.rs", "src/lib.rs"], 1);
    let a = parse_module(&ta).unwrap();
    assert_eq!(module_to_string(&a), ta);
    let f = a.body(a.decls.func_by_name("f").unwrap()).unwrap();
    assert_eq!(f.locs.iter().map(|&l| unpack_loc(l)).collect::<Vec<_>>(), [(1, 7, 5), (1, 7, 5), (1, 9, 0)]);
    let (dir, abs) = if cfg!(windows) { ("C:/work/b", "D:/src/x.rs") } else { ("/b", "/abs/x.rs") };
    let b = parse_module(&unit(dir, "g", &["src/lib.rs", abs], 1)).unwrap();
    let c = parse_module(&unit("/a", "h", &["src/lib.rs"], 0)).unwrap();
    let m = crate::merge_modules(vec![a, b, c]);
    let d = m.decls.debug.as_ref().unwrap();
    assert_eq!((d.name.as_str(), d.comp_dir.as_str()), ("f", "/a"));
    // `unused.rs` and `dead`'s file are not named by a kept function;
    // `h`'s file is `f`'s.
    assert_eq!(d.files, ["src/lib.rs", abs]);
    let lines = |name: &str| {
        let id = m.decls.func_by_name(name).unwrap();
        let df = d.funcs.iter().find(|x| x.func == id).unwrap();
        (df.file, df.line, m.body(id).unwrap().locs.iter().map(|&l| unpack_loc(l)).collect::<Vec<_>>())
    };
    assert_eq!(lines("f"), (0, 6, vec![(0, 7, 5), (0, 7, 5), (0, 9, 0)]));
    assert_eq!(lines("g"), (1, 6, vec![(1, 7, 5), (1, 7, 5), (1, 9, 0)]));
    assert_eq!(lines("h"), (0, 6, vec![(0, 7, 5), (0, 7, 5), (0, 9, 0)]));
    assert_eq!(d.funcs.len(), 3);
    // Without debug info nothing is printed.
    assert!(!module_to_string(&parse_module(SAMPLE).unwrap()).contains("\n  loc "));
}

/// A duplicate that supersedes a weak definition changes the symbol: with a
/// body of its own it replaces the debug entry, without one the earlier body
/// (and its entry) stays.
#[test]
fn merge_supersedes_debug_entries_only_with_a_body() {
    let weak = |line: u32| {
        parse_module(&format!(
            "debug \"forge\" \"unit\" \"/a\"\ndfile \"lib.rs\"\ndfunc @f \"m::f\" 0 {line}\n\n\
             func @f() -> i64 weak {{\nblock0:\n  v0 = iconst.i64 1\n  return v0\n}}\n"
        ))
        .unwrap()
    };
    let strong = parse_module("decl @f() -> i64 export\n").unwrap();
    let m = crate::merge_modules(vec![weak(6), strong]);
    let id = m.decls.func_by_name("f").unwrap();
    assert_eq!(m.decls.func(id).linkage, Linkage::Export);
    assert!(m.body(id).is_some(), "the weak body stays");
    let d = m.decls.debug.as_ref().unwrap();
    let entry = d.funcs.iter().find(|df| df.func == id).expect("the entry of the staying body");
    assert_eq!(entry.line, 6);
    // With a body, the new definition prevails and so does its entry.
    let strong = parse_module(
        "debug \"forge\" \"unit\" \"/b\"\ndfile \"b.rs\"\ndfunc @f \"m::f\" 0 9\n\n\
         func @f() -> i64 export {\nblock0:\n  v0 = iconst.i64 2\n  return v0\n}\n",
    )
    .unwrap();
    let m = crate::merge_modules(vec![weak(6), strong]);
    let id = m.decls.func_by_name("f").unwrap();
    let entries: Vec<_> = m.decls.debug.as_ref().unwrap().funcs.iter().filter(|df| df.func == id).collect();
    assert_eq!(entries.len(), 1, "one entry for the prevailing body");
    assert_eq!(entries[0].line, 9);
}

#[test]
fn weak_symbol_resolution_is_order_independent() {
    let declaration = |linkage: Linkage, value: u8| {
        let mut m = Module::new();
        let f = m.declare_func("f", Signature::new(&[], &[Type::I64]), linkage);
        let d = m.declare_data("d", linkage, DataKind::ReadOnly);
        if linkage.is_definition() {
            let mut body = Function::new("f", m.decls.func(f).sig.clone());
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut body, &mut ssa);
            let entry = b.create_block();
            b.switch_to_block(entry);
            b.seal_block(entry);
            let v = b.iconst(Type::I64, value.into());
            b.ret(&[v]);
            b.finalize();
            m.define_func(f, body);
            m.decls.define_data(d, 1, vec![value], vec![]);
        }
        m
    };
    use Linkage::{Export, Import, Weak, WeakImport};
    for (lower, higher) in [(WeakImport, Import), (WeakImport, Weak), (WeakImport, Export), (Import, Weak), (Weak, Export)] {
        for reverse in [false, true] {
            let mut mods = vec![declaration(lower, 1), declaration(higher, 2)];
            if reverse {
                mods.reverse();
            }
            let m = merge_modules(mods);
            let f = m.decls.func_by_name("f").unwrap();
            let d = m.decls.data(m.decls.data_by_name("d").unwrap());
            assert_eq!((m.decls.func(f).linkage, d.linkage), (higher, higher));
            if higher.is_definition() {
                assert_eq!(d.bytes, [2]);
                assert!(m.body(f).unwrap().insts.iter().any(|i| matches!(i, InstData::Iconst { imm: 2, .. })));
            } else {
                assert!(m.body(f).is_none() && d.bytes.is_empty());
            }
        }
    }
}

#[test]
fn variadic_signature_with_no_optional_arguments_round_trips() {
    for text in ["(...)", "(f64, i32, ...)"] {
        let src = format!("decl @c_variadic{text} import\n");
        let module = parse_module(&src).unwrap();
        let sig = &module.decls.funcs[0].sig;
        assert_eq!(sig.variadic_from, Some(sig.params.len() as u16));
        assert_eq!(crate::print::sig_to_string(sig), text);
    }
}

#[test]
fn composite_parameter_layout_survives_text_serialization() {
    let text = "(f32 aggregate 3 4, f32, f32, i64 aggregate 2 8, i64)";
    let module = parse_module(&format!("decl @c{text} import\n")).unwrap();
    assert_eq!(crate::print::sig_to_string(&module.decls.funcs[0].sig), text);
    // A two-f16 HFA has a 2-byte stride (what the AArch64 ABI accepts for it).
    let text = "(f16 aggregate 2 2, f16)";
    let module = parse_module(&format!("decl @c{text} import\n")).unwrap();
    assert_eq!(crate::print::sig_to_string(&module.decls.funcs[0].sig), text);
    assert!(parse_module("decl @c(f16 aggregate 2 3) import\n").is_err());
}

/// Text written before columns: `loc` and one number, the file index (14
/// bits) and the line (18 bits). It is the same file and line today.
#[test]
fn legacy_text_locations_are_converted() {
    let old = |file: u32, line: u32| file << 18 | line;
    let src = format!(
        "debug \"forge\" \"unit\" \"/src\"\ndfile \"a.rs\"\ndfile \"b.rs\"\ndfunc @f \"m::f\" 1 6\n\n\
         func @f(i64) -> i64 export {{\nblock0(v0: i64):\n  loc {}\n  v1 = iconst.i64 1\n  loc {}\n  v2 = iadd v0, v1\n  loc 0\n  v3 = iadd v2, v1\n  loc {}\n  return v3\n}}\n",
        old(1, 7), old(0, 200_000), old(16_383, 262_143),
    );
    let m = parse_module(&src).unwrap();
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    assert_eq!(f.locs.iter().map(|&l| unpack_loc(l)).collect::<Vec<_>>(), [(1, 7, 0), (0, 200_000, 0), (0, 0, 0), (16_383, 262_143, 0)]);
    assert_eq!(legacy_loc(old(1, 7)), pack_loc(1, 7, 0));
    // It is written with columns, and read back unchanged.
    let text = module_to_string(&m);
    assert!(text.contains("\n  loc 1 7 0\n") && text.contains("\n  loc 0 200000 0\n") && text.contains("\n  loc 0\n"), "{text}");
    let again = parse_module(&text).unwrap();
    assert_eq!(again.body(again.decls.func_by_name("f").unwrap()).unwrap().locs, f.locs);
    // No location of either format.
    for bad in ["loc 4294967296", "loc 268435456 1 1", "loc 1 16777216 1", "loc 1 1 4096", "loc 1 1"] {
        assert!(parse_module(&src.replacen(&format!("loc {}", old(1, 7)), bad, 1)).is_err(), "{bad}");
    }
}

#[test]
fn rejects_mixed_pointer_widths_when_merging_and_decoding() {
    let source = "func @f() export {\nblock0:\n  return\n}\n";
    let narrow = parse_module(&format!("ptr32\n{source}")).unwrap();
    let wide = parse_module(source).unwrap();
    for parts in [vec![narrow.clone(), wide.clone()], vec![wide.clone(), narrow.clone()]] {
        assert!(crate::try_merge_modules(parts).unwrap_err().contains("pointer widths"));
    }
    assert!(crate::try_merge_modules(vec![narrow.clone()]).unwrap().decls.ptr_32);
    let mut broken = narrow;
    broken.bodies[0].as_mut().unwrap().ptr_32 = false;
    assert!(crate::try_merge_modules(vec![broken.clone()]).unwrap_err().contains("pointer widths"));
    let payload = crate::sidecar::encode_wire_module(&broken).unwrap();
    assert!(crate::sidecar::decode_wire_module(&payload).unwrap_err().to_string().contains("pointer widths"));

    let legacy = crate::sidecar::encode_binary_module(&wide).unwrap();
    let legacy = crate::sidecar::decode_binary_module(&legacy).unwrap();
    assert!(!legacy.decls.ptr_32);
    assert!(!legacy.bodies[0].as_ref().unwrap().ptr_32);
}

#[test]
fn data_section_survives_text_wire_and_merge() {
    let source = concat!(
        "data @a export data align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" section \"__DATA,__col,regular,no_dead_strip\"\n",
        "data @b export bss align 8 zero 16 section \"my_registry\"\n",
        "data @c export data align 8 = \"\\01\\00\\00\\00\\00\\00\\00\\00\"\n",
    );
    let m = parse_module(source).unwrap();
    let section = |m: &crate::Module, n: &str| m.decls.data(m.decls.data_by_name(n).unwrap()).section.clone();
    assert_eq!(section(&m, "a").as_deref(), Some("__DATA,__col,regular,no_dead_strip"));
    assert_eq!(section(&m, "b").as_deref(), Some("my_registry"));
    assert_eq!(section(&m, "c"), None);
    assert_eq!(module_to_string(&parse_module(&module_to_string(&m)).unwrap()), module_to_string(&m));
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    let back = crate::sidecar::decode_wire_module(&payload).unwrap();
    for n in ["a", "b", "c"] {
        assert_eq!(section(&back, n), section(&m, n), "{n}");
    }
    let merged = crate::try_merge_modules(vec![parse_module("data @a import data align 8 zero 8\n").unwrap(), m.clone()]).unwrap();
    assert_eq!(section(&merged, "a").as_deref(), Some("__DATA,__col,regular,no_dead_strip"));
}

#[test]
fn used_data_survives_text_wire_and_merge() {
    let source = concat!(
        "data @a export rodata align 1 = \"a\" used\n",
        "data @b local rodata align 1 = \"b\"\n",
    );
    let m = parse_module(source).unwrap();
    let used = |m: &crate::Module, n: &str| m.decls.data(m.decls.data_by_name(n).unwrap()).used;
    assert!(used(&m, "a") && !used(&m, "b"));
    assert!(m.decls.data(m.decls.data_by_name("a").unwrap()).is_root());
    assert!(!m.decls.data(m.decls.data_by_name("b").unwrap()).is_root());

    let printed = module_to_string(&m);
    assert!(printed.contains("= \"a\" used\n"), "{printed}");
    let text = parse_module(&printed).unwrap();
    assert!(used(&text, "a") && !used(&text, "b"));
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    let wire = crate::sidecar::decode_wire_module(&payload).unwrap();
    assert!(used(&wire, "a") && !used(&wire, "b"));
    let imported = parse_module("data @a import rodata align 1 = \"\0\"\n").unwrap();
    let merged = crate::try_merge_modules(vec![imported, m.clone()]).unwrap();
    assert!(used(&merged, "a"));
    assert!(crate::sidecar::encode_binary_module(&m).unwrap_err().to_string().contains("used statics"));
}

#[test]
fn home_survives_text_wire_and_binary() {
    // Which module each body came from after the whole-program merge: the
    // inliner's `from_another_module` reads it (see `XCRATE_THRESHOLD`).
    let m = parse_module("func @f() export {\nblock0:\n  return\n}\n").unwrap();
    assert!(m.decls.home.is_empty());
    assert!(!module_to_string(&m).contains("home"));
    let mut m = m;
    m.decls.home = vec![0, 2, crate::HOME_SHARED, u32::MAX];
    let text = module_to_string(&m);
    assert!(text.contains("home 0 2 4294967294 4294967295\n"), "{text}");
    assert_eq!(parse_module(&text).unwrap().decls.home, m.decls.home);
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    assert_eq!(crate::sidecar::decode_wire_module(&payload).unwrap().decls.home, m.decls.home);
    let payload = crate::sidecar::encode_binary_module(&m).unwrap();
    assert_eq!(crate::sidecar::decode_binary_module(&payload).unwrap().decls.home, m.decls.home);
}

#[test]
fn symbol_references_name_the_kind_when_a_function_and_data_share_a_name() {
    // Functions and data have separate name spaces: a merged whole program
    // can hold a static and a function with one linker name. A bare `@x`
    // means the function, so a text round trip must say `data @x` for the
    // static instead of silently retargeting its relocations.
    let mut m = Module::new();
    let f = m.declare_func("x", Signature::new(&[Type::I64], &[]), Linkage::Local);
    let d = m.declare_data("x", Linkage::Local, DataKind::ReadOnly);
    m.decls.define_data(
        d,
        8,
        vec![0; 16],
        vec![
            DataReloc { offset: 0, target: Symbol::Data(d), addend: 3 },
            DataReloc { offset: 8, target: Symbol::Func(f), addend: -4 },
        ],
    );
    verify_module(&m).unwrap();
    let text = module_to_string(&m);
    assert!(text.contains("reloc 0 data @x+3"), "{text}");
    assert!(text.contains("reloc 8 func @x-4"), "{text}");
    let back = parse_module(&text).unwrap();
    assert_eq!(back.decls.data(back.decls.data_by_name("x").unwrap()).relocs, m.decls.data(d).relocs);
}

#[test]
fn compiler_used_and_data_aliases_survive_text_wire_merge_and_compaction() {
    let source = concat!(
        "data @__forge_alloc.0 local rodata align 1 = \"dup\"\n",
        "data @__forge_alloc.1 local rodata align 1 = \"dup\"\n",
        "data @impl_a local rodata align 8 = \"\\05\\00\\00\\00\\00\\00\\00\\00\"\n",
        "data @keep_c local rodata align 1 = \"k\" compiler_used\n",
        "data_alias @eii_sym weak @impl_a\n",
    );
    let m = parse_module(source).unwrap();
    crate::verify::verify_module(&m).unwrap();
    let keep_c = m.decls.data(m.decls.data_by_name("keep_c").unwrap());
    assert!(keep_c.compiler_used && !keep_c.used && keep_c.is_root());
    assert_eq!(m.decls.data_aliases.len(), 1);
    assert_eq!(m.decls.data_aliases[0].name, "eii_sym");
    assert_eq!(m.decls.data_aliases[0].linkage, crate::Linkage::Weak);

    // Text and wire round-trips preserve both compiler_used and data_aliases.
    let printed = module_to_string(&m);
    assert!(printed.contains("compiler_used\n"), "{printed}");
    assert!(printed.contains("data_alias @eii_sym weak @impl_a\n"), "{printed}");
    assert_eq!(module_to_string(&parse_module(&printed).unwrap()), printed);
    let wire = crate::sidecar::decode_wire_module(&crate::sidecar::encode_wire_module(&m).unwrap()).unwrap();
    assert_eq!(module_to_string(&wire), printed);
    assert!(crate::sidecar::encode_binary_module(&m).is_err());

    // Constant compaction remaps data_alias targets.
    let mut compacted = m.clone();
    assert_eq!(crate::merge_identical_consts(&mut compacted), 1);
    crate::verify::verify_module(&compacted).unwrap();
    assert_eq!(compacted.decls.data(compacted.decls.data_aliases[0].target).name, "impl_a");

    // Merging a strong alias supersedes a weak alias with the same name.
    let strong = parse_module(concat!(
        "data @impl_b local rodata align 8 = \"\\09\\00\\00\\00\\00\\00\\00\\00\"\n",
        "data_alias @eii_sym export @impl_b\n",
    ))
    .unwrap();
    let merged = crate::try_merge_modules(vec![m, strong]).unwrap();
    crate::verify::verify_module(&merged).unwrap();
    assert_eq!(merged.decls.data_aliases.len(), 1);
    assert_eq!(merged.decls.data_aliases[0].linkage, crate::Linkage::Export);
    assert_eq!(merged.decls.data(merged.decls.data_aliases[0].target).name, "impl_b");
}

#[test]
fn legacy_binary_sidecar_rejects_metadata_it_cannot_carry() {
    // `forge-lto 3` (bincode) predates these fields and its serde layout
    // skips them: encoding must fail instead of silently dropping them, as
    // it already does for pointer width, stack protector, opt_size, used
    // statics, link sections, target features and function alignment.
    let source = "func @f() export {\nblock0:\n  return\n}\n";
    let mut m = parse_module(source).unwrap();
    m.decls.commute_float_nans = true;
    assert!(crate::sidecar::encode_binary_module(&m).unwrap_err().to_string().contains("commute_float_nans"));
    let mut m = parse_module(source).unwrap();
    m.decls.no_builtins = true;
    assert!(crate::sidecar::encode_binary_module(&m).unwrap_err().to_string().contains("no_builtins"));
    let mut m = parse_module(source).unwrap();
    m.decls.unordered_float_zeros = true;
    assert!(crate::sidecar::encode_binary_module(&m).unwrap_err().to_string().contains("unordered_float_zeros"));
    let mut m = parse_module(source).unwrap();
    m.decls.wasm_features.insert(crate::WasmFeatures::SIMD128);
    assert!(crate::sidecar::encode_binary_module(&m).unwrap_err().to_string().contains("wasm_simd"));
    for (feature, name, _) in crate::WasmFeatures::ALL {
        let mut m = parse_module(source).unwrap();
        m.decls.wasm_features.insert(feature);
        assert!(crate::sidecar::encode_binary_module(&m).unwrap_err().to_string().contains("wasm_"), "{name}");
    }
    let mut m = parse_module("decl @host() import\nfunc @f() export {\nblock0:\n  return\n}\n").unwrap();
    m.decls.funcs[0].wasm_import = Some(Box::new(crate::WasmImport { module: "env".into(), name: "host".into() }));
    assert!(crate::sidecar::encode_binary_module(&m).unwrap_err().to_string().contains("wasm imports"));

    // A module without them still round-trips through the legacy format.
    let m = parse_module(source).unwrap();
    let bytes = crate::sidecar::encode_binary_module(&m).unwrap();
    let decoded = crate::sidecar::decode_binary_module(&bytes).unwrap();
    assert_eq!(module_to_string(&decoded), module_to_string(&m));
}

#[test]
fn wasm_simd_survives_text_wire_merge_and_cache_keys() {
    let source = "ptr32\nwasm_simd\nfunc @f() export {\nblock0:\n  return\n}\n";
    let m = parse_module(source).unwrap();
    assert!(m.decls.wasm_simd());
    assert_eq!(m.decls.wasm_features, crate::WasmFeatures::SIMD128);
    assert!(module_to_string(&m).starts_with("ptr32\nwasm_simd\n"));
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    assert!(crate::sidecar::decode_wire_module(&payload).unwrap().decls.wasm_simd());
    let scalar = parse_module(&source.replace("wasm_simd\n", "")).unwrap();
    assert!(scalar.decls.wasm_features.is_empty());
    let payload = crate::sidecar::encode_wire_module(&scalar).unwrap();
    assert!(!crate::sidecar::decode_wire_module(&payload).unwrap().decls.wasm_simd());
    // A merged module (the link step) has the features of all its inputs.
    assert!(crate::try_merge_modules(vec![m.clone(), scalar.clone()]).unwrap().decls.wasm_simd());
    assert!(crate::try_merge_modules(vec![scalar.clone(), m.clone()]).unwrap().decls.wasm_simd());
    assert!(!crate::try_merge_modules(vec![scalar.clone(), scalar.clone()]).unwrap().decls.wasm_simd());
    // `+simd128` and `-simd128` modules never share cached results.
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&m), digest(&scalar));
}

#[test]
fn wasm_features_survive_text_wire_merge_and_cache_keys() {
    use crate::WasmFeatures;
    let body = "func @f() export {\nblock0:\n  return\n}\n";
    let scalar = parse_module(&format!("ptr32\n{body}")).unwrap();
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    let decl_bytes = |m: &crate::Module| {
        let mut bytes = Vec::new();
        crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut bytes), &m.decls);
        bytes
    };
    // Every subset of the features, alone and combined.
    let mut digests = std::collections::HashSet::new();
    for bits in 0..=0x1Fu8 {
        let features = WasmFeatures::from_bits(bits).unwrap();
        let keywords: String = features.keywords().map(|k| format!("{k}\n")).collect();
        let source = format!("ptr32\n{keywords}{body}");
        // Text.
        let m = parse_module(&source).unwrap();
        assert_eq!(m.decls.wasm_features, features, "{source}");
        assert_eq!(m.decls.wasm_simd(), features.contains(WasmFeatures::SIMD128));
        let text = module_to_string(&m);
        assert!(text.starts_with(&format!("ptr32\n{keywords}\n")), "{text}");
        assert_eq!(text.matches("wasm_").count(), features.keywords().count(), "{text}");
        assert_eq!(parse_module(&text).unwrap().decls.wasm_features, features);
        // Wire (`forge-lto 7`).
        let payload = crate::sidecar::encode_wire_module(&m).unwrap();
        assert_eq!(crate::sidecar::decode_wire_module(&payload).unwrap().decls.wasm_features, features);
        // A merged module has the features of all its inputs, in whatever
        // order they come: the link step must not drop `atomics` because
        // the crate being compiled (first) does not use it.
        for mods in [vec![m.clone(), scalar.clone()], vec![scalar.clone(), m.clone()], vec![scalar.clone(), m.clone(), scalar.clone()]] {
            assert_eq!(crate::try_merge_modules(mods).unwrap().decls.wasm_features, features);
        }
        let other = WasmFeatures::from_bits(!bits & 0x1F).unwrap();
        let mut rest = scalar.clone();
        rest.decls.wasm_features = other;
        assert_eq!(crate::try_merge_modules(vec![m.clone(), rest]).unwrap().decls.wasm_features, features | other);
        // Modules of different feature sets never share cached results.
        assert!(digests.insert(digest(&m)), "{features:?} shares a digest");

        // The declarations of a module with `simd128` at most are the bytes
        // they were before the other features existed: no third flag, no
        // feature byte. Last byte is the `home` length, then `flags2`.
        let bytes = decl_bytes(&m);
        let ext = bits & !WasmFeatures::SIMD128.bits();
        if ext == 0 {
            assert_eq!(bytes.len(), decl_bytes(&scalar).len());
            assert_eq!(bytes[bytes.len() - 2], 0, "flags2 of {features:?}");
        } else {
            assert_eq!(bytes.len(), decl_bytes(&scalar).len() + 1);
            assert_eq!(bytes[bytes.len() - 3..], [0x04, ext, 0], "flags2, features and home of {features:?}");
        }
        // `simd128` stays bit 7 of the first flags byte.
        let flags = bytes[bytes.len() - if ext == 0 { 3 } else { 4 }];
        assert_eq!(flags & 0x80 != 0, features.contains(WasmFeatures::SIMD128));
        assert_eq!(flags & 0x40, 0x40, "ptr32");
    }
    assert_eq!(digests.len(), 32);
    assert!(parse_module(&format!("ptr32\nwasm_gc\n{body}")).is_err());
}

#[test]
fn wire_module_decls_reject_malformed_wasm_features() {
    use crate::WasmFeatures;
    let mut m = parse_module("ptr32\nwasm_tail_call\nfunc @f() export {\nblock0:\n  return\n}\n").unwrap();
    let read = |bytes: &[u8]| crate::wire::read_module_decls(&mut crate::wire::Reader::new(bytes)).map(|d| d.wasm_features);
    let mut bytes = Vec::new();
    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut bytes), &m.decls);
    assert_eq!(read(&bytes).unwrap(), WasmFeatures::TAIL_CALL);
    // `[.., flags2 = 0x04, features, home length = 0]`.
    let at = bytes.len() - 2;
    assert_eq!(bytes[at - 1..], [0x04, WasmFeatures::TAIL_CALL.bits(), 0]);
    let with = |features: u8| {
        let mut bytes = bytes.clone();
        bytes[at] = features;
        bytes
    };
    assert_eq!(read(&with(0x1E)).unwrap().bits(), 0x1E);
    // The byte is there only for a feature other than `simd128`...
    assert!(read(&with(0)).is_err());
    // ...`simd128` has its own flag...
    assert!(read(&with(WasmFeatures::TAIL_CALL.bits() | WasmFeatures::SIMD128.bits())).is_err());
    // ...and a bit no feature owns is not skipped.
    assert!(read(&with(0x20)).is_err());
    assert!(read(&with(0x80 | WasmFeatures::TAIL_CALL.bits())).is_err());
    // Truncated before the byte.
    assert!(read(&bytes[..at]).is_err());
    // Debug-vars bit (0x08) without debug section and reserved bit (0x10) are rejected.
    let mut no_dbg = bytes.clone();
    no_dbg[at - 1] |= 0x08;
    assert!(read(&no_dbg).is_err());
    let mut reserved = bytes.clone();
    reserved[at - 1] |= 0x10;
    assert!(read(&reserved).is_err());

    // With `simd128` too: one bit in each place.
    m.decls.wasm_features.insert(WasmFeatures::SIMD128);
    let mut both = Vec::new();
    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut both), &m.decls);
    assert_eq!(both[at], WasmFeatures::TAIL_CALL.bits());
    assert_eq!(read(&both).unwrap(), WasmFeatures::SIMD128 | WasmFeatures::TAIL_CALL);
}

#[test]
fn wire_function_decl_rejects_reserved_flag() {
    let m = parse_module("decl @f() import\n").unwrap();
    let mut bytes = Vec::new();
    crate::wire::write_func_decl(&mut crate::wire::Writer::new(&mut bytes), &m.decls.funcs[0]);
    assert!(crate::wire::read_func_decl(&mut crate::wire::Reader::new(&bytes)).is_ok());
    *bytes.last_mut().unwrap() |= 0x40;
    assert!(crate::wire::read_func_decl(&mut crate::wire::Reader::new(&bytes)).is_err());
}

#[test]
fn stack_protector_mode_roundtrips_through_text_and_wire() {
    use crate::StackProtector;
    for mode in StackProtector::ALL {
        let attr = if mode == StackProtector::None { String::new() } else { format!("  stack_protector {}\n", mode.name()) };
        let src = format!("func @f() -> i64 export {{\n{attr}  ss0 = slot 16 align 1\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}}\n");
        let m = parse_module(&src).unwrap();
        crate::verify::verify_module(&m).unwrap();
        assert_eq!(m.bodies[0].as_ref().unwrap().stack_protector, mode);
        // Text.
        let text = crate::print::module_to_string(&m);
        assert_eq!(text.contains("stack_protector"), mode != StackProtector::None, "{text}");
        let again = parse_module(&text).unwrap();
        assert_eq!(again.bodies[0].as_ref().unwrap().stack_protector, mode);
        // Wire (`forge-lto 4`).
        let payload = crate::sidecar::encode_wire_module(&m).unwrap();
        let decoded = crate::sidecar::decode_wire_module(&payload).unwrap();
        assert_eq!(decoded.bodies[0].as_ref().unwrap().stack_protector, mode);
        // Function encoding only: the mode lives in bits 5-6 of the flags.
        let f = m.bodies[0].as_ref().unwrap();
        let mut bytes = Vec::new();
        crate::wire::write_function(&mut crate::wire::Writer::new(&mut bytes), f, false);
        let (g, _) = crate::wire::read_function(&mut crate::wire::Reader::new(&bytes), Some((f.name.clone(), f.sig.clone()))).unwrap();
        assert_eq!(g.stack_protector, mode);
        // The mode does not touch bit 7 (`LOCS_COLUMNS`, set only with
        // locations, and this body has none).
        assert_eq!(bytes[0] & crate::wire::LOCS_COLUMNS, 0);
        assert_eq!((bytes[0] >> 5) & 0x03, mode.bits());
    }
    assert!(parse_module("func @f() export {\n  stack_protector sometimes\nblock0:\n  return\n}\n").is_err());
}

#[test]
fn block_hints_round_trip_through_text_and_wire() {
    let src = "func @f() export {\nblock0:\n  jump block1\nblock1: cold\n  jump block2\nblock2: aside\n  jump block3\nblock3: cold aside\n  return\n}\n";
    let hints = |m: &Module| m.bodies[0].as_ref().unwrap().blocks.iter().map(|b| (b.cold, b.aside)).collect::<Vec<_>>();
    let want = [(false, false), (true, false), (false, true), (true, true)];
    let m = parse_module(src).unwrap();
    assert_eq!(hints(&m), want);
    assert_eq!(hints(&parse_module(&crate::print::module_to_string(&m)).unwrap()), want);
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    assert_eq!(hints(&crate::sidecar::decode_wire_module(&payload).unwrap()), want);
}

#[test]
fn win64_call_conv_round_trips_through_text_and_wire() {
    let mut sig = Signature::new(&[Type::I64], &[Type::I32]);
    sig.call_conv = CallConv::Win64;
    assert!(crate::print::sig_to_string(&sig).contains("win64cc"));
    let mut bytes = Vec::new();
    crate::wire::write_signature(&mut crate::wire::Writer::new(&mut bytes), &sig);
    let got = crate::wire::read_signature(&mut crate::wire::Reader::new(&bytes)).unwrap();
    assert_eq!(got, sig);
}

#[test]
fn commute_float_nans_roundtrips_through_text_wire_merge_and_cache() {
    assert!(!crate::ModuleDecls::default().commute_float_nans);
    let src = "commute_float_nans\nfunc @f(f64, f64) -> f64 export {\nblock0(a: f64, b: f64):\n  c = fadd a, b\n  return c\n}\n";
    let m = parse_module(src).unwrap();
    assert!(m.decls.commute_float_nans);
    assert!(module_to_string(&m).contains("commute_float_nans\n"));
    let again = parse_module(&module_to_string(&m)).unwrap();
    assert!(again.decls.commute_float_nans);

    // Wire roundtrip (true and false).
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    assert!(crate::sidecar::decode_wire_module(&payload).unwrap().decls.commute_float_nans);

    let strict = parse_module(&src.replace("commute_float_nans\n", "")).unwrap();
    assert!(!strict.decls.commute_float_nans);
    let strict_payload = crate::sidecar::encode_wire_module(&strict).unwrap();
    assert!(!crate::sidecar::decode_wire_module(&strict_payload).unwrap().decls.commute_float_nans);

    // Reserved bits in `flags2` are rejected.
    let mut decl_bytes = Vec::new();
    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut decl_bytes), &strict.decls);
    assert!(crate::wire::read_module_decls(&mut crate::wire::Reader::new(&decl_bytes)).is_ok());
    // Last byte of an empty-home/no-debug decl is `home` len (0), preceded by `flags2`.
    let flags2_idx = decl_bytes.len() - 2;
    decl_bytes[flags2_idx] |= 0x02;
    assert!(crate::wire::read_module_decls(&mut crate::wire::Reader::new(&decl_bytes)).is_err());

    // Merge uses conservative AND for `commute_float_nans`.
    let other_strict = parse_module("func @g(f64) -> f64 export {\nblock0(a: f64):\n  return a\n}\n").unwrap();
    let other_comm = parse_module("commute_float_nans\nfunc @g(f64) -> f64 export {\nblock0(a: f64):\n  return a\n}\n").unwrap();
    assert!(!crate::try_merge_modules(vec![m.clone(), other_strict.clone()]).unwrap().decls.commute_float_nans);
    assert!(!crate::try_merge_modules(vec![other_strict.clone(), m.clone()]).unwrap().decls.commute_float_nans);
    assert!(crate::try_merge_modules(vec![m.clone(), other_comm]).unwrap().decls.commute_float_nans);
    assert!(!crate::try_merge_modules(vec![strict.clone(), other_strict]).unwrap().decls.commute_float_nans);

    // Body cache digest distinguishes strict vs RFC 3514 NaN commutativity.
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&m), digest(&strict));
}

/// `#![no_builtins]` (and `compiler_builtins`): no pass may make a call of
/// `memcpy`/`memset` there, so the flag survives every form of a module and
/// keys cached bodies; a merge with such a module is one.
#[test]
fn no_builtins_roundtrips_through_text_wire_merge_and_cache() {
    assert!(!crate::ModuleDecls::default().no_builtins);
    let body = "func @f() export {\nblock0:\n  return\n}\n";
    let m = parse_module(&format!("no_builtins\n{body}")).unwrap();
    let plain = parse_module(body).unwrap();
    assert!(m.decls.no_builtins && !plain.decls.no_builtins);
    assert!(module_to_string(&m).contains("no_builtins\n"));
    assert!(parse_module(&module_to_string(&m)).unwrap().decls.no_builtins);
    for (module, want) in [(&m, true), (&plain, false)] {
        let payload = crate::sidecar::encode_wire_module(module).unwrap();
        assert_eq!(crate::sidecar::decode_wire_module(&payload).unwrap().decls.no_builtins, want);
    }
    let other = parse_module("func @g() export {\nblock0:\n  return\n}\n").unwrap();
    assert!(crate::try_merge_modules(vec![other.clone(), m.clone()]).unwrap().decls.no_builtins);
    assert!(!crate::try_merge_modules(vec![other, plain.clone()]).unwrap().decls.no_builtins);
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&m), digest(&plain));
}

#[test]
fn unordered_float_zeros_roundtrips_through_text_wire_merge_and_cache() {
    assert!(!crate::ModuleDecls::default().unordered_float_zeros);
    let src = "unordered_float_zeros\nfunc @f(f32, f32) -> f32 export {\nblock0(a: f32, b: f32):\n  c = fmin a, b\n  return c\n}\n";
    let relaxed = parse_module(src).unwrap();
    let strict = parse_module(&src.replace("unordered_float_zeros\n", "")).unwrap();
    for (m, want) in [(&relaxed, true), (&strict, false)] {
        assert_eq!(m.decls.unordered_float_zeros, want);
        assert!(!m.decls.commute_float_nans);
        assert_eq!(parse_module(&module_to_string(m)).unwrap().decls.unordered_float_zeros, want);
        let payload = crate::sidecar::encode_wire_module(m).unwrap();
        let decoded = crate::sidecar::decode_wire_module(&payload).unwrap();
        assert_eq!(decoded.decls.unordered_float_zeros, want);
        assert!(!decoded.decls.commute_float_nans);
    }

    // A merge keeps the order unless every module gives it up.
    let g = parse_module(&src.replace("@f", "@g")).unwrap();
    assert!(crate::try_merge_modules(vec![relaxed.clone(), g.clone()]).unwrap().decls.unordered_float_zeros);
    assert!(!crate::try_merge_modules(vec![strict.clone(), g.clone()]).unwrap().decls.unordered_float_zeros);
    assert!(!crate::try_merge_modules(vec![g, strict.clone()]).unwrap().decls.unordered_float_zeros);

    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&relaxed), digest(&strict));
}

#[test]
fn whole_program_survives_the_text_format() {
    // The text format is the input of `forge compile`/`opt` on `.fir` files:
    // a dumped whole-program module read back must keep the mode that gates
    // the interprocedural passes (IPCP, constant merging, devirtualization).
    let mut m = parse_module("func @f() export {\nblock0:\n  return\n}\n").unwrap();
    assert!(!m.decls.whole_program);
    for whole in [true, false] {
        m.decls.whole_program = whole;
        let text = module_to_string(&m);
        assert_eq!(text.contains("whole_program"), whole, "{text}");
        assert_eq!(parse_module(&text).unwrap().decls.whole_program, whole, "{text}");
    }
}

#[test]
fn builder_terminates_in_unreachable_cycles_without_a_preheader() {
    // Two unreachable blocks whose only predecessors are each other, and a
    // later block that reads the variable: following single-predecessor
    // blocks used to recurse forever.
    let mut f = Function::new("cycle", Signature::new(&[], &[Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    let a = b.create_block();
    let c = b.create_block();
    let read = b.create_block();
    let exit = b.create_block();
    let v = b.declare_var(Type::I64);
    b.switch_to_block(entry);
    let init = b.iconst(Type::I64, 5);
    b.def_var(v, init);
    b.jump(exit, &[]);
    b.switch_to_block(a);
    b.jump(c, &[]);
    b.switch_to_block(c);
    let cond = b.iconst(Type::I32, 1);
    b.brif(cond, a, &[], read, &[]);
    b.switch_to_block(read);
    let _ = b.use_var(v);
    b.jump(exit, &[]);
    b.switch_to_block(exit);
    let r = b.use_var(v);
    b.ret(&[r]);
    b.finalize();
    crate::verify::verify_function(&f, None).unwrap();
}

#[test]
fn builder_keeps_a_parameter_that_guards_its_own_result() {
    // An unreachable self-loop uses a variable before defining it: the back
    // edge passes the result around, and replacing the header parameter with
    // it would make the instruction use its own result.
    let mut f = Function::new("self_loop", Signature::new(&[], &[Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    let loop_block = b.create_block();
    let exit = b.create_block();
    let v = b.declare_var(Type::I64);
    b.switch_to_block(entry);
    let init = b.iconst(Type::I64, 5);
    b.def_var(v, init);
    b.jump(exit, &[]);
    b.switch_to_block(loop_block);
    let x = b.use_var(v);
    let y = b.imul(x, x);
    b.def_var(v, y);
    b.jump(loop_block, &[]);
    b.switch_to_block(exit);
    let r = b.use_var(v);
    b.ret(&[r]);
    b.finalize();
    crate::verify::verify_function(&f, None).unwrap();
}

#[test]
fn target_features_roundtrip_subset_wire_merge_and_cache() {
    use crate::TargetFeatures;

    // Subset logic and canonicalization.
    let aes = TargetFeatures::new(vec!["aes".into()]).unwrap();
    let avx2_aes = TargetFeatures::new(vec!["avx2".into(), "aes".into(), "aes".into()]).unwrap();
    let avx2_vaes = TargetFeatures::new(vec!["vaes".into(), "avx2".into(), "aes".into()]).unwrap();
    let neon = TargetFeatures::new(vec!["neon".into()]).unwrap();
    assert_eq!(avx2_aes.as_slice(), &["aes", "avx2"]);
    assert!(TargetFeatures::new(vec![]).is_none());
    assert!(TargetFeatures::new(vec![String::new()]).is_none());
    assert!(aes.is_subset_of(&aes));
    assert!(aes.is_subset_of(&avx2_aes));
    assert!(avx2_aes.is_subset_of(&avx2_vaes));
    assert!(!avx2_aes.is_subset_of(&aes));
    assert!(!aes.is_subset_of(&neon));
    assert!(!neon.is_subset_of(&avx2_vaes));

    // Text parse/print roundtrip (including canonical sorting, deduplication,
    // and explicit_target_features).
    let src = r#"
decl @ext_aes(i64) -> i64 import target_features "vaes,aes,aes"
func @helper(i64) -> i64 local alwaysinline target_features "avx2, aes" explicit_target_features {
block0(v0: i64):
  return v0
}
func @plain(i64) -> i64 export {
block0(v0: i64):
  v1 = call @helper(v0)
  return v1
}
"#;
    let m = parse_module(src).unwrap();
    crate::verify::verify_module(&m).unwrap();
    let ext = m.decls.func_by_name("ext_aes").unwrap();
    let helper = m.decls.func_by_name("helper").unwrap();
    let plain = m.decls.func_by_name("plain").unwrap();
    assert_eq!(m.decls.func(ext).target_features(), &["aes", "vaes"]);
    assert!(!m.decls.func(ext).explicit_target_features);
    assert_eq!(m.decls.func(helper).target_features(), &["aes", "avx2"]);
    assert!(m.decls.func(helper).explicit_target_features);
    assert!(m.decls.func(plain).target_features().is_empty());
    assert!(!m.decls.func(plain).explicit_target_features);
    assert!(!m.decls.func(helper).target_features_compatible_with(m.decls.func(plain)));
    assert!(m.decls.func(plain).target_features_compatible_with(m.decls.func(helper)));
    assert!(m.decls.func(helper).target_features_compatible_with(m.decls.func(helper)));

    let text = module_to_string(&m);
    assert!(text.contains("target_features \"aes,vaes\""), "{text}");
    assert!(!text.contains("target_features \"aes,vaes\" explicit_target_features"), "{text}");
    assert!(text.contains("target_features \"aes,avx2\" explicit_target_features"), "{text}");
    assert_eq!(module_to_string(&parse_module(&text).unwrap()), text);

    // Reject empty, invalid, or dangling explicit_target_features in text IR and verifier.
    assert!(parse_module("decl @bad() import target_features \"\"\n").is_err());
    assert!(parse_module("decl @bad() import target_features \", ,\"\n").is_err());
    assert!(parse_module("decl @bad() import target_features \"bad feat\"\n").is_err());
    assert!(parse_module("decl @bad() import explicit_target_features\n").is_err());
    {
        let mut bad_mod = parse_module("decl @bad() import\n").unwrap();
        let bad_id = bad_mod.decls.func_by_name("bad").unwrap();
        bad_mod.decls.funcs[bad_id.index()].explicit_target_features = true;
        assert!(crate::verify::verify_module(&bad_mod).is_err());
    }

    // Wire (`forge-lto 7`) roundtrip + pruning.
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    let decoded = crate::sidecar::decode_wire_module(&payload).unwrap();
    assert_eq!(module_to_string(&decoded), text);
    let dec_helper = decoded.decls.func(decoded.decls.func_by_name("helper").unwrap());
    let dec_ext = decoded.decls.func(decoded.decls.func_by_name("ext_aes").unwrap());
    let dec_plain = decoded.decls.func(decoded.decls.func_by_name("plain").unwrap());
    assert_eq!(dec_helper.target_features(), &["aes", "avx2"]);
    assert!(dec_helper.explicit_target_features);
    assert_eq!(dec_ext.target_features(), &["aes", "vaes"]);
    assert!(!dec_ext.explicit_target_features);
    assert!(dec_plain.target_features().is_empty());
    assert!(!dec_plain.explicit_target_features);

    // Legacy `forge-lto 3` rejects target_features rather than silently dropping them.
    assert!(crate::sidecar::encode_binary_module(&m).is_err());

    // Functions without target_features leave bit 6 (`0x40`) clear.
    let mut plain_bytes = Vec::new();
    crate::wire::write_func_decl(&mut crate::wire::Writer::new(&mut plain_bytes), m.decls.func(plain));
    assert_eq!(*plain_bytes.last().unwrap() & 0x40, 0);

    // Wire decoder rejects `explicit_target_features` (linkage bit 6) when `target_features` is absent.
    {
        let mut dangling = plain_bytes.clone();
        let linkage_pos = dangling.len() - 2;
        dangling[linkage_pos] |= 0x40;
        assert!(crate::wire::read_func_decl(&mut crate::wire::Reader::new(&dangling)).is_err());
    }

    // Wire decoder rejects malformed `target_features` payloads (count 0, unsorted, duplicate, invalid name).
    let make_bad = |feats: &[&str]| {
        let mut bytes = plain_bytes.clone();
        *bytes.last_mut().unwrap() |= 0x40;
        let mut w = crate::wire::Writer::new(&mut bytes);
        w.len(feats.len());
        for f in feats {
            w.str(f);
        }
        bytes
    };
    for bad in [
        make_bad(&[]),
        make_bad(&["avx2", "aes"]),
        make_bad(&["aes", "aes"]),
        make_bad(&[""]),
        make_bad(&["bad feat"]),
    ] {
        assert!(crate::wire::read_func_decl(&mut crate::wire::Reader::new(&bad)).is_err());
    }

    // `merge_modules` preserves definition target_features and explicit_target_features
    // across Import + Export in either order.
    let caller_mod = parse_module(r#"
decl @aes_fn(i64) -> i64 import
func @main(i64) -> i64 export {
block0(v0: i64):
  v1 = call @aes_fn(v0)
  return v1
}
"#).unwrap();
    let callee_mod = parse_module(r#"
func @aes_fn(i64) -> i64 export target_features "aes" explicit_target_features {
block0(v0: i64):
  return v0
}
"#).unwrap();
    for pair in [vec![caller_mod.clone(), callee_mod.clone()], vec![callee_mod, caller_mod]] {
        let merged = crate::try_merge_modules(pair).unwrap();
        let id = merged.decls.func_by_name("aes_fn").unwrap();
        assert_eq!(merged.decls.func(id).target_features(), &["aes"]);
        assert!(merged.decls.func(id).explicit_target_features);
    }

    // Body cache digest distinguishes target_features and explicit_target_features.
    let no_tf = parse_module(
        &src.replace(" target_features \"vaes,aes,aes\"", "")
            .replace(" target_features \"avx2, aes\" explicit_target_features", ""),
    )
    .unwrap();
    let session_only = parse_module(&src.replace(" explicit_target_features", "")).unwrap();
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&m), digest(&no_tf));
    assert_ne!(digest(&m), digest(&session_only));
}

#[test]
fn target_features_implications_and_soundness() {
    use crate::{TargetArch, TargetFeatures};
    let tf = |fs: &[&str]| TargetFeatures::new(fs.iter().map(|s| (*s).to_string()).collect()).unwrap();

    // x86-64 positive implications (transitive chain).
    let avx2 = tf(&["avx2"]);
    let avx = tf(&["avx"]);
    let sse42 = tf(&["sse4.2"]);
    let sse41 = tf(&["sse4.1"]);
    let ssse3 = tf(&["ssse3"]);
    let sse3 = tf(&["sse3"]);
    let sse2 = tf(&["sse2"]);
    let fma = tf(&["fma"]);
    let f16c = tf(&["f16c"]);
    let avx512f = tf(&["avx512f"]);
    let avx512bw = tf(&["avx512bw"]);
    let avx512vbmi = tf(&["avx512vbmi"]);
    let vaes = tf(&["vaes"]);
    let aes = tf(&["aes"]);
    let sm4 = tf(&["sm4"]);
    let vpclmulqdq = tf(&["vpclmulqdq"]);
    let pclmulqdq = tf(&["pclmulqdq"]);
    let bmi2 = tf(&["bmi2"]);
    let unknown = tf(&["custom_isa_v9"]);

    for sub in [&avx, &sse42, &sse41, &ssse3, &sse3, &sse2] {
        assert!(sub.is_subset_of(&avx2), "{sub:?} must be implied by avx2");
    }
    assert!(avx.is_subset_of(&fma));
    assert!(sse41.is_subset_of(&fma));
    assert!(avx2.is_subset_of(&avx512f));
    assert!(fma.is_subset_of(&avx512f));
    assert!(f16c.is_subset_of(&avx512f));
    assert!(avx512f.is_subset_of(&avx512bw));
    assert!(avx512bw.is_subset_of(&avx512vbmi));
    assert!(avx2.is_subset_of(&avx512vbmi));
    assert!(avx2.is_subset_of(&vaes));
    assert!(aes.is_subset_of(&vaes));
    assert!(avx.is_subset_of(&vpclmulqdq));
    assert!(pclmulqdq.is_subset_of(&vpclmulqdq));
    assert!(sse2.is_subset_of_arch(&aes, Some(TargetArch::X86_64)));
    assert!(!sse2.is_subset_of_arch(&aes, Some(TargetArch::AArch64)));
    assert!(!sse2.is_subset_of(&aes));
    assert!(avx2.is_subset_of_arch(&sm4, Some(TargetArch::X86_64)));
    assert!(sse2.is_subset_of_arch(&sm4, Some(TargetArch::X86_64)));
    assert!(!avx2.is_subset_of_arch(&sm4, Some(TargetArch::AArch64)));
    assert!(!avx2.is_subset_of(&sm4));

    // x86-64 negative / soundness checks.
    assert!(!avx2.is_subset_of(&avx));
    assert!(!avx2.is_subset_of(&fma));
    assert!(!fma.is_subset_of(&avx2));
    assert!(!f16c.is_subset_of(&avx2));
    assert!(!avx512f.is_subset_of(&avx2));
    assert!(!avx512bw.is_subset_of(&avx512f));
    assert!(!bmi2.is_subset_of(&avx2));
    assert!(!aes.is_subset_of(&avx2));
    assert!(!unknown.is_subset_of(&avx2));
    assert!(!avx.is_subset_of(&unknown));

    // Negative / disabled feature markers never imply and block disabled features.
    let neg_avx = tf(&["-avx", "avx2"]);
    assert!(!avx.is_subset_of(&neg_avx));
    assert!(!sse41.is_subset_of(&neg_avx));
    let neg_avx2 = tf(&["-avx2", "avx2"]);
    assert!(!avx2.is_subset_of(&neg_avx2));

    // aarch64 positive implications.
    let neon = tf(&["neon"]);
    let dotprod = tf(&["dotprod"]);
    let sha2 = tf(&["sha2"]);
    let sha3 = tf(&["sha3"]);
    let crc = tf(&["crc"]);
    let fp16 = tf(&["fp16"]);
    let fhm = tf(&["fhm"]);
    let sve = tf(&["sve"]);
    let sve2 = tf(&["sve2"]);
    let rcpc = tf(&["rcpc"]);
    let rcpc2 = tf(&["rcpc2"]);
    let bf16 = tf(&["bf16"]);
    let i8mm = tf(&["i8mm"]);

    for sup in [&dotprod, &sha2, &sha3, &fp16, &fhm, &sve, &sve2] {
        assert!(neon.is_subset_of(sup), "neon must be implied by {sup:?}");
    }
    assert!(sha2.is_subset_of(&sha3));
    assert!(fp16.is_subset_of(&fhm));
    assert!(fp16.is_subset_of(&sve));
    assert!(sve.is_subset_of(&sve2));
    assert!(rcpc.is_subset_of(&rcpc2));
    assert!(neon.is_subset_of_arch(&aes, Some(TargetArch::AArch64)));
    assert!(!neon.is_subset_of_arch(&aes, Some(TargetArch::X86_64)));
    assert!(!neon.is_subset_of(&aes));
    assert!(neon.is_subset_of_arch(&sm4, Some(TargetArch::AArch64)));
    assert!(!neon.is_subset_of_arch(&sm4, Some(TargetArch::X86_64)));
    assert!(!neon.is_subset_of(&sm4));

    // aarch64 negative / soundness checks (neither bf16 nor i8mm implies neon).
    for arch in [None, Some(TargetArch::AArch64), Some(TargetArch::X86_64)] {
        assert!(!neon.is_subset_of_arch(&bf16, arch), "bf16 must NOT imply neon ({arch:?})");
        assert!(!neon.is_subset_of_arch(&i8mm, arch), "i8mm must NOT imply neon ({arch:?})");
    }
    assert!(!sha3.is_subset_of(&sha2));
    assert!(!sha2.is_subset_of(&neon));
    assert!(!dotprod.is_subset_of(&neon));
    assert!(!aes.is_subset_of(&neon));
    assert!(!sm4.is_subset_of(&neon));
    assert!(!crc.is_subset_of(&neon));
    assert!(!dotprod.is_subset_of(&aes));
    assert!(!sve2.is_subset_of(&sve));
}

#[test]
fn func_align_roundtrip_wire_merge_and_verify() {
    use crate::parse::parse_module;

    let src = r#"
decl @ext_aligned() import align 64
func @aligned_fn(i64) -> i64 export align 4096 {
block0(v0: i64):
  return v0
}
func @plain(i64) -> i64 local {
block0(v0: i64):
  return v0
}
"#;
    let m = parse_module(src).unwrap();
    crate::verify::verify_module(&m).unwrap();
    let ext = m.decls.func_by_name("ext_aligned").unwrap();
    let aligned = m.decls.func_by_name("aligned_fn").unwrap();
    let plain = m.decls.func_by_name("plain").unwrap();
    assert_eq!(m.decls.func(ext).align, 64);
    assert_eq!(m.decls.func(aligned).align, 4096);
    assert_eq!(m.decls.func(plain).align, 0);

    let printed = m.to_string();
    assert!(printed.contains("align 4096"), "{printed}");
    assert!(printed.contains("align 64"), "{printed}");
    assert!(!printed.contains("func @plain(i64) -> i64 local align"), "{printed}");

    // Wire (`forge-lto 7`) roundtrip preserves alignment.
    let wire = crate::sidecar::encode_wire_module(&m).unwrap();
    let decoded = crate::sidecar::decode_wire_module(&wire).unwrap();
    assert_eq!(decoded.decls.func(decoded.decls.func_by_name("aligned_fn").unwrap()).align, 4096);
    assert_eq!(decoded.decls.func(decoded.decls.func_by_name("ext_aligned").unwrap()).align, 64);
    assert_eq!(decoded.decls.func(decoded.decls.func_by_name("plain").unwrap()).align, 0);

    // Legacy `forge-lto 3` rejects explicit function alignment rather than dropping it.
    assert!(crate::sidecar::encode_binary_module(&m).is_err());

    // Verifier rejects non-power-of-two and oversized alignments.
    let mut bad = m.clone();
    bad.decls.funcs[aligned.index()].align = 3;
    assert!(crate::verify::verify_module(&bad).is_err());
    bad.decls.funcs[aligned.index()].align = 1 << 30;
    assert!(crate::verify::verify_module(&bad).is_err());

    // `merge_modules` preserves alignment across Import + Export in either order.
    let caller = parse_module("decl @aligned_fn(i64) -> i64 import\n").unwrap();
    let callee = parse_module(
        "func @aligned_fn(i64) -> i64 export align 4096 {\nblock0(v0: i64):\n  return v0\n}\n",
    )
    .unwrap();
    for pair in [vec![caller.clone(), callee.clone()], vec![callee, caller]] {
        let merged = crate::try_merge_modules(pair).unwrap();
        let id = merged.decls.func_by_name("aligned_fn").unwrap();
        assert_eq!(merged.decls.func(id).align, 4096);
    }

    // Body cache digest distinguishes function alignment.
    let no_align = parse_module(&src.replace(" align 4096", "").replace(" align 64", "")).unwrap();
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&m), digest(&no_align));
}

#[test]
fn merge_identical_consts_with_statics_redirects_anon_to_static() {
    use crate::parse::parse_module;

    let src = r#"
data @__forge_alloc.0 local rodata align 8 = "\2a\00\00\00\00\00\00\00"
data @__forge_alloc.1 local rodata align 8 = "\2a\00\00\00\00\00\00\00"
data @__forge_alloc.2 local rodata align 8 = "\63\00\00\00\00\00\00\00"
data @__forge_alloc.3 local rodata align 8 = "\77\00\00\00\00\00\00\00"
data @FOO hidden rodata align 8 = "\2a\00\00\00\00\00\00\00"
data @PUB export rodata align 8 = "\63\00\00\00\00\00\00\00"
data @MUT hidden data align 8 = "\77\00\00\00\00\00\00\00"
func @f() -> i64 export {
block0:
  v0 = symbol_addr @__forge_alloc.0
  v1 = symbol_addr @__forge_alloc.1
  v2 = symbol_addr @__forge_alloc.2
  v3 = symbol_addr @__forge_alloc.3
  v4 = symbol_addr @FOO
  return v0
}
"#;
    // Without statics (unoptimized): only the two identical anon constants merge.
    let mut no_stat = parse_module(src).unwrap();
    assert_eq!(crate::merge_identical_consts(&mut no_stat), 1);
    crate::verify::verify_module(&no_stat).unwrap();
    assert!(no_stat.decls.data_by_name("__forge_alloc.0").is_some());
    assert!(no_stat.decls.data_by_name("FOO").is_some());

    // With statics (optimized): both anon copies of 42 redirect to `@FOO`
    // (declared *after* them), while exported `@PUB` and writable `@MUT` are not targets.
    let mut with_stat = parse_module(src).unwrap();
    assert_eq!(crate::merge_identical_consts_with_statics(&mut with_stat), 2);
    crate::verify::verify_module(&with_stat).unwrap();
    assert!(with_stat.decls.data_by_name("__forge_alloc.0").is_none());
    assert!(with_stat.decls.data_by_name("__forge_alloc.1").is_none());
    assert!(with_stat.decls.data_by_name("__forge_alloc.2").is_some());
    assert!(with_stat.decls.data_by_name("__forge_alloc.3").is_some());
    assert!(with_stat.decls.data_by_name("FOO").is_some());
    let printed = with_stat.to_string();
    assert!(printed.contains("v0 = symbol_addr @FOO\n  v1 = symbol_addr @FOO\n"), "{printed}");
}

/// A duplicate definition whose earlier copy is only a declaration: the
/// later module's body is the only one, and must not be dropped (nor be
/// recorded as shared).
#[test]
fn merge_keeps_a_body_when_the_earlier_duplicate_has_none() {
    use crate::parse::parse_module;
    for linkage in ["export", "weak", "hidden"] {
        let decl = parse_module(&format!("decl @f() -> i64 {linkage}\n")).unwrap();
        let body = parse_module(&format!(
            "func @f() -> i64 {linkage} target_features \"avx2\" {{\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}}\n"
        ))
        .unwrap();
        let m = crate::merge_modules(vec![decl, body]);
        let id = m.decls.func_by_name("f").unwrap();
        assert!(m.body(id).is_some(), "{linkage}: the only body was dropped");
        assert_eq!(m.decls.home[id.index()], 1, "{linkage}: home must name the body's module");
        assert_eq!(m.decls.func(id).target_features(), &["avx2"], "{linkage}: target_features must be preserved");
        crate::verify::verify_module(&m).unwrap();
    }
    // Two bodies still merge to the first, recorded as shared.
    let a = parse_module("func @f() -> i64 weak {\nblock0:\n  v0 = iconst.i64 1\n  return v0\n}\n").unwrap();
    let b = parse_module("func @f() -> i64 weak {\nblock0:\n  v0 = iconst.i64 2\n  return v0\n}\n").unwrap();
    let m = crate::merge_modules(vec![a, b]);
    let id = m.decls.func_by_name("f").unwrap();
    assert!(m.body(id).is_some());
    assert_eq!(m.decls.home[id.index()], crate::HOME_SHARED);
}

/// The module that brings the only body need not share the earlier
/// declaration's linkage: `export` next to `hidden`, or a strong reference
/// next to a weak definition, still name one symbol.
#[test]
fn merge_keeps_a_body_across_linkages() {
    use crate::parse::parse_module;
    for first in ["export", "weak", "hidden"] {
        for second in ["export", "weak", "hidden"] {
            let decl = parse_module(&format!("decl @f() -> i64 {first}\n")).unwrap();
            let body = parse_module(&format!(
                "func @f() -> i64 {second} target_features \"avx2\" {{\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}}\n"
            ))
            .unwrap();
            let m = crate::merge_modules(vec![decl, body]);
            let id = m.decls.func_by_name("f").unwrap();
            assert!(m.body(id).is_some(), "{first} then {second}: the only body was dropped");
            assert_eq!(m.decls.home[id.index()], 1, "{first} then {second}: home must name the body");
            assert_eq!(m.decls.func(id).target_features(), &["avx2"], "{first} then {second}: features");
            crate::verify::verify_module(&m).unwrap();
        }
    }

    // `export` decl + `weak` body and `weak` body + `export` decl must both
    // keep the body and resolve to `export` linkage.
    let export_decl = || parse_module("decl @f() -> i64 export\n").unwrap();
    let weak_body =
        || parse_module("func @f() -> i64 weak {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n").unwrap();
    let decl_then_body = crate::merge_modules(vec![export_decl(), weak_body()]);
    let body_then_decl = crate::merge_modules(vec![weak_body(), export_decl()]);
    let id1 = decl_then_body.decls.func_by_name("f").unwrap();
    let id2 = body_then_decl.decls.func_by_name("f").unwrap();
    assert!(decl_then_body.body(id1).is_some());
    assert!(body_then_decl.body(id2).is_some());
    assert_eq!(decl_then_body.decls.func(id1).linkage, Linkage::Export);
    assert_eq!(body_then_decl.decls.func(id2).linkage, Linkage::Export);
    crate::verify::verify_module(&decl_then_body).unwrap();
    crate::verify::verify_module(&body_then_decl).unwrap();
}

#[test]
fn heap_promoted_survives_the_text_format_without_pre_opt() {
    let mut decls = ModuleDecls::default();
    decls.declare_func("f", Signature::new(&[], &[]), Linkage::Local);
    for (pre_opt, heap_promoted) in [(false, 0u32), (false, 7), (true, 0), (true, 9)] {
        let mut f = Function::new("f", Signature::new(&[], &[]));
        f.pre_opt = pre_opt;
        f.heap_promoted = heap_promoted;
        let b = f.append_block();
        let t = f.make_inst(InstData::Return { args: ValueList::EMPTY }, &[]);
        f.append_inst(b, t);
        let text = crate::print::function_to_string(&f, Some(&decls));
        let back = crate::parse::parse_function(&text, &decls).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert_eq!((back.pre_opt, back.heap_promoted), (pre_opt, heap_promoted), "{text}");
    }
}

#[test]
fn v256_types_shapes_and_text_wire_roundtrips() {
    assert_eq!(Type::V256.bits(), 256);
    assert_eq!(Type::V256.bytes(), 32);
    assert!(Type::V256.is_vector());
    assert!(Type::V256.uses_fp_regs());
    assert!(!Type::V256.is_int());
    assert!(!Type::V256.is_float());
    assert_eq!(Type::V256.name(), "v256");
    assert_eq!(Type::from_name("v256"), Some(Type::V256));
    assert_eq!(Type::V256 as usize, 9);
    const { assert!(Type::COUNT == 11) };
    const { assert!(std::mem::size_of::<InstData>() <= 32) };

    // VecShape::ALL stays 128-bit; VecShape::WIRE covers all 18 shapes.
    assert_eq!(VecShape::ALL.len(), 6);
    assert!(VecShape::ALL.iter().all(|s| s.bits() == 128 && s.vec_type() == Type::V128));
    assert_eq!(VecShape::WIRE.len(), 18);

    let wide_shapes = [
        (VecShape::I8x32, "i8x32", Type::I8, 32, VecShape::I8x16, false),
        (VecShape::I16x16, "i16x16", Type::I16, 16, VecShape::I16x8, false),
        (VecShape::I32x8, "i32x8", Type::I32, 8, VecShape::I32x4, false),
        (VecShape::I64x4, "i64x4", Type::I64, 4, VecShape::I64x2, false),
        (VecShape::F32x8, "f32x8", Type::F32, 8, VecShape::F32x4, true),
        (VecShape::F64x4, "f64x4", Type::F64, 4, VecShape::F64x2, true),
    ];
    for (s, name, lane_ty, lanes, half, is_float) in wide_shapes {
        assert_eq!(s.bits(), 256);
        assert_eq!(s.vec_type(), Type::V256);
        assert_eq!(s.lane_ty(), lane_ty);
        assert_eq!(s.lanes(), lanes);
        assert_eq!(s.half(), half);
        assert_eq!(s.is_float(), is_float);
        assert_eq!(s.name(), name);
        assert_eq!(VecShape::from_name(name), Some(s));
    }

    let src = r#"
func @v256_all(v256, v128, i64) -> v256 export {
  ss0 = slot 32 align 32
block0(v0: v256, v1: v128, v2: i64):
  v3 = vconcat v1, v1
  v4 = vhalf.lo v0
  v5 = vhalf.hi v0
  v6 = vconcat v4, v5
  v7 = iconst.i8 7
  v8 = splat.i8x32 v7
  v9 = viadd.i8x32 v3, v8
  v10 = vbitmask.i8x32 v9
  v11 = iconst.i16 11
  v12 = splat.i16x16 v11
  v13 = visub.i16x16 v9, v12
  v14 = iconst.i32 3
  v15 = splat.i32x8 v14
  v16 = vimul.i32x8 v13, v15
  v17 = insertlane.i32x8 v16, v10, 7
  v18 = extractlane.i32x8 v17, 7
  v19 = splat.i64x4 v2
  v20 = vicmp.i64x4 eq v17, v19
  v21 = vselect v20, v6, v19
  v22 = fconst.f32 0x3fc00000
  v23 = splat.f32x8 v22
  v24 = vfadd.f32x8 v23, v21
  v25 = vstof.f32x8 v17
  v26 = vftos_sat.i32x8 v25
  v27 = fconst.f64 0x3ff8000000000000
  v28 = splat.f64x4 v27
  v29 = vfmul.f64x4 v28, v28
  v30 = vfcmp.f64x4 lt v28, v29
  v31 = vreduce_iadd.i32x8 v26
  v32 = iadd v18, v31
  v33 = insertlane.i32x8 v30, v32, 0
  v34 = stack_addr ss0
  store v33, v34
  v35 = load.v256 v34
  v36 = vbxor.i64x4 v35, v24
  return v36
}
"#;
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e}"));
    verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e}"));

    // Text round-trip.
    let printed = crate::print::module_to_string(&m);
    assert!(printed.contains("vconcat"));
    assert!(printed.contains("vhalf.lo"));
    assert!(printed.contains("vhalf.hi"));
    assert!(printed.contains("v256"));
    let reparsed = parse_module(&printed).unwrap_or_else(|e| panic!("reparse failed: {e}\n{printed}"));
    verify_module(&reparsed).unwrap_or_else(|e| panic!("reverify failed: {e}"));
    assert_eq!(crate::print::module_to_string(&reparsed), printed);

    // Wire (sidecar) round-trip.
    let wire_bytes = crate::sidecar::encode_wire_module(&m).unwrap();
    let decoded = crate::sidecar::decode_wire_module(&wire_bytes).unwrap_or_else(|e| panic!("wire decode failed: {e}"));
    verify_module(&decoded).unwrap_or_else(|e| panic!("wire verify failed: {e}"));
    assert_eq!(crate::print::module_to_string(&decoded), printed);
}

#[test]
fn v256_verifier_rejects_invalid_ir() {
    let cases = [
        // vconcat needs two v128 operands.
        ("func @f(v256, v128) -> v256 export {\nblock0(v0: v256, v1: v128):\n  v2 = vconcat v0, v1\n  return v2\n}\n", "vconcat"),
        ("func @f(i64, v128) -> v256 export {\nblock0(v0: i64, v1: v128):\n  v2 = vconcat v0, v1\n  return v2\n}\n", "vconcat"),
        // vhalf needs a v256 operand.
        ("func @f(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vhalf.lo v0\n  return v1\n}\n", "vhalf"),
        ("func @f(i64) -> v128 export {\nblock0(v0: i64):\n  v1 = vhalf.hi v0\n  return v1\n}\n", "vhalf"),
        // 128-bit shape on v256 operand, and 256-bit shape on v128 operand.
        ("func @f(v256) -> v128 export {\nblock0(v0: v256):\n  v1 = viadd.i32x4 v0, v0\n  return v1\n}\n", "v128"),
        ("func @f(v128) -> v256 export {\nblock0(v0: v128):\n  v1 = viadd.i32x8 v0, v0\n  return v1\n}\n", "v256"),
        ("func @f(v128) -> i32 export {\nblock0(v0: v128):\n  v1 = extractlane.i32x8 v0, 0\n  return v1\n}\n", "extractlane"),
        ("func @f(v128) -> i32 export {\nblock0(v0: v128):\n  v1 = vbitmask.i8x32 v0\n  return v1\n}\n", "vbitmask"),
        ("func @f(v128) -> i32 export {\nblock0(v0: v128):\n  v1 = vreduce_iadd.i32x8 v0\n  return v1\n}\n", "vreduce"),
        // vselect mixing v128 and v256.
        ("func @f(v256, v128) -> v256 export {\nblock0(v0: v256, v1: v128):\n  v2 = vselect v0, v1, v0\n  return v2\n}\n", "vselect"),
        // shuffle rejects v256.
        ("func @f(v256) -> v128 export {\nblock0(v0: v256):\n  v1 = shuffle v0, v0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]\n  return v1\n}\n", "shuffle"),
        // Unsupported vector shapes rejected on wide shapes (i8x32 vpopcnt is valid since Wave 31C, vswizzle since Wave 32C).
        ("func @f(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vpopcnt.i16x16 v0\n  return v1\n}\n", "invalid"),
        ("func @f(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vswizzle.i16x16 v0, v0\n  return v1\n}\n", "invalid"),
        ("func @f(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vsqdmulh.i16x16 v0, v0\n  return v1\n}\n", "invalid"),
        // bitcast and scalar select reject v256.
        ("func @f(v256) -> i128 export {\nblock0(v0: v256):\n  v1 = bitcast.i128 v0\n  return v1\n}\n", "bitcast"),
        ("func @f(i8, v256) -> v256 export {\nblock0(v0: i8, v1: v256):\n  v2 = select v0, v1, v1\n  return v2\n}\n", "select"),
        // Atomic ops reject vector types (v256 and v128).
        ("func @f(i64) -> v256 export {\nblock0(v0: i64):\n  v1 = atomic_load.v256 acquire v0\n  return v1\n}\n", "atomic_load"),
        ("func @f(i64, v256) export {\nblock0(v0: i64, v1: v256):\n  atomic_store release v1, v0\n  return\n}\n", "atomic_store"),
        ("func @f(i64, v256) -> v256 export {\nblock0(v0: i64, v1: v256):\n  v2 = atomic_cas.v256 seqcst v0, v1, v1\n  return v2\n}\n", "atomic_cas"),
        ("func @f(i64) -> v128 export {\nblock0(v0: i64):\n  v1 = atomic_load.v128 acquire v0\n  return v1\n}\n", "atomic_load"),
        ("func @f(i64, v128) export {\nblock0(v0: i64, v1: v128):\n  atomic_store release v1, v0\n  return\n}\n", "atomic_store"),
        ("func @f(i64, v128) -> v128 export {\nblock0(v0: i64, v1: v128):\n  v2 = atomic_cas.v128 seqcst v0, v1, v1\n  return v2\n}\n", "atomic_cas"),
    ];
    for (src, needle) in cases {
        let m = parse_module(src).unwrap_or_else(|e| panic!("unexpected parse failure for {src}: {e}"));
        let err = verify_module(&m).expect_err(&format!("verifier should have rejected:\n{src}"));
        assert!(err.msg.contains(needle), "expected error mentioning {needle:?}, got: {}", err.msg);
    }

    // Out-of-range lane index for wide shapes rejected by parser and verifier.
    assert!(parse_module("func @f(v256) -> i8 export {\nblock0(v0: v256):\n  v1 = extractlane.i8x32 v0, 32\n  return v1\n}\n").is_err());
    assert!(parse_module("func @f(v256, f64) -> v256 export {\nblock0(v0: v256, v1: f64):\n  v2 = insertlane.f64x4 v0, v1, 4\n  return v2\n}\n").is_err());
    // Manually construct an out-of-range lane in IR to check verifier too.
    let mut f = Function::new("bad_lane", Signature::new(&[Type::V256], &[Type::F64]));
    let b = f.append_block();
    let p = f.append_block_param(b, Type::V256);
    let ex = f.make_inst(InstData::ExtractLane { shape: VecShape::F64x4, lane: 4, arg: p }, &[Type::F64]);
    f.append_inst(b, ex);
    let r = f.first_result(ex);
    let args = f.make_list(&[r]);
    let ret = f.make_inst(InstData::Return { args }, &[]);
    f.append_inst(b, ret);
    assert!(crate::verify::verify_function(&f, None).is_err());
}

#[test]
fn v256_builder_uninitialized_var_materializes_valid_zero() {
    let mut f = Function::new("v256_zero", Signature::new(&[], &[Type::V256]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    b.switch_to_block(entry);
    b.seal_block(entry);
    let var = b.declare_var(Type::V256);
    let v = b.use_var(var);
    b.ret(&[v]);
    b.finalize();
    crate::verify::verify_function(&f, None).unwrap();
}

#[test]
fn v512_types_shapes_and_text_wire_roundtrips() {
    assert_eq!(Type::V512.bits(), 512);
    assert_eq!(Type::V512.bytes(), 64);
    assert!(Type::V512.is_vector());
    assert!(Type::V512.uses_fp_regs());
    assert!(!Type::V512.is_int());
    assert!(!Type::V512.is_float());
    assert_eq!(Type::V512.name(), "v512");
    assert_eq!(Type::from_name("v512"), Some(Type::V512));
    assert_eq!(Type::V512 as usize, 10);

    // The three vector types form one chain of halves and doubles.
    assert_eq!(Type::V128.double_vector(), Some(Type::V256));
    assert_eq!(Type::V256.double_vector(), Some(Type::V512));
    assert_eq!(Type::V512.double_vector(), None);
    assert_eq!(Type::V512.half_vector(), Some(Type::V256));
    assert_eq!(Type::V256.half_vector(), Some(Type::V128));
    assert_eq!(Type::V128.half_vector(), None);
    assert_eq!(Type::I64.double_vector(), None);
    assert_eq!(Type::I64.half_vector(), None);

    let shapes = [
        (VecShape::I8x64, "i8x64", Type::I8, 64, VecShape::I8x16, VecShape::I8x32, false),
        (VecShape::I16x32, "i16x32", Type::I16, 32, VecShape::I16x8, VecShape::I16x16, false),
        (VecShape::I32x16, "i32x16", Type::I32, 16, VecShape::I32x4, VecShape::I32x8, false),
        (VecShape::I64x8, "i64x8", Type::I64, 8, VecShape::I64x2, VecShape::I64x4, false),
        (VecShape::F32x16, "f32x16", Type::F32, 16, VecShape::F32x4, VecShape::F32x8, true),
        (VecShape::F64x8, "f64x8", Type::F64, 8, VecShape::F64x2, VecShape::F64x4, true),
    ];
    for (i, (s, name, lane_ty, lanes, half, narrower, is_float)) in shapes.into_iter().enumerate() {
        assert_eq!(s.bits(), 512);
        assert_eq!(s.vec_type(), Type::V512);
        assert_eq!(s.lane_ty(), lane_ty);
        assert_eq!(s.lanes(), lanes);
        assert_eq!(s.lanes() * s.lane_bits(), 512);
        assert_eq!(s.half(), half);
        assert_eq!(s.is_float(), is_float);
        assert_eq!(s.name(), name);
        assert_eq!(VecShape::from_name(name), Some(s));
        // The wire tags of the 512-bit shapes follow the 256-bit ones.
        assert_eq!(VecShape::WIRE[12 + i], s);

        // Same lane type, one width down and back up.
        assert_eq!(s.narrower(), Some(narrower));
        assert_eq!(narrower.wider(), Some(s));
        assert_eq!(narrower.narrower(), Some(half));
        assert_eq!(half.narrower(), None);
        assert_eq!(s.wider(), None);
        for (bits, shape) in [(128, half), (256, narrower), (512, s)] {
            assert_eq!(VecShape::with_lane(lane_ty, bits), Some(shape));
        }
        assert_eq!(VecShape::with_lane(lane_ty, 64), None);
        assert_eq!(VecShape::from_lane(lane_ty), Some(half));

        // Integer and float views keep the width.
        assert_eq!(s.as_int().bits(), 512);
        assert!(!s.as_int().is_float());
        assert_eq!(s.as_int().lane_bits(), s.lane_bits());
        if let Some(f) = s.as_float() {
            assert!(f.is_float());
            assert_eq!((f.bits(), f.lane_bits()), (512, s.lane_bits()));
        } else {
            assert!(s.lane_bits() < 32);
        }
    }
    assert_eq!(VecShape::with_lane(Type::I128, 512), None);

    // One mask bit per lane: only the 64-lane shape needs more than 32.
    for s in VecShape::WIRE {
        assert_eq!(s.bitmask_ty(), if *s == VecShape::I8x64 { Type::I64 } else { Type::I32 }, "{}", s.name());
    }

    let src = r#"
func @v512_all(v512, v256, i64) -> v512, i32 export {
  ss0 = slot 64 align 64
block0(v0: v512, v1: v256, v2: i64):
  v3 = vconcat v1, v1
  v4 = vhalf.lo v0
  v5 = vhalf.hi v0
  v6 = vconcat v4, v5
  v7 = iconst.i8 7
  v8 = splat.i8x64 v7
  v9 = viadd.i8x64 v3, v8
  v10 = vbitmask.i8x64 v9
  v11 = iconst.i16 11
  v12 = splat.i16x32 v11
  v13 = visub.i16x32 v9, v12
  v14 = iconst.i32 3
  v15 = splat.i32x16 v14
  v16 = vimul.i32x16 v13, v15
  v17 = insertlane.i64x8 v16, v10, 7
  v18 = extractlane.i32x16 v17, 15
  v19 = splat.i64x8 v2
  v20 = vicmp.i64x8 eq v17, v19
  v21 = vselect v20, v6, v19
  v22 = fconst.f32 0x3fc00000
  v23 = splat.f32x16 v22
  v24 = vfadd.f32x16 v23, v21
  v25 = vstof.f32x16 v17
  v26 = vftos_sat.i32x16 v25
  v27 = fconst.f64 0x3ff8000000000000
  v28 = splat.f64x8 v27
  v29 = vfmul.f64x8 v28, v28
  v30 = vfcmp.f64x8 lt v28, v29
  v31 = vreduce_iadd.i32x16 v26
  v32 = iadd v18, v31
  v33 = insertlane.i32x16 v30, v32, 0
  v34 = stack_addr ss0
  store v33, v34
  v35 = load.v512 v34
  v36 = vbxor.i64x8 v35, v24
  v37 = vbitmask.i16x32 v36
  v38 = vbitmask.i32x16 v36
  v39 = vbitmask.i64x8 v36
  v40 = iadd v37, v38
  v41 = iadd v40, v39
  v42 = vhalf.hi v36
  v43 = vhalf.lo v42
  v44 = vconcat v43, v43
  v45 = vconcat v44, v42
  v46 = vband.i32x16 v45, v36
  return v46, v41
}
"#;
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e}"));
    verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e}"));

    // The parser gives each result the type its operands call for.
    let (_, f) = m.defined_funcs().next().unwrap();
    let result_types: Vec<(String, Type)> = f
        .layout_insts()
        .filter(|&(_, i)| f.num_results(i) == 1)
        .map(|(_, i)| (f.inst(i).opcode_name().to_string(), f.value_type(f.first_result(i))))
        .collect();
    let types_of = |op: &str| result_types.iter().filter(|(n, _)| n == op).map(|&(_, t)| t).collect::<Vec<_>>();
    assert_eq!(types_of("vconcat"), [Type::V512, Type::V512, Type::V256, Type::V512]);
    assert_eq!(types_of("vhalf"), [Type::V256, Type::V256, Type::V256, Type::V128]);
    assert_eq!(types_of("vbitmask"), [Type::I64, Type::I32, Type::I32, Type::I32]);
    assert!(f.uses_v512() && f.uses_v256());
    assert!(f.sig.uses_v512() && f.sig.uses_v256());

    // Text round-trip.
    let printed = crate::print::module_to_string(&m);
    for needle in ["v512", "slot 64 align 64", "load.v512", "vbitmask.i8x64", "splat.i16x32", "vimul.i32x16"] {
        assert!(printed.contains(needle), "{needle} missing from:\n{printed}");
    }
    for needle in ["insertlane.i64x8", "vfadd.f32x16", "vfmul.f64x8"] {
        assert!(printed.contains(needle), "{needle} missing from:\n{printed}");
    }
    let reparsed = parse_module(&printed).unwrap_or_else(|e| panic!("reparse failed: {e}\n{printed}"));
    verify_module(&reparsed).unwrap_or_else(|e| panic!("reverify failed: {e}"));
    assert_eq!(crate::print::module_to_string(&reparsed), printed);

    // Wire (sidecar) round-trip.
    let wire_bytes = crate::sidecar::encode_wire_module(&m).unwrap();
    let decoded = crate::sidecar::decode_wire_module(&wire_bytes).unwrap_or_else(|e| panic!("wire decode failed: {e}"));
    verify_module(&decoded).unwrap_or_else(|e| panic!("wire verify failed: {e}"));
    assert_eq!(crate::print::module_to_string(&decoded), printed);
}

/// `uses_v512` sees a 512-bit value wherever it can appear, and a function
/// without one stays out: that is what keeps the backends, which do not
/// lower 512-bit vectors yet, from being asked to.
#[test]
fn uses_v512_finds_every_512_bit_use() {
    let uses = |src: &str| {
        let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        // The single walk of `vector_widths` answers both questions alike.
        assert_eq!(f.vector_widths(), (f.uses_v256(), f.uses_v512()), "{src}");
        (f.uses_v256(), f.uses_v512())
    };
    // Parameter, return, memory, a call signature, an intermediate value.
    for src in [
        "func @f(v512) export {\nblock0(v0: v512):\n  return\n}\n",
        "func @f(i64) export {\nblock0(v0: i64):\n  v1 = load.v512 v0\n  store v1, v0\n  return\n}\n",
        "decl @g(v512) import\nfunc @f(i64) export {\nblock0(v0: i64):\n  v1 = load.v512 v0\n  call @g(v1)\n  return\n}\n",
        "func @f(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = splat.i64x8 v0\n  v2 = vreduce_iadd.i64x8 v1\n  return v2\n}\n",
        "func @f(i8) -> i64 export {\nblock0(v0: i8):\n  v1 = splat.i8x64 v0\n  v2 = vbitmask.i8x64 v1\n  return v2\n}\n",
    ] {
        assert_eq!(uses(src), (false, true), "{src}");
    }
    // Joining or splitting crosses both widths.
    for src in [
        "func @f(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
        "func @f(i64, i64) export {\nblock0(v0: i64, v1: i64):\n  v2 = load.v512 v0\n  v3 = vhalf.lo v2\n  store v3, v1\n  return\n}\n",
    ] {
        assert_eq!(uses(src), (true, true), "{src}");
    }
    // Narrower vectors and scalars are neither.
    assert_eq!(uses("func @f(v128, i64) -> v128 export {\nblock0(v0: v128, v1: i64):\n  return v0\n}\n"), (false, false));
    assert_eq!(
        uses("func @f(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vconcat v0, v0\n  v2 = vhalf.lo v1\n  return v2\n}\n"),
        (true, false)
    );
}

#[test]
fn v512_verifier_rejects_invalid_ir() {
    let cases = [
        // vconcat joins two vectors of the same type, and v512 has no double.
        ("func @f(v512) -> v512 export {\nblock0(v0: v512):\n  v1 = vconcat v0, v0\n  return v1\n}\n", "vconcat"),
        ("func @f(v512, v256) -> v512 export {\nblock0(v0: v512, v1: v256):\n  v2 = vconcat v0, v1\n  return v2\n}\n", "vconcat"),
        ("func @f(v256, v128) -> v512 export {\nblock0(v0: v256, v1: v128):\n  v2 = vconcat v0, v1\n  return v2\n}\n", "vconcat"),
        ("func @f(v128, v256) -> v256 export {\nblock0(v0: v128, v1: v256):\n  v2 = vconcat v0, v1\n  return v2\n}\n", "vconcat"),
        // The half of a v512 is a v256, not a v128.
        ("func @f(v512) -> v128 export {\nblock0(v0: v512):\n  v1 = vhalf.lo v0\n  return v1\n}\n", "v128"),
        // A shape works on operands of its own width only.
        ("func @f(v512) -> v256 export {\nblock0(v0: v512):\n  v1 = viadd.i32x8 v0, v0\n  return v1\n}\n", "v256"),
        ("func @f(v512) -> v128 export {\nblock0(v0: v512):\n  v1 = viadd.i32x4 v0, v0\n  return v1\n}\n", "v128"),
        ("func @f(v256) -> v512 export {\nblock0(v0: v256):\n  v1 = viadd.i32x16 v0, v0\n  return v1\n}\n", "v512"),
        ("func @f(v128) -> v512 export {\nblock0(v0: v128):\n  v1 = vfadd.f64x8 v0, v0\n  return v1\n}\n", "v512"),
        ("func @f(v256) -> i32 export {\nblock0(v0: v256):\n  v1 = extractlane.i32x16 v0, 0\n  return v1\n}\n", "extractlane"),
        ("func @f(v256) -> i64 export {\nblock0(v0: v256):\n  v1 = vbitmask.i8x64 v0\n  return v1\n}\n", "vbitmask"),
        ("func @f(v256) -> i32 export {\nblock0(v0: v256):\n  v1 = vreduce_iadd.i32x16 v0\n  return v1\n}\n", "vreduce"),
        // The mask of 64 lanes is an i64.
        ("func @f(v512) -> i32 export {\nblock0(v0: v512):\n  v1 = vbitmask.i8x64 v0\n  return v1\n}\n", "return"),
        // vselect mixing widths.
        ("func @f(v512, v256) -> v512 export {\nblock0(v0: v512, v1: v256):\n  v2 = vselect v0, v1, v0\n  return v2\n}\n", "vselect"),
        // shuffle is 128-bit only.
        ("func @f(v512) -> v128 export {\nblock0(v0: v512):\n  v1 = shuffle v0, v0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]\n  return v1\n}\n", "shuffle"),
        // 128-bit-only vector ops rejected on 512-bit shapes.
        ("func @f(v512) -> v512 export {\nblock0(v0: v512):\n  v1 = vpopcnt.i8x64 v0\n  return v1\n}\n", "invalid"),
        ("func @f(v512) -> v512 export {\nblock0(v0: v512):\n  v1 = vswizzle.i8x64 v0, v0\n  return v1\n}\n", "invalid"),
        ("func @f(v512) -> v512 export {\nblock0(v0: v512):\n  v1 = vsqdmulh.i16x32 v0, v0\n  return v1\n}\n", "invalid"),
        // bitcast and scalar select reject v512.
        ("func @f(v512) -> i128 export {\nblock0(v0: v512):\n  v1 = bitcast.i128 v0\n  return v1\n}\n", "bitcast"),
        ("func @f(i8, v512) -> v512 export {\nblock0(v0: i8, v1: v512):\n  v2 = select v0, v1, v1\n  return v2\n}\n", "select"),
        // Atomic ops reject v512.
        ("func @f(i64) -> v512 export {\nblock0(v0: i64):\n  v1 = atomic_load.v512 acquire v0\n  return v1\n}\n", "atomic_load"),
        ("func @f(i64, v512) export {\nblock0(v0: i64, v1: v512):\n  atomic_store release v1, v0\n  return\n}\n", "atomic_store"),
        ("func @f(i64, v512) -> v512 export {\nblock0(v0: i64, v1: v512):\n  v2 = atomic_cas.v512 seqcst v0, v1, v1\n  return v2\n}\n", "atomic_cas"),
    ];
    for (src, needle) in cases {
        let m = parse_module(src).unwrap_or_else(|e| panic!("unexpected parse failure for {src}: {e}"));
        let err = verify_module(&m).expect_err(&format!("verifier should have rejected:\n{src}"));
        assert!(err.msg.contains(needle), "expected error mentioning {needle:?}, got: {}", err.msg);
    }

    // Out-of-range lane index rejected by the parser and by the verifier.
    assert!(parse_module("func @f(v512) -> i8 export {\nblock0(v0: v512):\n  v1 = extractlane.i8x64 v0, 64\n  return v1\n}\n").is_err());
    assert!(parse_module("func @f(v512, f64) -> v512 export {\nblock0(v0: v512, v1: f64):\n  v2 = insertlane.f64x8 v0, v1, 8\n  return v2\n}\n").is_err());
    assert!(parse_module("func @f(v512) -> i8 export {\nblock0(v0: v512):\n  v1 = extractlane.i8x64 v0, 63\n  return v1\n}\n").is_ok());

    // Results the parser never builds: each must have the type of its operand.
    let build = |param: Type, data: fn(Value) -> InstData, result: Type| {
        let mut f = Function::new("bad", Signature::new(&[param], &[result]));
        let b = f.append_block();
        let p = f.append_block_param(b, param);
        let inst = f.make_inst(data(p), &[result]);
        f.append_inst(b, inst);
        let r = f.first_result(inst);
        let args = f.make_list(&[r]);
        let ret = f.make_inst(InstData::Return { args }, &[]);
        f.append_inst(b, ret);
        crate::verify::verify_function(&f, None)
    };
    let extract = |p| InstData::ExtractLane { shape: VecShape::F64x8, lane: 8, arg: p };
    assert!(build(Type::V512, extract, Type::F64).is_err());
    let bitmask = |p| InstData::VBitmask { shape: VecShape::I8x64, arg: p };
    assert!(build(Type::V512, bitmask, Type::I32).is_err());
    assert!(build(Type::V512, bitmask, Type::I64).is_ok());
    let narrow_mask = |p| InstData::VBitmask { shape: VecShape::I16x32, arg: p };
    assert!(build(Type::V512, narrow_mask, Type::I64).is_err());
    assert!(build(Type::V512, narrow_mask, Type::I32).is_ok());
    let half = |p| InstData::VHalf { hi: true, arg: p };
    assert!(build(Type::V512, half, Type::V128).is_err());
    assert!(build(Type::V512, half, Type::V512).is_err());
    assert!(build(Type::V512, half, Type::V256).is_ok());
    assert!(build(Type::V256, half, Type::V256).is_err());
    assert!(build(Type::V256, half, Type::V128).is_ok());
    let concat = |p| InstData::VConcat { args: [p, p] };
    assert!(build(Type::V256, concat, Type::V256).is_err());
    assert!(build(Type::V256, concat, Type::V512).is_ok());
    assert!(build(Type::V128, concat, Type::V512).is_err());
    assert!(build(Type::V128, concat, Type::V256).is_ok());
}

#[test]
fn v512_builder_uninitialized_var_materializes_valid_zero() {
    let mut f = Function::new("v512_zero", Signature::new(&[], &[Type::V512]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    b.switch_to_block(entry);
    b.seal_block(entry);
    let var = b.declare_var(Type::V512);
    let v = b.use_var(var);
    b.ret(&[v]);
    b.finalize();
    crate::verify::verify_function(&f, None).unwrap();
    assert!(f.uses_v512());

    // The builder's own vector helpers follow the operand's width.
    let mut f = Function::new("v512_build", Signature::new(&[Type::V256], &[Type::V256, Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    let p = b.append_block_param(entry, Type::V256);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let wide = b.vconcat(p, p);
    let mask = b.vbitmask(VecShape::I8x64, wide);
    let hi = b.vhalf(true, wide);
    b.ret(&[hi, mask]);
    b.finalize();
    crate::verify::verify_function(&f, None).unwrap();
    assert_eq!(f.value_type(wide), Type::V512);
    assert_eq!(f.value_type(mask), Type::I64);
    assert_eq!(f.value_type(hi), Type::V256);
}

/// A declaration that supersedes a weak definition but brings no body of
/// its own (a strong reference next to a weak definition) keeps the earlier
/// body: what describes that body must stay with it. Otherwise the inliner
/// sees no target features on a body that uses them and may inline it into
/// a caller that does not have them.
#[test]
fn merge_keeps_a_staying_body_declaration_fields() {
    use crate::parse::parse_module;
    for linkage in ["export", "hidden"] {
        let body = parse_module(
            "func @f() -> i64 weak target_features \"avx2\" align 64 {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n",
        )
        .unwrap();
        let decl = parse_module(&format!("decl @f() -> i64 {linkage}\n")).unwrap();
        let m = crate::merge_modules(vec![body, decl]);
        let id = m.decls.func_by_name("f").unwrap();
        assert!(m.body(id).is_some(), "{linkage}: the body stays");
        assert_eq!(m.decls.func(id).target_features(), &["avx2"], "{linkage}: features of the staying body");
        assert_eq!(m.decls.func(id).align, 64, "{linkage}: alignment of the staying body");
        crate::verify::verify_module(&m).unwrap();
    }
    // The order does not decide whether the body survives: a declaration
    // without one first, the weak definition with the only body second.
    for linkage in ["export", "hidden"] {
        let decl = parse_module(&format!("decl @f() -> i64 {linkage}\n")).unwrap();
        let body = parse_module(
            "func @f() -> i64 weak target_features \"avx2\" align 64 {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n",
        )
        .unwrap();
        let m = crate::merge_modules(vec![decl, body]);
        let id = m.decls.func_by_name("f").unwrap();
        let tag = format!("{linkage} first");
        assert!(m.body(id).is_some(), "{tag}: the only body was dropped");
        let f = m.decls.func(id);
        let want = Linkage::from_name(linkage).unwrap();
        assert_eq!(f.linkage, want, "{tag}: linkage");
        assert_eq!(f.target_features(), &["avx2"], "{tag}: features");
        assert_eq!(f.align, 64, "{tag}: alignment of the body");
        assert_eq!(m.decls.home[id.index()], 1, "{tag}: home names the body");
        crate::verify::verify_module(&m).unwrap();
    }
}

/// Copies of one mangled local instance are one symbol. When only one copy
/// has a body it must stay under the shared name: renaming it apart left the
/// declaration - and every call to it - without a definition.
#[test]
fn merge_keeps_one_symbol_for_a_mangled_local_instance() {
    use crate::parse::parse_module;
    let decl = || {
        parse_module(
            "decl @_Rfoo() -> i64 local\nfunc @caller() -> i64 export {\nblock0:\n  v0 = call @_Rfoo()\n  return v0\n}\n",
        )
        .unwrap()
    };
    let body = || {
        parse_module("func @_Rfoo() -> i64 local {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n").unwrap()
    };
    for mods in [vec![decl(), body()], vec![body(), decl()]] {
        let m = crate::merge_modules(mods);
        let id = m.decls.func_by_name("_Rfoo").unwrap();
        assert!(m.body(id).is_some(), "the only body must stay with the symbol");
        assert!(m.decls.func_by_name("_Rfoo.m1").is_none(), "no copy renamed apart");
        let caller = m.decls.func_by_name("caller").unwrap();
        let callee = m
            .body(caller)
            .unwrap()
            .insts
            .iter()
            .find_map(|inst| match inst {
                crate::InstData::Call { callee, .. } => Some(*callee),
                _ => None,
            })
            .unwrap();
        assert_eq!(callee, id, "the call must reach the body");
        crate::verify::verify_module(&m).unwrap();
    }
    // Two bodies still keep the first, recorded as shared.
    let m = crate::merge_modules(vec![body(), body()]);
    let id = m.decls.func_by_name("_Rfoo").unwrap();
    assert_eq!(m.decls.home[id.index()], crate::HOME_SHARED);
}

/// Merges declarations of `@f` (each a linkage and its attributes, with a
/// body when the linkage ends in `body`) of modules where calls unwind, and
/// returns whether calls of `@f` still may.
fn merged_f_may_unwind(copies: &[&str]) -> bool {
    use crate::parse::parse_module;
    let mods = copies
        .iter()
        .map(|copy| {
            let src = match copy.split_once(" body") {
                Some((linkage, attrs)) => format!("unwind\nfunc @f() {linkage}{attrs} {{\nblock0:\n  return\n}}\n"),
                None => format!("unwind\ndecl @f() {copy}\n"),
            };
            parse_module(&src).unwrap_or_else(|e| panic!("{src}: {e:?}"))
        })
        .collect();
    let m = crate::try_merge_modules(mods).unwrap();
    crate::verify::verify_module(&m).unwrap();
    m.decls.may_unwind(m.decls.func_by_name("f").unwrap())
}

/// An `extern "C"` declaration (`nounwind`) in one crate promises nothing
/// about the calls of a crate that declares the same symbol
/// `extern "C-unwind"`: those may unwind, into landing pads that run
/// destructors or catch the panic.
#[test]
fn merge_keeps_an_import_that_may_unwind() {
    for (copies, may_unwind) in [
        (&["import nounwind", "import"][..], true),
        (&["import", "import nounwind"], true),
        (&["import nounwind", "import nounwind"], false),
        (&["import", "import"], true),
        // A third crate does not bring the promise back.
        (&["import nounwind", "import", "import nounwind"], true),
        // A weak reference is a declaration like any other, whichever
        // linkage the merged symbol takes.
        (&["weak_import", "import nounwind"], true),
        (&["import nounwind", "weak_import"], true),
        (&["weak_import nounwind", "import nounwind"], false),
    ] {
        assert_eq!(merged_f_may_unwind(copies), may_unwind, "{copies:?}");
    }
}

/// A strong definition knows its body: what it says stands, whatever the
/// other modules declare and in either order. Without one, a weak definition
/// included (the linker may prefer another), every copy has to agree.
#[test]
fn merge_takes_nounwind_from_a_strong_definition_only() {
    let check = |a: &str, b: &str, may_unwind: bool| {
        assert_eq!(merged_f_may_unwind(&[a, b]), may_unwind, "{a} then {b}");
        assert_eq!(merged_f_may_unwind(&[b, a]), may_unwind, "{b} then {a}");
    };
    for strong in ["export body", "hidden body"] {
        let quiet = format!("{strong} nounwind");
        for other in ["import", "import nounwind", "weak_import", "weak body", "weak body nounwind"] {
            check(strong, other, true);
            check(&quiet, other, false);
        }
    }
    for other in ["import", "weak", "weak body"] {
        check("weak body nounwind", other, true);
        check("weak body nounwind", &format!("{other} nounwind"), false);
        check("weak body", &format!("{other} nounwind"), true);
    }
    // A strong declaration without a body leaves the weak one in place.
    check("export nounwind", "weak body", true);
    check("export", "weak body nounwind", true);
    check("export nounwind", "weak body nounwind", false);
    // The strong definition decides, also last of three.
    assert!(!merged_f_may_unwind(&["import", "weak body", "export body nounwind"]));
    assert!(merged_f_may_unwind(&["import nounwind", "weak body nounwind", "export body"]));
}

/// `noreturn` is merged the same way: a crate may declare `-> !` a function
/// it only calls where that function exits, while the calls of another crate
/// return and what they wrote is read.
#[test]
fn merge_keeps_a_declaration_that_may_return() {
    use crate::parse::parse_module;
    let body = "{\nblock0:\n  return\n}";
    let check = |a: &str, b: &str, noreturn: bool| {
        for (first, second) in [(a, b), (b, a)] {
            let part = |copy: &str| {
                let src = match copy.split_once(" body") {
                    Some((linkage, attrs)) => format!("func @f() {linkage}{attrs} {body}\n"),
                    None => format!("decl @f() {copy}\n"),
                };
                parse_module(&src).unwrap_or_else(|e| panic!("{src}: {e:?}"))
            };
            let m = crate::try_merge_modules(vec![part(first), part(second)]).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            assert_eq!(m.decls.func(id).noreturn, noreturn, "{first} then {second}");
        }
    };
    check("import noreturn", "import", false);
    check("import noreturn", "import noreturn", true);
    check("import noreturn", "export body", false);
    check("import", "export body noreturn", true);
    check("import noreturn", "weak body", false);
    check("import", "weak body noreturn", false);
    check("weak body noreturn", "weak body", false);
    check("weak body", "hidden body noreturn", true);
}

/// The body of a mangled local instance decides for its declarations.
#[test]
fn merge_takes_nounwind_from_the_body_of_a_local_instance() {
    use crate::parse::parse_module;
    let body = |attr: &str| parse_module(&format!("unwind\nfunc @_Rfoo() local{attr} {{\nblock0:\n  return\n}}\n")).unwrap();
    let decl = |attr: &str| parse_module(&format!("unwind\ndecl @_Rfoo() local{attr}\n")).unwrap();
    for (of_body, of_decl, nounwind) in [("", " nounwind", false), (" nounwind", "", true)] {
        for mods in [vec![body(of_body), decl(of_decl)], vec![decl(of_decl), body(of_body)]] {
            let m = crate::try_merge_modules(mods).unwrap();
            let id = m.decls.func_by_name("_Rfoo").unwrap();
            assert_eq!(m.decls.func(id).nounwind, nounwind, "body{of_body}, declaration{of_decl}");
        }
    }
}

/// Modules where calls do not unwind (`panic=abort`) leave `nounwind` unset
/// on most declarations: that is no claim that calls may unwind, and must
/// not take the attribute from a module that does set it.
#[test]
fn merge_ignores_unset_nounwind_where_calls_do_not_unwind() {
    use crate::parse::parse_module;
    let import = |header: &str, attr: &str| parse_module(&format!("{header}decl @logf(f32) -> f32 import{attr}\n")).unwrap();
    for (first, second, nounwind) in [
        (("", ""), ("", " nounwind"), true),
        (("", " nounwind"), ("", ""), true),
        (("", ""), ("unwind\n", " nounwind"), true),
        (("unwind\n", " nounwind"), ("", ""), true),
        (("unwind\n", ""), ("", " nounwind"), false),
        (("", " nounwind"), ("unwind\n", ""), false),
    ] {
        let m = crate::try_merge_modules(vec![import(first.0, first.1), import(second.0, second.1)]).unwrap();
        let id = m.decls.func_by_name("logf").unwrap();
        assert_eq!(m.decls.func(id).nounwind, nounwind, "{first:?} then {second:?}");
    }
}

#[test]
fn lifetime_markers_roundtrip_through_text_and_binary() {
    let src = "\nfunc @scoped(i64) -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  lifetime_start ss0\n  store v0, v1\n  v2 = load.i64 v1\n  lifetime_end ss0\n  lifetime_start ss1\n  lifetime_end ss1\n  return v2\n}\n";
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}"));
    verify_module(&m).unwrap();
    let text = module_to_string(&m);
    assert_eq!(text, src);
    let bin = crate::sidecar::encode_binary_module(&m).unwrap();
    let back = crate::sidecar::decode_binary_module(&bin).unwrap();
    assert_eq!(module_to_string(&back), src);
    // A marker names a slot of its function.
    let bad = src.replace("lifetime_start ss1", "lifetime_start ss2");
    let m = parse_module(&bad);
    assert!(m.is_err() || verify_module(&m.unwrap()).is_err());
}

#[test]
fn debug_vars_wire_compat_i64_offsets_and_bounds_checks() {
    use crate::{DebugFunc, DebugInfo, DebugTypeKind, DebugVar, FuncId};

    let mut m = parse_module("func @f() export {\nblock0:\n  return\n}\n").unwrap();
    let f = m.decls.func_by_name("f").unwrap();
    m.decls.debug = Some(Box::new(DebugInfo {
        producer: "forge".into(),
        name: "u".into(),
        comp_dir: "/src".into(),
        files: vec!["lib.rs".into()],
        funcs: vec![DebugFunc { func: f, name: "u::f".into(), linkage_name: "f".into(), file: 0, line: 1 }],
        vars: Vec::new(),
        ..Default::default()
    }));

    // Empty vars keep flags2 bit 0x08 cleared so existing forge-lto 7 payloads
    // stay byte-identical and backward-compatible.
    let mut no_vars_bytes = Vec::new();
    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut no_vars_bytes), &m.decls);
    let back = crate::wire::read_module_decls(&mut crate::wire::Reader::new(&no_vars_bytes)).unwrap();
    assert!(back.debug.as_ref().unwrap().vars.is_empty());

    // Round-trip full signed i64 offsets without i32 truncation.
    let offsets = [0i64, -1, 16, 1i64 << 31, -(1i64 << 40), 1i64 << 33, i64::MIN, i64::MAX];
    let kinds = [
        DebugTypeKind::Signed,
        DebugTypeKind::Unsigned,
        DebugTypeKind::Float,
        DebugTypeKind::Bool,
        DebugTypeKind::Char,
        DebugTypeKind::Pointer,
        DebugTypeKind::Unit,
        DebugTypeKind::Composite,
    ];
    let vars: Vec<DebugVar> = offsets
        .iter()
        .zip(kinds.iter())
        .enumerate()
        .map(|(i, (&offset, &type_kind))| DebugVar {
            func: f,
            name: format!("v{i}"),
            type_name: format!("T{i}"),
            type_size: (i as u32) * 4,
            type_kind,
            file: 0,
            line: (i + 1) as u32,
            arg: i % 2 == 0,
            slot: if i == 6 { None } else { Some(i as u32) },
            offset,
        })
        .collect();
    m.decls.debug.as_mut().unwrap().vars = vars.clone();
    verify_module(&m).unwrap();

    let wire = crate::sidecar::encode_wire_module(&m).unwrap();
    let decoded = crate::sidecar::decode_wire_module(&wire).unwrap();
    assert_eq!(decoded.decls.debug.as_ref().unwrap().vars, vars);

    // Out-of-range DebugVar function index (999): rejected cleanly in wire
    // decode, verify_module, and try_merge_modules with zero panic.
    let mut bad = m.clone();
    bad.decls.debug.as_mut().unwrap().vars[0].func = FuncId(999);
    assert!(verify_module(&bad).is_err());
    let mut bad_bytes = Vec::new();
    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut bad_bytes), &bad.decls);
    assert!(crate::wire::read_module_decls(&mut crate::wire::Reader::new(&bad_bytes)).is_err());
    assert!(crate::try_merge_modules(vec![bad]).is_err());

    // Merging two modules remaps DebugVar func and file indices cleanly.
    let mut m2 = parse_module("func @g() export {\nblock0:\n  return\n}\n").unwrap();
    let g = m2.decls.func_by_name("g").unwrap();
    m2.decls.debug = Some(Box::new(DebugInfo {
        producer: "forge".into(),
        name: "u2".into(),
        comp_dir: "/src".into(),
        files: vec!["other.rs".into()],
        funcs: vec![DebugFunc { func: g, name: "u2::g".into(), linkage_name: "g".into(), file: 0, line: 5 }],
        vars: vec![DebugVar {
            func: g,
            name: "x".into(),
            type_name: "i64".into(),
            type_size: 8,
            type_kind: DebugTypeKind::Signed,
            file: 0,
            line: 5,
            arg: true,
            slot: Some(0),
            offset: 0,
        }],
        ..Default::default()
    }));
    let merged = crate::try_merge_modules(vec![m, m2]).unwrap();
    verify_module(&merged).unwrap();
    let mdbg = merged.decls.debug.as_ref().unwrap();
    let mf = merged.decls.func_by_name("f").unwrap();
    let mg = merged.decls.func_by_name("g").unwrap();
    assert_eq!(mdbg.vars.len(), vars.len() + 1);
    let gvar = mdbg.vars.iter().find(|v| v.func == mg).unwrap();
    assert_eq!(gvar.name, "x");
    assert_eq!(mdbg.files[gvar.file as usize], "other.rs");
    assert!(mdbg.has_vars_for(mf));
    assert!(mdbg.has_vars_for(mg));
}

#[test]
fn debug_level_text_wire_and_merge_roundtrip() {
    use crate::DebugLevel;

    for (tag, want) in [
        ("", DebugLevel::Full),
        (" full", DebugLevel::Full),
        (" limited", DebugLevel::Limited),
        (" line_tables_only", DebugLevel::LineTablesOnly),
    ] {
        let src = format!(
            "debug \"forge\" \"unit\" \"/src\"{tag}\ndfile \"a.rs\"\ndfunc @f \"u::f\" 0 1\n\
             func @f() export {{\nblock0:\n  return\n}}\n"
        );
        let m = parse_module(&src).unwrap();
        assert_eq!(m.decls.debug.as_ref().unwrap().level, want);
        // Text round-trip preserves level.
        let reparsed = parse_module(&m.to_string()).unwrap();
        assert_eq!(reparsed.decls.debug.as_ref().unwrap().level, want);
        // Wire (`forge-lto 7`) round-trip preserves level.
        let wire = crate::sidecar::encode_wire_module(&m).unwrap();
        let decoded = crate::sidecar::decode_wire_module(&wire).unwrap();
        assert_eq!(decoded.decls.debug.as_ref().unwrap().level, want);
    }

    // Merging preserves LineTablesOnly when all inputs are LineTablesOnly,
    // and widens to the richest level when mixed.
    let make = |sym: &str, level: &str| {
        parse_module(&format!(
            "debug \"forge\" \"u\" \"/src\" {level}\ndfile \"a.rs\"\ndfunc @{sym} \"u::{sym}\" 0 1\n\
             func @{sym}() export {{\nblock0:\n  return\n}}\n"
        ))
        .unwrap()
    };
    let merged_lt = crate::try_merge_modules(vec![make("a", "line_tables_only"), make("b", "line_tables_only")]).unwrap();
    assert_eq!(merged_lt.decls.debug.as_ref().unwrap().level, DebugLevel::LineTablesOnly);
    let merged_mixed = crate::try_merge_modules(vec![make("a", "line_tables_only"), make("b", "limited")]).unwrap();
    assert_eq!(merged_mixed.decls.debug.as_ref().unwrap().level, DebugLevel::Limited);
    let merged_full = crate::try_merge_modules(vec![make("a", "limited"), make("b", "full")]).unwrap();
    assert_eq!(merged_full.decls.debug.as_ref().unwrap().level, DebugLevel::Full);
}

#[test]
fn debug_vars_sorting_invariant_and_lookup_above_32() {
    const N: usize = 40;
    let mut src = String::new();
    for i in 0..N {
        src.push_str(&format!("func @f{i}() export {{\nblock0:\n  return\n}}\n"));
    }
    let mut m = parse_module(&src).unwrap();
    let fids: Vec<FuncId> = (0..N).map(|i| m.decls.func_by_name(&format!("f{i}")).unwrap()).collect();
    // Insert >32 DebugVar entries in reverse FuncId order (unsorted).
    let unsorted_vars: Vec<DebugVar> = fids
        .iter()
        .enumerate()
        .rev()
        .map(|(i, &func)| DebugVar {
            func,
            name: format!("v{i}"),
            type_name: "i64".into(),
            type_size: 8,
            type_kind: DebugTypeKind::Signed,
            file: 0,
            line: (i + 1) as u32,
            arg: true,
            slot: Some(0),
            offset: 0,
        })
        .collect();
    m.decls.debug = Some(Box::new(DebugInfo {
        producer: "forge".into(),
        name: "sort_test".into(),
        comp_dir: "/src".into(),
        files: vec!["a.rs".into()],
        funcs: fids
            .iter()
            .enumerate()
            .map(|(i, &func)| DebugFunc { func, name: format!("f{i}"), linkage_name: format!("f{i}"), file: 0, line: (i + 1) as u32 })
            .collect(),
        vars: unsorted_vars,
        ..Default::default()
    }));

    // verify_module must reject unsorted DebugVar entries rather than letting
    // binary-search lookups silently drop entries past the 32-item threshold.
    assert!(verify_module(&m).is_err());

    // Wire decode sorts vars so every entry is reachable via has_vars_for / for_each_var.
    let wire = crate::sidecar::encode_wire_module(&m).unwrap();
    let decoded = crate::sidecar::decode_wire_module(&wire).unwrap();
    verify_module(&decoded).unwrap();
    let ddbg = decoded.decls.debug.as_ref().unwrap();
    assert!(ddbg.vars.is_sorted_by_key(|v| v.func));
    for (i, &fid) in fids.iter().enumerate() {
        assert!(ddbg.has_vars_for(fid), "wire decode dropped f{i}");
        let mut names = Vec::new();
        ddbg.for_each_var(fid, |v| names.push(v.name.clone()));
        assert_eq!(names, [format!("v{i}")]);
    }

    // try_merge_modules also sorts vars across modules so none are dropped.
    let merged = crate::try_merge_modules(vec![m]).unwrap();
    verify_module(&merged).unwrap();
    let mdbg = merged.decls.debug.as_ref().unwrap();
    assert!(mdbg.vars.is_sorted_by_key(|v| v.func));
    for i in 0..N {
        let fid = merged.decls.func_by_name(&format!("f{i}")).unwrap();
        assert!(mdbg.has_vars_for(fid), "merge dropped f{i}");
        let mut names = Vec::new();
        mdbg.for_each_var(fid, |v| names.push(v.name.clone()));
        assert_eq!(names, [format!("v{i}")]);
    }
}

#[test]
fn merge_modules_indirects_clashing_extern_call_signatures() {
    // Two CGUs declaring the same external symbol with different arities
    // (as happens when multiple wasm_import_module blocks share a link_name
    // on a native target). The second module's direct call must become
    // `symbol_addr` + `call_indirect` with its own call-site signature,
    // including across an `invoke` terminator.
    let m1 = parse_module(
        r#"
unwind
decl @lookup(i32, i32, i64, i64) -> i32 import
func @call_four(i32, i32, i64, i64) -> i32 export {
block0(v0: i32, v1: i32, v2: i64, v3: i64):
  v4 = call @lookup(v0, v1, v2, v3)
  invoke block1, unwind block2
block1:
  return v4
block2: cold
  v5 = landingpad
  trap 1
}
"#,
    )
    .unwrap();
    let m2 = parse_module(
        r#"
unwind
decl @lookup(i64, i64, i32, i64, i64) -> i32 import
func @call_five(i64, i64, i32, i64, i64) -> i32 export {
block0(v0: i64, v1: i64, v2: i32, v3: i64, v4: i64):
  v5 = call @lookup(v0, v1, v2, v3, v4)
  invoke block1, unwind block2
block1:
  return v5
block2: cold
  v6 = landingpad
  trap 1
}
"#,
    )
    .unwrap();

    for (label, parts) in [("4-then-5", vec![m1.clone(), m2.clone()]), ("5-then-4", vec![m2, m1])] {
        let merged = crate::try_merge_modules(parts).unwrap();
        verify_module(&merged).unwrap_or_else(|e| panic!("{label}: {e}"));
        let four = merged.body(merged.decls.func_by_name("call_four").unwrap()).unwrap();
        let five = merged.body(merged.decls.func_by_name("call_five").unwrap()).unwrap();
        let has_indirect = |f: &Function| f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::CallIndirect { .. }));
        let has_direct = |f: &Function| f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Call { .. }));
        if label == "4-then-5" {
            assert!(has_direct(four) && !has_indirect(four));
            assert!(has_indirect(five) && !has_direct(five));
        } else {
            assert!(has_direct(five) && !has_indirect(five));
            assert!(has_indirect(four) && !has_direct(four));
        }
    }
}

#[test]
fn merge_modules_indirects_previously_merged_calls_when_sig_is_superseded() {
    // Module 0 imports `@shared` with 1 arg and calls it directly; Module 1
    // defines `@shared` with 2 args, superseding the import's signature.
    // Module 0's already-merged call must become `symbol_addr` + `call_indirect`
    // with the 1-arg signature, while Module 1's own call stays direct.
    let m0 = parse_module(
        r#"
decl @shared(i32) -> i32 import
func @from_import(i32) -> i32 export {
block0(v0: i32):
  v1 = call @shared(v0)
  return v1
}
"#,
    )
    .unwrap();
    let m1 = parse_module(
        r#"
func @shared(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = iadd v0, v1
  return v2
}
func @from_def(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = call @shared(v0, v1)
  return v2
}
"#,
    )
    .unwrap();

    let merged = crate::try_merge_modules(vec![m0, m1]).unwrap();
    verify_module(&merged).unwrap();
    let from_import = merged.body(merged.decls.func_by_name("from_import").unwrap()).unwrap();
    let from_def = merged.body(merged.decls.func_by_name("from_def").unwrap()).unwrap();
    assert!(from_import.layout_insts().any(|(_, i)| matches!(from_import.inst(i), InstData::CallIndirect { .. })));
    assert!(!from_import.layout_insts().any(|(_, i)| matches!(from_import.inst(i), InstData::Call { .. })));
    assert!(from_def.layout_insts().any(|(_, i)| matches!(from_def.inst(i), InstData::Call { .. })));
    assert!(!from_def.layout_insts().any(|(_, i)| matches!(from_def.inst(i), InstData::CallIndirect { .. })));
}

// ------------------------------------------------- pool ownership (Wave 28)

/// `f` of `src`, with every operand list each laid-out instruction reads.
fn pool_fn(src: &str) -> Module {
    parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"))
}

fn operand_lists(f: &Function) -> Vec<Vec<Value>> {
    let mut out = Vec::new();
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::Call { args, .. } | InstData::CallIndirect { args, .. } | InstData::Return { args } => out.push(f.list(args).to_vec()),
            _ if f.inst(i).is_terminator() => f.for_each_dest(i, |bc| out.push(f.list(bc.args).to_vec())),
            _ => {}
        }
    }
    out
}

const TWO_RETURNS: &str = r#"
func @f(i8, i64, i64) -> i64 export {
block0(c: i8, x: i64, y: i64):
  brif c, block1(x, y), block2(y, x)
block1(a: i64, b: i64):
  return a
block2(p: i64, q: i64):
  return p
}
"#;

#[test]
fn pool_ownership_rejects_a_list_two_returns_read() {
    let mut m = pool_fn(TWO_RETURNS);
    verify_module(&m).unwrap();
    let f = m.bodies[0].as_mut().unwrap();
    let rets: Vec<Inst> = f.layout_insts().map(|(_, i)| i).filter(|&i| matches!(f.inst(i), InstData::Return { .. })).collect();
    // Block 2 returns block 1's list: `a`, which does not dominate it either;
    // give block 2 a list naming its own `p` in the same slots instead.
    let InstData::Return { args } = *f.inst(rets[0]) else { unreachable!() };
    let p = f.block_params(f.layout[2])[0];
    f.pool[args.start as usize] = p;
    f.insts[rets[1].index()] = InstData::Return { args };
    let e = crate::verify::check_pool_ownership(f).unwrap_err();
    assert!(e.contains("shares value-list pool slot"), "{e}");
    assert!(verify_module(&m).unwrap_err().msg.contains("shares value-list pool slot"));
    let f = m.bodies[0].as_mut().unwrap();
    let before = operand_lists(f);
    assert!(f.unshare_pool_entries());
    assert_eq!(operand_lists(f), before, "unsharing keeps every operand");
    assert_eq!(f.first_shared_pool_entry(), None);
    assert!(!f.unshare_pool_entries(), "a second walk finds nothing");
}

#[test]
fn pool_ownership_sees_partly_overlapping_lists() {
    let mut m = pool_fn(TWO_RETURNS);
    let f = m.bodies[0].as_mut().unwrap();
    let br = f.terminator(f.layout[0]).unwrap();
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(br) else { unreachable!() };
    // `[x, y, x]`: the then edge reads `(x, y)` from its first two slots,
    // the else edge `(y, x)` from its last two.
    let (x, y) = (f.list(then_dest.args)[0], f.list(then_dest.args)[1]);
    let l = f.make_list(&[x, y, x]);
    let head = ValueList { start: l.start, len: 2 };
    let tail = ValueList { start: l.start + 1, len: 2 };
    f.insts[br.index()] = InstData::Brif {
        cond,
        then_dest: BlockCall { block: then_dest.block, args: head },
        else_dest: BlockCall { block: else_dest.block, args: tail },
    };
    assert_eq!(operand_lists(f)[0..2], [vec![x, y], vec![y, x]]);
    assert!(f.first_shared_pool_entry().unwrap().contains("shares value-list pool slot"));
    let before = operand_lists(f);
    assert!(f.unshare_pool_entries());
    assert_eq!(operand_lists(f), before);
    assert_eq!(f.first_shared_pool_entry(), None);
}

const TWO_SWITCHES: &str = r#"
func @f(i8, i8, i64) -> i64 export {
block0(c: i8, s: i8, x: i64):
  brif c, block1, block2
block1:
  switch s, block3(x) [1: block4, 2: block3(x)]
block2:
  switch s, block3(x) [1: block4, 2: block3(x)]
block3(r: i64):
  return r
block4:
  return x
}
"#;

#[test]
fn pool_ownership_rejects_a_shared_switch_table_and_unshares_it_deeply() {
    let mut m = pool_fn(TWO_SWITCHES);
    verify_module(&m).unwrap();
    let f = m.bodies[0].as_mut().unwrap();
    let sws: Vec<Inst> = f.layout_insts().map(|(_, i)| i).filter(|&i| matches!(f.inst(i), InstData::Switch { .. })).collect();
    let InstData::Switch { table, .. } = *f.inst(sws[0]) else { unreachable!() };
    let InstData::Switch { arg, .. } = *f.inst(sws[1]) else { unreachable!() };
    f.insts[sws[1].index()] = InstData::Switch { arg, table };
    assert!(f.first_shared_pool_entry().unwrap().contains("shares switch table"));
    let before = operand_lists(f);
    assert!(f.unshare_pool_entries());
    assert_eq!(operand_lists(f), before);
    assert_eq!(f.first_shared_pool_entry(), None, "the copied table's lists are private too");
    let tables: Vec<SwitchRef> = sws.iter().map(|&i| match *f.inst(i) { InstData::Switch { table, .. } => table, _ => unreachable!() }).collect();
    assert_ne!(tables[0], tables[1]);
    assert_eq!(f.switches[tables[0].index()], {
        let mut t = f.switches[tables[1].index()].clone();
        // Same targets and values; only the list slots differ.
        t.default.args = f.switches[tables[0].index()].default.args;
        for (k, c) in t.cases.iter_mut().enumerate() {
            c.1.args = f.switches[tables[0].index()].cases[k].1.args;
        }
        t
    });
    verify_module(&m).unwrap();
}

#[test]
fn creating_instructions_and_tables_gives_each_edge_its_own_list() {
    let mut m = pool_fn(TWO_SWITCHES);
    let f = m.bodies[0].as_mut().unwrap();
    let x = f.block_params(f.layout[0])[2];
    let c = f.block_params(f.layout[0])[0];
    let (b3, b4) = (f.layout[3], f.layout[4]);
    let l = f.make_list(&[x]);
    // One list given to both edges of a `brif`: `make_inst` copies it.
    let br = f.make_inst(InstData::Brif { cond: c, then_dest: BlockCall { block: b3, args: l }, else_dest: BlockCall { block: b3, args: l } }, &[]);
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(br) else { unreachable!() };
    assert!(!lists_overlap(then_dest.args, else_dest.args));
    assert_eq!(f.list(then_dest.args), f.list(else_dest.args));
    // One list given to two edges of a table: `create_switch` copies it.
    let t = f.create_switch(SwitchData {
        cases: vec![(1, BlockCall { block: b3, args: l }), (2, BlockCall { block: b4, args: ValueList::EMPTY })],
        default: BlockCall { block: b3, args: l },
    });
    let d = &f.switches[t.index()];
    assert!(!lists_overlap(d.cases[0].1.args, d.default.args));
    assert_eq!(f.list(d.cases[0].1.args), f.list(d.default.args));
    // A copied instruction owns its lists and its table.
    let sw = f.terminator(f.layout[1]).unwrap();
    let copy = f.copy_inst_data(*f.inst(sw));
    let (InstData::Switch { table: t0, .. }, InstData::Switch { table: t1, .. }) = (*f.inst(sw), copy) else { unreachable!() };
    assert_ne!(t0, t1);
    let (a, b) = (&f.switches[t0.index()], &f.switches[t1.index()]);
    assert!(!lists_overlap(a.default.args, b.default.args));
    assert!(a.cases.iter().zip(&b.cases).all(|(p, q)| p.0 == q.0 && p.1.block == q.1.block && !lists_overlap(p.1.args, q.1.args)));
}

/// One walk has to reach ownership: here a call's list is also a table's
/// default, and two switches share that table. Copying the default's list
/// through the shared table, before the second switch got a table of its
/// own, left both switches reading the copy.
#[test]
fn unsharing_gives_each_switch_its_table_before_copying_lists() {
    let mut m = pool_fn(
        r#"
decl @g(i64) -> i64 import
func @f(i8, i64) -> i64 export {
block0(s: i8, x: i64):
  r = call @g(x)
  brif s, block1, block2
block1:
  switch s, block3(x) [1: block4]
block2:
  switch s, block3(x) [1: block4]
block3(v: i64):
  return v
block4:
  return x
}
"#,
    );
    let f = m.bodies[1].as_mut().unwrap();
    let insts: Vec<Inst> = f.layout_insts().map(|(_, i)| i).collect();
    let call = insts.iter().copied().find(|&i| matches!(f.inst(i), InstData::Call { .. })).unwrap();
    let sws: Vec<Inst> = insts.iter().copied().filter(|&i| matches!(f.inst(i), InstData::Switch { .. })).collect();
    let InstData::Call { args, .. } = *f.inst(call) else { unreachable!() };
    let InstData::Switch { table, .. } = *f.inst(sws[0]) else { unreachable!() };
    let InstData::Switch { arg, .. } = *f.inst(sws[1]) else { unreachable!() };
    f.insts[sws[1].index()] = InstData::Switch { arg, table };
    f.switches[table.index()].default.args = args;
    let before = operand_lists(f);
    assert!(f.unshare_pool_entries());
    assert_eq!(f.first_shared_pool_entry(), None, "{f}");
    assert_eq!(operand_lists(f), before);
    assert!(!f.unshare_pool_entries(), "a second walk finds nothing");
    verify_module(&m).unwrap();
}

/// `unshare_pool_entries` reaches ownership in one call whatever the
/// sharing: random list handles (overlapping, nested, repeated) on every
/// edge cell, random tables on every switch. Operands keep their values.
#[test]
fn unsharing_random_sharing_reaches_ownership_in_one_walk() {
    const SRC: &str = r#"
decl @g(i64, i64) -> i64 import
func @f(i8, i64, i64) -> i64 export {
block0(s: i8, x: i64, y: i64):
  c0 = call @g(x, y)
  brif s, block1(x, y), block2(y, x)
block1(a: i64, b: i64):
  c1 = call @g(a, b)
  switch s, block3(a) [1: block4(b, a), 2: block3(b)]
block2(p: i64, q: i64):
  switch s, block3(q) [1: block4(p, q), 2: block3(p), 3: block4(q, q)]
block3(v: i64):
  return v
block4(u: i64, w: i64):
  switch s, block3(u) [1: block3(w)]
}
"#;
    let base = pool_fn(SRC);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    for _ in 0..4000 {
        let mut m = base.clone();
        let f = m.bodies[1].as_mut().unwrap();
        let n = f.pool.len();
        let rand_list = |next: &mut dyn FnMut(usize) -> usize| {
            let start = next(n);
            ValueList { start: start as u32, len: next(n - start + 1).min(3) as u32 }
        };
        let tables = f.switches.len();
        let insts: Vec<Inst> = f.layout_insts().map(|(_, i)| i).collect();
        for &i in &insts {
            let mut d = *f.inst(i);
            match &mut d {
                InstData::Call { args, .. } | InstData::Return { args } if next(2) == 0 => *args = rand_list(&mut next),
                InstData::Brif { then_dest, else_dest, .. } => {
                    for e in [then_dest, else_dest] {
                        if next(2) == 0 {
                            e.args = rand_list(&mut next);
                        }
                    }
                }
                InstData::Switch { table, .. } if next(2) == 0 => *table = SwitchRef::new(next(tables)),
                _ => {}
            }
            f.insts[i.index()] = d;
        }
        for t in f.switches.iter_mut() {
            for k in 0..=t.cases.len() {
                if next(2) == 0 {
                    let l = rand_list(&mut next);
                    match t.cases.get_mut(k) {
                        Some(c) => c.1.args = l,
                        None => t.default.args = l,
                    }
                }
            }
        }
        let before = operand_lists(f);
        f.unshare_pool_entries();
        assert_eq!(f.first_shared_pool_entry(), None, "{f}");
        assert_eq!(operand_lists(f), before, "{f}");
        assert!(!f.unshare_pool_entries());
    }
}

/// Two returns share one list `[v]` (a body recorded before pool
/// ownership). Each reader gives them a list each, so it verifies.
fn shared_returns_module() -> Module {
    let mut m = pool_fn(
        r#"
func @f(i8, i64, i64) -> i64 export {
block0(c: i8, x: i64, y: i64):
  v = select c, x, y
  brif c, block1, block2
block1:
  return v
block2:
  return v
}
"#,
    );
    let f = m.bodies[0].as_mut().unwrap();
    let rets: Vec<Inst> = f.layout_insts().map(|(_, i)| i).filter(|&i| matches!(f.inst(i), InstData::Return { .. })).collect();
    f.insts[rets[1].index()] = f.insts[rets[0].index()];
    assert!(verify_module(&m).unwrap_err().msg.contains("shares value-list pool slot"));
    m
}

#[test]
fn sidecar_readers_give_old_shared_bodies_owners() {
    let m = shared_returns_module();
    let wire = crate::sidecar::decode_wire_module(&crate::sidecar::encode_wire_module(&m).unwrap()).unwrap();
    let binary = crate::sidecar::decode_binary_module(&crate::sidecar::encode_binary_module(&m).unwrap()).unwrap();
    for d in [wire, binary] {
        verify_module(&d).unwrap_or_else(|e| panic!("{e}\n{d}"));
        assert_eq!(operand_lists(d.bodies[0].as_ref().unwrap()), operand_lists(m.bodies[0].as_ref().unwrap()));
    }
}

/// A 10,000-case table whose cases all name one list: `create_switch`
/// copies all but one, in time linear in the table.
#[test]
fn create_switch_privatizes_a_large_table_linearly() {
    let mut m = pool_fn(TWO_SWITCHES);
    let f = m.bodies[0].as_mut().unwrap();
    let x = f.block_params(f.layout[0])[2];
    let b3 = f.layout[3];
    let l = f.make_list(&[x]);
    let cases: Vec<(u64, BlockCall)> = (0..10_000).map(|k| (k, BlockCall { block: b3, args: l })).collect();
    let t = f.create_switch(SwitchData { cases, default: BlockCall { block: b3, args: l } });
    let d = &f.switches[t.index()];
    let mut slots = std::collections::HashSet::new();
    for bc in d.cases.iter().map(|c| c.1).chain([d.default]) {
        assert_eq!(f.list(bc.args), [x]);
        assert!(slots.insert(bc.args.start), "two edges share slot {}", bc.args.start);
    }
}

/// Unsharing fails cleanly, with nothing wrapped: two switches share a
/// table whose default and case 2 each pass `[x]`. Owning it takes a
/// three-entry table copy and two one-slot list copies; one byte or one
/// pool slot short of that (`u32::MAX` slots in production, a small cap
/// here) is `PoolFull`, where a wrapped `u32` start would have pointed
/// the second copy back at slot 0.
#[test]
fn unsharing_past_its_budget_or_the_slot_reach_fails_cleanly() {
    let mut m = pool_fn(TWO_SWITCHES);
    let f = m.bodies[0].as_mut().unwrap();
    let sws: Vec<Inst> = f.layout_insts().map(|(_, i)| i).filter(|&i| matches!(f.inst(i), InstData::Switch { .. })).collect();
    let InstData::Switch { table, .. } = *f.inst(sws[0]) else { unreachable!() };
    let InstData::Switch { arg, .. } = *f.inst(sws[1]) else { unreachable!() };
    f.insts[sws[1].index()] = InstData::Switch { arg, table };
    let n = f.pool.len();
    let need = 3 * std::mem::size_of::<(u64, BlockCall)>() + 2 * std::mem::size_of::<Value>();
    assert_eq!(f.clone().try_unshare_pool_entries(need - 1), Err(PoolFull));
    assert_eq!(f.clone().unshare_within(usize::MAX, n + 1), Err(PoolFull));
    let before = operand_lists(f);
    assert_eq!(f.unshare_within(need, n + 2), Ok(true));
    assert_eq!(f.pool.len(), n + 2);
    assert_eq!(f.first_shared_pool_entry(), None, "{f}");
    assert_eq!(operand_lists(f), before);
    verify_module(&m).unwrap();
}

/// `create_switch` copies exactly the lists that overlap one kept before
/// them, however far apart the lists sit: lists at `i` and `i + 500` stay
/// (the old span bitset cost `Θ(n)` per table here); a list nested in an
/// earlier-starting one, and the second of two equal ones, get copies.
#[test]
fn create_switch_copies_only_overlapping_lists_whatever_their_span() {
    let mut m = pool_fn(TWO_SWITCHES);
    let f = m.bodies[0].as_mut().unwrap();
    let x = f.block_params(f.layout[0])[2];
    let b3 = f.layout[3];
    let lists: Vec<ValueList> = (0..1000).map(|_| f.make_list(&[x])).collect();
    let wide = f.make_list(&[x, x, x]);
    let edge = |args| BlockCall { block: b3, args };
    for i in 0..500 {
        let n = f.pool.len();
        let t = f.create_switch(SwitchData { cases: vec![(0, edge(lists[i]))], default: edge(lists[i + 500]) });
        assert_eq!(f.pool.len(), n, "lists {i} and {} are apart", i + 500);
        assert_eq!((f.switches[t.index()].cases[0].1.args, f.switches[t.index()].default.args), (lists[i], lists[i + 500]));
    }
    let inner = ValueList { start: wide.start + 1, len: 1 };
    let n = f.pool.len();
    let t = f.create_switch(SwitchData { cases: vec![(0, edge(inner)), (1, edge(wide)), (2, edge(lists[7]))], default: edge(lists[7]) });
    let d = &f.switches[t.index()];
    assert_eq!(f.pool.len(), n + 2);
    assert_eq!((d.cases[1].1.args, d.cases[2].1.args), (wide, lists[7]), "the first list to start keeps its own");
    assert!(d.cases[0].1.args.start as usize >= n && d.default.args.start as usize >= n);
    assert_eq!((f.list(d.cases[0].1.args), f.list(d.default.args)), (&[x][..], &[x][..]));
}
