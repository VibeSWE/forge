//! Differential fuzzing of the vectorizers: random loop kernels and
//! straight-line code over memory, shaped like what the vectorizers look
//! for (unit-stride accesses, lane-wise arithmetic, selects, reductions)
//! plus operations they must refuse. Each program runs in the interpreter
//! before and after optimization with many trip counts and pointer offsets
//! (overlapping in both directions).

use forge_interp::progen::Rng;
use forge_interp::{Val, check_refines, run_outcome};
use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;
use forge_ir::*;
use std::fmt::Write;

use crate::*;

struct Gen {
    rng: Rng,
    out: String,
    next: u32,
}

impl Gen {
    fn v(&mut self) -> String {
        self.next += 1;
        format!("v{}", self.next)
    }
    fn line(&mut self, s: String) {
        self.out.push_str("  ");
        self.out.push_str(&s);
        self.out.push('\n');
    }
    fn ins(&mut self, rhs: String) -> String {
        let v = self.v();
        self.line(format!("{v} = {rhs}"));
        v
    }
    fn konst(&mut self, ty: Type) -> String {
        let r = &mut self.rng;
        let rhs = match ty {
            Type::F32 => {
                let x = [0.0f32, 1.0, -2.5, 0.5, 1e10, -0.0][r.below(6) as usize];
                format!("fconst.f32 {:#x}", x.to_bits())
            }
            Type::F64 => {
                let x = [0.0f64, 1.0, -2.5, 0.5, 1e300, -0.0, 3.25][r.below(7) as usize];
                format!("fconst.f64 {:#x}", x.to_bits())
            }
            t => {
                let k = [0i64, 1, -1, 2, 3, 7, 100, -128, 0x7fff_ffff][r.below(9) as usize];
                format!("iconst.{t} {k}")
            }
        };
        self.ins(rhs)
    }
}

const INT_OPS: &[&str] = &["iadd", "isub", "imul", "band", "bor", "bxor", "smin", "smax", "umin", "umax", "ishl", "ushr", "sshr", "rotl", "umulhi"];
const FLOAT_OPS: &[&str] = &["fadd", "fsub", "fmul", "fdiv", "fmin", "fmax", "fcopysign"];
const INT_CC: &[&str] = &["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"];
const FLOAT_CC: &[&str] = &["eq", "ne", "lt", "le", "gt", "ge", "ord", "uno"];

/// A random loop kernel `kern(p0, p1, p2: ptr, n: i64, inv: T) -> i64` and
/// its driver `drive(n, a, b, c) -> i64` (element offsets of the pointers in
/// one buffer).
pub(crate) fn gen_loop_kernel(seed: u64) -> String {
    let mut g = Gen { rng: Rng::new(seed), out: String::new(), next: 100 };
    let tys = [Type::I8, Type::I16, Type::I32, Type::I64, Type::F32, Type::F64];
    let ty = tys[g.rng.below(6) as usize];
    let esz = ty.bytes() as i64;
    let lg = esz.trailing_zeros();
    let int = ty.is_int();
    let ptr_iv = g.rng.chance(1, 4);
    let nred = if int { g.rng.below(3) } else { 0 };
    let float_red = !int && g.rng.chance(1, 5);
    let float_red_op = ["fadd", "fmin", "fmax"][g.rng.below(3) as usize];
    let cc = ["ult", "slt", "ne"][g.rng.below(3) as usize];
    let mut src = String::from("decl @malloc(i64) -> i64 import\n\nfunc @kern(i64, i64, i64, i64, ");
    write!(src, "{ty}) -> i64 local {{\nblock0(v0: i64, v1: i64, v2: i64, v3: i64, v4: {ty}):\n").unwrap();
    // Reduction initial values.
    let mut red_init = Vec::new();
    for _ in 0..nred {
        red_init.push(g.konst(ty));
    }
    let finit = if float_red { Some(g.konst(ty)) } else { None };
    let zero = g.ins("iconst.i64 0".into());
    let lgv = g.ins(format!("iconst.i64 {lg}"));
    let end = if ptr_iv {
        let sh = g.ins(format!("ishl v3, {lgv}"));
        Some(g.ins(format!("iadd v0, {sh}")))
    } else {
        None
    };
    // Header params: iv (index or pointer), reductions, float reduction.
    let iv0 = if ptr_iv { "v0".to_string() } else { zero.clone() };
    let mut hargs = vec![iv0];
    hargs.extend(red_init.iter().cloned());
    if let Some(fi) = &finit {
        hargs.push(fi.clone());
    }
    g.line(format!("jump block1({})", hargs.join(", ")));
    src.push_str(&g.out);
    g.out.clear();
    // Header.
    let iv = g.v();
    let reds: Vec<String> = (0..nred).map(|_| g.v()).collect();
    let fred = finit.as_ref().map(|_| g.v());
    let mut ps = vec![format!("{iv}: i64")];
    ps.extend(reds.iter().map(|r| format!("{r}: {ty}")));
    if let Some(fr) = &fred {
        ps.push(format!("{fr}: {ty}"));
    }
    writeln!(src, "block1({}):", ps.join(", ")).unwrap();
    let mut exit_args = vec![iv.clone()];
    exit_args.extend(reds.iter().cloned());
    if let Some(fr) = &fred {
        exit_args.push(fr.clone());
    }
    let (cmp_l, cmp_r, ccx) = if ptr_iv { (iv.clone(), end.clone().unwrap(), "ne") } else { (iv.clone(), "v3".to_string(), cc) };
    let c = g.ins(format!("icmp {ccx} {cmp_l}, {cmp_r}"));
    if g.rng.chance(1, 2) {
        g.line(format!("brif {c}, block2, block3({})", exit_args.join(", ")));
    } else {
        let nc = g.ins(format!("bxor {c}, {}", "VONE"));
        g.line(format!("brif {nc}, block3({}), block2", exit_args.join(", ")));
    }
    src.push_str(&g.out.replace("VONE", "v99"));
    if src.contains("v99") {
        // Constant 1 for the inverted test, defined in the entry block.
        src = src.replacen("jump block1(", "v99 = iconst.i8 1\n  jump block1(", 1);
    }
    g.out.clear();
    // Body.
    src.push_str("block2:\n");
    let offv = if ptr_iv { None } else { Some(g.ins(format!("ishl {iv}, {lgv}"))) };
    let addr_of = |g: &mut Gen, p: &str| -> String {
        match &offv {
            Some(o) => g.ins(format!("iadd {p}, {o}")),
            None => {
                // Pointer IV: the other pointers advance with it.
                let d = g.ins(format!("isub {iv}, v0"));
                g.ins(format!("iadd {p}, {d}"))
            }
        }
    };
    let ptrs = ["v0", "v1", "v2"];
    let mut leaves: Vec<String> = vec!["v4".into()];
    let nloads = 1 + g.rng.below(3);
    for _ in 0..nloads {
        let p = ptrs[g.rng.below(3) as usize];
        let a = if p == "v0" && ptr_iv {
            iv.clone()
        } else if !ptr_iv && g.rng.chance(1, 4) {
            // Walking down: p[n - 1 - i].
            let m = g.ins(format!("isub v3, {iv}"));
            let one = g.ins("iconst.i64 -1".into());
            let r = g.ins(format!("iadd {m}, {one}"));
            let o = g.ins(format!("ishl {r}, {lgv}"));
            g.ins(format!("iadd {p}, {o}"))
        } else {
            addr_of(&mut g, p)
        };
        let off = esz * g.rng.below(3) as i64;
        let fl = if g.rng.chance(1, 2) { "notrap " } else { "" };
        let x = g.ins(format!("load.{ty} {fl}{a}+{off}"));
        leaves.push(x);
    }
    if int && g.rng.chance(1, 4) {
        // Induction as data (non-i64 types truncate: refused).
        let d = if ty == Type::I64 { iv.clone() } else { g.ins(format!("trunc.{ty} {iv}")) };
        leaves.push(d);
    }
    let nexpr = 1 + g.rng.below(6);
    for _ in 0..nexpr {
        let pick = |g: &mut Gen, l: &Vec<String>| l[g.rng.below(l.len() as u64) as usize].clone();
        let a = pick(&mut g, &leaves);
        let b = if g.rng.chance(1, 5) { g.konst(ty) } else { pick(&mut g, &leaves) };
        let r = match g.rng.below(10) {
            0 | 1 => {
                // compare + select
                let cmp = if int {
                    format!("icmp {} {a}, {b}", INT_CC[g.rng.below(10) as usize])
                } else {
                    format!("fcmp {} {a}, {b}", FLOAT_CC[g.rng.below(8) as usize])
                };
                let c = g.ins(cmp);
                let x = pick(&mut g, &leaves);
                g.ins(format!("select {c}, {x}, {b}"))
            }
            2 => {
                let op = if int { ["ineg", "bnot", "popcnt", "clz"][g.rng.below(4) as usize] } else { ["fneg", "fabs", "sqrt", "floor", "nearest"][g.rng.below(5) as usize] };
                g.ins(format!("{op}.{ty} {a}"))
            }
            3 if int && ty.bits() >= 32 => {
                // Round trip through floats of the same width.
                let ft = if ty == Type::I32 { Type::F32 } else { Type::F64 };
                let conv = ["stof", "utof"][g.rng.below(2) as usize];
                let f = g.ins(format!("{conv}.{ft} {a}"));
                let back = ["ftos_sat", "ftou_sat"][g.rng.below(2) as usize];
                g.ins(format!("{back}.{ty} {f}"))
            }
            4 if g.rng.chance(1, 3) => {
                // Same-width bitcast to the other kind and back.
                if ty.bits() >= 32 {
                    let ot = match ty {
                        Type::I32 => Type::F32,
                        Type::F32 => Type::I32,
                        Type::I64 => Type::F64,
                        _ => Type::I64,
                    };
                    let x = g.ins(format!("bitcast.{ot} {a}"));
                    g.ins(format!("bitcast.{ty} {x}"))
                } else {
                    a.clone()
                }
            }
            _ => {
                let op = if int { INT_OPS[g.rng.below(INT_OPS.len() as u64) as usize] } else { FLOAT_OPS[g.rng.below(FLOAT_OPS.len() as u64) as usize] };
                g.ins(format!("{op} {a}, {b}"))
            }
        };
        leaves.push(r);
    }
    // Stores.
    let nstores = if nred == 0 && !float_red { 1 + g.rng.below(2) } else { g.rng.below(2) };
    for _ in 0..nstores {
        let p = ptrs[g.rng.below(3) as usize];
        let a = if p == "v0" && ptr_iv { iv.clone() } else { addr_of(&mut g, p) };
        let off = esz * g.rng.below(2) as i64;
        let x = leaves[leaves.len() - 1 - g.rng.below(leaves.len().min(3) as u64) as usize].clone();
        g.line(format!("store {x}, {a}+{off}"));
    }
    // Latch.
    let mut largs = Vec::new();
    let step = if ptr_iv { esz } else { 1 };
    let stepv = g.ins(format!("iconst.i64 {step}"));
    largs.push(g.ins(format!("iadd {iv}, {stepv}")));
    for r in &reds {
        let x = leaves[1 + g.rng.below(leaves.len() as u64 - 1) as usize].clone();
        let op = ["iadd", "smin", "smax", "umin", "umax", "isub", "bxor"][g.rng.below(7) as usize];
        let u = if op == "isub" || g.rng.chance(1, 2) { g.ins(format!("{op} {r}, {x}")) } else { g.ins(format!("{op} {x}, {r}")) };
        largs.push(u);
    }
    if let Some(fr) = &fred {
        let x = leaves[leaves.len() - 1].clone();
        let r = format!("{float_red_op} {fr}, {x}");
        largs.push(g.ins(r));
    }
    g.line(format!("jump block1({})", largs.join(", ")));
    src.push_str(&g.out);
    g.out.clear();
    // Exit: fold everything into an i64.
    let xs: Vec<String> = exit_args.iter().map(|_| g.v()).collect();
    let mut ps = vec![format!("{}: i64", xs[0])];
    for x in &xs[1..] {
        ps.push(format!("{x}: {ty}"));
    }
    writeln!(src, "block3({}):", ps.join(", ")).unwrap();
    let mut acc = xs[0].clone();
    for x in &xs[1..] {
        let w = match ty {
            Type::I64 => x.clone(),
            Type::F64 => g.ins(format!("bitcast.i64 {x}")),
            Type::F32 => {
                let b = g.ins(format!("bitcast.i32 {x}"));
                g.ins(format!("uext.i64 {b}"))
            }
            _ => g.ins(format!("sext.i64 {x}")),
        };
        acc = g.ins(format!("bxor {acc}, {w}"));
    }
    g.line(format!("return {acc}"));
    src.push_str(&g.out);
    src.push_str("}\n");
    // Driver.
    let inv = match ty {
        Type::F32 => format!("fconst.f32 {:#x}", 1.5f32.to_bits()),
        Type::F64 => format!("fconst.f64 {:#x}", 1.5f64.to_bits()),
        t => format!("iconst.{t} 77"),
    };
    write!(
        src,
        r#"
func @drive(i64, i64, i64, i64) -> i64 export {{
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = iconst.i64 8192
  v5 = call @malloc(v4)
  v6 = iconst.i64 0
  v7 = iconst.i64 1
  v8 = iconst.i64 {lg}
  v9 = iconst.i64 1024
  v10 = iconst.i64 -7046029254386353131
  v11 = iconst.i64 29
  jump block1(v6)
block1(v20: i64):
  v21 = icmp ult v20, v9
  brif v21, block2, block3
block2:
  v22 = iconst.i64 3
  v23 = ishl v20, v22
  v24 = iadd v5, v23
  v25 = iadd v20, v7
  v26 = imul v25, v10
  v27 = ushr v26, v11
  v28 = bxor v26, v27
  v29 = iconst.i64 {mask}
  v30 = band v28, v29
  store v30, v24
  jump block1(v25)
block3:
  v40 = ishl v1, v8
  v41 = iadd v5, v40
  v42 = ishl v2, v8
  v43 = iadd v5, v42
  v44 = ishl v3, v8
  v45 = iadd v5, v44
  v46 = {inv}
  v47 = call @kern(v41, v43, v45, v0, v46)
  return v47
}}
"#,
        // Floats: keep values finite most of the time (clear high exponent bits).
        mask = match ty {
            Type::F64 => 0x3fff_ffff_ffff_ffffu64 as i64,
            Type::F32 => 0x3fff_ffff_3fff_ffffu64 as i64,
            _ => -1,
        }
    )
    .unwrap();
    src
}

/// Trip counts and pointer offsets (elements).
pub(crate) fn kernel_cases(seed: u64) -> Vec<Vec<Val>> {
    let mut r = Rng::new(seed ^ 0xabcdef);
    let mut v = Vec::new();
    for n in [0i64, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 64, 100] {
        let base = 4 + r.below(40) as i64;
        let pick = |r: &mut Rng| -> i64 {
            match r.below(4) {
                0 => base,
                1 => base + r.below(4) as i64,
                2 => (base - r.below(4) as i64).max(0),
                _ => r.below(200) as i64,
            }
        };
        for _ in 0..3 {
            let (a, b, c) = (pick(&mut r), pick(&mut r), pick(&mut r));
            v.push(vec![Val::i64(n), Val::i64(a), Val::i64(b), Val::i64(c)]);
        }
    }
    v
}

fn check_program(seed: u64, src: &str, passes: &[&str], cases: &[Vec<Val>]) -> bool {
    let orig = parse_module(src).unwrap_or_else(|e| panic!("seed {seed}: parse: {e}\n{src}"));
    verify_module(&orig).unwrap_or_else(|e| panic!("seed {seed}: input does not verify: {e}\n{src}"));
    let mut m = orig.clone();
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    let mut changed = false;
    for b in m.bodies.iter_mut().flatten() {
        for p in passes {
            changed |= run_pass(p, b, &cx);
            if let Err(e) = forge_ir::verify::verify_function(b, Some(&decls)) {
                panic!("seed {seed}: {p} produced invalid IR: {e}\n{b}\n--- source:\n{src}");
            }
        }
    }
    let id = orig.decls.func_by_name("drive").unwrap();
    for args in cases {
        let a = run_outcome(&orig, id, args, 4_000_000);
        let b = run_outcome(&m, id, args, 16_000_000);
        if let Err(e) = check_refines(&a, &b) {
            panic!("seed {seed}: drive({args:?}): {e}\n--- source:\n{src}\n--- after {passes:?}:\n{m}");
        }
    }
    changed
}

pub(crate) fn fuzz_loop_kernels(seeds: std::ops::Range<u64>) -> (usize, usize) {
    let mut vectorized = 0;
    let n = seeds.end - seeds.start;
    for seed in seeds {
        let src = gen_loop_kernel(seed);
        let cases = kernel_cases(seed);
        let m = parse_module(&src).unwrap_or_else(|e| panic!("seed {seed}: parse: {e}\n{src}"));
        let mut t = m.clone();
        let decls = t.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
        let kid = m.decls.func_by_name("kern").unwrap();
        if let Some(b) = t.bodies[kid.index()].as_mut()
            && run_pass("loop_vectorize", b, &cx)
        {
            vectorized += 1;
        }
        check_program(seed, &src, &["loop_vectorize"], &cases);
        if seed % 4 == 0 {
            check_program(seed, &src, &["loop_vectorize", "instcombine", "cse", "licm", "dce", "cfg_simplify"], &cases);
        }
    }
    (vectorized, n as usize)
}

#[test]
fn fuzz_vector_loop_kernels() {
    let (v, n) = fuzz_loop_kernels(0..400);
    // The generator must actually exercise the vectorizer.
    assert!(v * 5 > n, "only {v} of {n} kernels vectorized");
}

#[test]
#[ignore]
fn fuzz_vector_long() {
    let n: u64 = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5000);
    let start: u64 = std::env::var("FORGE_FUZZ_START").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let (v, n) = fuzz_loop_kernels(start..start + n);
    eprintln!("vectorized {v} of {n} loop kernels");
}

// ------------------------------------------------------------------- SLP

/// Random expression tree for one lane; `lane` selects per-lane leaves
/// (`a[lane]`), `div` makes this lane's shape differ (not isomorphic).
fn slp_expr(g: &mut Gen, ty: Type, shape_seed: u64, lane: usize, depth: u32, div: bool, out: &mut Vec<String>) -> String {
    let mut r = Rng::new(shape_seed);
    let int = ty.is_int();
    let esz = ty.bytes() as usize;
    let kind = if depth == 0 { 4 + r.below(3) } else { r.below(7) };
    let kind = if div && depth == 0 { (kind + 1) % 7 } else { kind };
    fn ins(g: &mut Gen, out: &mut Vec<String>, rhs: String) -> String {
        let v = g.v();
        out.push(format!("{v} = {rhs}"));
        v
    }
    match kind {
        0..=2 => {
            let ops = if int { &["iadd", "isub", "imul", "band", "bor", "bxor", "smin", "umax", "ishl"][..] } else { FLOAT_OPS };
            let op = ops[r.below(ops.len() as u64) as usize];
            let a = slp_expr(g, ty, r.next_u64(), lane, depth.saturating_sub(1), div && r.chance(1, 2), out);
            let b = slp_expr(g, ty, r.next_u64(), lane, depth.saturating_sub(1), div && r.chance(1, 2), out);
            ins(g, out, format!("{op} {a}, {b}"))
        }
        3 => {
            let op = if int { ["ineg", "bnot"][r.below(2) as usize] } else { ["fneg", "fabs", "sqrt"][r.below(3) as usize] };
            let a = slp_expr(g, ty, r.next_u64(), lane, depth.saturating_sub(1), div, out);
            ins(g, out, format!("{op}.{ty} {a}"))
        }
        4 | 5 => {
            // Load lane `lane` of one of the inputs (sometimes a shifted lane).
            let p = ["v1", "v2"][r.below(2) as usize];
            let shift = if r.chance(1, 6) { 1 } else { 0 };
            ins(g, out, format!("load.{ty} {p}+{}", (lane + shift) * esz))
        }
        _ => {
            if r.chance(1, 2) {
                "v3".to_string()
            } else {
                ins(g, out, if int { format!("iconst.{ty} {}", 3 + lane as i64 * r.below(2) as i64) } else { format!("fconst.{ty} {:#x}", if ty == Type::F64 { (1.5f64 + lane as f64 * r.below(2) as f64).to_bits() } else { (1.5f32 + lane as f32).to_bits() as u64 }) })
            }
        }
    }
}

/// Straight-line kernel `kern(p, a, b, x) -> T`: `p[l] = expr_l(a, b, x)`
/// for every lane, statements of the lanes interleaved at random, an extra
/// store through `b` sometimes, and a scalar result using some lanes.
pub(crate) fn gen_slp_block(seed: u64) -> String {
    let mut g = Gen { rng: Rng::new(seed), out: String::new(), next: 10 };
    let ty = [Type::F64, Type::I64, Type::F32, Type::I32][g.rng.below(4) as usize];
    let lanes = (16 / ty.bytes()) as usize;
    let esz = ty.bytes() as usize;
    let shape = g.rng.next_u64();
    let depth = 1 + g.rng.below(3) as u32;
    let mut per_lane: Vec<Vec<String>> = Vec::new();
    let mut results = Vec::new();
    for l in 0..lanes {
        let div = g.rng.chance(1, 8);
        let mut out = Vec::new();
        let r = slp_expr(&mut g, ty, shape, l, depth, div, &mut out);
        let r = if r == "v3" {
            let v = g.v();
            out.push(format!("{v} = {} v3, v3", if ty.is_int() { "iadd" } else { "fadd" }));
            v
        } else {
            r
        };
        out.push(format!("store {r}, v0+{}", l * esz));
        results.push(r);
        per_lane.push(out);
    }
    // Interleave the lanes' statements (each lane keeps its order).
    let mut body = Vec::new();
    let mut idx = vec![0usize; lanes];
    let grouped = g.rng.chance(1, 2);
    loop {
        let live: Vec<usize> = (0..lanes).filter(|&l| idx[l] < per_lane[l].len()).collect();
        if live.is_empty() {
            break;
        }
        let l = if grouped { live[0] } else { live[g.rng.below(live.len() as u64) as usize] };
        body.push(per_lane[l][idx[l]].clone());
        idx[l] += 1;
        if g.rng.chance(1, 40) {
            body.push(format!("store v3, v2+{}", esz * g.rng.below(4) as usize));
        }
    }
    let mut ret = results[0].clone();
    if g.rng.chance(1, 2) {
        let v = g.v();
        body.push(format!("{v} = {} {ret}, {}", if ty.is_int() { "bxor" } else { "fsub" }, results[lanes - 1]));
        ret = v;
    }
    slp_program(ty, &body, &ret)
}

/// `kern(p, a, b, x) -> T` with the given body and its driver (128 words
/// of pseudo-random lanes behind `p`, `a` and `b`).
fn slp_program(ty: Type, body: &[String], ret: &str) -> String {
    let esz = ty.bytes() as usize;
    let mut src = format!("decl @malloc(i64) -> i64 import\n\nfunc @kern(i64, i64, i64, {ty}) -> {ty} local {{\nblock0(v0: i64, v1: i64, v2: i64, v3: {ty}):\n");
    for s in body {
        writeln!(src, "  {s}").unwrap();
    }
    writeln!(src, "  return {ret}\n}}").unwrap();
    let (inv, rt) = match ty {
        Type::F32 => (format!("fconst.f32 {:#x}", 0.75f32.to_bits()), "f32"),
        Type::F64 => (format!("fconst.f64 {:#x}", 0.75f64.to_bits()), "f64"),
        Type::I32 => ("iconst.i32 1234567".to_string(), "i32"),
        _ => ("iconst.i64 -98765432123".to_string(), "i64"),
    };
    write!(
        src,
        r#"
func @drive(i64, i64, i64, i64) -> {rt} export {{
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = iconst.i64 1024
  v5 = call @malloc(v4)
  v6 = iconst.i64 0
  v7 = iconst.i64 1
  v9 = iconst.i64 128
  v10 = iconst.i64 -7046029254386353131
  v11 = iconst.i64 29
  jump block1(v6)
block1(v20: i64):
  v21 = icmp ult v20, v9
  brif v21, block2, block3
block2:
  v22 = iconst.i64 3
  v23 = ishl v20, v22
  v24 = iadd v5, v23
  v25 = iadd v20, v7
  v26 = imul v25, v10
  v27 = ushr v26, v11
  v28 = bxor v26, v27
  v29 = iconst.i64 {mask}
  v30 = band v28, v29
  store v30, v24
  jump block1(v25)
block3:
  v40 = iconst.i64 {lg}
  v41 = ishl v1, v40
  v42 = iadd v5, v41
  v43 = ishl v2, v40
  v44 = iadd v5, v43
  v45 = ishl v3, v40
  v46 = iadd v5, v45
  v47 = {inv}
  v48 = call @kern(v42, v44, v46, v47)
  return v48
}}
"#,
        lg = esz.trailing_zeros(),
        mask = match ty {
            Type::F64 => 0x3fff_ffff_ffff_ffffu64 as i64,
            Type::F32 => 0x3fff_ffff_3fff_ffffu64 as i64,
            _ => -1,
        }
    )
    .unwrap();
    src
}

fn slp_cases(seed: u64) -> Vec<Vec<Val>> {
    let mut r = Rng::new(seed ^ 0x5151);
    let mut v = Vec::new();
    for _ in 0..24 {
        let base = 8 + r.below(16) as i64;
        let mut pick = || if r.chance(1, 2) { base + r.below(6) as i64 - 3 } else { r.below(100) as i64 };
        v.push(vec![Val::i64(0), Val::i64(pick()), Val::i64(pick()), Val::i64(pick())]);
    }
    v
}

/// Loop with loop-carried lanes `s_l' = expr_l(s, x)` and a horizontal
/// combination used after the loop.
pub(crate) fn gen_slp_loop(seed: u64) -> String {
    let mut g = Gen { rng: Rng::new(seed), out: String::new(), next: 30 };
    let ty = [Type::F64, Type::I64, Type::F32, Type::I32][g.rng.below(4) as usize];
    let lanes = (16 / ty.bytes()) as usize;
    let int = ty.is_int();
    let as_bits = !int && g.rng.chance(1, 2);
    let pty = if as_bits { ty.as_int() } else { ty };
    let shape = g.rng.next_u64();
    // Params: i, then the lanes, then an extra scalar accumulator.
    let ps: Vec<String> = (0..lanes).map(|_| g.v()).collect();
    let acc = g.v();
    let iv = g.v();
    let mut body = Vec::new();
    let mut vals = Vec::new();
    // Lane values as `ty`.
    for (l, p) in ps.iter().enumerate() {
        if as_bits {
            let v = g.v();
            body.push(format!("{v} = bitcast.{ty} {p}"));
            vals.push(v);
        } else {
            vals.push(p.clone());
        }
        let _ = l;
    }
    let mut next = Vec::new();
    let div_lane = if g.rng.chance(1, 6) { Some(g.rng.below(lanes as u64) as usize) } else { None };
    for l in 0..lanes {
        let mut r = Rng::new(shape);
        let op1 = if int { ["iadd", "isub", "bxor", "imul", "smax"][r.below(5) as usize] } else { ["fadd", "fsub", "fmul", "fmin"][r.below(4) as usize] };
        let op2 = if int { ["iadd", "bor", "umin"][r.below(3) as usize] } else { ["fadd", "fmul", "fsub"][r.below(3) as usize] };
        let k = g.v();
        body.push(if int { format!("{k} = iconst.{ty} {}", 3 + l) } else { format!("{k} = fconst.{ty} {:#x}", if ty == Type::F64 { (0.5f64 + l as f64 * 0.25).to_bits() } else { (0.5f32 + l as f32 * 0.25).to_bits() as u64 }) });
        let other = if r.chance(1, 3) { vals[(l + 1) % lanes].clone() } else { "v1".into() };
        let t = g.v();
        let op1 = if Some(l) == div_lane { op2 } else { op1 };
        body.push(format!("{t} = {op1} {}, {other}", vals[l]));
        let u = g.v();
        body.push(format!("{u} = {op2} {t}, {k}"));
        let nb = if as_bits {
            let b = g.v();
            body.push(format!("{b} = bitcast.{pty} {u}"));
            b
        } else {
            u.clone()
        };
        next.push((u, nb));
    }
    // Horizontal op of the first two new lanes into the accumulator.
    let h = g.v();
    let hop = if int { "iadd" } else { "fadd" };
    body.push(format!("{h} = {hop} {}, {}", next[0].0, next[1].0));
    let acc2 = g.v();
    body.push(format!("{acc2} = {hop} {acc}, {h}"));
    let one = g.v();
    let iv2 = g.v();
    body.push(format!("{one} = iconst.i64 1"));
    body.push(format!("{iv2} = iadd {iv}, {one}"));
    let mut src = format!("func @kern(i64, {ty}) -> {ty} export {{\nblock0(v0: i64, v1: {ty}):\n");
    let mut init = Vec::new();
    for l in 0..lanes {
        let c = format!("v{}", 2 + l);
        writeln!(src, "  {c} = {}", if pty.is_int() { format!("iconst.{pty} {}", 7 * l as i64 - 5) } else { format!("fconst.{pty} {:#x}", if pty == Type::F64 { (1.0f64 - l as f64).to_bits() } else { (1.0f32 - l as f32).to_bits() as u64 }) }).unwrap();
        init.push(c);
    }
    writeln!(src, "  v20 = {}", if int { format!("iconst.{ty} 0") } else { format!("fconst.{ty} 0x0") }).unwrap();
    writeln!(src, "  v21 = iconst.i64 0").unwrap();
    writeln!(src, "  jump block1({}, v20, v21)", init.join(", ")).unwrap();
    let mut params: Vec<String> = ps.iter().map(|p| format!("{p}: {pty}")).collect();
    params.push(format!("{acc}: {ty}"));
    params.push(format!("{iv}: i64"));
    writeln!(src, "block1({}):", params.join(", ")).unwrap();
    writeln!(src, "  v22 = icmp ult {iv}, v0\n  brif v22, block2, block3").unwrap();
    writeln!(src, "block2:").unwrap();
    for s in &body {
        writeln!(src, "  {s}").unwrap();
    }
    let mut largs: Vec<String> = next.iter().map(|x| x.1.clone()).collect();
    largs.push(acc2);
    largs.push(iv2);
    writeln!(src, "  jump block1({})", largs.join(", ")).unwrap();
    writeln!(src, "block3:").unwrap();
    // Use every lane after the loop.
    let mut r = acc.clone();
    for p in &ps {
        let x = if as_bits {
            let v = g.v();
            writeln!(src, "  {v} = bitcast.{ty} {p}").unwrap();
            v
        } else {
            p.clone()
        };
        let v = g.v();
        writeln!(src, "  {v} = {} {r}, {x}", if int { "bxor" } else { "fsub" }).unwrap();
        r = v;
    }
    writeln!(src, "  return {r}\n}}").unwrap();
    src
}

pub(crate) fn fuzz_slp(seeds: std::ops::Range<u64>) -> (usize, usize) {
    let mut packed = 0;
    let n = (seeds.end - seeds.start) as usize;
    for seed in seeds {
        let src = gen_slp_block(seed);
        if check_program(seed, &src, &["slp", "dce"], &slp_cases(seed)) {
            packed += 1;
        }
        let src = gen_slp_loop(seed);
        let m = parse_module(&src).unwrap_or_else(|e| panic!("seed {seed}: parse: {e}\n{src}"));
        verify_module(&m).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{src}"));
        let mut t = m.clone();
        let decls = t.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
        let changed = t.bodies.iter_mut().flatten().fold(false, |c, b| {
            let r = run_pass("slp", b, &cx);
            run_pass("dce", b, &cx);
            forge_ir::verify::verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("seed {seed}: slp loop: {e}\n{b}\n--- source:\n{src}"));
            c | r
        });
        if changed {
            packed += 1;
        }
        let id = m.decls.func_by_name("kern").unwrap();
        let ty = m.decls.func(id).sig.params[1].ty;
        for nn in [0i64, 1, 2, 5, 33] {
            for x in [0.5f64, -3.0, f64::NAN, 1e200] {
                let xv = match ty {
                    Type::F64 => Val::f64(x),
                    Type::F32 => Val::f32(x as f32),
                    t => Val::new(t, x as i64 as u128),
                };
                let args = vec![Val::i64(nn), xv];
                let a = run_outcome(&m, id, &args, 1_000_000);
                let b = run_outcome(&t, id, &args, 4_000_000);
                if let Err(e) = check_refines(&a, &b) {
                    panic!("seed {seed}: kern({args:?}): {e}\n--- source:\n{src}\n--- after slp:\n{t}");
                }
            }
        }
    }
    (packed, 2 * n)
}

#[test]
fn fuzz_slp_kernels() {
    let (p, n) = fuzz_slp(0..300);
    assert!(p * 6 > n, "only {p} of {n} SLP programs packed");
}

/// Straight-line f64 kernel with several division / square-root chains
/// (isomorphic most of the time), each result used by scalar code before
/// the next chain starts; some chains read a horizontal sum, some depend
/// on the previous result.
pub(crate) fn gen_slp_pairs(seed: u64) -> String {
    let mut g = Gen { rng: Rng::new(seed ^ 0x7a1e), out: String::new(), next: 10 };
    let ty = Type::F64;
    let shape = g.rng.next_u64();
    let depth = 1 + g.rng.below(3) as u32;
    let n = 2 + g.rng.below(5) as usize;
    let root = g.rng.below(4);
    let hsum = g.rng.chance(1, 2);
    let mut body: Vec<String> = Vec::new();
    let mut acc = "v3".to_string();
    let mut prev: Option<String> = None;
    for k in 0..n {
        let mut out = Vec::new();
        let odd = g.rng.chance(1, 10);
        let mut e = slp_expr(&mut g, ty, shape, k, depth, odd, &mut out);
        if hsum {
            let (v, q, h, s) = (g.v(), g.v(), g.v(), g.v());
            out.push(format!("{v} = load.v128 v1+{}", 8 * k));
            out.push(format!("{q} = vfmul.f64x2 {v}, {v}"));
            out.push(format!("{h} = vreduce_fadd.f64x2 {q}"));
            out.push(format!("{s} = fadd {h}, {e}"));
            e = s;
        }
        if let Some(p) = prev.as_ref().filter(|_| g.rng.chance(1, 12)) {
            let s = g.v();
            out.push(format!("{s} = fmul {e}, {p}"));
            e = s;
        }
        let r = g.v();
        let c = g.v();
        match root {
            0 => {
                out.push(format!("{c} = fconst.f64 {:#x}", 0.01f64.to_bits()));
                out.push(format!("{r} = fdiv {c}, {e}"));
            }
            1 => out.push(format!("{r} = fdiv {e}, v3")),
            2 => out.push(format!("{r} = sqrt.f64 {e}")),
            _ => {
                let q = g.v();
                out.push(format!("{q} = sqrt.f64 {e}"));
                out.push(format!("{c} = fmul {e}, {q}"));
                out.push(format!("{r} = fdiv v3, {c}"));
            }
        }
        // Scalar users of the result (and sometimes of the operand).
        let a = g.v();
        out.push(format!("{a} = fadd {acc}, {r}"));
        acc = a;
        if g.rng.chance(1, 3) {
            out.push(format!("store {r}, v0+{}", 8 * k));
        }
        if g.rng.chance(1, 4) {
            let a = g.v();
            out.push(format!("{a} = fmul {acc}, {e}"));
            acc = a;
        }
        if g.rng.chance(1, 10) {
            out.push(format!("store v3, v2+{}", 8 * g.rng.below(4)));
        }
        prev = Some(r);
        body.extend(out);
    }
    slp_program(ty, &body, &acc)
}

pub(crate) fn fuzz_slp_pairs(seeds: std::ops::Range<u64>) -> (usize, usize) {
    let mut packed = 0;
    let n = (seeds.end - seeds.start) as usize;
    for seed in seeds {
        let src = gen_slp_pairs(seed);
        if check_program(seed, &src, &["slp_pairs", "dce"], &slp_cases(seed)) {
            packed += 1;
        }
        check_program(seed, &src, &["slp", "dce", "slp_pairs", "dce"], &slp_cases(seed));
    }
    (packed, n)
}

#[test]
fn fuzz_slp_pair_kernels() {
    let (p, n) = fuzz_slp_pairs(0..400);
    assert!(p * 5 > n, "only {p} of {n} division-pair programs packed");
}

#[test]
#[ignore]
fn fuzz_slp_long() {
    let n: u64 = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5000);
    let start: u64 = std::env::var("FORGE_FUZZ_START").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let (p, n) = fuzz_slp(start..start + n);
    eprintln!("packed {p} of {n} SLP programs");
    let (p, n) = fuzz_slp_pairs(start..start + n as u64);
    eprintln!("packed {p} of {n} division-pair programs");
}

fn run_loop_vec_for_target(src: &str, x86_64: bool, level: OptLevel) -> (Module, Module, bool) {
    let orig = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    verify_module(&orig).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let mut opt = orig.clone();
    opt.decls.x86_64 = x86_64;
    let id = opt.decls.func_by_name("kernel").unwrap();
    let cx = PassCtx { decls: &opt.decls, level, attrs: None };
    let changed = run_pass("loop_vectorize", opt.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&opt).unwrap_or_else(|e| panic!("{e}\n{}", opt.body(id).unwrap()));
    (orig, opt, changed)
}

fn run_loop_vec_for_arch(src: &str, arch: &str, level: OptLevel) -> (Module, Module, bool) {
    let orig = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    verify_module(&orig).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let mut opt = orig.clone();
    opt.decls.x86_64 = arch == "x86_64";
    opt.decls.aarch64 = arch == "aarch64";
    let id = opt.decls.func_by_name("kernel").unwrap();
    let cx = PassCtx { decls: &opt.decls, level, attrs: None };
    let changed = run_pass("loop_vectorize", opt.bodies[id.index()].as_mut().unwrap(), &cx);
    verify_module(&opt).unwrap_or_else(|e| panic!("{e}\n{}", opt.body(id).unwrap()));
    (orig, opt, changed)
}

fn has_v256(m: &Module, name: &str) -> bool {
    let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
    f.uses_v256()
}

fn has_v128(m: &Module, name: &str) -> bool {
    let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
    f.values.iter().any(|v| v.ty == Type::V128)
}

const EDGE_COUNTS: &[i64] = &[0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33];

#[test]
fn avx2_v256_vectorizes_wide_loops_and_respects_trip_count_and_fallbacks() {
    let make = |feat: &str, ty: &str, shift: u32, op: &str, bound_expr: &str| {
        format!(
            r#"
data @buf local data align 32 zero 2048
func @kernel(i64, i64, i64) local{feat} {{
  noalias_args 0 1
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  sh = iconst.i64 {shift}
  lim = {bound_expr}
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, lim
  brif go, block2, block3
block2:
  off = ishl i, sh
  p = iadd src, off
  q = iadd dst, off
  x = load.{ty} notrap p
  {op}
  store notrap y, q
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  c1024 = iconst.i64 1024
  dst = iadd base, c1024
  z = iconst.i64 0
  one = iconst.i64 1
  c256 = iconst.i64 256
  jump block1(z)
block1(i: i64):
  go = icmp ult i, c256
  brif go, block2, block3
block2:
  p = iadd base, i
  b = trunc.i8 i
  store b, p
  ni = iadd i, one
  jump block1(ni)
block3:
  call @kernel(dst, base, n)
  jump block4(z, z)
block4(j: i64, h: i64):
  go2 = icmp ult j, c256
  brif go2, block5, block6
block5:
  q = iadd dst, j
  v = load.i8 q
  ve = uext.i64 v
  m = iconst.i64 31
  h1 = imul h, m
  h2 = iadd h1, ve
  nj = iadd j, one
  jump block4(nj, h2)
block6:
  return h
}}
"#
        )
    };

    for (ty, shift, op) in [
        ("i32", 2, "c = iconst.i32 13\n  y = iadd x, c"),
        ("f32", 2, "c = fconst.f32 0x3fc00000\n  y = fmul x, c"),
        ("i16", 1, "c = iconst.i16 7\n  y = imul x, c"),
        ("i8", 0, "c = iconst.i8 3\n  y = iadd x, c"),
        ("i64", 3, "c = iconst.i64 9\n  y = bxor x, c"),
        ("f64", 3, "c = fconst.f64 0x4004000000000000\n  y = fadd x, c"),
    ] {
        // With AVX2: emits v256 and refines scalar across edge trip counts.
        let avx_src = make(" target_features \"avx2\"", ty, shift, op, "iadd n, zero");
        let (orig, opt, changed) = run_loop_vec_for_target(&avx_src, true, OptLevel::O3);
        assert!(changed, "{ty} AVX2 should vectorize");
        assert!(has_v256(&opt, "kernel"), "{ty} AVX2 should emit v256:\n{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
        let drv = orig.decls.func_by_name("drive").unwrap();
        for &n in EDGE_COUNTS {
            let before = run_outcome(&orig, drv, &[Val::i64(n)], 50_000);
            assert!(before.result.is_ok(), "{ty} n={n}: {:?}", before.result);
            check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 50_000)).unwrap();
        }

        // Without AVX2: stays v128.
        let sse_src = make("", ty, shift, op, "iadd n, zero");
        let (_, opt_sse, changed_sse) = run_loop_vec_for_target(&sse_src, true, OptLevel::O3);
        assert!(changed_sse, "{ty} baseline should vectorize");
        assert!(!has_v256(&opt_sse, "kernel"), "{ty} baseline must not emit v256");
        assert!(has_v128(&opt_sse, "kernel"), "{ty} baseline should emit v128");
    }

    // Short constant trip count (4 x i32 < 256/32 = 8): falls back to v128 so the loop still vectorizes.
    let short_src = make(" target_features \"avx2\"", "i32", 2, "c = iconst.i32 5\n  y = iadd x, c", "iconst.i64 4");
    let (orig, opt, changed) = run_loop_vec_for_target(&short_src, true, OptLevel::O3);
    assert!(changed);
    assert!(!has_v256(&opt, "kernel"), "4-trip i32 loop must fall back to v128");
    assert!(has_v128(&opt, "kernel"), "4-trip i32 loop should vectorize as v128");
    let drv = orig.decls.func_by_name("drive").unwrap();
    check_refines(&run_outcome(&orig, drv, &[Val::i64(4)], 50_000), &run_outcome(&opt, drv, &[Val::i64(4)], 50_000)).unwrap();

    // Op without native AVX2 v256 lowering (i64 sshr by constant): falls back cleanly to v128.
    let no_v256_src = make(" target_features \"avx2\"", "i64", 3, "c = iconst.i64 3\n  y = sshr x, c", "iadd n, zero");
    let (_, opt_fb, changed_fb) = run_loop_vec_for_target(&no_v256_src, true, OptLevel::O3);
    assert!(changed_fb);
    assert!(!has_v256(&opt_fb, "kernel"), "i64 sshr must fall back to v128 on AVX2");
    assert!(has_v128(&opt_fb, "kernel"));
    // 64-bit lane min/max: `vpcmpgtq` + `vpblendvb` at v256 on AVX2 (Wave 31 `minmax64`).
    for op in ["smin", "smax", "umin", "umax"] {
        let i64_src = make(" target_features \"avx2\"", "i64", 3, &format!("c = iconst.i64 100\n  y = {op} x, c"), "iadd n, zero");
        let (orig, opt, changed) = run_loop_vec_for_target(&i64_src, true, OptLevel::O3);
        assert!(changed, "i64 {op} must vectorize on x86-64");
        assert!(has_v256(&opt, "kernel"), "i64 {op} should emit v256 on AVX2");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for &n in EDGE_COUNTS {
            check_refines(&run_outcome(&orig, drv, &[Val::i64(n)], 50_000), &run_outcome(&opt, drv, &[Val::i64(n)], 50_000)).unwrap();
        }
    }
}

#[test]
fn mixed_width_fill_samples_i32_fast_vectorizes_v256_and_v128_and_refines() {
    // Models j2k `fill_samples_i32_fast`:
    //   for i in 0..n {
    //       let s = src[i];
    //       let neg = s < 0;
    //       let mag = if neg { -s } else { s } as u32;
    //       let f = (mag | 1) as f32;
    //       let exp = ((f.to_bits() >> 23) as u8).wrapping_sub(126);
    //       out_val[i] = (mag << 1) | (neg as u32);
    //       out_exp[i] = exp;
    //   }
    let make = |feat: &str, noalias: &str| {
        format!(
            r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64, i64) local{feat} {{
{noalias}block0(src: i64, out_val: i64, out_exp: i64, n: i64):
  zero = iconst.i64 0
  one64 = iconst.i64 1
  two64 = iconst.i64 2
  z32 = iconst.i32 0
  one32 = iconst.i32 1
  c23 = iconst.i32 23
  c126 = iconst.i8 126
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off4 = ishl i, two64
  ps = iadd src, off4
  s = load.i32 notrap ps
  neg = icmp slt s, z32
  ns = ineg.i32 s
  mag = select neg, ns, s
  m1 = bor mag, one32
  mf = utof.f32 m1
  bits = bitcast.i32 mf
  e32 = ushr bits, c23
  e8 = trunc.i8 e32
  exp = isub e8, c126
  sh = ishl mag, one32
  sgn32 = uext.i32 neg
  packed = bor sh, sgn32
  pv = iadd out_val, off4
  store notrap packed, pv
  pe = iadd out_exp, i
  store notrap exp, pe
  ni = iadd i, one64
  jump block1(ni)
block3:
  return
}}
func @drive(i64, i64) -> i64 export {{
block0(n: i64, alias_disp: i64):
  c4 = iconst.i64 4
  sz = imul n, c4
  c64 = iconst.i64 64
  alloc = iadd sz, c64
  src = call @malloc(alloc)
  out_val = call @malloc(alloc)
  out_exp_sep = call @malloc(alloc)
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  use_sep = icmp slt alias_disp, z
  out_exp_aliased = iadd src, alias_disp
  out_exp = select use_sep, out_exp_sep, out_exp_aliased
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, two
  p = iadd src, off
  k0 = iconst.i64 0
  k1 = iconst.i64 1
  k2 = iconst.i64 2
  k3 = iconst.i64 3
  c_min = iconst.i32 -2147483648
  c_max = iconst.i32 2147483647
  c_zero = iconst.i32 0
  c_neg1 = iconst.i32 -1
  i32v = trunc.i32 i
  c13 = iconst.i32 13
  c7 = iconst.i32 7
  v0 = imul i32v, c13
  v1 = isub v0, c7
  m3 = iconst.i64 7
  r = band i, m3
  is0 = icmp eq r, k0
  is1 = icmp eq r, k1
  is2 = icmp eq r, k2
  is3 = icmp eq r, k3
  t0 = select is0, c_min, v1
  t1 = select is1, c_max, t0
  t2 = select is2, c_zero, t1
  t3 = select is3, c_neg1, t2
  store t3, p
  ni = iadd i, one
  jump block1(ni)
block3:
  call @kernel(src, out_val, out_exp, n)
  jump block4(z, z)
block4(j: i64, h: i64):
  go2 = icmp ult j, n
  brif go2, block5, block6
block5:
  off2 = ishl j, two
  pv2 = iadd out_val, off2
  v = load.i32 pv2
  ve = uext.i64 v
  pe2 = iadd out_exp, j
  e = load.i8 pe2
  ee = uext.i64 e
  m = iconst.i64 131
  h1 = imul h, m
  h2 = bxor h1, ve
  h3 = imul h2, m
  h4 = iadd h3, ee
  nj = iadd j, one
  jump block4(nj, h4)
block6:
  return h
}}
"#
        )
    };

    for (feat, expect_256) in [(" target_features \"avx2\"", true), ("", false)] {
        // 1. Disjoint (`noalias`) buffers with exact-sized allocation.
        let src = make(feat, "  noalias_args 0 1 2\n");
        let (orig, opt, changed) = run_loop_vec_for_target(&src, true, OptLevel::O3);
        assert!(changed, "fill_samples_i32_fast should vectorize ({feat})");
        assert_eq!(has_v256(&opt, "kernel"), expect_256, "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
        let drv = orig.decls.func_by_name("drive").unwrap();
        for &n in EDGE_COUNTS {
            let before = run_outcome(&orig, drv, &[Val::i64(n), Val::i64(-1)], 200_000);
            assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
            check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n), Val::i64(-1)], 200_000)).unwrap();
        }

        // 2. Potentially aliasing buffers (no `noalias`): overlapping `out_exp` and `src` must fall back cleanly!
        let alias_src = make(feat, "");
        let (orig_a, opt_a, changed_a) = run_loop_vec_for_target(&alias_src, true, OptLevel::O3);
        assert!(changed_a);
        let drv_a = orig_a.decls.func_by_name("drive").unwrap();
        for &disp in &[-1i64, 0, 1, 4, 8, 16, 32] {
            for &n in &[0, 1, 4, 7, 8, 9, 16, 17, 32] {
                let before = run_outcome(&orig_a, drv_a, &[Val::i64(n), Val::i64(disp)], 200_000);
                assert!(before.result.is_ok(), "disp={disp} n={n}: {:?}", before.result);
                check_refines(&before, &run_outcome(&opt_a, drv_a, &[Val::i64(n), Val::i64(disp)], 200_000)).unwrap();
            }
        }
    }
}

#[test]
fn mixed_width_widening_narrowing_selects_and_fptoi_refine() {
    // 1. Widening u8 + i16 -> i32 -> f32 + cross-width select + storing compare bool.
    let widen_src = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64, i64, i64) local target_features "avx2" {
  noalias_args 0 1 2 3
block0(a8: i64, b16: i64, out_f32: i64, out_flag: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  c100 = iconst.i32 100
  c_alt = iconst.i32 -50
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p8 = iadd a8, i
  x8 = load.i8 notrap p8
  off2 = ishl i, one
  p16 = iadd b16, off2
  y16 = load.i16 notrap p16
  xu = uext.i32 x8
  ys = sext.i32 y16
  sum = iadd xu, ys
  big = icmp sgt sum, c100
  picked = select x8, sum, c_alt
  flt = stof.f32 picked
  off4 = ishl i, two
  pf = iadd out_f32, off4
  store notrap flt, pf
  pflag = iadd out_flag, i
  store notrap big, pflag
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  c2 = iconst.i64 2
  c4 = iconst.i64 4
  sz1 = iadd n, c4
  sz2 = imul sz1, c2
  sz4 = imul sz1, c4
  a8 = call @malloc(sz1)
  b16 = call @malloc(sz2)
  out_f = call @malloc(sz4)
  out_fl = call @malloc(sz1)
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p8 = iadd a8, i
  c37 = iconst.i64 37
  v8 = imul i, c37
  b8 = trunc.i8 v8
  store b8, p8
  off2 = ishl i, one
  p16 = iadd b16, off2
  c1000 = iconst.i64 1000
  c15000 = iconst.i64 15000
  v16a = imul i, c1000
  v16b = isub v16a, c15000
  s16 = trunc.i16 v16b
  store s16, p16
  ni = iadd i, one
  jump block1(ni)
block3:
  call @kernel(a8, b16, out_f, out_fl, n)
  jump block4(z, z)
block4(j: i64, h: i64):
  go2 = icmp ult j, n
  brif go2, block5, block6
block5:
  off4 = ishl j, two
  pf = iadd out_f, off4
  fv = load.i32 pf
  fe = uext.i64 fv
  pfl = iadd out_fl, j
  fl = load.i8 pfl
  fle = uext.i64 fl
  m = iconst.i64 257
  h1 = imul h, m
  h2 = bxor h1, fe
  h3 = imul h2, m
  h4 = iadd h3, fle
  nj = iadd j, one
  jump block4(nj, h4)
block6:
  return h
}
"#;
    let (orig, opt, changed) = run_loop_vec_for_target(widen_src, true, OptLevel::O3);
    assert!(changed);
    assert!(has_v256(&opt, "kernel"), "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
    let drv = orig.decls.func_by_name("drive").unwrap();
    for &n in EDGE_COUNTS {
        let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
        assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
        check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 200_000)).unwrap();
    }

    // 2. Float-to-narrow-int saturating conversions (NaN, -0.0, subnormals, overflow, underflow).
    let fptoi_src = r#"
data @fvals local rodata align 16 = "\00\00\c0\7f\00\00\00\80\01\00\00\00\00\00\80\ff\00\00\80\7f\00\00\7f\43\00\00\80\43\00\00\00\c3\00\00\fe\42\00\00\00\bf\00\00\80\3f\00\00\00\00\ff\ff\7f\7f\ff\ff\7f\ff\00\00\48\42\00\00\48\c2"
data @out_s local data align 16 zero 64
data @out_u local data align 16 zero 64
func @kernel(i64, i64, i64, i64) local {
  noalias_args 0 1 2
block0(src: i64, dst_s: i64, dst_u: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, two
  pf = iadd src, off
  x = load.f32 notrap pf
  s8 = ftos_sat.i8 x
  u8 = ftou_sat.i8 x
  ps = iadd dst_s, i
  pu = iadd dst_u, i
  store notrap s8, ps
  store notrap u8, pu
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  src = symbol_addr @fvals
  ds = symbol_addr @out_s
  du = symbol_addr @out_u
  call @kernel(src, ds, du, n)
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z)
block1(j: i64, h: i64):
  go = icmp ult j, n
  brif go, block2, block3
block2:
  ps = iadd ds, j
  pu = iadd du, j
  a = load.i8 ps
  b = load.i8 pu
  ae = uext.i64 a
  be = uext.i64 b
  m = iconst.i64 257
  h1 = imul h, m
  h2 = iadd h1, ae
  h3 = imul h2, m
  h4 = iadd h3, be
  nj = iadd j, one
  jump block1(nj, h4)
block3:
  return h
}
"#;
    let (orig, opt, changed) = run_loop_vec_for_target(fptoi_src, true, OptLevel::O3);
    assert!(changed);
    let drv = orig.decls.func_by_name("drive").unwrap();
    for n in 0..=16i64 {
        let before = run_outcome(&orig, drv, &[Val::i64(n)], 50_000);
        assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
        check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 50_000)).unwrap();
    }
}

#[test]
fn stride2_quad_row_prep_vectorizes_and_refuses_unpaired_loads() {
    // Models j2k `QuadRowPrep::fill` / `fill_above`:
    //   for q in 0..quads {
    //       let (e0, o0) = (row0[2*q], row0[2*q + 1]);
    //       let (e1, o1) = (row1[2*q], row1[2*q + 1]);
    //       let m = e0.max(o0).max(e1.max(o1));
    //       out_max[q] = m as u8;
    //       out_or[q] = e0 | o0 | e1 | o1;
    //   }
    // Uses exact-size `malloc` buffers so any out-of-bounds read traps in forge-interp!
    let make = |feat: &str, noalias: &str| {
        format!(
            r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64, i64, i64) local{feat} {{
{noalias}block0(row0: i64, row1: i64, out_max: i64, out_or: i64, quads: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  three = iconst.i64 3
  jump block1(z)
block1(q: i64):
  go = icmp ult q, quads
  brif go, block2, block3
block2:
  off8 = ishl q, three
  p0 = iadd row0, off8
  e0 = load.i32 notrap p0
  o0 = load.i32 notrap p0+4
  p1 = iadd row1, off8
  e1 = load.i32 notrap p1
  o1 = load.i32 notrap p1+4
  m0 = umax e0, o0
  m1 = umax e1, o1
  m = umax m0, m1
  m8 = trunc.i8 m
  b0 = bor e0, o0
  b1 = bor e1, o1
  b = bor b0, b1
  pm = iadd out_max, q
  store notrap m8, pm
  off4 = ishl q, two
  po = iadd out_or, off4
  store notrap b, po
  nq = iadd q, one
  jump block1(nq)
block3:
  return
}}
func @drive(i64) -> i64 export {{
block0(quads: i64):
  c8 = iconst.i64 8
  c4 = iconst.i64 4
  c1 = iconst.i64 1
  rbytes = imul quads, c8
  obytes = imul quads, c4
  safe_r = umax rbytes, c1
  safe_o = umax obytes, c1
  safe_q = umax quads, c1
  row0 = call @malloc(safe_r)
  row1 = call @malloc(safe_r)
  out_max = call @malloc(safe_q)
  out_or = call @malloc(safe_o)
  z = iconst.i64 0
  two = iconst.i64 2
  n2 = imul quads, two
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n2
  brif go, block2, block3
block2:
  off = ishl i, two
  p0 = iadd row0, off
  p1 = iadd row1, off
  i32v = trunc.i32 i
  c19 = iconst.i32 19
  c53 = iconst.i32 53
  v0 = imul i32v, c19
  v1 = imul i32v, c53
  store v0, p0
  store v1, p1
  ni = iadd i, c1
  jump block1(ni)
block3:
  call @kernel(row0, row1, out_max, out_or, quads)
  jump block4(z, z)
block4(j: i64, h: i64):
  go2 = icmp ult j, quads
  brif go2, block5, block6
block5:
  pm = iadd out_max, j
  mv = load.i8 pm
  me = uext.i64 mv
  off4 = ishl j, two
  po = iadd out_or, off4
  ov = load.i32 po
  oe = uext.i64 ov
  m = iconst.i64 131
  h1 = imul h, m
  h2 = bxor h1, me
  h3 = imul h2, m
  h4 = iadd h3, oe
  nj = iadd j, c1
  jump block4(nj, h4)
block6:
  return h
}}
"#
        )
    };

    for (feat, expect_256) in [(" target_features \"avx2\"", true), ("", false)] {
        let src = make(feat, "  noalias_args 0 1 2 3\n");
        let (orig, opt, changed) = run_loop_vec_for_target(&src, true, OptLevel::O3);
        assert!(changed, "stride-2 QuadRowPrep should vectorize ({feat})");
        assert_eq!(has_v256(&opt, "kernel"), expect_256);
        let drv = orig.decls.func_by_name("drive").unwrap();
        for &n in EDGE_COUNTS {
            let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
            assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
            check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 200_000)).unwrap();
        }
    }

    // Unpaired stride-2 load (`src[2*q]` WITHOUT `src[2*q + 1]`) MUST be refused
    // so we never read `src[2*q + 1]` out of bounds!
    let unpaired = r#"
func @kernel(i64, i64, i64) local target_features "avx2" {
  noalias_args 0 1
block0(src: i64, dst: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  three = iconst.i64 3
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off8 = ishl i, three
  ps = iadd src, off8
  x = load.i32 notrap ps
  off4 = ishl i, two
  pd = iadd dst, off4
  store notrap x, pd
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
"#;
    assert!(!run_loop_vec_for_target(unpaired, true, OptLevel::O3).2, "unpaired stride-2 load must stay scalar");
}

#[test]
fn variable_shifts_and_uitofp_dequantize_row_avx2_neon_and_sse2_guard() {
    // Models j2k `dequantize_row`:
    //   for i in 0..n {
    //       let shifted = src[i] << (shifts[i] as u32);
    //       dst[i] = (shifted as f32) * step;
    //   }
    // Tests all 3 shift ops (ishl, ushr, sshr) with shift counts covering 0..=31 and >= 32 (wrapping mod 32)
    // and u32 values exercising IEEE-754 tie-to-even boundaries around 2^24 and 2^31.
    let make = |feat: &str, shift_op: &str| {
        format!(
            r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64, i64, f32) local{feat} {{
  noalias_args 0 1 2
block0(src: i64, shifts: i64, dst: i64, n: i64, step: f32):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off4 = ishl i, two
  ps = iadd src, off4
  x = load.i32 notrap ps
  psh = iadd shifts, i
  s8 = load.i8 notrap psh
  s32 = uext.i32 s8
  y = {shift_op} x, s32
  flt = utof.f32 y
  scaled = fmul flt, step
  pd = iadd dst, off4
  store notrap scaled, pd
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  c4 = iconst.i64 4
  c1 = iconst.i64 1
  sz4 = imul n, c4
  safe4 = umax sz4, c1
  safe1 = umax n, c1
  src = call @malloc(safe4)
  shifts = call @malloc(safe1)
  dst = call @malloc(safe4)
  z = iconst.i64 0
  two = iconst.i64 2
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, two
  ps = iadd src, off
  c_big = iconst.i32 -2147483519
  c_mul = iconst.i32 2654435761
  i32v = trunc.i32 i
  v0 = imul i32v, c_mul
  v1 = bxor v0, c_big
  store v1, ps
  psh = iadd shifts, i
  c3 = iconst.i64 3
  s_raw = imul i, c3
  s8 = trunc.i8 s_raw
  store s8, psh
  ni = iadd i, c1
  jump block1(ni)
block3:
  step = fconst.f32 0x3e200000
  call @kernel(src, shifts, dst, n, step)
  jump block4(z, z)
block4(j: i64, h: i64):
  go2 = icmp ult j, n
  brif go2, block5, block6
block5:
  off2 = ishl j, two
  pd = iadd dst, off2
  fv = load.i32 pd
  fe = uext.i64 fv
  m = iconst.i64 131
  h1 = imul h, m
  h2 = bxor h1, fe
  nj = iadd j, c1
  jump block4(nj, h2)
block6:
  return h
}}
"#
        )
    };

    for shift_op in ["ishl", "ushr", "sshr"] {
        // 1. x86-64 AVX2: vectorizes to v256 and refines scalar!
        let avx_src = make(" target_features \"avx2\"", shift_op);
        let (orig, opt, changed) = run_loop_vec_for_target(&avx_src, true, OptLevel::O3);
        assert!(changed, "AVX2 {shift_op} dequantize_row should vectorize");
        assert!(has_v256(&opt, "kernel"), "AVX2 {shift_op} should emit v256");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for &n in EDGE_COUNTS {
            let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
            assert!(before.result.is_ok(), "{shift_op} n={n}: {:?}", before.result);
            check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 200_000)).unwrap();
        }

        // 2. x86-64 without AVX2 (SSE2..SSE4.2): must NOT emit slow scalarized variable shift loop!
        let sse_src = make("", shift_op);
        let (_, _, changed_sse) = run_loop_vec_for_target(&sse_src, true, OptLevel::O3);
        assert!(!changed_sse, "SSE2 {shift_op} per-lane variable shift must stay scalar");

        // 3. AArch64 NEON (`x86_64 = false`): vectorizes cleanly to v128!
        let (orig_arm, opt_arm, changed_arm) = run_loop_vec_for_target(&sse_src, false, OptLevel::O3);
        assert!(changed_arm, "AArch64 NEON {shift_op} dequantize_row should vectorize");
        assert!(!has_v256(&opt_arm, "kernel"));
        assert!(has_v128(&opt_arm, "kernel"));
        let drv_arm = orig_arm.decls.func_by_name("drive").unwrap();
        for &n in EDGE_COUNTS {
            let before = run_outcome(&orig_arm, drv_arm, &[Val::i64(n)], 200_000);
            check_refines(&before, &run_outcome(&opt_arm, drv_arm, &[Val::i64(n)], 200_000)).unwrap();
        }
    }
}

#[test]
fn avx2_v256_reductions_and_grouped_loops_refine() {
    // 1. AVX2 v256 i32 sum + smin + u8->u32 widening sum.
    let red_src = r#"
data @bytes local rodata align 32 = "\01\02\03\04\05\06\07\08\09\0a\0b\0c\0d\0e\0f\10\11\12\13\14\15\16\17\18\19\1a\1b\1c\1d\1e\1f\20\21\22\23\24\25\26\27\28\29\2a\2b\2c\2d\2e\2f\30\31\32\33\34\35\36\37\38\39\3a\3b\3c\3d\3e\3f\40\41\42\43\44\45\46\47\48\49\4a\4b\4c\4d\4e\4f\50\51\52\53\54\55\56\57\58\59\5a\5b\5c\5d\5e\5f\60"
func @kernel(i64, i64) -> i32 export target_features "avx2" {
block0(ptr: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  z32 = iconst.i32 0
  jump block1(z, z32)
block1(i: i64, acc: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p = iadd ptr, i
  b = load.i8 notrap p
  w = uext.i32 b
  nacc = iadd acc, w
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}
func @drive(i64) -> i32 export {
block0(n: i64):
  p = symbol_addr @bytes
  r = call @kernel(p, n)
  return r
}
"#;
    let (orig, opt, changed) = run_loop_vec_for_target(red_src, true, OptLevel::O3);
    assert!(changed);
    assert!(has_v256(&opt, "kernel"), "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
    let drv = orig.decls.func_by_name("drive").unwrap();
    for &n in &[0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96] {
        let before = run_outcome(&orig, drv, &[Val::i64(n)], 50_000);
        check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 50_000)).unwrap();
    }

    // 2. AVX2 v256 grouped stereo f32x2 loop.
    let grp_src = r#"
data @mem local data align 32 zero 1024
func @kernel(i64, i64, i64, f32, f32) local target_features "avx2" {
  noalias_args 0 1
block0(dst: i64, src: i64, n: i64, gl: f32, gr: f32):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, three
  ps = iadd src, off
  pd = iadd dst, off
  l = load.f32 notrap ps
  r = load.f32 notrap ps+4
  ml = fmul l, gl
  mr = fmul r, gr
  store notrap ml, pd
  store notrap mr, pd+4
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  src = symbol_addr @mem
  c512 = iconst.i64 512
  dst = iadd src, c512
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  n2 = imul n, two
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n2
  brif go, block2, block3
block2:
  off = ishl i, two
  p = iadd src, off
  i32v = trunc.i32 i
  fv = stof.f32 i32v
  store fv, p
  ni = iadd i, one
  jump block1(ni)
block3:
  gl = fconst.f32 0x3f000000
  gr = fconst.f32 0x3fc00000
  call @kernel(dst, src, n, gl, gr)
  jump block4(z, z)
block4(j: i64, h: i64):
  go2 = icmp ult j, n2
  brif go2, block5, block6
block5:
  off2 = ishl j, two
  pd = iadd dst, off2
  v = load.i32 pd
  ve = uext.i64 v
  m = iconst.i64 131
  h1 = imul h, m
  h2 = bxor h1, ve
  nj = iadd j, one
  jump block4(nj, h2)
block6:
  return h
}
"#;
    let (orig, opt, changed) = run_loop_vec_for_target(grp_src, true, OptLevel::O3);
    assert!(changed);
    assert!(has_v256(&opt, "kernel"), "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
    let drv = orig.decls.func_by_name("drive").unwrap();
    for &n in EDGE_COUNTS {
        let before = run_outcome(&orig, drv, &[Val::i64(n)], 50_000);
        check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 50_000)).unwrap();
    }
}

#[test]
fn widening_reduction_fixpoint_demotion_refines() {
    // Regression test for B1: demoting an earlier widening reduction raises `max_w`
    // (16 -> 64), which must also demote later widening reductions whose narrow
    // source width is smaller than the new `max_w` so inactive lanes from ops like
    // `bxor(load.i16, -1)` are never summed by `widen_pairs`.
    let make_b1 = |feat: &str, reversed: bool| {
        let (init_args, hdr_params, next_args) = if reversed {
            ("z, z32, z16, z64", "i: i64, acca: i32, acc16: i16, accb: i64", "ni, nacca, nacc16, naccb")
        } else {
            ("z, z64, z16, z32", "i: i64, accb: i64, acc16: i16, acca: i32", "ni, naccb, nacc16, nacca")
        };
        format!(
            r#"
data @buf local data align 32 zero 1024
func @kernel(i64, i64, i64, i64) -> i64 local{feat} {{
block0(p8: i64, p16a: i64, p16b: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  z64 = iconst.i64 0
  z16 = iconst.i16 0
  z32 = iconst.i32 0
  neg1 = iconst.i16 -1
  jump block1({init_args})
block1({hdr_params}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  a8 = iadd p8, i
  v8 = load.i8 notrap a8
  e8 = uext.i64 v8
  naccb = iadd accb, e8
  off2 = ishl i, one
  a16a = iadd p16a, off2
  v16a = load.i16 notrap a16a
  nacc16 = iadd acc16, v16a
  a16b = iadd p16b, off2
  v16b = load.i16 notrap a16b
  inv16 = bxor v16b, neg1
  e16 = uext.i32 inv16
  nacca = iadd acca, e16
  ni = iadd i, one
  jump block1({next_args})
block3:
  r16 = uext.i64 acc16
  r32 = uext.i64 acca
  c131 = iconst.i64 131
  h1 = imul accb, c131
  h2 = bxor h1, r16
  h3 = imul h2, c131
  h4 = bxor h3, r32
  return h4
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  c256 = iconst.i64 256
  c512 = iconst.i64 512
  p16a = iadd base, c256
  p16b = iadd base, c512
  z = iconst.i64 0
  one = iconst.i64 1
  c128 = iconst.i64 128
  jump block1(z)
block1(i: i64):
  go = icmp ult i, c128
  brif go, block2, block3
block2:
  a8 = iadd base, i
  c7 = iconst.i64 7
  c3 = iconst.i64 3
  m8 = imul i, c7
  m8b = iadd m8, c3
  b8 = trunc.i8 m8b
  store b8, a8
  off2 = ishl i, one
  a16a = iadd p16a, off2
  c19 = iconst.i64 19
  m16a = imul i, c19
  v16a = trunc.i16 m16a
  store v16a, a16a
  a16b = iadd p16b, off2
  c257 = iconst.i64 257
  m16b = imul i, c257
  v16b = trunc.i16 m16b
  store v16b, a16b
  ni = iadd i, one
  jump block1(ni)
block3:
  r = call @kernel(base, p16a, p16b, n)
  return r
}}
"#
        )
    };

    for reversed in [false, true] {
        for (label, feat, x86_64) in [
            ("sse", "", true),
            ("avx2", " target_features \"avx2\"", true),
            ("aarch64", "", false),
        ] {
            let src = make_b1(feat, reversed);
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            assert!(changed, "{label} reversed={reversed}: expected vectorization");
            let drv = orig.decls.func_by_name("drive").unwrap();
            for n in (0..=17).chain([31, 32, 33]) {
                let before = run_outcome(&orig, drv, &[Val::i64(n)], 100_000);
                let after = run_outcome(&opt, drv, &[Val::i64(n)], 100_000);
                check_refines(&before, &after)
                    .unwrap_or_else(|e| panic!("{label} reversed={reversed} n={n}: {e}\n{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap()));
            }
        }
    }
}

#[test]
fn sext_of_compare_mask_produces_zero_or_one() {
    // Regression test for B2: scalar `icmp`/`fcmp` produces i8 `0` or `1`, so
    // `sext` of a compare result must produce `0` or `1`, never `0` or `-1`.
    let make_cmp_sext = |feat: &str, cmp_ty: &str, cmp_shift: u32, cmp_op: &str, dst_ty: &str, dst_shift: u32| {
        let init_x = match cmp_ty {
            "f32" => "  iv = trunc.i32 i\n  fx = stof.f32 iv\n  store fx, px\n  c5 = iconst.i32 5\n  sub = isub iv, c5\n  c2 = iconst.i32 1\n  and1 = band iv, c2\n  zero32 = iconst.i32 0\n  sel = select and1, sub, iv\n  fy = stof.f32 sel\n  store fy, py",
            "f64" => "  fx = stof.f64 i\n  store fx, px\n  c5 = iconst.i64 5\n  sub = isub i, c5\n  and1 = band i, one\n  sel = select and1, sub, i\n  fy = stof.f64 sel\n  store fy, py",
            "i64" => "  c17 = iconst.i64 17\n  c3 = iconst.i64 3\n  vx = imul i, c17\n  store vx, px\n  vy0 = imul i, c3\n  vy = iadd vy0, c17\n  store vy, py",
            _ => &format!(
                "  c17 = iconst.i64 17\n  c3 = iconst.i64 3\n  vx0 = imul i, c17\n  vx = trunc.{cmp_ty} vx0\n  store vx, px\n  vy0 = imul i, c3\n  vy1 = iadd vy0, c17\n  vy = trunc.{cmp_ty} vy1\n  store vy, py"
            ),
        };
        let load_dst_read = match dst_ty {
            "i16" => "  dv = load.i16 pd\n  de = uext.i64 dv",
            "i32" => "  dv = load.i32 pd\n  de = uext.i64 dv",
            "i64" => "  de = load.i64 pd",
            _ => unreachable!(),
        };
        format!(
            r#"
data @buf local data align 32 zero 2048
func @kernel(i64, i64, i64, i64) local{feat} {{
  noalias_args 0 1 2
block0(px: i64, py: i64, pd: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  cs = iconst.i64 {cmp_shift}
  ds = iconst.i64 {dst_shift}
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  coff = ishl i, cs
  ax = iadd px, coff
  ay = iadd py, coff
  x = load.{cmp_ty} notrap ax
  y = load.{cmp_ty} notrap ay
  c = {cmp_op} x, y
  s = sext.{dst_ty} c
  doff = ishl i, ds
  ad = iadd pd, doff
  store notrap s, ad
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  c512 = iconst.i64 512
  c1024 = iconst.i64 1024
  py0 = iadd base, c512
  pd0 = iadd base, c1024
  z = iconst.i64 0
  one = iconst.i64 1
  cs = iconst.i64 {cmp_shift}
  ds = iconst.i64 {dst_shift}
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  coff = ishl i, cs
  px = iadd base, coff
  py = iadd py0, coff
{init_x}
  ni = iadd i, one
  jump block1(ni)
block3:
  call @kernel(base, py0, pd0, n)
  jump block4(z, z)
block4(j: i64, h: i64):
  go2 = icmp ult j, n
  brif go2, block5, block6
block5:
  doff = ishl j, ds
  pd = iadd pd0, doff
{load_dst_read}
  c131 = iconst.i64 131
  h1 = imul h, c131
  h2 = bxor h1, de
  nj = iadd j, one
  jump block4(nj, h2)
block6:
  return h
}}
"#
        )
    };

    let cases = [
        ("i8", 0, "icmp slt", "i16", 1),
        ("i8", 0, "icmp slt", "i32", 2),
        ("i16", 1, "icmp slt", "i32", 2),
        ("i32", 2, "icmp slt", "i16", 1),
        ("i32", 2, "icmp slt", "i32", 2),
        ("i32", 2, "icmp slt", "i64", 3),
        ("i64", 3, "icmp slt", "i32", 2),
        ("i64", 3, "icmp slt", "i64", 3),
        ("f32", 2, "fcmp lt", "i16", 1),
        ("f32", 2, "fcmp lt", "i32", 2),
        ("f32", 2, "fcmp lt", "i64", 3),
        ("f64", 3, "fcmp lt", "i32", 2),
        ("f64", 3, "fcmp lt", "i64", 3),
    ];

    for (cmp_ty, cmp_shift, cmp_op, dst_ty, dst_shift) in cases {
        for (label, feat, x86_64) in [
            ("sse", "", true),
            ("avx2", " target_features \"avx2\"", true),
            ("aarch64", "", false),
        ] {
            let src = make_cmp_sext(feat, cmp_ty, cmp_shift, cmp_op, dst_ty, dst_shift);
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            assert!(changed, "{label} {cmp_op} {cmp_ty} -> sext.{dst_ty}: expected vectorization");
            if label == "avx2" {
                assert!(has_v256(&opt, "kernel"), "{label} {cmp_op} {cmp_ty} -> sext.{dst_ty}: expected v256");
            }
            let drv = orig.decls.func_by_name("drive").unwrap();
            for n in 0..=33 {
                let before = run_outcome(&orig, drv, &[Val::i64(n)], 100_000);
                let after = run_outcome(&opt, drv, &[Val::i64(n)], 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| {
                    panic!(
                        "{label} {cmp_op} {cmp_ty} -> sext.{dst_ty} n={n}: {e}\n{}",
                        opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap()
                    )
                });
            }
        }
    }
}

/// Generates a deterministic mixed-width loop exercising combinations of
/// `i8`/`i16`/`i32`/`i64`/`f32`, `uext`/`sext`/`trunc`, `icmp`/`fcmp`,
/// `select`, shifts (constant and variable), reductions (including multiple
/// widening reductions), and paired stride-2 loads.
fn gen_mixed_width_kernel(seed: u64, feat: &str) -> String {
    let mut rng = Rng::new(seed ^ 0x51a7_c0de);
    let mut next = 100u32;
    let fresh = |next: &mut u32| {
        *next += 1;
        format!("v{}", *next)
    };
    let int_tys = [Type::I8, Type::I16, Type::I32, Type::I64];
    let shift_of = |t: Type| t.bytes().trailing_zeros();

    let use_stride2 = rng.chance(1, 4);
    let use_float = rng.chance(1, 3);
    let n_reds = rng.below(4) as usize; // 0..=3 reductions
    let do_store = n_reds == 0 || rng.chance(2, 3);

    // Pick 3 input load types (if stride-2, inputs 0 and 1 are a paired stride-2 load of the same type).
    let t0 = int_tys[rng.below(4) as usize];
    let t1 = if use_stride2 { t0 } else { int_tys[rng.below(4) as usize] };
    let t2 = int_tys[rng.below(4) as usize];
    let store_ty = if use_float && rng.chance(1, 2) { Type::F32 } else { int_tys[rng.below(4) as usize] };

    struct RedSpec {
        acc_ty: Type,
        op: &'static str,
        widen_from: Option<(Type, bool)>,
    }
    let mut red_specs: Vec<RedSpec> = Vec::new();
    for _ in 0..n_reds {
        let acc_ty = int_tys[1 + rng.below(3) as usize]; // i16, i32, i64
        let op = match rng.below(6) {
            0 | 1 => "iadd",
            2 => "isub",
            3 => "smin",
            4 => "smax",
            _ => "umin",
        };
        let widen_from = if matches!(op, "iadd" | "isub") && rng.chance(2, 3) {
            let narrower: Vec<Type> = int_tys.iter().copied().filter(|t| t.bits() < acc_ty.bits()).collect();
            let ft = narrower[rng.below(narrower.len() as u64) as usize];
            Some((ft, rng.chance(1, 2)))
        } else {
            None
        };
        red_specs.push(RedSpec { acc_ty, op, widen_from });
    }

    // Track typed values available in the loop body: (ssa_name, Type).
    let mut vals: Vec<(String, Type)> = Vec::new();
    let mut body = String::new();
    let emit = |next: &mut u32, body: &mut String, rhs: String| -> String {
        *next += 1;
        let v = format!("v{}", *next);
        writeln!(body, "  {v} = {rhs}").unwrap();
        v
    };

    // Emit loads from p0 (offset 0), p1 (offset 768), p2 (offset 1536).
    if use_stride2 {
        let s = shift_of(t0) + 1;
        let sh = emit(&mut next, &mut body, format!("iconst.i64 {s}"));
        let off = emit(&mut next, &mut body, format!("ishl i, {sh}"));
        let addr = emit(&mut next, &mut body, format!("iadd p0, {off}"));
        let ev = emit(&mut next, &mut body, format!("load.{t0} notrap {addr}"));
        let od = emit(&mut next, &mut body, format!("load.{t0} notrap {addr}+{}", t0.bytes()));
        vals.push((ev, t0));
        vals.push((od, t0));
    } else {
        for (ptr, ty) in [("p0", t0), ("p1", t1)] {
            let sh = emit(&mut next, &mut body, format!("iconst.i64 {}", shift_of(ty)));
            let off = emit(&mut next, &mut body, format!("ishl i, {sh}"));
            let addr = emit(&mut next, &mut body, format!("iadd {ptr}, {off}"));
            let lv = emit(&mut next, &mut body, format!("load.{ty} notrap {addr}"));
            vals.push((lv, ty));
        }
    }
    {
        let sh = emit(&mut next, &mut body, format!("iconst.i64 {}", shift_of(t2)));
        let off = emit(&mut next, &mut body, format!("ishl i, {sh}"));
        let addr = emit(&mut next, &mut body, format!("iadd p2, {off}"));
        let lv = emit(&mut next, &mut body, format!("load.{t2} notrap {addr}"));
        vals.push((lv, t2));
    }
    if use_float {
        let sh = emit(&mut next, &mut body, "iconst.i64 2".to_string());
        let off = emit(&mut next, &mut body, format!("ishl i, {sh}"));
        let addr = emit(&mut next, &mut body, format!("iadd pf, {off}"));
        let lv = emit(&mut next, &mut body, format!("load.f32 notrap {addr}"));
        vals.push((lv, Type::F32));
    }

    // Helper to coerce any value in `vals` to a target integer or f32 type.
    let coerce = |rng: &mut Rng, next: &mut u32, body: &mut String, vals: &[(String, Type)], want: Type| -> String {
        let (v, ft) = vals[rng.below(vals.len() as u64) as usize].clone();
        if ft == want {
            return v;
        }
        if want == Type::F32 {
            // Convert integer (possibly truncated to i32) to f32.
            let iv = if ft.bits() > 32 {
                emit(next, body, format!("trunc.i32 {v}"))
            } else {
                v
            };
            let op = if rng.chance(1, 2) { "stof.f32" } else { "utof.f32" };
            emit(next, body, format!("{op} {iv}"))
        } else if ft == Type::F32 {
            let sat_op = if rng.chance(1, 2) { "ftos_sat" } else { "ftou_sat" };
            let i32v = emit(next, body, format!("{sat_op}.i32 {v}"));
            match want.bits().cmp(&32) {
                std::cmp::Ordering::Equal => i32v,
                std::cmp::Ordering::Less => emit(next, body, format!("trunc.{want} {i32v}")),
                std::cmp::Ordering::Greater => {
                    let ext = if rng.chance(1, 2) { "uext" } else { "sext" };
                    emit(next, body, format!("{ext}.{want} {i32v}"))
                }
            }
        } else if ft.bits() < want.bits() {
            let ext = if rng.chance(1, 2) { "uext" } else { "sext" };
            emit(next, body, format!("{ext}.{want} {v}"))
        } else {
            emit(next, body, format!("trunc.{want} {v}"))
        }
    };

    // Emit 3..=6 mixed-width operations.
    let n_ops = 3 + rng.below(4);
    for _ in 0..n_ops {
        let kind = rng.below(7);
        match kind {
            0 => {
                // Resize (uext / sext / trunc)
                let dst = int_tys[rng.below(4) as usize];
                let res = coerce(&mut rng, &mut next, &mut body, &vals, dst);
                vals.push((res, dst));
            }
            1 => {
                // Integer arithmetic / bitwise
                let ty = int_tys[rng.below(4) as usize];
                let a = coerce(&mut rng, &mut next, &mut body, &vals, ty);
                let b = if rng.chance(1, 3) {
                    let k = [-1i64, 1, 7, 15, 0x55][rng.below(5) as usize];
                    emit(&mut next, &mut body, format!("iconst.{ty} {k}"))
                } else {
                    coerce(&mut rng, &mut next, &mut body, &vals, ty)
                };
                let op = ["iadd", "isub", "band", "bor", "bxor", "smin", "smax"][rng.below(7) as usize];
                let res = emit(&mut next, &mut body, format!("{op} {a}, {b}"));
                vals.push((res, ty));
            }
            2 => {
                // Shift (constant or per-lane variable)
                let ty = int_tys[rng.below(4) as usize];
                let a = coerce(&mut rng, &mut next, &mut body, &vals, ty);
                let amt = if rng.chance(1, 2) {
                    let k = 1 + rng.below((ty.bits() - 1) as u64);
                    emit(&mut next, &mut body, format!("iconst.{ty} {k}"))
                } else {
                    coerce(&mut rng, &mut next, &mut body, &vals, ty)
                };
                let op = ["ishl", "ushr", "sshr"][rng.below(3) as usize];
                let res = emit(&mut next, &mut body, format!("{op} {a}, {amt}"));
                vals.push((res, ty));
            }
            3 => {
                // Compare (`icmp` or `fcmp`) + `uext` or `sext` to a target int width
                let cmp_is_f = use_float && rng.chance(1, 2);
                let cond = if cmp_is_f {
                    let a = coerce(&mut rng, &mut next, &mut body, &vals, Type::F32);
                    let b = coerce(&mut rng, &mut next, &mut body, &vals, Type::F32);
                    let cc = ["lt", "le", "gt", "ge", "eq", "ne"][rng.below(6) as usize];
                    emit(&mut next, &mut body, format!("fcmp {cc} {a}, {b}"))
                } else {
                    let ty = int_tys[rng.below(4) as usize];
                    let a = coerce(&mut rng, &mut next, &mut body, &vals, ty);
                    let b = coerce(&mut rng, &mut next, &mut body, &vals, ty);
                    let cc = INT_CC[rng.below(INT_CC.len() as u64) as usize];
                    emit(&mut next, &mut body, format!("icmp {cc} {a}, {b}"))
                };
                let dst = int_tys[1 + rng.below(3) as usize];
                let ext = if rng.chance(1, 2) { "sext" } else { "uext" };
                let res = emit(&mut next, &mut body, format!("{ext}.{dst} {cond}"));
                vals.push((res, dst));
            }
            4 => {
                // `select` driven by `icmp`/`fcmp` mask or vector integer cond
                let cond = if rng.chance(3, 4) {
                    let cty = int_tys[rng.below(4) as usize];
                    let a = coerce(&mut rng, &mut next, &mut body, &vals, cty);
                    let b = coerce(&mut rng, &mut next, &mut body, &vals, cty);
                    let cc = INT_CC[rng.below(INT_CC.len() as u64) as usize];
                    emit(&mut next, &mut body, format!("icmp {cc} {a}, {b}"))
                } else {
                    let cty = int_tys[rng.below(3) as usize];
                    coerce(&mut rng, &mut next, &mut body, &vals, cty)
                };
                let dst = if use_float && rng.chance(1, 3) { Type::F32 } else { int_tys[rng.below(4) as usize] };
                let t = coerce(&mut rng, &mut next, &mut body, &vals, dst);
                let f_v = coerce(&mut rng, &mut next, &mut body, &vals, dst);
                let res = emit(&mut next, &mut body, format!("select {cond}, {t}, {f_v}"));
                vals.push((res, dst));
            }
            5 if use_float => {
                // Float arithmetic (`fadd`, `fsub`, `fmul`)
                let a = coerce(&mut rng, &mut next, &mut body, &vals, Type::F32);
                let b = coerce(&mut rng, &mut next, &mut body, &vals, Type::F32);
                let op = ["fadd", "fsub", "fmul"][rng.below(3) as usize];
                let res = emit(&mut next, &mut body, format!("{op} {a}, {b}"));
                vals.push((res, Type::F32));
            }
            _ => {
                // `bxor(x, -1)` (triggers non-zero upper lanes in partial vectors)
                let ty = int_tys[rng.below(3) as usize];
                let a = coerce(&mut rng, &mut next, &mut body, &vals, ty);
                let m1 = emit(&mut next, &mut body, format!("iconst.{ty} -1"));
                let res = emit(&mut next, &mut body, format!("bxor {a}, {m1}"));
                vals.push((res, ty));
            }
        }
    }

    // Store result if requested.
    if do_store {
        let sv = coerce(&mut rng, &mut next, &mut body, &vals, store_ty);
        let sh = emit(&mut next, &mut body, format!("iconst.i64 {}", shift_of(store_ty)));
        let off = emit(&mut next, &mut body, format!("ishl i, {sh}"));
        let addr = emit(&mut next, &mut body, format!("iadd pd, {off}"));
        writeln!(body, "  store notrap {sv}, {addr}").unwrap();
    }

    // Update reductions.
    let mut init_decls = String::new();
    let mut init_args = vec!["z".to_string()];
    let mut hdr_params = vec!["i: i64".to_string()];
    let mut next_args = vec!["ni".to_string()];
    let mut exit_hash = String::new();
    let mut h_var = "z".to_string();

    for (idx, spec) in red_specs.iter().enumerate() {
        let RedSpec { acc_ty, op, widen_from } = *spec;
        let acc = format!("acc{idx}");
        let nacc = format!("nacc{idx}");
        let init_v = format!("init{idx}");
        writeln!(init_decls, "  {init_v} = iconst.{acc_ty} 0").unwrap();
        init_args.push(init_v);
        hdr_params.push(format!("{acc}: {acc_ty}"));
        next_args.push(nacc.clone());

        let term = if let Some((ft, signed)) = widen_from {
            let narrow = coerce(&mut rng, &mut next, &mut body, &vals, ft);
            let ext = if signed { "sext" } else { "uext" };
            emit(&mut next, &mut body, format!("{ext}.{acc_ty} {narrow}"))
        } else {
            coerce(&mut rng, &mut next, &mut body, &vals, acc_ty)
        };
        writeln!(body, "  {nacc} = {op} {acc}, {term}").unwrap();

        let ext64 = if acc_ty == Type::I64 {
            acc.clone()
        } else {
            let ev = fresh(&mut next);
            writeln!(exit_hash, "  {ev} = uext.i64 {acc}").unwrap();
            ev
        };
        let m = fresh(&mut next);
        let nh = fresh(&mut next);
        writeln!(exit_hash, "  {m} = imul {h_var}, c131").unwrap();
        writeln!(exit_hash, "  {nh} = bxor {m}, {ext64}").unwrap();
        h_var = nh;
    }

    let read_store = match store_ty {
        Type::I8 => "  sv = load.i8 pq\n  se = uext.i64 sv",
        Type::I16 => "  sv = load.i16 pq\n  se = uext.i64 sv",
        Type::I32 | Type::F32 => "  sv = load.i32 pq\n  se = uext.i64 sv",
        Type::I64 => "  se = load.i64 pq",
        _ => unreachable!(),
    };
    let store_hash_block = if do_store {
        format!(
            r#"  jump block4(z, r)
block4(j: i64, h: i64):
  go2 = icmp ult j, n
  brif go2, block5, block6
block5:
  ds = iconst.i64 {ds}
  doff = ishl j, ds
  pq = iadd pd0, doff
{read_store}
  c131 = iconst.i64 131
  h1 = imul h, c131
  h2 = bxor h1, se
  nj = iadd j, one
  jump block4(nj, h2)
block6:
  return h"#,
            ds = shift_of(store_ty),
        )
    } else {
        "  return r".to_string()
    };

    format!(
        r#"
data @buf local data align 32 zero 4096
func @kernel(i64, i64, i64, i64, i64, i64) -> i64 local{feat} {{
  noalias_args 0 1 2 3 4
block0(p0: i64, p1: i64, p2: i64, pf: i64, pd: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  c131 = iconst.i64 131
{init_decls}  jump block1({init_args})
block1({hdr_params}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
{body}  ni = iadd i, one
  jump block1({next_args})
block3:
{exit_hash}  return {h_var}
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  c768 = iconst.i64 768
  c1536 = iconst.i64 1536
  c2304 = iconst.i64 2304
  c3072 = iconst.i64 3072
  p1 = iadd base, c768
  p2 = iadd base, c1536
  pf = iadd base, c2304
  pd0 = iadd base, c3072
  z = iconst.i64 0
  one = iconst.i64 1
  c192 = iconst.i64 192
  c4 = iconst.i64 4
  jump block1(z)
block1(i: i64):
  go = icmp ult i, c192
  brif go, block2, block3
block2:
  off = imul i, c4
  a0 = iadd base, off
  a1 = iadd p1, off
  a2 = iadd p2, off
  af = iadd pf, off
  c2654435761 = iconst.i32 -1640531535
  c1013904223 = iconst.i32 1013904223
  c37 = iconst.i32 37
  iv = trunc.i32 i
  v0 = imul iv, c2654435761
  v0b = iadd v0, c1013904223
  store v0b, a0
  v1 = bxor v0b, c37
  store v1, a1
  v2 = isub v0b, iv
  store v2, a2
  c16 = iconst.i32 16
  s0 = isub iv, c16
  fv = stof.f32 s0
  c_scale = fconst.f32 0x3e800000
  fv2 = fmul fv, c_scale
  store fv2, af
  ni = iadd i, one
  jump block1(ni)
block3:
  r = call @kernel(base, p1, p2, pf, pd0, n)
{store_hash_block}
}}
"#,
        init_args = init_args.join(", "),
        hdr_params = hdr_params.join(", "),
        next_args = next_args.join(", "),
    )
}

#[test]
fn fuzz_mixed_width_loop_vectorize() {
    let mut vec_sse = 0usize;
    let mut vec_avx2 = 0usize;
    let mut vec_v256 = 0usize;
    let mut vec_arm = 0usize;
    let counts = [0i64, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33];
    for seed in 0..200u64 {
        for (label, feat, x86_64) in [
            ("sse", "", true),
            ("avx2", " target_features \"avx2\"", true),
            ("aarch64", "", false),
        ] {
            let src = gen_mixed_width_kernel(seed, feat);
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            if !changed {
                continue;
            }
            match label {
                "sse" => vec_sse += 1,
                "avx2" => {
                    vec_avx2 += 1;
                    if has_v256(&opt, "kernel") {
                        vec_v256 += 1;
                    }
                }
                "aarch64" => vec_arm += 1,
                _ => unreachable!(),
            }
            let drv = orig.decls.func_by_name("drive").unwrap();
            for &n in &counts {
                let before = run_outcome(&orig, drv, &[Val::i64(n)], 150_000);
                assert!(before.result.is_ok(), "seed {seed} {label} n={n}: {:?}", before.result);
                let after = run_outcome(&opt, drv, &[Val::i64(n)], 150_000);
                check_refines(&before, &after).unwrap_or_else(|e| {
                    panic!(
                        "seed {seed} {label} n={n}: {e}\n--- orig:\n{src}\n--- opt:\n{}",
                        opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap()
                    )
                });
            }
        }
    }
    assert!(vec_sse >= 50, "too few SSE mixed-width loops vectorized: {vec_sse}");
    assert!(vec_avx2 >= 60, "too few AVX2 mixed-width loops vectorized: {vec_avx2}");
    assert!(vec_v256 >= 30, "too few AVX2 v256 mixed-width loops vectorized: {vec_v256}");
    assert!(vec_arm >= 60, "too few AArch64 mixed-width loops vectorized: {vec_arm}");
}

fn has_load_ty(m: &Module, name: &str, want: Type) -> bool {
    let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
    f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty, .. } if ty == want))
}

#[test]
fn conditional_count_widening_mask_all_widths_and_targets() {
    let make_int_count = |feat: &str, elem_ty: &str, shift: u32, cc: &str, acc_ty: &str, form: &str, red_op: &str, init: u64| {
        let count_expr = match form {
            "uext" => format!("  w = uext.{acc_ty} c"),
            "sext" => format!("  w = sext.{acc_ty} c"),
            "sel10" => format!("  k1 = iconst.{acc_ty} 1\n  k0 = iconst.{acc_ty} 0\n  w = select c, k1, k0"),
            "sel01" => format!("  k1 = iconst.{acc_ty} 1\n  k0 = iconst.{acc_ty} 0\n  w = select c, k0, k1"),
            _ => unreachable!(),
        };
        let init_elem = match elem_ty {
            "i8" => "  v0 = trunc.i8 m\n  store v0, at",
            "i16" => "  v0 = trunc.i16 m\n  store v0, at",
            "i32" => "  v0 = trunc.i32 m\n  store v0, at",
            _ => unreachable!(),
        };
        let thresh = match elem_ty {
            "i8" => "-12",
            "i16" => "1000",
            "i32" => "-500000",
            _ => unreachable!(),
        };
        let ret_cast = if acc_ty == "i64" {
            "  return acc"
        } else {
            "  r = uext.i64 acc\n  return r"
        };
        format!(
            r#"
data @buf local data align 32 zero 2048
func @kernel(i64, i64, {elem_ty}) -> i64 local{feat} {{
  noalias_args 0
block0(p: i64, n: i64, thresh: {elem_ty}):
  z = iconst.i64 0
  init = iconst.{acc_ty} {init}
  sh = iconst.i64 {shift}
  one = iconst.i64 1
  jump block1(z, init)
block1(i: i64, acc: {acc_ty}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd p, off
  x = load.{elem_ty} notrap at
  c = icmp {cc} x, thresh
{count_expr}
  nacc = {red_op} acc, w
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
{ret_cast}
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  z = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 256
  sh = iconst.i64 {shift}
  mul = iconst.i64 1103515245
  add = iconst.i64 12345
  jump block1(z)
block1(i: i64):
  go = icmp ult i, lim
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd base, off
  p0 = imul i, mul
  m = iadd p0, add
{init_elem}
  ni = iadd i, one
  jump block1(ni)
block3:
  th = iconst.{elem_ty} {thresh}
  r = call @kernel(base, n, th)
  return r
}}
"#
        )
    };

    let cases = [
        ("i8", 0, "eq", "i16", "uext", "iadd", 7),
        ("i8", 0, "ugt", "i32", "uext", "iadd", 0xffff_fffcu64),
        ("i8", 0, "slt", "i64", "uext", "iadd", 0),
        ("i8", 0, "sge", "i64", "sext", "isub", 1000),
        ("i8", 0, "ne", "i64", "sel10", "iadd", 5),
        ("i8", 0, "eq", "i64", "sel01", "isub", 500),
        ("i16", 1, "slt", "i32", "uext", "iadd", 11),
        ("i16", 1, "sgt", "i64", "uext", "iadd", 0),
        ("i16", 1, "ule", "i64", "sel01", "iadd", 19),
        ("i32", 2, "sgt", "i64", "uext", "iadd", 0),
        ("i32", 2, "slt", "i64", "sext", "isub", 42),
        ("i32", 2, "eq", "i64", "sel10", "iadd", 99),
        ("i32", 2, "ne", "i64", "sel01", "isub", 99),
    ];
    let counts = [0i64, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 129];
    for (elem_ty, shift, cc, acc_ty, form, red_op, init) in cases {
        for (label, feat, x86_64, want_v256) in [
            ("aarch64", "", false, false),
            ("sse", "", true, false),
            ("avx2", " target_features \"avx2\"", true, true),
        ] {
            let src = make_int_count(feat, elem_ty, shift, cc, acc_ty, form, red_op, init);
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            assert!(changed, "{label} {elem_ty}->{acc_ty} {form} {red_op}: not vectorized");
            if want_v256 {
                assert!(
                    has_load_ty(&opt, "kernel", Type::V256),
                    "{label} {elem_ty}->{acc_ty} {form} {red_op}: expected full load.v256\n{}",
                    opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap()
                );
            } else {
                assert!(
                    has_load_ty(&opt, "kernel", Type::V128),
                    "{label} {elem_ty}->{acc_ty} {form} {red_op}: expected full load.v128\n{}",
                    opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap()
                );
            }
            let drv = orig.decls.func_by_name("drive").unwrap();
            for &n in &counts {
                let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
                let after = run_outcome(&opt, drv, &[Val::i64(n)], 200_000);
                check_refines(&before, &after).unwrap_or_else(|e| {
                    panic!(
                        "{label} {elem_ty}->{acc_ty} {form} {red_op} n={n}: {e}\n{}",
                        opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap()
                    )
                });
            }
        }
    }
}

#[test]
fn conditional_count_f32_and_f64_with_nans_and_signs_refines() {
    // Buffer of f32 values including +NaN, -NaN, -0.0, +0.0, -inf, +inf, negatives, positives.
    let f32_bits: [u32; 16] = [
        0x7fc0_0000, // qNaN
        0xffc0_0000, // -qNaN
        0x8000_0000, // -0.0
        0x0000_0000, // +0.0
        0xff80_0000, // -inf
        0x7f80_0000, // +inf
        (-3.5f32).to_bits(),
        (0.25f32).to_bits(),
        (1.0f32).to_bits(),
        (1.5f32).to_bits(),
        (2.0f32).to_bits(),
        (-0.001f32).to_bits(),
        0x7f80_0001, // sNaN
        (100.0f32).to_bits(),
        (-100.0f32).to_bits(),
        (1.0f32).to_bits(),
    ];
    let mut raw = String::new();
    for _ in 0..8 {
        for &b in &f32_bits {
            for byte in b.to_le_bytes() {
                raw.push_str(&format!("\\{byte:02x}"));
            }
        }
    }
    for (cc, acc_ty, form) in [
        ("gt", "i32", "uext"),
        ("gt", "i64", "uext"),
        ("ne", "i64", "uext"),
        ("le", "i64", "sel01"),
        ("eq", "i64", "sel10"),
    ] {
        let count_expr = match form {
            "uext" => format!("  w = uext.{acc_ty} c"),
            "sel10" => format!("  k1 = iconst.{acc_ty} 1\n  k0 = iconst.{acc_ty} 0\n  w = select c, k1, k0"),
            "sel01" => format!("  k1 = iconst.{acc_ty} 1\n  k0 = iconst.{acc_ty} 0\n  w = select c, k0, k1"),
            _ => unreachable!(),
        };
        let ret = if acc_ty == "i64" { "  return acc".to_string() } else { "  r = uext.i64 acc\n  return r".to_string() };
        for (label, feat, x86_64, want_v256) in [
            ("aarch64", "", false, false),
            ("sse", "", true, false),
            ("avx2", " target_features \"avx2\"", true, true),
        ] {
            let src = format!(
                r#"
data @vals local rodata align 32 = "{raw}"
func @kernel(i64, i64, f32) -> i64 local{feat} {{
  noalias_args 0
block0(p: i64, n: i64, thresh: f32):
  z = iconst.i64 0
  init = iconst.{acc_ty} 3
  sh = iconst.i64 2
  one = iconst.i64 1
  jump block1(z, init)
block1(i: i64, acc: {acc_ty}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd p, off
  x = load.f32 notrap at
  c = fcmp {cc} x, thresh
{count_expr}
  nacc = iadd acc, w
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
{ret}
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  p = symbol_addr @vals
  th = fconst.f32 0x3f800000
  r = call @kernel(p, n, th)
  return r
}}
"#
            );
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            assert!(changed, "{label} f32 {cc}->{acc_ty} {form}");
            let want_load = if want_v256 { Type::V256 } else { Type::V128 };
            assert!(has_load_ty(&opt, "kernel", want_load), "{label} f32 {cc}->{acc_ty} {form}: expected {want_load}");
            let drv = orig.decls.func_by_name("drive").unwrap();
            for n in [0i64, 1, 3, 4, 7, 8, 15, 16, 17, 33, 65, 128] {
                let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
                let after = run_outcome(&opt, drv, &[Val::i64(n)], 200_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} f32 {cc}->{acc_ty} {form} n={n}: {e}"));
            }
        }
    }

    // Narrowing f64 -> i32 with NaN values (partial_mask must zero inactive lanes).
    let f64_bits: [u64; 8] = [
        0x7ff8_0000_0000_0000, // qNaN
        0xfff8_0000_0000_0000, // -qNaN
        (-0.0f64).to_bits(),
        (0.0f64).to_bits(),
        (2.5f64).to_bits(),
        (-2.5f64).to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
    ];
    let mut raw64 = String::new();
    for _ in 0..8 {
        for &b in &f64_bits {
            for byte in b.to_le_bytes() {
                raw64.push_str(&format!("\\{byte:02x}"));
            }
        }
    }
    for (label, feat, x86_64) in [
        ("aarch64", "", false),
        ("sse", "", true),
        ("avx2", " target_features \"avx2\"", true),
    ] {
        let src = format!(
            r#"
data @vals local rodata align 32 = "{raw64}"
func @kernel(i64, i64, f64) -> i32 local{feat} {{
  noalias_args 0
block0(p: i64, n: i64, thresh: f64):
  z = iconst.i64 0
  init = iconst.i32 5
  sh = iconst.i64 3
  one = iconst.i64 1
  jump block1(z, init)
block1(i: i64, acc: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd p, off
  x = load.f64 notrap at
  c = fcmp gt x, thresh
  w = uext.i32 c
  nacc = iadd acc, w
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}}
func @drive(i64) -> i32 export {{
block0(n: i64):
  p = symbol_addr @vals
  th = fconst.f64 0x0000000000000000
  r = call @kernel(p, n, th)
  return r
}}
"#
        );
        let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
        assert!(changed, "{label} f64->i32");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 2, 3, 4, 7, 8, 9, 17, 33, 64] {
            let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
            let after = run_outcome(&opt, drv, &[Val::i64(n)], 200_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} f64->i32 n={n}: {e}"));
        }
    }
}

#[test]
fn conditional_count_large_trip_counts_never_overflow_narrow_lanes() {
    // All elements match (zero buffer compared equal to 0): trip counts > 256 and > 65536
    // immediately catch any bug that accumulates in narrow i8 or i16 lanes across iterations.
    for (elem_ty, shift, acc_ty, trip_counts) in [
        ("i8", 0u32, "i32", &[260i64, 513, 66_000][..]),
        ("i8", 0u32, "i64", &[260i64, 513, 66_000][..]),
        ("i16", 1u32, "i64", &[260i64, 66_000][..]),
    ] {
        let ret = if acc_ty == "i64" { "  return acc".to_string() } else { "  r = uext.i64 acc\n  return r".to_string() };
        for (label, feat, x86_64) in [
            ("aarch64", "", false),
            ("sse", "", true),
            ("avx2", " target_features \"avx2\"", true),
        ] {
            let src = format!(
                r#"
data @big local rodata align 32 zero 132096
func @kernel(i64, i64, {elem_ty}) -> i64 local{feat} {{
  noalias_args 0
block0(p: i64, n: i64, target: {elem_ty}):
  z = iconst.i64 0
  init = iconst.{acc_ty} 0
  sh = iconst.i64 {shift}
  one = iconst.i64 1
  jump block1(z, init)
block1(i: i64, acc: {acc_ty}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd p, off
  x = load.{elem_ty} notrap at
  c = icmp eq x, target
  w = uext.{acc_ty} c
  nacc = iadd acc, w
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
{ret}
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  p = symbol_addr @big
  t = iconst.{elem_ty} 0
  r = call @kernel(p, n, t)
  return r
}}
"#
            );
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            assert!(changed, "{label} {elem_ty}->{acc_ty} large");
            let drv = opt.decls.func_by_name("drive").unwrap();
            for &n in trip_counts {
                let after = run_outcome(&opt, drv, &[Val::i64(n)], 500_000);
                assert_eq!(
                    after.result,
                    Ok(vec![Val::i64(n)]),
                    "{label} {elem_ty}->{acc_ty} n={n}: expected exact count {n}"
                );
                if n <= 1024 {
                    let before = run_outcome(&orig, orig.decls.func_by_name("drive").unwrap(), &[Val::i64(n)], 500_000);
                    check_refines(&before, &after).unwrap();
                }
            }
        }
    }
}

#[test]
fn conditional_count_mask_combinators_masked_widening_and_fixpoint_demotion() {
    // 1. Mask combinators (`band`, `bor`, `bxor`, `bxor(_, 1)`, `select(m1, m2, 0)`, `select(m1, 1, m2)`)
    // feeding widening `uext.i64` keep full `i32` width (`load.v128` / `load.v256`).
    let comb_forms = [
        ("band", "  m = band c1, c2"),
        ("bor", "  m = bor c1, c2"),
        ("bxor", "  m = bxor c1, c2"),
        ("bnot", "  k1 = iconst.i8 1\n  m = bxor c1, k1"),
        ("sel_and", "  k0 = iconst.i8 0\n  m = select c1, c2, k0"),
        ("sel_or", "  k1 = iconst.i8 1\n  m = select c1, k1, c2"),
        ("sel_andnot", "  k0 = iconst.i8 0\n  m = select c1, k0, c2"),
        ("sel_ornot", "  k1 = iconst.i8 1\n  m = select c1, c2, k1"),
    ];
    for (name, comb) in comb_forms {
        for (label, feat, x86_64, want_v256) in [
            ("aarch64", "", false, false),
            ("sse", "", true, false),
            ("avx2", " target_features \"avx2\"", true, true),
        ] {
            let src = format!(
                r#"
data @buf local data align 32 zero 1024
func @kernel(i64, i64, i32, i32) -> i64 local{feat} {{
  noalias_args 0
block0(p: i64, n: i64, lo: i32, hi: i32):
  z = iconst.i64 0
  sh = iconst.i64 2
  one = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd p, off
  x = load.i32 notrap at
  c1 = icmp sgt x, lo
  c2 = icmp slt x, hi
{comb}
  w = uext.i64 m
  nacc = iadd acc, w
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  z = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 128
  sh = iconst.i64 2
  c37 = iconst.i32 37
  c64 = iconst.i32 64
  jump block1(z)
block1(i: i64):
  go = icmp ult i, lim
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd base, off
  iv = trunc.i32 i
  v0 = imul iv, c37
  v1 = isub v0, c64
  store v1, at
  ni = iadd i, one
  jump block1(ni)
block3:
  lo = iconst.i32 100
  hi = iconst.i32 2500
  r = call @kernel(base, n, lo, hi)
  return r
}}
"#
            );
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            assert!(changed, "{label} {name}");
            let want_load = if want_v256 { Type::V256 } else { Type::V128 };
            assert!(has_load_ty(&opt, "kernel", want_load), "{label} {name}: expected {want_load}");
            let drv = orig.decls.func_by_name("drive").unwrap();
            for n in [0i64, 1, 3, 4, 7, 8, 15, 16, 33, 65, 100] {
                let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
                let after = run_outcome(&opt, drv, &[Val::i64(n)], 200_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} {name} n={n}: {e}"));
            }
        }
    }

    // 2. Conditional masked widening (`select(mask, sext/uext.i64(x), 0)` and inverted).
    for (ext, sel_line, want_avx2_v256) in [
        ("sext", "  w = select c, e, zero", true),
        ("sext", "  w = select c, zero, e", true),
        ("uext", "  w = select c, e, zero", true),
        ("uext", "  w = select c, zero, e", true),
    ] {
        for (label, feat, x86_64, expect_v256) in [
            ("aarch64", "", false, false),
            ("sse", "", true, false),
            ("avx2", " target_features \"avx2\"", true, want_avx2_v256),
        ] {
            let src = format!(
                r#"
data @buf local data align 32 zero 1024
func @kernel(i64, i64, i32) -> i64 local{feat} {{
  noalias_args 0
block0(p: i64, n: i64, th: i32):
  z = iconst.i64 0
  sh = iconst.i64 2
  one = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd p, off
  x = load.i32 notrap at
  c = icmp sgt x, th
  e = {ext}.i64 x
  zero = iconst.i64 0
{sel_line}
  nacc = iadd acc, w
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  z = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 128
  sh = iconst.i64 2
  c_min = iconst.i32 -2147483648
  c_step = iconst.i32 50000000
  jump block1(z)
block1(i: i64):
  go = icmp ult i, lim
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd base, off
  iv = trunc.i32 i
  v0 = imul iv, c_step
  v1 = iadd v0, c_min
  store v1, at
  ni = iadd i, one
  jump block1(ni)
block3:
  th = iconst.i32 -1000000000
  r = call @kernel(base, n, th)
  return r
}}
"#
            );
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            assert!(changed, "{label} {ext} {sel_line}");
            let want_load = if expect_v256 { Type::V256 } else { Type::V128 };
            assert!(has_load_ty(&opt, "kernel", want_load), "{label} {ext} {sel_line}: expected {want_load}");
            let kf = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
            if x86_64 {
                assert!(
                    !kf.layout_insts().any(|(_, i)| matches!(
                        *kf.inst(i),
                        InstData::VBinary { op: BinaryOp::Sshr, shape: VecShape::I64x2 | VecShape::I64x4, .. }
                    )),
                    "{label} {ext} {sel_line}: x86-64 must not emit 64-bit vsshr\n{kf}"
                );
            }
            let drv = orig.decls.func_by_name("drive").unwrap();
            for n in [0i64, 1, 3, 4, 7, 8, 15, 16, 33, 65, 100] {
                let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
                let after = run_outcome(&opt, drv, &[Val::i64(n)], 200_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} {ext} {sel_line} n={n}: {e}"));
            }
        }
    }

    // 3. Fixpoint demotion: an `i8` mask count paired with an `i64` load reduction
    // demotes `Widen::ExtendMask` cleanly to fixed-VF and still refines scalar.
    for (label, feat, x86_64) in [
        ("aarch64", "", false),
        ("sse", "", true),
        ("avx2", " target_features \"avx2\"", true),
    ] {
        let src = format!(
            r#"
data @b8 local data align 32 zero 256
data @b64 local data align 32 zero 2048
func @kernel(i64, i64, i64) -> i64 local{feat} {{
  noalias_args 0 1
block0(p8: i64, p64: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  sh3 = iconst.i64 3
  th = iconst.i8 5
  jump block1(z, z, z)
block1(i: i64, cnt: i64, sum: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  a8 = iadd p8, i
  x8 = load.i8 notrap a8
  c = icmp ugt x8, th
  w = uext.i64 c
  ncnt = iadd cnt, w
  o64 = ishl i, sh3
  a64 = iadd p64, o64
  x64 = load.i64 notrap a64
  nsum = iadd sum, x64
  ni = iadd i, one
  jump block1(ni, ncnt, nsum)
block3:
  r = bxor cnt, sum
  return r
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  p8 = symbol_addr @b8
  p64 = symbol_addr @b64
  z = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 100
  sh3 = iconst.i64 3
  c13 = iconst.i64 13
  jump block1(z)
block1(i: i64):
  go = icmp ult i, lim
  brif go, block2, block3
block2:
  a8 = iadd p8, i
  v8 = trunc.i8 i
  store v8, a8
  o64 = ishl i, sh3
  a64 = iadd p64, o64
  v64 = imul i, c13
  store v64, a64
  ni = iadd i, one
  jump block1(ni)
block3:
  r = call @kernel(p8, p64, n)
  return r
}}
"#
        );
        let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
        assert!(changed, "{label} demote");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 2, 3, 4, 7, 8, 9, 17, 33, 65] {
            let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
            let after = run_outcome(&opt, drv, &[Val::i64(n)], 200_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} demote n={n}: {e}"));
        }
    }
}

#[test]
fn conditional_count_same_width_narrowing_bottom_tested_and_psadbw_shape() {
    // 1. Same-width mask counts (uext, sext, select 1/0, select 0/1; iadd and isub)
    // avoid dead `vband` when single-use and refine scalar across all widths.
    for (ty, shift, form, red_op) in [
        ("i8", 0u32, "uext", "iadd"),
        ("i16", 1, "sext", "iadd"),
        ("i32", 2, "uext", "iadd"),
        ("i32", 2, "sel10", "iadd"),
        ("i32", 2, "sel01", "isub"),
        ("i64", 3, "uext", "isub"),
        ("i64", 3, "sel01", "iadd"),
    ] {
        let expr = match form {
            "uext" if ty == "i8" => "  w = bxor c, z8".to_string(),
            "uext" => format!("  w = uext.{ty} c"),
            "sext" => format!("  w = sext.{ty} c"),
            "sel10" => format!("  k1 = iconst.{ty} 1\n  k0 = iconst.{ty} 0\n  w = select c, k1, k0"),
            "sel01" => format!("  k1 = iconst.{ty} 1\n  k0 = iconst.{ty} 0\n  w = select c, k0, k1"),
            _ => unreachable!(),
        };
        let init_elem = match ty {
            "i8" => "  v0 = trunc.i8 m\n  store v0, at",
            "i16" => "  v0 = trunc.i16 m\n  store v0, at",
            "i32" => "  v0 = trunc.i32 m\n  store v0, at",
            "i64" => "  store m, at",
            _ => unreachable!(),
        };
        let ret = if ty == "i64" { "  return acc".to_string() } else { "  r = uext.i64 acc\n  return r".to_string() };
        for (label, feat, x86_64) in [
            ("aarch64", "", false),
            ("sse", "", true),
            ("avx2", " target_features \"avx2\"", true),
        ] {
            let src = format!(
                r#"
data @buf local data align 32 zero 2048
func @kernel(i64, i64, {ty}) -> i64 local{feat} {{
  noalias_args 0
block0(p: i64, n: i64, th: {ty}):
  z = iconst.i64 0
  z8 = iconst.i8 0
  init = iconst.{ty} 13
  sh = iconst.i64 {shift}
  one = iconst.i64 1
  jump block1(z, init)
block1(i: i64, acc: {ty}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd p, off
  x = load.{ty} notrap at
  c = icmp sgt x, th
{expr}
  nacc = {red_op} acc, w
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
{ret}
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  z = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 128
  sh = iconst.i64 {shift}
  mul = iconst.i64 2654435761
  sub = iconst.i64 50
  jump block1(z)
block1(i: i64):
  go = icmp ult i, lim
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd base, off
  d = isub i, sub
  m = imul d, mul
{init_elem}
  ni = iadd i, one
  jump block1(ni)
block3:
  th = iconst.{ty} 0
  r = call @kernel(base, n, th)
  return r
}}
"#
            );
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            assert!(changed, "{label} same {ty} {form} {red_op}");
            if ty != "i8" {
                let kf = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
                assert!(
                    !kf.layout_insts().any(|(_, i)| matches!(*kf.inst(i), InstData::VBinary { op: BinaryOp::Band, .. })),
                    "{label} same {ty} {form} {red_op}: unexpected dead vband\n{kf}"
                );
            }
            let drv = orig.decls.func_by_name("drive").unwrap();
            for n in [0i64, 1, 2, 3, 4, 7, 8, 15, 16, 33, 65] {
                let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
                let after = run_outcome(&opt, drv, &[Val::i64(n)], 200_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} same {ty} {form} {red_op} n={n}: {e}"));
            }
        }
    }

    // 2. Bottom-tested loop (`slice::Iter::filter().count()` shape) for `u8 -> u64` and `i32 -> u64`,
    // plus x86-64 `u8 -> u32`/`u64` 3-step unsigned widening shape for `psadbw`/`vpsadbw`.
    for (elem_ty, shift, acc_ty) in [("i8", 0u32, "i64"), ("i8", 0, "i32"), ("i32", 2, "i64")] {
        let ret = if acc_ty == "i64" { "  return r".to_string() } else { "  e = uext.i64 r\n  return e".to_string() };
        let init_elem = if elem_ty == "i8" {
            "  v0 = trunc.i8 i\n  store v0, at"
        } else {
            "  v0 = trunc.i32 i\n  store v0, at"
        };
        for (label, feat, x86_64, want_v256) in [
            ("aarch64", "", false, false),
            ("sse", "", true, false),
            ("avx2", " target_features \"avx2\"", true, true),
        ] {
            let src = format!(
                r#"
data @buf local data align 32 zero 1024
func @kernel(i64, i64, {elem_ty}) -> i64 local{feat} {{
  noalias_args 0
block0(p: i64, n: i64, th: {elem_ty}):
  z = iconst.i64 0
  init = iconst.{acc_ty} 0
  sh = iconst.i64 {shift}
  one = iconst.i64 1
  empty = icmp eq n, z
  brif empty, block2(init), block1(z, init)
block1(i: i64, acc: {acc_ty}):
  off = ishl i, sh
  at = iadd p, off
  x = load.{elem_ty} notrap at
  c = icmp ugt x, th
  w = uext.{acc_ty} c
  nacc = iadd acc, w
  ni = iadd i, one
  done = icmp eq ni, n
  brif done, block2(nacc), block1(ni, nacc)
block2(r: {acc_ty}):
{ret}
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  z = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 140
  sh = iconst.i64 {shift}
  jump block1(z)
block1(i: i64):
  go = icmp ult i, lim
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd base, off
{init_elem}
  ni = iadd i, one
  jump block1(ni)
block3:
  th = iconst.{elem_ty} 25
  r = call @kernel(base, n, th)
  return r
}}
"#
            );
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            assert!(changed, "{label} bottom {elem_ty}->{acc_ty}");
            let kf = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
            if x86_64 && elem_ty == "i8" {
                let want_shape = if want_v256 { VecShape::I64x4 } else { VecShape::I64x2 };
                assert!(
                    kf.layout_insts().any(|(_, i)| matches!(
                        *kf.inst(i),
                        InstData::VBinary { op: BinaryOp::Ushr, shape, .. } if shape == want_shape
                    )),
                    "{label} bottom {elem_ty}->{acc_ty}: expected {want_shape:?} ushr for psadbw\n{kf}"
                );
            }
            let drv = orig.decls.func_by_name("drive").unwrap();
            for n in [0i64, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 129] {
                let before = run_outcome(&orig, drv, &[Val::i64(n)], 200_000);
                let after = run_outcome(&opt, drv, &[Val::i64(n)], 200_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} bottom {elem_ty}->{acc_ty} n={n}: {e}"));
            }
        }
    }
}

#[test]
fn x86_64_signed_widening_to_i64_avoids_64bit_sshr_and_refines() {
    // Signed i8/i16/i32 -> i64 masked sums (and plain sums) on x86-64 SSE2/AVX2
    // must widen via the branchless bias trick (no 64-bit `vsshr`, full `v256` on
    // AVX2), while AArch64 keeps `vsshr.i64x2` for `sadalp` fusion.
    for (elem_ty, shift, thresh, min_val, max_val) in [
        ("i8", 0u32, "-50", "-128", "127"),
        ("i16", 1, "-10000", "-32768", "32767"),
        ("i32", 2, "-1000000000", "-2147483648", "2147483647"),
    ] {
        let init_elem = match elem_ty {
            "i8" => "  v0 = trunc.i8 m\n  store v0, at",
            "i16" => "  v0 = trunc.i16 m\n  store v0, at",
            "i32" => "  v0 = trunc.i32 m\n  store v0, at",
            _ => unreachable!(),
        };
        for (red_op, init_acc, inverted) in [("iadd", 0i64, false), ("iadd", -9876543210i64, true), ("isub", 123456789i64, false)] {
            let sel_line = if inverted { "  w = select c, zero, e" } else { "  w = select c, e, zero" };
            for (label, feat, x86_64, want_v256) in [
                ("aarch64", "", false, false),
                ("sse", "", true, false),
                ("avx2", " target_features \"avx2\"", true, true),
            ] {
                let src = format!(
                    r#"
data @buf local data align 32 zero 2048
func @kernel(i64, i64, {elem_ty}) -> i64 local{feat} {{
  noalias_args 0
block0(p: i64, n: i64, th: {elem_ty}):
  z = iconst.i64 0
  init = iconst.i64 {init_acc}
  sh = iconst.i64 {shift}
  one = iconst.i64 1
  jump block1(z, init)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd p, off
  x = load.{elem_ty} notrap at
  c = icmp sgt x, th
  e = sext.i64 x
  zero = iconst.i64 0
{sel_line}
  nacc = {red_op} acc, w
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  z = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 300
  sh = iconst.i64 {shift}
  mul = iconst.i64 1664525
  add = iconst.i64 1013904223
  jump block1(z)
block1(i: i64):
  go = icmp ult i, lim
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd base, off
  p0 = imul i, mul
  m = iadd p0, add
{init_elem}
  ni = iadd i, one
  jump block1(ni)
block3:
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  c2 = iconst.i64 2
  c3 = iconst.i64 3
  c4 = iconst.i64 4
  o1 = ishl c1, sh
  o2 = ishl c2, sh
  o3 = ishl c3, sh
  o4 = ishl c4, sh
  a0 = iadd base, c0
  a1 = iadd base, o1
  a2 = iadd base, o2
  a3 = iadd base, o3
  a4 = iadd base, o4
  vmin = iconst.{elem_ty} {min_val}
  vmax = iconst.{elem_ty} {max_val}
  vm1 = iconst.{elem_ty} -1
  vz = iconst.{elem_ty} 0
  vp1 = iconst.{elem_ty} 1
  store vmin, a0
  store vmax, a1
  store vm1, a2
  store vz, a3
  store vp1, a4
  th = iconst.{elem_ty} {thresh}
  r = call @kernel(base, n, th)
  return r
}}
"#
                );
                let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
                assert!(changed, "{label} {elem_ty}->i64 {red_op} inv={inverted}: not vectorized");
                let want_load = if want_v256 { Type::V256 } else { Type::V128 };
                assert!(
                    has_load_ty(&opt, "kernel", want_load),
                    "{label} {elem_ty}->i64 {red_op} inv={inverted}: expected {want_load}\n{}",
                    opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap()
                );
                let kf = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
                let has_i64_sshr = kf.layout_insts().any(|(_, i)| {
                    matches!(*kf.inst(i), InstData::VBinary { op: BinaryOp::Sshr, shape: VecShape::I64x2 | VecShape::I64x4, .. })
                });
                if x86_64 {
                    assert!(!has_i64_sshr, "{label} {elem_ty}->i64: unexpected 64-bit vsshr\n{kf}");
                } else {
                    assert!(has_i64_sshr, "{label} {elem_ty}->i64: expected vsshr.i64x2 for AArch64 sadalp\n{kf}");
                }
                let drv = orig.decls.func_by_name("drive").unwrap();
                for n in (0i64..=33).chain([63, 64, 65, 128, 257]) {
                    let before = run_outcome(&orig, drv, &[Val::i64(n)], 400_000);
                    let after = run_outcome(&opt, drv, &[Val::i64(n)], 400_000);
                    check_refines(&before, &after)
                        .unwrap_or_else(|e| panic!("{label} {elem_ty}->i64 {red_op} inv={inverted} n={n}: {e}\n{kf}"));
                }
            }
        }
    }
}

#[test]
fn stride2_planar_rotation_blend_bounds_checked_refines_and_prunes_guards() {
    // Interleaved stride-2 planar rotation + linear blend with full slice bounds checks:
    //   for i in 0..half {
    //       let x0 = x[2*i]; let x1 = x[2*i + 1];
    //       let c = cos[i]; let s = sin[i];
    //       let r0 = c * x0 - s * x1;
    //       let r1 = s * x0 + c * x1;
    //       out[2*i] = alpha * r0 + beta * y[2*i];
    //       out[2*i + 1] = alpha * r1 + beta * y[2*i + 1];
    //   }
    let make = |feat: &str, noalias: &str| {
        format!(
            r#"
decl @malloc(i64) -> i64 import
decl @panic_bounds(i64, i64) import cold noreturn
func @kernel(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, f32, f32) local{feat} {{
{noalias}block0(cos_p: i64, half: i64, sin_p: i64, sin_len: i64, x_p: i64, x_len: i64, y_p: i64, y_len: i64, out_p: i64, out_len: i64, alpha: f32, beta: f32):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp ugt half, i
  brif go, block9, block10
block9:
  one = iconst.i64 1
  ni = iadd i, one
  i2 = ishl i, one
  ok_x0 = icmp ugt x_len, i2
  brif ok_x0, block2, block17
block2:
  three = iconst.i64 3
  off8 = ishl i, three
  px0 = iadd x_p, off8
  x0 = load.f32 notrap px0
  i2p1 = iadd one, i2
  ok_x1 = icmp ugt x_len, i2p1
  brif ok_x1, block3, block11
block3:
  two = iconst.i64 2
  off_odd = ishl i2p1, two
  px1 = iadd x_p, off_odd
  x1 = load.f32 notrap px1
  off4 = ishl i, two
  pc = iadd cos_p, off4
  c = load.f32 notrap pc
  ok_sin = icmp ugt sin_len, i
  brif ok_sin, block4, block12
block4:
  ps = iadd sin_p, off4
  s = load.f32 notrap ps
  t0 = fmul c, x0
  t1 = fmul s, x1
  r0 = fsub t0, t1
  t2 = fmul s, x0
  t3 = fmul c, x1
  r1 = fadd t2, t3
  ar0 = fmul alpha, r0
  ok_y0 = icmp ugt y_len, i2
  brif ok_y0, block5, block13
block5:
  py0 = iadd y_p, off8
  y0 = load.f32 notrap py0
  by0 = fmul beta, y0
  ok_o0 = icmp ugt out_len, i2
  brif ok_o0, block6, block14
block6:
  po0 = iadd out_p, off8
  res0 = fadd ar0, by0
  store notrap res0, po0
  ar1 = fmul alpha, r1
  ok_y1 = icmp ugt y_len, i2p1
  brif ok_y1, block7, block15
block7:
  py1 = iadd y_p, off_odd
  y1 = load.f32 notrap py1
  by1 = fmul beta, y1
  ok_o1 = icmp ugt out_len, i2p1
  brif ok_o1, block8, block16
block8:
  po1 = iadd out_p, off_odd
  res1 = fadd ar1, by1
  store notrap res1, po1
  jump block1(ni)
block10:
  return
block11: cold
  call @panic_bounds(i2p1, x_len)
  trap 1
block12: cold
  call @panic_bounds(i, sin_len)
  trap 1
block13: cold
  call @panic_bounds(i2, y_len)
  trap 1
block14: cold
  call @panic_bounds(i2, out_len)
  trap 1
block15: cold
  call @panic_bounds(i2p1, y_len)
  trap 1
block16: cold
  call @panic_bounds(i2p1, out_len)
  trap 1
block17: cold
  call @panic_bounds(i2, x_len)
  trap 1
}}
func @drive(i64, i64, i64, i64, i64, i64) -> i64 export {{
block0(half: i64, sin_len: i64, x_len: i64, y_len: i64, out_len: i64, alias_mode: i64):
  c1 = iconst.i64 1
  c4 = iconst.i64 4
  n_cos = umax half, c1
  n_sin = umax sin_len, c1
  n_x = umax x_len, c1
  n_y = umax y_len, c1
  n_out = umax out_len, c1
  b_cos = imul n_cos, c4
  b_sin = imul n_sin, c4
  b_x = imul n_x, c4
  b_y = imul n_y, c4
  b_out = imul n_out, c4
  cos_p = call @malloc(b_cos)
  sin_p = call @malloc(b_sin)
  x_p = call @malloc(b_x)
  y_p = call @malloc(b_y)
  out_p = call @malloc(b_out)
  z = iconst.i64 0
  two = iconst.i64 2
  jump block1(z)
block1(i: i64):
  go1 = icmp ult i, n_cos
  brif go1, block2, block3
block2:
  off = ishl i, two
  pc = iadd cos_p, off
  i32v = trunc.i32 i
  cf = stof.f32 i32v
  k0 = fconst.f32 0x3dcccccd
  v = fmul cf, k0
  store v, pc
  ni = iadd i, c1
  jump block1(ni)
block3:
  jump block4(z)
block4(j: i64):
  go2 = icmp ult j, n_sin
  brif go2, block5, block6
block5:
  off2 = ishl j, two
  ps = iadd sin_p, off2
  j32 = trunc.i32 j
  jf = stof.f32 j32
  k1 = fconst.f32 0xbe4ccccd
  sv = fmul jf, k1
  store sv, ps
  nj = iadd j, c1
  jump block4(nj)
block6:
  jump block7(z)
block7(k: i64):
  go3 = icmp ult k, n_x
  brif go3, block8, block9
block8:
  off3 = ishl k, two
  px = iadd x_p, off3
  k32 = trunc.i32 k
  kf = stof.f32 k32
  k2 = fconst.f32 0x3e800000
  xv = fmul kf, k2
  store xv, px
  nk = iadd k, c1
  jump block7(nk)
block9:
  ; Seed special IEEE-754 bit patterns (-0.0, subnormal, NaN, +inf) when buffer fits
  c8 = iconst.i64 8
  has8 = icmp uge n_x, c8
  brif has8, block10, block11
block10:
  neg_zero = iconst.i32 -2147483648
  subnorm = iconst.i32 1
  qnan = iconst.i32 2143289344
  pos_inf = iconst.i32 2139095040
  store neg_zero, x_p
  store subnorm, x_p+4
  store qnan, x_p+8
  store pos_inf, x_p+12
  jump block11
block11:
  jump block12(z)
block12(m: i64):
  go4 = icmp ult m, n_y
  brif go4, block13, block14
block13:
  off4 = ishl m, two
  py = iadd y_p, off4
  m32 = trunc.i32 m
  mf = stof.f32 m32
  k3 = fconst.f32 0xbf000000
  yv = fmul mf, k3
  store yv, py
  nm = iadd m, c1
  jump block12(nm)
block14:
  jump block15(z)
block15(q: i64):
  go5 = icmp ult q, n_out
  brif go5, block16, block17
block16:
  off5 = ishl q, two
  po = iadd out_p, off5
  seed = iconst.i32 1065353216
  store seed, po
  nq = iadd q, c1
  jump block15(nq)
block17:
  ; alias_mode: 0 = disjoint, 1 = out == x, 2 = out == x + 1 element
  c2 = iconst.i64 2
  is_m1 = icmp eq alias_mode, c1
  is_m2 = icmp eq alias_mode, c2
  x_p4 = iadd x_p, c4
  use_out1 = select is_m1, x_p, out_p
  use_out = select is_m2, x_p4, use_out1
  eff_out_len1 = select is_m1, x_len, out_len
  x_len_m1 = isub x_len, c1
  eff_out_len = select is_m2, x_len_m1, eff_out_len1
  alpha = fconst.f32 0x3f333333
  beta = fconst.f32 0x3e99999a
  call @kernel(cos_p, half, sin_p, sin_len, x_p, x_len, y_p, y_len, use_out, eff_out_len, alpha, beta)
  jump block18(z, z)
block18(r: i64, hash: i64):
  go6 = icmp ult r, eff_out_len
  brif go6, block19, block20
block19:
  off6 = ishl r, two
  pr = iadd use_out, off6
  bits = load.i32 pr
  b64 = uext.i64 bits
  prime = iconst.i64 1315423911
  h1 = imul hash, prime
  h2 = bxor h1, b64
  nr = iadd r, c1
  jump block18(nr, h2)
block20:
  return hash
}}
"#
        )
    };

    for (label, x86_64, feat, expect_v256, noalias) in [
        ("aarch64", false, "", false, "  noalias_args 0 2 4 6 8\n"),
        ("x86_64-sse2", true, "", false, "  noalias_args 0 2 4 6 8\n"),
        ("x86_64-avx2", true, " target_features \"avx2\"", true, "  noalias_args 0 2 4 6 8\n"),
        ("aarch64-aliasing", false, "", false, ""),
    ] {
        let src = make(feat, noalias);
        let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
        assert!(changed, "{label}: rotation_blend should vectorize");
        assert_eq!(has_v256(&opt, "kernel"), expect_v256, "{label}: unexpected v256 state");
        let kf = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        let has_shuffle = kf.layout_insts().any(|(_, i)| matches!(*kf.inst(i), InstData::Shuffle { .. }));
        assert!(has_shuffle, "{label}: expected deinterleave/interleave shuffles\n{kf}");

        // Verify dominated `2*i < len` guards were pruned (only 4 range guards: x, sin, y, out).
        // Each `SideGuard::Range` emits `x0 < len` and `span < len - x0`, so 4 guards produce
        // at most 12 icmps in the guard block (7 unpruned guards would produce >= 21).
        let guard_blk = kf.layout[1];
        let guard_icmps = kf
            .block_insts(guard_blk)
            .iter()
            .filter(|&&i| matches!(*kf.inst(i), InstData::Icmp { .. }))
            .count();
        let max_guard_icmps = if noalias.is_empty() { 22 } else { 14 };
        assert!(
            guard_icmps <= max_guard_icmps,
            "{label}: expected dominated 2*i guards to be pruned (got {guard_icmps} icmps in guard)\n{kf}"
        );

        let drv = orig.decls.func_by_name("drive").unwrap();
        // Exact bit-for-bit IEEE-754 parity across edge lengths (including odd/small/large).
        for &half in &[0i64, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
            let n2 = 2 * half;
            let args = [Val::i64(half), Val::i64(half), Val::i64(n2), Val::i64(n2), Val::i64(n2), Val::i64(0)];
            let before = run_outcome(&orig, drv, &args, 500_000);
            assert!(before.result.is_ok(), "{label} half={half}: {:?}", before.result);
            let after = run_outcome(&opt, drv, &args, 500_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} half={half}: {e}\n{kf}"));
        }

        // Out-of-bounds panic parity (odd lengths and short slices for x, y, out, sin).
        for &(half, sl, xl, yl, ol) in &[
            (5i64, 5, 9, 10, 10),
            (5, 5, 10, 9, 10),
            (5, 5, 10, 10, 9),
            (5, 4, 10, 10, 10),
            (9, 9, 17, 18, 18),
            (9, 9, 18, 18, 17),
            (1, 1, 1, 2, 2),
            (8, 8, 0, 16, 16),
        ] {
            let args = [Val::i64(half), Val::i64(sl), Val::i64(xl), Val::i64(yl), Val::i64(ol), Val::i64(0)];
            let before = run_outcome(&orig, drv, &args, 500_000);
            let after = run_outcome(&opt, drv, &args, 500_000);
            check_refines(&before, &after)
                .unwrap_or_else(|e| panic!("{label} oob=({half},{sl},{xl},{yl},{ol}): {e}\n{kf}"));
        }

        // Runtime aliasing parity when `noalias_args` is absent (`out == x` and `out == x + 1`).
        if noalias.is_empty() {
            for &mode in &[1i64, 2] {
                for &half in &[0i64, 1, 4, 8, 9, 16, 17] {
                    let n2 = 2 * half + 2;
                    let args = [Val::i64(half), Val::i64(half), Val::i64(n2), Val::i64(n2), Val::i64(n2), Val::i64(mode)];
                    let before = run_outcome(&orig, drv, &args, 500_000);
                    assert!(before.result.is_ok(), "{label} mode={mode} half={half}: {:?}", before.result);
                    let after = run_outcome(&opt, drv, &args, 500_000);
                    check_refines(&before, &after)
                        .unwrap_or_else(|e| panic!("{label} mode={mode} half={half}: {e}\n{kf}"));
                }
            }
        }
    }
}

#[test]
fn stride2_interleaved_stores_types_inplace_and_hazards() {
    // 1. Complex multiply in-place on f64 (reversed store order: odd before even) + i32 + mixed-width i32->i16/i8.
    let inplace_f64 = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, f64, f64) local {
  noalias_args 0
block0(buf: i64, n: i64, cr: f64, ci: f64):
  z = iconst.i64 0
  one = iconst.i64 1
  four = iconst.i64 4
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, four
  p = iadd buf, off
  re = load.f64 notrap p
  im = load.f64 notrap p+8
  t0 = fmul re, cr
  t1 = fmul im, ci
  nre = fsub t0, t1
  t2 = fmul re, ci
  t3 = fmul im, cr
  nim = fadd t2, t3
  ; Write odd before even to exercise reversed store ordering
  store notrap nim, p+8
  store notrap nre, p
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  c1 = iconst.i64 1
  c16 = iconst.i64 16
  bytes = imul n, c16
  safe = umax bytes, c1
  buf = call @malloc(safe)
  z = iconst.i64 0
  two = iconst.i64 2
  three = iconst.i64 3
  n2 = imul n, two
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n2
  brif go, block2, block3
block2:
  off = ishl i, three
  p = iadd buf, off
  v = stof.f64 i
  k = fconst.f64 0x3fd0000000000000
  f = fmul v, k
  store f, p
  ni = iadd i, c1
  jump block1(ni)
block3:
  cr = fconst.f64 0x3fe3333333333333
  ci = fconst.f64 0x3fe999999999999a
  call @kernel(buf, n, cr, ci)
  jump block4(z, z)
block4(j: i64, h: i64):
  go2 = icmp ult j, n2
  brif go2, block5, block6
block5:
  off2 = ishl j, three
  p2 = iadd buf, off2
  bits = load.i64 p2
  prime = iconst.i64 131
  h1 = imul h, prime
  h2 = bxor h1, bits
  nj = iadd j, c1
  jump block4(nj, h2)
block6:
  return h
}
"#;
    for x86_64 in [false, true] {
        let (orig, opt, changed) = run_loop_vec_for_target(inplace_f64, x86_64, OptLevel::O3);
        assert!(changed, "in-place f64 stride-2 complex scale should vectorize (x86_64={x86_64})");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for &n in &[0i64, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17] {
            let before = run_outcome(&orig, drv, &[Val::i64(n)], 300_000);
            assert!(before.result.is_ok(), "f64 n={n}: {:?}", before.result);
            check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 300_000)).unwrap();
        }
    }

    // 2. Mixed-width i32 -> i8 stride-2 store (`store_bits = 64 <= 128` on v128, `128` on AVX2 v256).
    let mixed_i32_to_i8 = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64) local target_features "avx2" {
  noalias_args 0 1
block0(src: i64, dst: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off8 = ishl i, three
  ps = iadd src, off8
  a = load.i32 notrap ps
  b = load.i32 notrap ps+4
  s = iadd a, b
  d = isub a, b
  sb = trunc.i8 s
  db = trunc.i8 d
  off2 = ishl i, one
  pd = iadd dst, off2
  store notrap sb, pd
  store notrap db, pd+1
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  c1 = iconst.i64 1
  c2 = iconst.i64 2
  c8 = iconst.i64 8
  sb = imul n, c8
  db = imul n, c2
  safe_s = umax sb, c1
  safe_d = umax db, c1
  src = call @malloc(safe_s)
  dst = call @malloc(safe_d)
  z = iconst.i64 0
  n2 = imul n, c2
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n2
  brif go, block2, block3
block2:
  off = ishl i, c2
  p = iadd src, off
  v = trunc.i32 i
  c17 = iconst.i32 17
  m = imul v, c17
  store m, p
  ni = iadd i, c1
  jump block1(ni)
block3:
  call @kernel(src, dst, n)
  jump block4(z, z)
block4(j: i64, h: i64):
  go2 = icmp ult j, n2
  brif go2, block5, block6
block5:
  p2 = iadd dst, j
  b = load.i8 p2
  b64 = uext.i64 b
  c31 = iconst.i64 31
  h1 = imul h, c31
  h2 = iadd h1, b64
  nj = iadd j, c1
  jump block4(nj, h2)
block6:
  return h
}
"#;
    for x86_64 in [false, true] {
        let (orig, opt, changed) = run_loop_vec_for_target(mixed_i32_to_i8, x86_64, OptLevel::O3);
        assert!(changed, "mixed-width i32->i8 stride-2 store should vectorize (x86_64={x86_64})");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for &n in &[0i64, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 33] {
            let before = run_outcome(&orig, drv, &[Val::i64(n)], 300_000);
            assert!(before.result.is_ok(), "i32->i8 n={n}: {:?}", before.result);
            check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 300_000)).unwrap();
        }
    }

    // 3. Interleaved in-place (even load -> even store -> odd load -> odd store) is sound and vectorizes.
    let interleaved_inplace = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64) local {
  noalias_args 0
block0(buf: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  k1 = iconst.i32 5
  k2 = iconst.i32 3
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, three
  p = iadd buf, off
  e = load.i32 notrap p
  ne = iadd e, k1
  store notrap ne, p
  o = load.i32 notrap p+4
  no = imul o, k2
  store notrap no, p+4
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  c1 = iconst.i64 1
  c2 = iconst.i64 2
  c8 = iconst.i64 8
  bytes = imul n, c8
  safe = umax bytes, c1
  buf = call @malloc(safe)
  z = iconst.i64 0
  n2 = imul n, c2
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n2
  brif go, block2, block3
block2:
  off = ishl i, c2
  p = iadd buf, off
  v = trunc.i32 i
  store v, p
  ni = iadd i, c1
  jump block1(ni)
block3:
  call @kernel(buf, n)
  jump block4(z, z)
block4(j: i64, h: i64):
  go2 = icmp ult j, n2
  brif go2, block5, block6
block5:
  off2 = ishl j, c2
  p2 = iadd buf, off2
  v2 = load.i32 p2
  e2 = uext.i64 v2
  c37 = iconst.i64 37
  h1 = imul h, c37
  h2 = bxor h1, e2
  nj = iadd j, c1
  jump block4(nj, h2)
block6:
  return h
}
"#;
    let (orig, opt, changed) = run_loop_vec_for_target(interleaved_inplace, false, OptLevel::O3);
    assert!(changed, "interleaved in-place even-before-odd should vectorize");
    let drv = orig.decls.func_by_name("drive").unwrap();
    for &n in &[0i64, 1, 3, 4, 5, 8, 9, 16, 17] {
        let before = run_outcome(&orig, drv, &[Val::i64(n)], 300_000);
        check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 300_000)).unwrap();
    }

    // 4. Hazards that MUST be refused:
    // 4a. Unpaired stride-2 store (writes only even lanes).
    let unpaired_store = r#"
func @kernel(i64, i64, i64) local {
  noalias_args 0 1
block0(src: i64, dst: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  three = iconst.i64 3
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off4 = ishl i, two
  ps = iadd src, off4
  v = load.f32 notrap ps
  off8 = ishl i, three
  pd = iadd dst, off8
  store notrap v, pd
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
"#;
    assert!(!run_loop_vec_for_target(unpaired_store, false, OptLevel::O3).2, "unpaired stride-2 store must stay scalar");

    // 4b. Duplicate stride-2 store at the same even offset.
    let dup_store = r#"
func @kernel(i64, i64, i64) local {
  noalias_args 0 1
block0(src: i64, dst: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off8 = ishl i, three
  ps = iadd src, off8
  a = load.i32 notrap ps
  b = load.i32 notrap ps+4
  pd = iadd dst, off8
  store notrap a, pd
  store notrap b, pd
  store notrap b, pd+4
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
"#;
    assert!(!run_loop_vec_for_target(dup_store, false, OptLevel::O3).2, "duplicate stride-2 store must stay scalar");

    // 4c. Same-lane read-after-write hazard (reloads even lane after writing it).
    let raw_hazard = r#"
func @kernel(i64, i64) local {
  noalias_args 0
block0(buf: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  k = iconst.i32 7
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off8 = ishl i, three
  p = iadd buf, off8
  e0 = load.i32 notrap p
  e1 = iadd e0, k
  store notrap e1, p
  e_after = load.i32 notrap p
  o0 = load.i32 notrap p+4
  o1 = iadd e_after, o0
  store notrap o1, p+4
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
"#;
    assert!(
        !run_loop_vec_for_target(raw_hazard, false, OptLevel::O3).2,
        "same-lane read-after-write stride-2 hazard must stay scalar"
    );
}

#[test]
fn guard_prune_wrap_after_wide_loop_u16() {
    // Regression test: when `uf >= WIDE_UF`, the vector loop emits a second
    // (tail) guard site after `K1` wide-loop iterations. If a pruned range
    // guard `4*i + ci <u l` and its dominator `4*i + cj <u l` lie in different
    // stride-aligned buckets (`ci >> lg != cj >> lg`), `4*i + cj` can wrap to
    // 0 at the end of the wide loop while `4*i + ci` is still `0xFFFF`,
    // inverting `xi <=u xj` at the tail guard.
    let template = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i16, i16) -> i32 local{FEAT} {
block0(src: i64, n: i16, l: i16):
  z16 = iconst.i16 0
  z32 = iconst.i32 0
  jump block1(z16, src, z32)
block1(i: i16, p: i64, acc: i32):
  go = icmp ult i, n
  brif go, block2, block4
block2:
  two = iconst.i16 2
  ci = iconst.i16 {CI}
  cj = iconst.i16 {CJ}
  m = ishl i, two
  xi = iadd m, ci
  oki = icmp ult xi, l
  brif oki, block3, block5
block3:
  xj = iadd m, cj
  okj = icmp ult xj, l
  brif okj, block6, block5
block6:
  v = load.i32 notrap p
  acc1 = iadd acc, v
  c4 = iconst.i64 4
  p1 = iadd p, c4
  one = iconst.i16 1
  i1 = iadd i, one
  jump block1(i1, p1, acc1)
block4:
  return acc
block5:
  bad = iconst.i32 -7
  return bad
}
func @drive(i64, i64) -> i32 export {
block0(n64: i64, l64: i64):
  cnt = iconst.i64 17000
  bytes = iconst.i64 68000
  buf = call @malloc(bytes)
  z = iconst.i64 0
  c1 = iconst.i64 1
  c2 = iconst.i64 2
  one = iconst.i32 1
  jump block1(z)
block1(j: i64):
  go = icmp ult j, cnt
  brif go, block2, block3
block2:
  off = ishl j, c2
  pj = iadd buf, off
  store one, pj
  nj = iadd j, c1
  jump block1(nj)
block3:
  n = trunc.i16 n64
  l = trunc.i16 l64
  r = call @kernel(buf, n, l)
  return r
}
"#;

    for (ci, cj) in [(127i64, 128i64), (63, 64), (3, 4), (0, 1)] {
        for (label, x86_64, feat) in [
            ("aarch64", false, ""),
            ("x86_64-sse2", true, ""),
            ("x86_64-avx2", true, " target_features \"avx2\""),
        ] {
            let src = template
                .replace("{CI}", &ci.to_string())
                .replace("{CJ}", &cj.to_string())
                .replace("{FEAT}", feat);
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
            assert!(changed, "{label} ci={ci} cj={cj}: expected vectorization");
            let drv = orig.decls.func_by_name("drive").unwrap();
            let wrap_i = (65536 - cj) / 4;
            let (ns, ls): (Vec<i64>, &[i64]) = if ci == 127 && cj == 128 {
                let mut ns: Vec<i64> = (16356..=16391).collect();
                ns.extend([0, 1, 5, 16, 17, wrap_i - 1, wrap_i - 16]);
                (ns, &[0xFFFF, 65532])
            } else {
                (
                    vec![0, 1, 16, 17, wrap_i - 1, wrap_i, wrap_i + 1, wrap_i + 4, wrap_i + 15, wrap_i + 16, wrap_i + 17],
                    &[0xFFFF, 65534],
                )
            };
            for n in ns {
                for &l in ls {
                    let args = [Val::i64(n), Val::i64(l)];
                    let before = run_outcome(&orig, drv, &args, 50_000_000);
                    let after = run_outcome(&opt, drv, &args, 50_000_000);
                    check_refines(&before, &after)
                        .unwrap_or_else(|e| panic!("{label} ci={ci} cj={cj} n={n} l={l}: {e}"));
                }
            }
        }
    }
}

#[test]
fn wave28_trunc_narrow_iv_uf_clamp_128_and_mask_fold() {
    // 1. Narrow-IV `trunc.i8(i64_iv) * 3 ^ x` must stay at full 8-bit SIMD width
    //    (`i8x32` on AVX2, `i8x16` on AArch64/SSE2/Wasm32) instead of 4-lane `i64x4`!
    let trunc_fill = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i8) local target_features "avx2" {
  noalias_args 0
block0(dst: i64, n: i64, x: i8):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i8 3
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  ti = trunc.i8 i
  m = imul ti, three
  v = bxor m, x
  p = iadd dst, i
  store notrap v, p
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i64, i8) -> i64 export {
block0(n: i64, x: i8):
  c1 = iconst.i64 1
  safe = umax n, c1
  dst = call @malloc(safe)
  call @kernel(dst, n, x)
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p = iadd dst, i
  b = load.i8 p
  b64 = uext.i64 b
  c31 = iconst.i64 31
  a1 = imul acc, c31
  a2 = iadd a1, b64
  ni = iadd i, c1
  jump block1(ni, a2)
block3:
  return acc
}
"#;
    for (label, x86_64, feat, expect_tok) in [
        ("avx2", true, " target_features \"avx2\"", "vbxor.i8x32"),
        ("aarch64", false, "", "vbxor.i8x16"),
    ] {
        let src = trunc_fill.replace(" target_features \"avx2\"", feat);
        let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
        assert!(changed, "{label}: trunc narrow-IV fill must vectorize");
        let kf = format!("{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
        assert!(kf.contains(expect_tok), "{label}: expected full-width {expect_tok}, got:\n{kf}");
        assert!(!kf.contains("viadd.i64x4"), "{label}: must NOT widen to i64x4:\n{kf}");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for &n in &[0i64, 1, 15, 16, 17, 31, 32, 33, 128, 300] {
            let args = [Val::i64(n), Val::i8(0x5a)];
            let before = run_outcome(&orig, drv, &args, 500_000);
            let after = run_outcome(&opt, drv, &args, 500_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} n={n}: {e}"));
        }
    }

    // 2. Astra 6 P0 regression (Lean W28 T17): `Trunc`-derived address on Wasm32 (`ptr_32`)
    //    MUST NOT vectorize because scalar `trunc32(i64_iv)` wraps modulo 2^32 while `v128.load` traps.
    let wasm_trunc_addr = r#"
func @kernel(i64, i32) -> i32 export {
block0(start: i64, n: i32):
  z = iconst.i32 0
  one32 = iconst.i32 1
  one64 = iconst.i64 1
  jump block1(z, start, z)
block1(i: i32, p64: i64, acc: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p32 = trunc.i32 p64
  b = load.i8 notrap p32
  b32 = uext.i32 b
  acc2 = iadd acc, b32
  ni = iadd i, one32
  np = iadd p64, one64
  jump block1(ni, np, acc2)
block3:
  return acc
}
"#;
    let mut mw = parse_module(wasm_trunc_addr).unwrap();
    mw.decls.ptr_32 = true;
    mw.decls.wasm_features = forge_ir::WasmFeatures::SIMD128;
    for b in mw.bodies.iter_mut().flatten() {
        b.ptr_32 = true;
    }
    let kfid = mw.decls.func_by_name("kernel").unwrap();
    let cxw = PassCtx { decls: &mw.decls, level: OptLevel::O3, attrs: None };
    let kf = mw.bodies[kfid.index()].as_mut().unwrap();
    let changed_w = crate::vectorize::run(kf, &cxw);
    assert!(!changed_w, "Wasm32 trunc32(i64_iv) address must be rejected (Astra 6 P0 / Lean T17)");

    // 3. Wave 28.2b + 28.2c: 128-bit `const_t = 16` `uf` clamping (2 -> 1) + `Mask(8) * 32` / `Mask(8) << 5`
    //    folding to single `VBinary::Band(mask, 32)` (Rust std `eq_ignore_ascii_inner` shape!)
    //    across x86-64, AArch64, and Wasm32 SIMD128.
    let eq_ascii_inner = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64) -> i8 local target_features "avx2" {
  noalias_args 0 1
block0(a: i64, b: i64):
  z = iconst.i64 0
  one64 = iconst.i64 1
  c16 = iconst.i64 16
  one8 = iconst.i8 1
  c65 = iconst.i8 65
  c25 = iconst.i8 25
  c32 = iconst.i8 32
  c5 = iconst.i8 5
  jump block1(z, one8)
block1(i: i64, ok: i8):
  go = icmp ult i, c16
  brif go, block2, block3
block2:
  pa = iadd a, i
  xa = load.i8 notrap pa
  da = isub xa, c65
  ua = icmp ule da, c25
  ma = imul ua, c32
  la = bor xa, ma
  pb = iadd b, i
  xb = load.i8 notrap pb
  db = isub xb, c65
  ub = icmp ule db, c25
  mb = ishl ub, c5
  lb = bor xb, mb
  eq = icmp eq la, lb
  ok2 = band ok, eq
  ni = iadd i, one64
  jump block1(ni, ok2)
block3:
  return ok
}
func @drive(i8, i8) -> i8 export {
block0(ca: i8, cb: i8):
  c16 = iconst.i64 16
  a = call @malloc(c16)
  b = call @malloc(c16)
  z = iconst.i64 0
  c1 = iconst.i64 1
  jump block1(z)
block1(i: i64):
  go = icmp ult i, c16
  brif go, block2, block3
block2:
  pa = iadd a, i
  pb = iadd b, i
  ti = trunc.i8 i
  va = iadd ca, ti
  vb = iadd cb, ti
  store va, pa
  store vb, pb
  ni = iadd i, c1
  jump block1(ni)
block3:
  r = call @kernel(a, b)
  return r
}
"#;
    for (label, x86_64, feat) in [("avx2-128", true, " target_features \"avx2\""), ("aarch64", false, "")] {
        let src = eq_ascii_inner.replace(" target_features \"avx2\"", feat);
        let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
        assert!(changed, "{label}: 16-byte eq_ignore_ascii_inner must vectorize via uf clamp 2->1");
        let kf = format!("{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
        assert!(kf.contains("vband.i8x16"), "{label}: expected folded vband.i8x16:\n{kf}");
        assert!(!kf.contains("vimul.i8x16"), "{label}: mask*32 must fold to vband:\n{kf}");
        assert!(!kf.contains("vishl.i8x16"), "{label}: mask<<5 must fold to vband:\n{kf}");
        // Verify guard uses 16 (uf=1), NOT 32 (uf=2 which would make the vector loop dead!).
        assert!(!kf.contains("iconst.i64 32"), "{label}: uf must clamp from 2 to 1 for const_t=16:\n{kf}");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for (ca, cb) in [(b'A', b'a'), (b'A', b'A'), (b'K', b'k'), (b'A', b'b'), (b'@', b'`'), (0x41, 0x62)] {
            let args = [Val::i8(ca as i8), Val::i8(cb as i8)];
            let before = run_outcome(&orig, drv, &args, 500_000);
            let after = run_outcome(&opt, drv, &args, 500_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} ca={ca} cb={cb}: {e}"));
        }
    }

    // Also verify Wasm32 SIMD128 legality accepts `to_ascii_lowercase` with 16-byte uf clamp + `mask * 32 -> vband`!
    let wasm_mask_store = r#"
ptr32
wasm_simd
func @kernel(i32, i32) export {
  noalias_args 0 1
block0(src: i32, dst: i32):
  z = iconst.i32 0
  one32 = iconst.i32 1
  c16 = iconst.i32 16
  c65 = iconst.i8 65
  c25 = iconst.i8 25
  c32 = iconst.i8 32
  jump block1(z)
block1(i: i32):
  go = icmp ult i, c16
  brif go, block2, block3
block2:
  ps = iadd src, i
  x = load.i8 notrap ps
  d = isub x, c65
  u = icmp ule d, c25
  m = imul u, c32
  lo = bor x, m
  pd = iadd dst, i
  store notrap lo, pd
  ni = iadd i, one32
  jump block1(ni)
block3:
  return
}
"#;
    // Helper: turn the emitted vector entry guard (`brif guard, vec_ph, scalar`) into
    // `return guard` so we can execute the EXACT emitted guard arithmetic on Wasm32
    // boundary addresses (`0xffff_fff8`, `0xffff_ffef`, `0xffff_fff0`, etc.) in `forge_interp`.
    let eval_wasm_guard = |m: &Module, fid: FuncId, src: u32, dst: u32| -> i8 {
        let mut probe = m.clone();
        probe.decls.funcs[fid.index()].sig.returns.clear();
        probe.decls.funcs[fid.index()].sig.returns.push(AbiParam::new(Type::I8));
        let f = probe.bodies[fid.index()].as_mut().unwrap();
        f.sig.returns.clear();
        f.sig.returns.push(AbiParam::new(Type::I8));
        let mut cur = f.entry_block().expect("entry block");
        let guard_blk = loop {
            let t = f.terminator(cur).expect("block terminator");
            match *f.inst(t) {
                InstData::Jump { ref dest } => cur = dest.block,
                InstData::Brif { .. } => break cur,
                ref other => panic!("unexpected terminator while locating guard block: {other:?}"),
            }
        };
        let t = f.terminator(guard_blk).unwrap();
        let InstData::Brif { cond, .. } = *f.inst(t) else { unreachable!() };
        let args = f.make_list(&[cond]);
        *f.inst_mut(t) = InstData::Return { args };
        let out = run_outcome(&probe, fid, &[Val::i32(src as i32), Val::i32(dst as i32)], 10_000);
        match out.result {
            Ok(vals) if vals.len() == 1 => vals[0].as_i128() as i8,
            other => panic!("guard evaluation failed for src={src:#x} dst={dst:#x}: {other:?}"),
        }
    };

    let mut mw3 = parse_module(wasm_mask_store).unwrap();
    let kf3 = mw3.decls.func_by_name("kernel").unwrap();
    let cxw3 = PassCtx { decls: &mw3.decls, level: OptLevel::O3, attrs: None };
    assert!(
        crate::vectorize::run(mw3.bodies[kf3.index()].as_mut().unwrap(), &cxw3),
        "Wasm32 SIMD128 must vectorize 16-byte to_ascii_lowercase via uf clamp + mask*32 -> vband"
    );
    let txt_w3 = format!("{}", mw3.body(kf3).unwrap());
    assert!(txt_w3.contains("vband.i8x16") && !txt_w3.contains("vimul.i8x16"), "{txt_w3}");
    // Astra 6 P0-1 regression: Wasm32 widened accesses MUST emit per-access MAX_PTR
    // non-wrapping footprint guards even with `noalias_args` (src=0xfffffff8 must fall back to scalar).
    assert_eq!(eval_wasm_guard(&mw3, kf3, 0xffff_fff8, 0x100), 0, "src=0xfffffff8 must reject SIMD");
    assert_eq!(eval_wasm_guard(&mw3, kf3, 0x100, 0xffff_fff8), 0, "dst=0xfffffff8 must reject SIMD");
    assert_eq!(eval_wasm_guard(&mw3, kf3, 0xffff_fff0, 0x200), 0, "src=0xfffffff0+16 wraps -> reject");
    assert_eq!(eval_wasm_guard(&mw3, kf3, 0xffff_ffef, 0x200), 1, "src=0xffffffef+16 fits -> accept");
    assert_eq!(eval_wasm_guard(&mw3, kf3, 0x100, 0x200), 1, "in-bounds nonwrap -> accept");

    // Astra 6 P0-2 regression: overlapping Wasm32 `dst[i] = src[i] ^ 1` (without `noalias_args`)
    // where `src = 0xffffffef, dst = 0xfffffff0, n = 16` (`dst + 16` wraps to 0) MUST reject the
    // wrapping endpoint via `MAX_PTR - lo >=u len` BEFORE testing `s1 <=u a0 || a1 <=u s0`!
    let wasm_overlap_wrap = r#"
ptr32
wasm_simd
func @kernel(i32, i32) export {
block0(src: i32, dst: i32):
  z = iconst.i32 0
  one32 = iconst.i32 1
  c16 = iconst.i32 16
  one8 = iconst.i8 1
  jump block1(z)
block1(i: i32):
  go = icmp ult i, c16
  brif go, block2, block3
block2:
  ps = iadd src, i
  x = load.i8 ps
  y = bxor x, one8
  pd = iadd dst, i
  store y, pd
  ni = iadd i, one32
  jump block1(ni)
block3:
  return
}
"#;
    let mut mw4 = parse_module(wasm_overlap_wrap).unwrap();
    let kf4 = mw4.decls.func_by_name("kernel").unwrap();
    let cxw4 = PassCtx { decls: &mw4.decls, level: OptLevel::O3, attrs: None };
    assert!(crate::vectorize::run(mw4.bodies[kf4.index()].as_mut().unwrap(), &cxw4));
    assert_eq!(
        eval_wasm_guard(&mw4, kf4, 0xffff_ffef, 0xffff_fff0),
        0,
        "Astra 6 P0-2: src=0xffffffef dst=0xfffffff0 (dst+16 wraps to 0) must reject SIMD"
    );
    assert_eq!(eval_wasm_guard(&mw4, kf4, 0x100, 0x108), 0, "overlapping ranges must reject SIMD");
    assert_eq!(eval_wasm_guard(&mw4, kf4, 0x108, 0x100), 0, "reverse overlapping must reject SIMD");
    assert_eq!(eval_wasm_guard(&mw4, kf4, 0x100, 0x110), 1, "disjoint nonwrap must accept SIMD");

    // Also verify grouped 128-bit `const_t = 2` (`g = 2, w = 32, vf = 2, uf = 2 -> 1`) clamps & guards nonwrap!
    let wasm_grouped_128 = r#"
ptr32
wasm_simd
func @kernel(i32, i32) export {
block0(src: i32, dst: i32):
  z = iconst.i32 0
  one32 = iconst.i32 1
  c2 = iconst.i32 2
  sh3 = iconst.i32 3
  k1 = iconst.i32 5
  jump block1(z)
block1(i: i32):
  go = icmp ult i, c2
  brif go, block2, block3
block2:
  off = ishl i, sh3
  ps = iadd src, off
  a0 = load.i32 ps
  a1 = load.i32 ps+4
  b0 = iadd a0, k1
  b1 = iadd a1, k1
  pd = iadd dst, off
  store b0, pd
  store b1, pd+4
  ni = iadd i, one32
  jump block1(ni)
block3:
  return
}
"#;
    let mut mw5 = parse_module(wasm_grouped_128).unwrap();
    let kf5 = mw5.decls.func_by_name("kernel").unwrap();
    let cxw5 = PassCtx { decls: &mw5.decls, level: OptLevel::O3, attrs: None };
    assert!(
        crate::vectorize::run(mw5.bodies[kf5.index()].as_mut().unwrap(), &cxw5),
        "grouped 128-bit const_t=2 must clamp uf 2->1 and vectorize"
    );
    let txt_w5 = format!("{}", mw5.body(kf5).unwrap());
    assert!(
        txt_w5.contains("viadd.i32x4") && txt_w5.matches("load.v128").count() == 1,
        "grouped 128-bit const_t=2 must clamp uf 2->1 (single load.v128) and emit viadd.i32x4:\n{txt_w5}"
    );
    assert_eq!(eval_wasm_guard(&mw5, kf5, 0xffff_fff0, 0x100), 0, "grouped wrapping src must reject");
    assert_eq!(eval_wasm_guard(&mw5, kf5, 0x100, 0x104), 0, "grouped overlapping must reject");
    assert_eq!(eval_wasm_guard(&mw5, kf5, 0x100, 0x110), 1, "grouped disjoint nonwrap must accept");

    // Astra 6 P0 regression: Wasm32 in-place loops whose address depends on a trapping
    // in-body instruction (`udiv base, divisor`) MUST NOT hoist that address into the
    // entry guard before the `K != 0` check (zero-trip `n=0, divisor=0` must not trap!).
    let wasm_udiv_inplace = r#"
ptr32
wasm_simd
func @kernel(i32, i32, i32) export {
block0(base: i32, divisor: i32, n: i32):
  z = iconst.i32 0
  one32 = iconst.i32 1
  one8 = iconst.i8 1
  jump block1(z)
block1(i: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  q = udiv base, divisor
  p = iadd q, i
  x = load.i8 p
  y = bxor x, one8
  store y, p
  ni = iadd i, one32
  jump block1(ni)
block3:
  return
}
"#;
    let mut mw6 = parse_module(wasm_udiv_inplace).unwrap();
    let kf6 = mw6.decls.func_by_name("kernel").unwrap();
    let cxw6 = PassCtx { decls: &mw6.decls, level: OptLevel::O3, attrs: None };
    assert!(
        !crate::vectorize::run(mw6.bodies[kf6.index()].as_mut().unwrap(), &cxw6),
        "Wasm32 ordinary in-place loop with non-speculatable udiv address must be rejected"
    );
    let out6 = run_outcome(&mw6, kf6, &[Val::i32(100), Val::i32(0), Val::i32(0)], 10_000);
    assert_eq!(out6.result, Ok(vec![]), "zero-trip (n=0, divisor=0) must return without trapping");

    let wasm_udiv_grouped = r#"
ptr32
wasm_simd
func @kernel(i32, i32, i32) export {
block0(base: i32, divisor: i32, n: i32):
  z = iconst.i32 0
  one32 = iconst.i32 1
  sh3 = iconst.i32 3
  k1 = iconst.i32 5
  jump block1(z)
block1(i: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  q = udiv base, divisor
  off = ishl i, sh3
  p = iadd q, off
  a0 = load.i32 p
  a1 = load.i32 p+4
  b0 = iadd a0, k1
  b1 = iadd a1, k1
  store b0, p
  store b1, p+4
  ni = iadd i, one32
  jump block1(ni)
block3:
  return
}
"#;
    let mut mw7 = parse_module(wasm_udiv_grouped).unwrap();
    let kf7 = mw7.decls.func_by_name("kernel").unwrap();
    let cxw7 = PassCtx { decls: &mw7.decls, level: OptLevel::O3, attrs: None };
    assert!(
        !crate::vectorize::run(mw7.bodies[kf7.index()].as_mut().unwrap(), &cxw7),
        "Wasm32 grouped in-place loop with non-speculatable udiv address must be rejected"
    );
    let out7 = run_outcome(&mw7, kf7, &[Val::i32(100), Val::i32(0), Val::i32(0)], 10_000);
    assert_eq!(out7.result, Ok(vec![]), "grouped zero-trip (n=0, divisor=0) must return without trapping");
}

#[test]
fn wave29_vector_linear_induction_ramps() {
    // 1. Affine u16 ramp (`(i as u16) * 3 ^ seed`), u8 fill (`(i as u8) * 5 + seed`),
    //    negative stride (`(0 - (i as u16) * 3) + seed`), and zero modular step
    //    (`(i as u8) * 4 ^ seed` on AVX2 VF=32 UF=2 -> 256 == 0 mod 256, Lean T20–T27).
    let ramp_u16 = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64, i16) local target_features "avx2" {
  noalias_args 0
block0(dst: i64, start: i64, end: i64, seed: i16):
  one = iconst.i64 1
  c3 = iconst.i16 3
  jump block1(start)
block1(i: i64):
  go = icmp ult i, end
  brif go, block2, block3
block2:
  s1 = iconst.i64 1
  off = ishl i, s1
  p = iadd dst, off
  ti = trunc.i16 i
  m = imul ti, c3
  v = bxor m, seed
  store notrap v, p
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i64, i64, i16) -> i64 export {
block0(start: i64, n: i64, seed: i16):
  end = iadd start, n
  c2 = iconst.i64 2
  bytes = imul end, c2
  c16 = iconst.i64 16
  alloc_sz = umax bytes, c16
  buf = call @malloc(alloc_sz)
  call @kernel(buf, start, end, seed)
  z = iconst.i64 0
  one = iconst.i64 1
  c131 = iconst.i64 131
  jump block1(start, z)
block1(i: i64, acc: i64):
  go = icmp ult i, end
  brif go, block2, block3
block2:
  s1 = iconst.i64 1
  off = ishl i, s1
  p = iadd buf, off
  x = load.i16 p
  xu = uext.i64 x
  a1 = imul acc, c131
  a2 = iadd a1, xu
  ni = iadd i, one
  jump block1(ni, a2)
block3:
  return acc
}
"#;
    for (lbl, x86, feat) in [("x86-avx2", true, " target_features \"avx2\""), ("aarch64", false, "")] {
        let src = ramp_u16.replace(" target_features \"avx2\"", feat);
        let (orig, opt, changed) = run_loop_vec_for_target(&src, x86, OptLevel::O3);
        assert!(changed, "{lbl}: ramp_u16 must vectorize");
        let kf = format!("{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
        // Carried vector ramp must exist as a vector block parameter (`: v256` or `: v128`).
        assert!(
            kf.contains(": v256)") || kf.contains(": v128)"),
            "{lbl}: expected carried vector ramp block param:\n{kf}"
        );
        let drv = orig.decls.func_by_name("drive").unwrap();
        for start in [0i64, 5, 19] {
            for n in [0i64, 1, 7, 15, 16, 17, 32, 63, 64, 65, 128, 131] {
                let args = [Val::i64(start), Val::i64(n), Val::i16(0x1357)];
                check_refines(
                    &run_outcome(&orig, drv, &args, 500_000),
                    &run_outcome(&opt, drv, &args, 500_000),
                )
                .unwrap_or_else(|e| panic!("{lbl} start={start} n={n}: {e}"));
            }
        }
    }

    // 2. Negative stride & zero modular increment (`i8` with `stride = -8`, VF=32 UF=1 => -256 == 0 mod 256, Lean T25).
    let ramp_u8_zero_step = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i8) local target_features "avx2" {
  noalias_args 0
block0(dst: i64, n: i64, seed: i8):
  z = iconst.i64 0
  one = iconst.i64 1
  cm8 = iconst.i8 -8
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p = iadd dst, i
  ti = trunc.i8 i
  m = imul ti, cm8
  v = bxor m, seed
  store notrap v, p
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i64, i8) -> i64 export {
block0(n: i64, seed: i8):
  c16 = iconst.i64 16
  alloc_sz = umax n, c16
  buf = call @malloc(alloc_sz)
  call @kernel(buf, n, seed)
  z = iconst.i64 0
  one = iconst.i64 1
  c131 = iconst.i64 131
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p = iadd buf, i
  x = load.i8 p
  xu = uext.i64 x
  a1 = imul acc, c131
  a2 = iadd a1, xu
  ni = iadd i, one
  jump block1(ni, a2)
block3:
  return acc
}
"#;
    let (orig_z, opt_z, ch_z) = run_loop_vec_for_target(ramp_u8_zero_step, true, OptLevel::O3);
    assert!(ch_z, "zero-modular-step u8 negative-stride ramp must vectorize");
    // Explicitly assert the carried V256 ramp parameter is reused directly unchanged on the backedge
    // (zero-modular-step path: `-8 * 32 * 1 = -256 ≡ 0 mod 256`, no `VBinary(Iadd)` on that param).
    let kz = opt_z.body(opt_z.decls.func_by_name("kernel").unwrap()).unwrap();
    let mut saw_zero_step_reuse = false;
    for &b in &kz.layout {
        let params = kz.block_params(b);
        if let Some((idx, &pv)) = params.iter().enumerate().find(|&(_, &v)| kz.value_type(v) == Type::V256)
            && let Some(term) = kz.terminator(b)
        {
            kz.for_each_dest(term, |bc| {
                if bc.block == b && kz.list(bc.args).get(idx).map(|&a| kz.resolve(a)) == Some(pv) {
                    saw_zero_step_reuse = true;
                }
            });
        }
    }
    assert!(saw_zero_step_reuse, "zero-modular-step ramp (-8*32 ≡ 0 mod 256) must reuse V256 param directly on backedge");
    let drv_z = orig_z.decls.func_by_name("drive").unwrap();
    for n in [0i64, 1, 31, 32, 64, 65, 128, 133] {
        let args = [Val::i64(n), Val::i8(0x5A)];
        check_refines(
            &run_outcome(&orig_z, drv_z, &args, 500_000),
            &run_outcome(&opt_z, drv_z, &args, 500_000),
        )
        .unwrap_or_else(|e| panic!("zero-mod-step n={n}: {e}"));
    }

    // 3. Trapping dependency (`q = udiv inv_a, inv_d; x = iadd i, q`): MUST NOT hoist `udiv`
    //    into `vph` when `speculatable` fails, and zero-trip (`n=0, inv_d=0`) must not trap (Lean T28)!
    let trap_ramp = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64, i64) local target_features "avx2" {
  noalias_args 0
block0(dst: i64, n: i64, inv_a: i64, inv_d: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  q = udiv inv_a, inv_d
  x = iadd i, q
  tx = trunc.i32 x
  s2 = iconst.i64 2
  off = ishl i, s2
  p = iadd dst, off
  store notrap tx, p
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i64, i64, i64) -> i64 export {
block0(n: i64, a: i64, d: i64):
  c64 = iconst.i64 64
  buf = call @malloc(c64)
  call @kernel(buf, n, a, d)
  z = iconst.i64 0
  return z
}
"#;
    let (orig_t, opt_t, ch_t) = run_loop_vec_for_target(trap_ramp, true, OptLevel::O3);
    assert!(ch_t, "trap_ramp loop must still vectorize via body-side evaluation");
    // Verify `speculatable` rejects `tx` (which depends on trapping `udiv`) from Wave 29.4
    // carried vector ramp promotion (zero V128/V256 block params on any loop header), AND
    // `udiv` is never placed in the unguarded function entry/guard block (runs on n=0).
    let kt = opt_t.body(opt_t.decls.func_by_name("kernel").unwrap()).unwrap();
    let entry_b = kt.entry_block().unwrap();
    assert!(
        !kt.block_insts(entry_b).iter().any(|&i| matches!(kt.inst(i), InstData::Binary { op: BinaryOp::Udiv, .. })),
        "trapping udiv must not be placed in unguarded entry block"
    );
    for &b in &kt.layout {
        assert!(
            !kt.block_params(b).iter().any(|&v| matches!(kt.value_type(v), Type::V128 | Type::V256)),
            "trapping ramp dependency must prevent carried vector ramp promotion (block {b:?})"
        );
    }
    let drv_t = orig_t.decls.func_by_name("drive").unwrap();
    let out_t0 = run_outcome(&opt_t, drv_t, &[Val::i64(0), Val::i64(10), Val::i64(0)], 50_000);
    assert_eq!(out_t0.result, Ok(vec![Val::i64(0)]), "zero-trip (n=0, inv_d=0) must not trap");
    check_refines(
        &run_outcome(&orig_t, drv_t, &[Val::i64(16), Val::i64(42), Val::i64(7)], 50_000),
        &run_outcome(&opt_t, drv_t, &[Val::i64(16), Val::i64(42), Val::i64(7)], 50_000),
    )
    .unwrap();
}




// ---- Wave 31C: saturating add, byte swap, constant rotations, bitwise and
// product reductions, 64-bit min/max, byte SAD and 256-bit byte popcount ----

/// Pseudo-random bytes with runs of the extremes (`0x00`, `0xff`, `0x80`, `0x7f`).
fn w31_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match i % 23 {
                3 | 4 => 0xff,
                9 => 0x00,
                14 => 0x80,
                19 => 0x7f,
                _ => x as u8,
            }
        })
        .collect()
}

fn w31_data(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("\\{b:02x}")).collect()
}

fn w31_kernel_insts(m: &Module) -> Vec<InstData> {
    let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
    f.layout_insts().map(|(_, i)| *f.inst(i)).collect()
}

fn w31_has_vbinary(insts: &[InstData], op: BinaryOp, shape: Option<VecShape>) -> bool {
    insts.iter().any(|d| matches!(*d, InstData::VBinary { op: o, shape: s, .. } if o == op && shape.is_none_or(|w| w == s)))
}

/// Trip counts whose elements of `bytes` each fit the 512-byte buffers.
fn w31_counts(bytes: u32) -> Vec<i64> {
    [0i64, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512]
        .into_iter()
        .filter(|&n| n * bytes as i64 <= 512)
        .collect()
}

/// `kernel(dst, a, b, n)`: `dst[i] = body(x = a[i], y = b[i])` on lanes of `ty`
/// (`body` defines `r`), and `drive(n)` hashing the whole destination.
fn w31_map_src(feat: &str, ty: Type, body: &str) -> String {
    let lg = ty.bytes().trailing_zeros();
    let data = w31_data(&w31_bytes(1024, 0x5eed_0031 ^ u64::from(ty.bits())));
    format!(
        r#"
data @src local rodata align 32 = "{data}"
data @dst local data align 32 zero 512
func @kernel(i64, i64, i64, i64) local{feat} {{
  noalias_args 0 1 2
block0(d: i64, a: i64, b: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  sh = iconst.i64 {lg}
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  pa = iadd a, off
  pb = iadd b, off
  pd = iadd d, off
  x = load.{ty} notrap pa
  y = load.{ty} notrap pb
  {body}
  store notrap r, pd
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  s = symbol_addr @src
  c512 = iconst.i64 512
  b = iadd s, c512
  d = symbol_addr @dst
  call @kernel(d, s, b, n)
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z)
block1(j: i64, h: i64):
  go = icmp ult j, c512
  brif go, block2, block3
block2:
  q = iadd d, j
  v = load.i8 q
  ve = uext.i64 v
  m = iconst.i64 31
  h1 = imul h, m
  h2 = iadd h1, ve
  nj = iadd j, one
  jump block1(nj, h2)
block3:
  return h
}}
"#
    )
}

/// Vectorizes `src` for x86-64 (`x86`) or AArch64 and checks that `drive(n)`
/// refines the scalar loop for every count; returns the optimized module.
fn w31_check_map(src: &str, x86: bool, ty: Type, what: &str) -> Module {
    let (orig, opt, changed) = run_loop_vec_for_target(src, x86, OptLevel::O3);
    assert!(changed, "{what} (x86 {x86}) should vectorize:\n{src}");
    let drv = orig.decls.func_by_name("drive").unwrap();
    for n in w31_counts(ty.bytes()) {
        let before = run_outcome(&orig, drv, &[Val::i64(n)], 400_000);
        assert!(before.result.is_ok(), "{what} n={n}: {:?}", before.result);
        check_refines(&before, &run_outcome(&opt, drv, &[Val::i64(n)], 400_000)).unwrap_or_else(|e| panic!("{what} (x86 {x86}) n={n}: {e}"));
    }
    opt
}

const W31_INT_TYS: [Type; 4] = [Type::I8, Type::I16, Type::I32, Type::I64];

#[test]
fn wave31_saturating_add_is_add_of_umin_with_the_headroom() {
    for ty in W31_INT_TYS {
        let max = crate::util::mask(ty, u128::MAX);
        let forms = [
            format!("s, o = uadd_overflow x, y\n  mx = iconst.{ty} {max}\n  r = select o, mx, s"),
            format!("s = iadd x, y\n  c = icmp ult s, x\n  mx = iconst.{ty} {max}\n  r = select c, mx, s"),
            format!("s = iadd x, y\n  c = icmp ult s, y\n  mx = iconst.{ty} {max}\n  r = select c, mx, s"),
            format!("s = iadd x, y\n  c = icmp ugt y, s\n  mx = iconst.{ty} {max}\n  r = select c, mx, s"),
            format!("s = iadd x, y\n  c = icmp uge s, x\n  mx = iconst.{ty} {max}\n  r = select c, s, mx"),
            format!("s = iadd x, y\n  c = icmp ule x, s\n  mx = iconst.{ty} {max}\n  r = select c, s, mx"),
        ];
        for (k, body) in forms.iter().enumerate() {
            for (feat, x86) in [("", true), (" target_features \"avx2\"", true), ("", false)] {
                let what = format!("uadd_sat.{ty} form {k}{feat}");
                let opt = w31_check_map(&w31_map_src(feat, ty, body), x86, ty, &what);
                let insts = w31_kernel_insts(&opt);
                assert!(
                    insts.iter().any(|d| matches!(d, InstData::VUnary { op: UnaryOp::Bnot, .. })) && w31_has_vbinary(&insts, BinaryOp::Umin, None),
                    "{what}: expected `a + umin(b, !a)`: {insts:?}"
                );
                // AVX2 runs every width at 256 bits (`vpaddus*` for bytes and words).
                if !feat.is_empty() {
                    assert!(has_v256(&opt, "kernel"), "{what} should use v256");
                }
            }
        }
    }
}

#[test]
fn wave31_saturating_add_lookalikes_are_not_saturating_adds() {
    for ty in [Type::I8, Type::I32] {
        let max = crate::util::mask(ty, u128::MAX);
        let bodies = [
            // `s <=u x` also holds for `y == 0` (no overflow).
            format!("s = iadd x, y\n  c = icmp ule s, x\n  mx = iconst.{ty} {max}\n  r = select c, mx, s"),
            // Wrong polarity: picks the wrapped sum on overflow.
            format!("s, o = uadd_overflow x, y\n  mx = iconst.{ty} {max}\n  r = select o, s, mx"),
            // Not `MAX`.
            format!("s = iadd x, y\n  c = icmp ult s, x\n  mx = iconst.{ty} 7\n  r = select c, mx, s"),
            // Compared against an unrelated value.
            format!("s = iadd x, y\n  t = iadd x, x\n  c = icmp ult s, t\n  mx = iconst.{ty} {max}\n  r = select c, mx, s"),
        ];
        for (k, body) in bodies.iter().enumerate() {
            let src = w31_map_src("", ty, body);
            let (orig, opt, _) = run_loop_vec_for_target(&src, true, OptLevel::O3);
            let insts = w31_kernel_insts(&opt);
            assert!(!w31_has_vbinary(&insts, BinaryOp::Umin, None), "lookalike {k} on {ty} became a saturating add: {insts:?}");
            let drv = orig.decls.func_by_name("drive").unwrap();
            for n in w31_counts(ty.bytes()) {
                check_refines(&run_outcome(&orig, drv, &[Val::i64(n)], 400_000), &run_outcome(&opt, drv, &[Val::i64(n)], 400_000))
                    .unwrap_or_else(|e| panic!("lookalike {k} on {ty} n={n}: {e}"));
            }
        }
    }
}

fn triple_split_source() -> String {
    r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64, i64, i64) local noinline {
  noalias_args 0 1 2 3
block0(src: i64, r: i64, g: i64, b: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  sn = nonnull.i64 src
  rn = nonnull.i64 r
  gn = nonnull.i64 g
  bn = nonnull.i64 b
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  next = iadd i, one
  i3 = imul i, three
  sp = iadd sn, i3
  rp = iadd rn, i
  gp = iadd gn, i
  bp = iadd bn, i
  v0 = load.i8 notrap aligned sp
  v1 = load.i8 notrap aligned sp+1
  v2 = load.i8 notrap aligned sp+2
  store notrap aligned v0, rp
  store notrap aligned v1, gp
  store notrap aligned v2, bp
  jump block1(next)
block3:
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  n1 = umax n, one
  n3 = imul n, three
  s3 = umax n3, one
  src = call @malloc(s3)
  r = call @malloc(n1)
  g = call @malloc(n1)
  b = call @malloc(n1)
  jump block1(z)
block1(i: i64):
  go0 = icmp ult i, n3
  brif go0, block2, block3
block2:
  v = trunc.i8 i
  k = iconst.i8 37
  x = imul v, k
  c = iconst.i8 11
  y = iadd x, c
  p = iadd src, i
  store y, p
  ni = iadd i, one
  jump block1(ni)
block3:
  jump block4(z)
block4(j: i64):
  go1 = icmp ult j, n
  brif go1, block5, block6
block5:
  rp1 = iadd r, j
  gp1 = iadd g, j
  bp1 = iadd b, j
  sentinel = iconst.i8 170
  store sentinel, rp1
  store sentinel, gp1
  store sentinel, bp1
  nj = iadd j, one
  jump block4(nj)
block6:
  call @kernel(src, r, g, b, n)
  jump block7(z, z)
block7(j2: i64, acc: i64):
  go2 = icmp ult j2, n
  brif go2, block8, block9
block8:
  rp2 = iadd r, j2
  gp2 = iadd g, j2
  bp2 = iadd b, j2
  b0 = load.i8 rp2
  b1 = load.i8 gp2
  b2 = load.i8 bp2
  f0 = uext.i64 b0
  f1 = uext.i64 b1
  f2 = uext.i64 b2
  prime = iconst.i64 257
  h0 = imul acc, prime
  h1 = iadd h0, f0
  h2 = imul h1, prime
  h3 = iadd h2, f1
  h4 = imul h3, prime
  acc2 = iadd h4, f2
  nj2 = iadd j2, one
  jump block7(nj2, acc2)
block9:
  return acc
}
"#
    .to_string()
}

#[test]
fn wave31_byte_swaps_are_lane_shuffles() {
    for ty in [Type::I16, Type::I32, Type::I64] {
        let body = format!("r = bswap.{ty} x");
        for (feat, x86) in [("", true), (" target_features \"avx2\"", true), ("", false)] {
            let what = format!("bswap.{ty}{feat}");
            let opt = w31_check_map(&w31_map_src(feat, ty, &body), x86, ty, &what);
            let insts = w31_kernel_insts(&opt);
            let w = ty.bytes() as usize;
            let want: [u8; 16] = std::array::from_fn(|i| (i / w * w + (w - 1 - i % w)) as u8);
            assert!(insts.iter().any(|d| matches!(*d, InstData::Shuffle { idx, .. } if idx == want)), "{what}: {insts:?}");
            assert!(!insts.iter().any(|d| matches!(d, InstData::VUnary { op: UnaryOp::Bswap, .. })), "{what}");
            if !feat.is_empty() {
                assert!(has_v256(&opt, "kernel"), "{what} should use v256 (two 128-bit shuffles)");
            }
        }
    }
    // A byte has nothing to swap: `bswap.i8` is not vectorized as a shuffle.
    let (_, opt, _) = run_loop_vec_for_target(&w31_map_src("", Type::I8, "r = bswap.i8 x"), true, OptLevel::O3);
    assert!(!w31_kernel_insts(&opt).iter().any(|d| matches!(d, InstData::Shuffle { .. })));
}

fn triple_merge_source() -> String {
    r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64, i64, i64) local noinline {
  noalias_args 0 1 2 3
block0(r: i64, g: i64, b: i64, dst: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  rn = nonnull.i64 r
  gn = nonnull.i64 g
  bn = nonnull.i64 b
  dn = nonnull.i64 dst
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  next = iadd i, one
  i3 = imul i, three
  dp = iadd dn, i3
  rp = iadd rn, i
  gp = iadd gn, i
  bp = iadd bn, i
  v0 = load.i8 notrap aligned rp
  v1 = load.i8 notrap aligned gp
  v2 = load.i8 notrap aligned bp
  store notrap aligned v0, dp
  store notrap aligned v1, dp+1
  store notrap aligned v2, dp+2
  jump block1(next)
block3:
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  n1 = umax n, one
  n3 = imul n, three
  s3 = umax n3, one
  dst = call @malloc(s3)
  r = call @malloc(n1)
  g = call @malloc(n1)
  b = call @malloc(n1)
  jump block1(z)
block1(i: i64):
  go0 = icmp ult i, n
  brif go0, block2, block3
block2:
  v = trunc.i8 i
  k1 = iconst.i8 37
  k2 = iconst.i8 91
  k3 = iconst.i8 163
  x1 = imul v, k1
  x2 = imul v, k2
  x3 = imul v, k3
  c1 = iconst.i8 11
  c2 = iconst.i8 29
  c3 = iconst.i8 47
  y1 = iadd x1, c1
  y2 = iadd x2, c2
  y3 = iadd x3, c3
  rp1 = iadd r, i
  gp1 = iadd g, i
  bp1 = iadd b, i
  store y1, rp1
  store y2, gp1
  store y3, bp1
  ni = iadd i, one
  jump block1(ni)
block3:
  jump block4(z)
block4(j: i64):
  go1 = icmp ult j, n3
  brif go1, block5, block6
block5:
  dj = iadd dst, j
  c4 = iconst.i8 170
  store c4, dj
  nj = iadd j, one
  jump block4(nj)
block6:
  call @kernel(r, g, b, dst, n)
  jump block7(z, z)
block7(j2: i64, acc: i64):
  go2 = icmp ult j2, n3
  brif go2, block8, block9
block8:
  dj2 = iadd dst, j2
  b0 = load.i8 dj2
  e0 = uext.i64 b0
  prime = iconst.i64 257
  hash = imul acc, prime
  acc2 = iadd hash, e0
  nj2 = iadd j2, one
  jump block7(nj2, acc2)
block9:
  return acc
}
"#
    .to_string()
}

#[test]
fn wave31_constant_rotations_are_two_shifts_and_an_or() {
    for ty in W31_INT_TYS {
        let w = u64::from(ty.bits());
        for (op, k) in [("rotl", 0), ("rotl", 1), ("rotl", 7), ("rotl", w - 1), ("rotl", w), ("rotl", w + 3), ("rotr", 0), ("rotr", 3), ("rotr", w), ("rotr", 2 * w - 1)] {
            let body = format!("k = iconst.{ty} {k}\n  r = {op} x, k");
            for (feat, x86) in [("", true), (" target_features \"avx2\"", true), ("", false)] {
                let what = format!("{op}.{ty} by {k}{feat}");
                let opt = w31_check_map(&w31_map_src(feat, ty, &body), x86, ty, &what);
                let insts = w31_kernel_insts(&opt);
                let shifts = w31_has_vbinary(&insts, BinaryOp::Ishl, None) && w31_has_vbinary(&insts, BinaryOp::Ushr, None);
                // A rotation by a multiple of the width is the value itself (no shift by `w`).
                assert_eq!(shifts, k % w != 0, "{what}: {insts:?}");
                assert!(!w31_has_vbinary(&insts, BinaryOp::Rotl, None) && !w31_has_vbinary(&insts, BinaryOp::Rotr, None), "{what}");
                if !feat.is_empty() {
                    assert!(has_v256(&opt, "kernel"), "{what} should use v256");
                }
            }
        }
    }
    // A rotation by a variable amount is still declined.
    let (_, _, changed) = run_loop_vec_for_target(&w31_map_src("", Type::I32, "r = rotl x, y"), true, OptLevel::O3);
    assert!(!changed, "a variable rotation must not vectorize");
}

#[test]
fn wave31_256_bit_byte_popcount() {
    let what = "popcnt.i8 avx2";
    let opt = w31_check_map(&w31_map_src(" target_features \"avx2\"", Type::I8, "r = popcnt.i8 x"), true, Type::I8, what);
    let insts = w31_kernel_insts(&opt);
    assert!(insts.iter().any(|d| matches!(d, InstData::VUnary { op: UnaryOp::Popcnt, shape: VecShape::I8x32, .. })), "{what}: {insts:?}");
    let opt = w31_check_map(&w31_map_src("", Type::I8, "r = popcnt.i8 x"), true, Type::I8, "popcnt.i8 sse");
    assert!(!has_v256(&opt, "kernel"));
}

#[test]
fn triple_structural_gate_and_non_vacuous_refinement() {
    for (label, src) in [("split", triple_split_source()), ("merge", triple_merge_source())] {
        for (arch, expect) in [("aarch64", true), ("x86_64", false), ("wasm", false)] {
            let (orig, opt, changed) = run_loop_vec_for_arch(&src, arch, OptLevel::O3);
            assert_eq!(changed, expect, "{label} {arch}");
            let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
            let vloads = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })).count();
            let vstores = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)).count();
            let shuffles = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Shuffle { .. })).count();
            let selects = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::VSelect { .. })).count();
            let scalar_loads = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I8, .. })).count();
            if expect {
                assert_eq!((vloads, vstores, shuffles, selects, scalar_loads), (3, 3, 6, 0, 3), "{label} {arch}:\n{f}");
                assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })), "{label} introduced a call:\n{f}");
                // Guard keeps the exact scalar tail loop for up to 15 remaining iterations.
                let guard = f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Band, .. }));
                assert!(guard, "{label} missing vector guard:\n{f}");
            } else {
                assert_eq!((vloads, vstores, shuffles, selects), (0, 0, 0, 0), "{label} {arch}:\n{f}");
            }
            if expect {
                let drv = orig.decls.func_by_name("drive").unwrap();
                for &n in &[0i64, 1, 2, 3, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64, 65] {
                    let before = run_outcome(&orig, drv, &[Val::i64(n)], 2_000_000);
                    assert!(before.result.is_ok(), "{label} n={n}: {:?}", before.result);
                    let after = run_outcome(&opt, drv, &[Val::i64(n)], 2_000_000);
                    check_refines(&before, &after).unwrap_or_else(|e| panic!("{label} n={n}: {e}"));
                    if n >= 16 {
                        // Non-vacuous: the result depends on every output byte.
                        let expected: i64 = if label == "split" {
                            (0..3 * n)
                                .map(|j| ((j * 37 + 11) as u8) as i64)
                                .fold(0i64, |h, x| h.wrapping_mul(257).wrapping_add(x))
                        } else {
                            (0..n)
                                .flat_map(|j| {
                                    [
                                        ((j * 37 + 11) as u8) as i64,
                                        ((j * 91 + 29) as u8) as i64,
                                        ((j * 163 + 47) as u8) as i64,
                                    ]
                                })
                                .fold(0i64, |h, x| h.wrapping_mul(257).wrapping_add(x))
                        };
                        assert_eq!(before.result.as_ref().unwrap(), &[Val::i64(expected)], "{label} driver n={n}");
                        assert_eq!(after.result.as_ref().unwrap(), &[Val::i64(expected)], "{label} opt n={n}");
                    }
                }
            }
        }
    }
}

/// `kernel(p, n) -> ty`: `acc = op(acc, p[i])` (`acc_rhs`: `op(p[i], acc)`)
/// from `init`, top-tested, over `values`; `drive(skip, n)` starts `skip` elements in.
fn w31_fold_src(feat: &str, ty: Type, op: &str, init: u64, acc_rhs: bool, values: &[u64]) -> String {
    let lg = ty.bytes().trailing_zeros();
    let data: String = values.iter().flat_map(|v| v.to_le_bytes().into_iter().take(ty.bytes() as usize)).map(|b| format!("\\{b:02x}")).collect();
    let upd = if acc_rhs { format!("{op} x, acc") } else { format!("{op} acc, x") };
    let init = crate::util::mask(ty, u128::from(init));
    format!(
        r#"
data @mem local rodata align 32 = "{data}"
func @kernel(i64, i64) -> {ty} export{feat} {{
block0(p: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  sh = iconst.i64 {lg}
  init = iconst.{ty} {init}
  jump block1(z, init)
block1(i: i64, acc: {ty}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  q = iadd p, off
  x = load.{ty} notrap q
  nacc = {upd}
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}}
func @drive(i64, i64) -> {ty} export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  sh = iconst.i64 {lg}
  off = ishl skip, sh
  p = iadd base, off
  r = call @kernel(p, n)
  return r
}}
"#
    )
}

fn w31_values(n: usize, seed: u64, f: impl Fn(u64) -> u64) -> Vec<u64> {
    let b = w31_bytes(8 * n, seed);
    b.as_chunks().0.iter().map(|&c| f(u64::from_le_bytes(c))).collect()
}

const W31_FOLD_LENS: [i64; 22] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 70, 99, 100];

#[test]
fn wave31_bitwise_and_product_reductions() {
    for ty in W31_INT_TYS {
        let m = crate::util::mask(ty, u128::MAX) as u64;
        let bits = u64::from(ty.bits());
        // Values that keep each fold informative over 100+ elements.
        let sets: [(&str, BinaryOp, Vec<u64>); 4] = [
            ("band", BinaryOp::Band, w31_values(110, 1, |x| !1u64.wrapping_shl((x % (2 * bits)) as u32) | (x & 1).wrapping_neg())),
            ("bor", BinaryOp::Bor, w31_values(110, 2, |x| if x % 3 == 0 { 1u64.wrapping_shl((x % (2 * bits)) as u32) } else { 0 })),
            ("bxor", BinaryOp::Bxor, w31_values(110, 3, |x| x)),
            ("imul", BinaryOp::Imul, w31_values(110, 4, |x| x | 1)),
        ];
        for (op, bop, values) in &sets {
            if *bop == BinaryOp::Imul && ty == Type::I64 {
                // No 64-bit lane multiply: declined, and still correct.
                let src = w31_fold_src("", ty, op, 3, false, values);
                let (_, _, changed) = run_loop_vec_for_target(&src, true, OptLevel::O3);
                assert!(!changed, "imul.i64 reduction must be declined");
                continue;
            }
            for init in [0u64, 1, 3, m, 0x8000_0000_8000_8080 & m, 0x1234_5678_9abc_def1 & m] {
                for acc_rhs in [false, true] {
                    for (feat, x86) in [("", true), (" target_features \"avx2\"", true), ("", false)] {
                        let what = format!("{op}.{ty} init={init:#x} acc_rhs={acc_rhs}{feat} x86={x86}");
                        let src = w31_fold_src(feat, ty, op, init, acc_rhs, values);
                        let (orig, opt, changed) = run_loop_vec_for_target(&src, x86, OptLevel::O3);
                        // AArch64 has no bitwise or product `vreduce`.
                        assert_eq!(changed, x86, "{what}");
                        if !x86 {
                            continue;
                        }
                        let insts = w31_kernel_insts(&opt);
                        assert!(insts.iter().any(|d| matches!(*d, InstData::VReduce { op: o, .. } if o == *bop)), "{what}: {insts:?}");
                        if !feat.is_empty() {
                            assert!(has_v256(&opt, "kernel"), "{what} should use v256");
                        }
                        let drv = orig.decls.func_by_name("drive").unwrap();
                        for skip in [0i64, 1, 3] {
                            for n in W31_FOLD_LENS {
                                let args = [Val::i64(skip), Val::i64(n)];
                                let before = run_outcome(&orig, drv, &args, 200_000);
                                let want = values[skip as usize..][..n as usize].iter().fold(init, |acc, &x| {
                                    (match *bop {
                                        BinaryOp::Band => acc & x,
                                        BinaryOp::Bor => acc | x,
                                        BinaryOp::Bxor => acc ^ x,
                                        _ => acc.wrapping_mul(x),
                                    }) & m
                                });
                                assert_eq!(before.result.as_ref().unwrap()[0].as_u64() & m, want, "{what} {args:?}");
                                check_refines(&before, &run_outcome(&opt, drv, &args, 200_000)).unwrap_or_else(|e| panic!("{what} {args:?}: {e}"));
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn wave31_64_bit_minmax_reductions_refine_on_avx2() {
    let values = w31_values(110, 5, |x| x);
    for op in ["smin", "smax", "umin", "umax"] {
        for init in [0u64, u64::MAX, 1 << 63, (1 << 63) - 1, 0x1234_5678_9abc_def1] {
            for (feat, wide) in [("", false), (" target_features \"avx2\"", true)] {
                let what = format!("{op}.i64 init={init:#x}{feat}");
                let src = w31_fold_src(feat, Type::I64, op, init, false, &values);
                let (orig, opt, changed) = run_loop_vec_for_target(&src, true, OptLevel::O3);
                assert!(changed, "{what}");
                assert_eq!(has_v256(&opt, "kernel"), wide, "{what}");
                let drv = orig.decls.func_by_name("drive").unwrap();
                for skip in [0i64, 1, 3] {
                    for n in W31_FOLD_LENS {
                        let args = [Val::i64(skip), Val::i64(n)];
                        check_refines(&run_outcome(&orig, drv, &args, 200_000), &run_outcome(&opt, drv, &args, 200_000))
                            .unwrap_or_else(|e| panic!("{what} {args:?}: {e}"));
                    }
                }
            }
        }
    }
}

/// `kernel(a, b, n) -> i32`: `sum += dist(a[i], b[i])` on bytes (`dist` defines `d8: i8`).
fn w31_sad_src(feat: &str, dist: &str) -> String {
    let data = w31_data(&w31_bytes(1024, 0x5ad));
    format!(
        r#"
data @mem local rodata align 32 = "{data}"
func @kernel(i64, i64, i64) -> i32 export{feat} {{
block0(a: i64, b: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  z32 = iconst.i32 0
  jump block1(z, z32)
block1(i: i64, acc: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  pa = iadd a, i
  pb = iadd b, i
  x = load.i8 notrap pa
  y = load.i8 notrap pb
  {dist}
  w = uext.i32 d8
  nacc = iadd acc, w
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}}
func @drive(i64, i64) -> i32 export {{
block0(skip: i64, n: i64):
  s = symbol_addr @mem
  a = iadd s, skip
  c512 = iconst.i64 512
  b = iadd s, c512
  r = call @kernel(a, b, n)
  return r
}}
"#
    )
}

#[test]
fn wave31_byte_sad_is_umax_minus_umin() {
    let bytes = w31_bytes(1024, 0x5ad);
    let forms = [
        // core's `u8::abs_diff`: `(x as i32 - y as i32).unsigned_abs() as u8`.
        "ux = uext.i32 x\n  uy = uext.i32 y\n  s = isub ux, uy\n  zc = iconst.i32 0\n  c = icmp slt s, zc\n  ns = ineg.i32 s\n  t = select c, ns, s\n  d8 = trunc.i8 t",
        "ux = uext.i32 x\n  uy = uext.i32 y\n  s = isub ux, uy\n  zc = iconst.i32 0\n  c = icmp sge s, zc\n  ns = ineg.i32 s\n  t = select c, s, ns\n  d8 = trunc.i8 t",
        "ux = uext.i32 x\n  uy = uext.i32 y\n  s = isub ux, uy\n  zc = iconst.i32 0\n  c = icmp sgt zc, s\n  ns = isub uy, ux\n  t = select c, ns, s\n  d8 = trunc.i8 t",
        "ux = uext.i16 x\n  uy = uext.i16 y\n  s = isub ux, uy\n  zc = iconst.i16 0\n  c = icmp sle s, zc\n  ns = ineg.i16 s\n  t = select c, ns, s\n  d8 = trunc.i8 t",
        // `if x < y { y - x } else { x - y }` on bytes.
        "c = icmp ult x, y\n  p = isub y, x\n  q = isub x, y\n  d8 = select c, p, q",
        "c = icmp uge x, y\n  p = isub x, y\n  q = isub y, x\n  d8 = select c, p, q",
    ];
    for (k, dist) in forms.iter().enumerate() {
        for (feat, x86) in [("", true), (" target_features \"avx2\"", true), ("", false)] {
            let what = format!("sad form {k}{feat} x86={x86}");
            let src = w31_sad_src(feat, dist);
            let (orig, opt, changed) = run_loop_vec_for_target(&src, x86, OptLevel::O3);
            assert!(changed, "{what}");
            let insts = w31_kernel_insts(&opt);
            let s8 = if feat.is_empty() { VecShape::I8x16 } else { VecShape::I8x32 };
            for op in [BinaryOp::Umax, BinaryOp::Umin, BinaryOp::Isub] {
                assert!(w31_has_vbinary(&insts, op, Some(s8)), "{what}: no {op:?}.{s8}: {insts:?}");
            }
            assert!(!insts.iter().any(|d| matches!(d, InstData::VSelect { .. })), "{what}: {insts:?}");
            let drv = orig.decls.func_by_name("drive").unwrap();
            for skip in [0i64, 1, 5] {
                for n in [0i64, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 256, 300, 500] {
                    let args = [Val::i64(skip), Val::i64(n)];
                    let before = run_outcome(&orig, drv, &args, 400_000);
                    let want: u32 = (0..n as usize).map(|i| u32::from(bytes[skip as usize + i].abs_diff(bytes[512 + i]))).sum();
                    assert_eq!(before.result.as_ref().unwrap()[0].as_u64() as u32, want, "{what} {args:?}");
                    check_refines(&before, &run_outcome(&opt, drv, &args, 400_000)).unwrap_or_else(|e| panic!("{what} {args:?}: {e}"));
                }
            }
        }
    }
    // Lookalikes that are not distances: `-|d|`, a signed byte compare, and
    // a non-strict difference test with swapped arms. Never `umax - umin`.
    let lookalikes = [
        "ux = uext.i32 x\n  uy = uext.i32 y\n  s = isub ux, uy\n  zc = iconst.i32 0\n  c = icmp slt s, zc\n  ns = ineg.i32 s\n  t = select c, s, ns\n  d8 = trunc.i8 t",
        "ux = sext.i32 x\n  uy = sext.i32 y\n  s = isub ux, uy\n  zc = iconst.i32 0\n  c = icmp slt s, zc\n  ns = ineg.i32 s\n  t = select c, ns, s\n  d8 = trunc.i8 t",
        "c = icmp slt x, y\n  p = isub y, x\n  q = isub x, y\n  d8 = select c, p, q",
        "c = icmp ult x, y\n  p = isub x, y\n  q = isub y, x\n  d8 = select c, p, q",
    ];
    for (k, dist) in lookalikes.iter().enumerate() {
        let src = w31_sad_src("", dist);
        let (orig, opt, _) = run_loop_vec_for_target(&src, true, OptLevel::O3);
        let insts = w31_kernel_insts(&opt);
        assert!(!w31_has_vbinary(&insts, BinaryOp::Umin, Some(VecShape::I8x16)), "lookalike {k}: {insts:?}");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 16, 17, 33, 100, 300] {
            let args = [Val::i64(1), Val::i64(n)];
            check_refines(&run_outcome(&orig, drv, &args, 400_000), &run_outcome(&opt, drv, &args, 400_000))
                .unwrap_or_else(|e| panic!("sad lookalike {k} {args:?}: {e}"));
        }
    }
}

#[test]
fn triple_permuted_lanes_vectorize_and_refine() {
    let src = triple_split_source()
        .replacen("  store notrap aligned v0, rp\n  store notrap aligned v1, gp\n", "  store notrap aligned v0, gp\n  store notrap aligned v1, rp\n", 1);
    let (orig, opt, changed) = run_loop_vec_for_arch(&src, "aarch64", OptLevel::O2);
    assert!(changed, "permuted split should vectorize at O2:\n{opt}");
    verify_module(&opt).unwrap();
    let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
    assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })), "{f}");
    let drv = orig.decls.func_by_name("drive").unwrap();
    for &n in &[0i64, 1, 15, 16, 17, 33] {
        let before = run_outcome(&orig, drv, &[Val::i64(n)], 2_000_000);
        assert!(before.result.is_ok(), "{:?}", before.result);
        let after = run_outcome(&opt, drv, &[Val::i64(n)], 2_000_000);
        check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n}: {e}"));
    }
}

#[test]
fn triple_negatives_reject_partial_holes_stride_alias_flags_overflow_effects() {
    let split = triple_split_source();
    let merge = triple_merge_source();
    let cases: Vec<(&str, String)> = vec![
        ("split-noalias-unknown", split.replacen("  noalias_args 0 1 2 3\n", "", 1)),
        ("merge-noalias-unknown", merge.replacen("  noalias_args 0 1 2 3\n", "", 1)),
        (
            "split-partial-triple",
            split
                .replacen("  v1 = load.i8 notrap aligned sp+1\n", "", 1)
                .replacen("  store notrap aligned v1, gp\n", "", 1),
        ),
        ("split-hole", split.replacen("load.i8 notrap aligned sp+2", "load.i8 notrap aligned sp+3", 1)),
        ("merge-hole", merge.replacen("store notrap aligned v2, dp+2", "store notrap aligned v2, dp+3", 1)),
        (
            "split-source-stride-4",
            split
                .replacen("three = iconst.i64 3", "four = iconst.i64 4", 1)
                .replacen("i3 = imul i, three", "i3 = imul i, four", 1),
        ),
        (
            "split-planar-stride-2",
            split.replacen(
                "  rp = iadd rn, i\n",
                "  two = iconst.i64 2\n  i2 = imul i, two\n  rp = iadd rn, i2\n",
                1,
            ),
        ),
        ("split-no-notrap", split.replacen("load.i8 notrap aligned sp", "load.i8 aligned sp", 1)),
        ("split-mixed-flags", split.replacen("store notrap aligned v1, gp", "store notrap v1, gp", 1)),
        ("merge-mixed-flags", merge.replacen("store notrap aligned v2, dp+2", "store notrap v2, dp+2", 1)),
        ("split-volatile", split.replacen("load.i8 notrap aligned sp+1", "load.i8 notrap volatile sp+1", 1)),
        (
            "split-shared-load",
            split.replacen("store notrap aligned v1, gp", "store notrap aligned v0, gp", 1),
        ),
        (
            "split-overlapping-source-dest",
            split.replacen("rp = iadd rn, i", "rp = iadd sn, i", 1),
        ),
        (
            "split-overlapping-planar-stores",
            split.replacen("gp = iadd gn, i", "gp = iadd rn, i", 1),
        ),
        (
            "merge-overlapping-source-dest",
            merge.replacen("dp = iadd dn, i3", "dp = iadd rn, i3", 1),
        ),
        (
            "split-offset-overflow",
            split
                .replacen("load.i8 notrap aligned sp\n", "load.i8 notrap aligned sp+2147483645\n", 1)
                .replacen("load.i8 notrap aligned sp+1\n", "load.i8 notrap aligned sp+2147483646\n", 1)
                .replacen("load.i8 notrap aligned sp+2\n", "load.i8 notrap aligned sp+2147483647\n", 1),
        ),
        (
            "split-side-effect-call",
            split.replacen("  v0 = load.i8 notrap aligned sp\n", "  dummy = call @malloc(one)\n  v0 = load.i8 notrap aligned sp\n", 1),
        ),
        (
            "split-extra-store",
            split.replacen("  jump block1(next)\n", "  store notrap aligned v0, rp\n  jump block1(next)\n", 1),
        ),
        (
            "bottom-tested-triple",
            r#"
func @kernel(i64, i64, i64, i64, i64) local noinline {
  noalias_args 0 1 2 3
block0(src: i64, r: i64, g: i64, b: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  sn = nonnull.i64 src
  rn = nonnull.i64 r
  gn = nonnull.i64 g
  bn = nonnull.i64 b
  jump block1(z)
block1(i: i64):
  i3 = imul i, three
  sp = iadd sn, i3
  rp = iadd rn, i
  gp = iadd gn, i
  bp = iadd bn, i
  v0 = load.i8 notrap aligned sp
  v1 = load.i8 notrap aligned sp+1
  v2 = load.i8 notrap aligned sp+2
  store notrap aligned v0, rp
  store notrap aligned v1, gp
  store notrap aligned v2, bp
  next = iadd i, one
  go = icmp ult next, n
  brif go, block1(next), block2
block2:
  return
}
"#
            .to_string(),
        ),
    ];
    for (label, src) in cases {
        let (_, opt, changed) = run_loop_vec_for_arch(&src, "aarch64", OptLevel::O3);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(!changed, "{label} must stay scalar:\n{f}");
        assert!(
            !f.layout_insts().any(|(_, i)| match *f.inst(i) {
                InstData::Load { ty: Type::V128, .. } => true,
                InstData::Store { value, .. } => f.value_type(value) == Type::V128,
                _ => false,
            }),
            "{label} emitted vectors:\n{f}"
        );
    }
}

#[test]
fn triple_o2_o3_pipeline_gate_and_scalar_controls() {
    for (label, src) in [("split", triple_split_source()), ("merge", triple_merge_source())] {
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut m = parse_module(&src).unwrap();
            crate::optimize_module_hooked_for_target(&mut m, level, None, "aarch64-unknown-linux-gnu", crate::InlinePolicy::Default);
            verify_module(&m).unwrap();
            let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
            assert!(
                f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })),
                "{label} {level:?} did not vectorize:\n{f}"
            );
            let drv = m.decls.func_by_name("drive").unwrap();
            let before = run_outcome(&m, drv, &[Val::i64(33)], 2_000_000);
            assert!(before.result.is_ok());
        }
        for level in [OptLevel::O0, OptLevel::O1] {
            let mut m = parse_module(&src).unwrap();
            crate::optimize_module_hooked_for_target(&mut m, level, None, "aarch64-unknown-linux-gnu", crate::InlinePolicy::Default);
            verify_module(&m).unwrap();
            let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
            assert!(
                !f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })),
                "{label} {level:?} must not vectorize:\n{f}"
            );
        }
        // Function-level size controls also keep the vectorizer off.
        let sized = src.replacen("func @kernel(i64, i64, i64, i64, i64) local noinline {\n", "func @kernel(i64, i64, i64, i64, i64) local noinline {\n  opt_size z\n", 1);
        let mut m = parse_module(&sized).unwrap();
        crate::optimize_module_hooked_for_target(&mut m, OptLevel::O3, None, "aarch64-unknown-linux-gnu", crate::InlinePolicy::Default);
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })), "{label} opt_size z vectorized:\n{f}");
    }
}


#[test]
fn triple_min_lengths_offsets_and_exact_tail_refine() {
    let src = r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64, i64, i64, i64, i64, i64) local noinline {
  noalias_args 0 2 4 6
block0(src: i64, sl: i64, r: i64, rl: i64, g: i64, gl: i64, b: i64, bl: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  sn = nonnull.i64 src
  rn = nonnull.i64 r
  gn = nonnull.i64 g
  bn = nonnull.i64 b
  m1 = umin sl, rl
  m2 = umin gl, m1
  m3 = umin bl, m2
  jump block1(z)
block1(i: i64):
  go = icmp ult i, m3
  brif go, block2, block3
block2:
  next = iadd i, one
  i3 = imul i, three
  sp = iadd sn, i3
  rp = iadd rn, i
  gp = iadd gn, i
  bp = iadd bn, i
  v0 = load.i8 notrap aligned sp
  v1 = load.i8 notrap aligned sp+1
  v2 = load.i8 notrap aligned sp+2
  store notrap aligned v0, rp
  store notrap aligned v1, gp
  store notrap aligned v2, bp
  jump block1(next)
block3:
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  three = iconst.i64 3
  five = iconst.i64 5
  sl = iadd n, five
  rl = iadd n, two
  bl = iadd n, three
  n3 = imul n, three
  sbytes = imul sl, three
  salloc = iadd sbytes, one
  ralloc = iadd rl, one
  galloc = iadd n, one
  balloc = iadd bl, one
  sbase = call @malloc(salloc)
  rbase = call @malloc(ralloc)
  gbase = call @malloc(galloc)
  bbase = call @malloc(balloc)
  sp = iadd sbase, one
  r = iadd rbase, one
  g = iadd gbase, one
  b = iadd bbase, one
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p0 = iadd r, i
  p1 = iadd g, i
  p2 = iadd b, i
  c = iconst.i8 170
  store c, p0
  store c, p1
  store c, p2
  ni = iadd i, one
  jump block1(ni)
block3:
  jump block4(z)
block4(j: i64):
  go2 = icmp ult j, sbytes
  brif go2, block5, block6
block5:
  v = trunc.i8 j
  k = iconst.i8 37
  x = imul v, k
  c2 = iconst.i8 11
  y = iadd x, c2
  ps = iadd sp, j
  store y, ps
  nj = iadd j, one
  jump block4(nj)
block6:
  call @kernel(sp, sl, r, rl, g, n, b, bl)
  jump block7(z, z)
block7(j2: i64, acc: i64):
  go3 = icmp ult j2, n
  brif go3, block8, block9
block8:
  q0 = iadd r, j2
  q1 = iadd g, j2
  q2 = iadd b, j2
  a0 = load.i8 q0
  a1 = load.i8 q1
  a2 = load.i8 q2
  e0 = uext.i64 a0
  e1 = uext.i64 a1
  e2 = uext.i64 a2
  s0 = iadd e0, e1
  s1 = iadd s0, e2
  acc2 = iadd acc, s1
  nj2 = iadd j2, one
  jump block7(nj2, acc2)
block9:
  return acc
}
"#;
    let (orig, opt, changed) = run_loop_vec_for_arch(src, "aarch64", OptLevel::O3);
    assert!(changed, "unequal-length offset split should vectorize:\n{opt}");
    verify_module(&opt).unwrap();
    let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
    assert!(
        f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })).count() == 3,
        "{f}"
    );
    let drv = orig.decls.func_by_name("drive").unwrap();
    for &n in &[0i64, 1, 2, 15, 16, 17, 31, 32, 33] {
        let before = run_outcome(&orig, drv, &[Val::i64(n)], 2_000_000);
        assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
        let after = run_outcome(&opt, drv, &[Val::i64(n)], 2_000_000);
        check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n}: {e}"));
        let expected: i64 = (0..3 * n).map(|j| ((j * 37 + 11) as u8) as i64).sum();
        assert_eq!(before.result.as_ref().unwrap(), &[Val::i64(expected)], "n={n}");
        assert_eq!(after.result.as_ref().unwrap(), &[Val::i64(expected)], "n={n}");
    }
}

// ------------------------------------------------- records of 3 or 4 elements

/// A loop over `n` records of `factor` elements of type `ty`. It loads the
/// fields `fields` of record `i` (in that order, as `f0`, `f1`, ..; a field
/// past `factor` belongs to a later record), computes `r` with `compute`, and
/// stores `r` to `dst[i]`, or adds it to an ordered sum.
struct Records<'a> {
    ty: &'a str,
    factor: i64,
    fields: &'a [i64],
    compute: &'a str,
    sum: bool,
    /// Function attributes, `noalias_args` line, flags of the loads.
    feat: &'a str,
    noalias: &'a str,
    flags: &'a str,
    /// The loop stops at record `len` too, as a bounds check does.
    checked: bool,
}

const NOALIAS: &str = "  noalias_args 0 1\n";

impl Default for Records<'_> {
    fn default() -> Self {
        Records {
            ty: "f32",
            factor: 3,
            fields: &[0, 1, 2],
            compute: NORM3,
            sum: false,
            feat: "",
            noalias: NOALIAS,
            flags: "notrap aligned",
            checked: false,
        }
    }
}

/// `(f0*f0 + f1*f1 + f2*f2).sqrt()`, and the same of four fields (`T` is the
/// element type).
const NORM3: &str = "a = fmul f0, f0\n  b = fmul f1, f1\n  c = fmul f2, f2\n  ab = fadd a, b\n  s = fadd ab, c\n  r = sqrt.T s";
const NORM4: &str = "a = fmul f0, f0\n  b = fmul f1, f1\n  c = fmul f2, f2\n  d = fmul f3, f3\n  ab = fadd a, b\n  cd = fadd c, d\n  s = fadd ab, cd\n  r = sqrt.T s";
const DOT3: &str = "a = fmul f0, f0\n  b = fmul f1, f1\n  c = fmul f2, f2\n  ab = fadd a, b\n  r = fadd ab, c";

impl Records<'_> {
    fn bytes(&self) -> i64 {
        if self.ty.ends_with("64") { 8 } else { 4 }
    }

    /// `@kernel(dst, src, n, len)`, then two drivers. `@drive(n, len)` gives
    /// it heap blocks that end with the last element the scalar loop reads or
    /// writes over `len` records: one byte further is a trap. `@overlap(n, d)`
    /// puts `dst` `d` bytes after `src` in one block.
    fn source(&self) -> String {
        let Records { ty, factor, compute, feat, noalias, flags, .. } = *self;
        let b = self.bytes();
        let record = factor * b;
        let loads: String =
            self.fields.iter().enumerate().map(|(k, f)| format!("  f{k} = load.{ty} {flags} p+{}\n", f * b)).collect();
        let compute = compute.replace(".T ", &format!(".{ty} "));
        let sink = if self.sum { "  acc2 = fadd acc, r\n" } else { "  q4 = imul i, size\n  q = iadd dst, q4\n  store notrap aligned r, q\n" };
        let next = if self.sum { "acc2" } else { "acc" };
        let check = if self.checked { "  ok = icmp ult i, len\n  brif ok, block4, block3(acc)\nblock4:\n" } else { "" };
        // Bytes from the start of the first record to the end of the last field read.
        let end = (self.fields.iter().max().unwrap() + 1) * b - record;
        let (int, conv) = if ty.starts_with('f') { ("i64", format!("utof.{ty} m")) } else { (ty, "iadd m, m".to_string()) };
        let trunc = if int == "i32" { "trunc.i32 k" } else { "iadd k, z" };
        let c63 = format!("iconst.{int} 63");
        format!(
            r#"
decl @malloc(i64) -> i64 import
func @kernel(i64, i64, i64, i64) -> {ty} local{feat} {{
{noalias}block0(dst: i64, src: i64, n: i64, len: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  size = iconst.i64 {b}
  record = iconst.i64 {record}
  init = {konst}.{ty} 0x0
  jump block1(z, init)
block1(i: i64, acc: {ty}):
  go = icmp ult i, n
  brif go, block2, block3(acc)
block2:
{check}  off = imul i, record
  p = iadd src, off
{loads}  {compute}
{sink}  ni = iadd i, one
  jump block1(ni, {next})
block3(res: {ty}):
  return res
}}
func @fill(i64, i64) local noinline {{
block0(p: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  size = iconst.i64 {b}
  mul = iconst.i64 37
  c63 = {c63}
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  k = imul i, mul
  t = {trunc}
  m = band t, c63
  v = {conv}
  off = imul i, size
  q = iadd p, off
  store v, q
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}}
func @drive(i64, i64) -> {ty} export {{
block0(n: i64, len: i64):
  z = iconst.i64 0
  size = iconst.i64 {b}
  record = iconst.i64 {record}
  end = iconst.i64 {end}
  all = imul len, record
  e = iadd all, end
  none = icmp eq len, z
  src_bytes = select none, z, e
  dst_bytes = imul n, size
  src = call @malloc(src_bytes)
  dst = call @malloc(dst_bytes)
  elems = udiv src_bytes, size
  call @fill(src, elems)
  r = call @kernel(dst, src, n, len)
  return r
}}
func @overlap(i64, i64) -> {ty} export {{
block0(n: i64, d: i64):
  bytes = iconst.i64 2048
  size = iconst.i64 {b}
  mid = iconst.i64 512
  buf = call @malloc(bytes)
  elems = udiv bytes, size
  call @fill(buf, elems)
  src = iadd buf, mid
  dst = iadd src, d
  r = call @kernel(dst, src, n, n)
  return r
}}
"#,
            konst = if ty.starts_with('f') { "fconst" } else { "iconst" },
        )
    }

    /// Vectorizes `@kernel` (it must) and compares both programs on every
    /// length in `lens`. Returns the optimized module.
    fn check(&self, x86_64: bool, lens: std::ops::RangeInclusive<i64>) -> Module {
        let src = self.source();
        let (orig, opt, changed) = run_loop_vec_for_target(&src, x86_64, OptLevel::O3);
        assert!(changed, "not vectorized:\n{src}");
        let f = kernel_of(&opt);
        assert!(count(f, |d| matches!(d, InstData::Shuffle { .. })) > 0, "{f}");
        // The whole pipeline as well: what the other passes make of the result.
        let mut full = orig.clone();
        full.decls.x86_64 = x86_64;
        optimize_module(&mut full, OptLevel::O3);
        verify_module(&full).unwrap();
        let drv = orig.decls.func_by_name("drive").unwrap();
        for n in lens {
            let spare = if self.checked { -2..=2 } else { 0..=0 };
            for len in spare.map(|s| (n + s).max(0)) {
                let args = [Val::i64(n), Val::i64(len)];
                let before = run_outcome(&orig, drv, &args, 200_000);
                assert!(before.result.is_ok(), "n={n} len={len}: {:?}\n{src}", before.result);
                for (what, m) in [("loop_vectorize", &opt), ("O3", &full)] {
                    let drv = m.decls.func_by_name("drive").unwrap();
                    check_refines(&before, &run_outcome(m, drv, &args, 200_000))
                        .unwrap_or_else(|e| panic!("{what} n={n} len={len}: {e}\n{src}\n--- {}", kernel_of(&opt)));
                }
            }
        }
        opt
    }

    fn vectorizes(&self, x86_64: bool) -> bool {
        run_loop_vec_for_target(&self.source(), x86_64, OptLevel::O3).2
    }
}

fn kernel_of(m: &Module) -> &Function {
    m.body(m.decls.func_by_name("kernel").unwrap()).unwrap()
}

fn count(f: &Function, is: impl Fn(&InstData) -> bool) -> usize {
    f.layout_insts().filter(|&(_, i)| is(f.inst(i))).count()
}

/// The flags of every `v128` load.
fn v128_load_flags(f: &Function) -> Vec<MemFlags> {
    f.layout_insts()
        .filter_map(|(_, i)| match *f.inst(i) {
            InstData::Load { ty: Type::V128, flags, .. } => Some(flags),
            _ => None,
        })
        .collect()
}

/// The shuffles of two different vectors, as 32-bit lanes (`4..8` are the
/// second's), then the number of those that permute one vector.
fn shuffles32(f: &Function) -> (Vec<[u8; 4]>, usize) {
    let (mut two, mut one) = (Vec::new(), 0);
    for (_, i) in f.layout_insts() {
        if let InstData::Shuffle { args, idx } = *f.inst(i) {
            if args[0] == args[1] {
                one += 1;
            } else {
                two.push(std::array::from_fn(|k| idx[4 * k] / 4));
            }
        }
    }
    (two, one)
}

/// Every way to read one to three fields of `[f32; 3]`, with a loop body that
/// is worth vectorizing.
const F32X3_FIELDS: [(&[i64], &str); 7] = [
    (&[0], "r = fmul f0, f0"),
    (&[1], "r = fmul f0, f0"),
    (&[2], "r = fmul f0, f0"),
    (&[0, 1], "a = fmul f0, f1\n  r = fsub a, f0"),
    (&[2, 0], "a = fmul f0, f1\n  r = fsub a, f0"),
    (&[1, 2], "a = fmul f0, f1\n  r = fsub a, f0"),
    (&[0, 1, 2], "a = fmul f0, f1\n  r = fsub a, f2"),
];

#[test]
fn f32x3_fields_take_one_shufps_a_step_on_x86_64() {
    // A lone field is the first of its record, whichever it is.
    for ((fields, compute), shuffles) in F32X3_FIELDS.into_iter().zip([2, 2, 2, 4, 4, 4, 5]) {
        let opt = Records { fields, compute, ..Default::default() }.check(true, 0..=25);
        let f = kernel_of(&opt);
        let parts = v128_load_flags(f).len() / 3;
        let (two, one) = shuffles32(f);
        assert_eq!((two.len(), one), (shuffles * parts, 0), "{fields:?}\n{f}");
        for lanes in two {
            // Two lanes of one input, then two of the other.
            let [a, b, c, d] = lanes.map(|l| l < 4);
            assert!(a == b && c == d && a != c, "{fields:?} {lanes:?}\n{f}");
        }
    }
}

#[test]
fn f32x3_fields_gather_one_lane_a_step_elsewhere() {
    for (fields, compute) in F32X3_FIELDS {
        let opt = Records { fields, compute, ..Default::default() }.check(false, 0..=25);
        let f = kernel_of(&opt);
        let parts = v128_load_flags(f).len() / 3;
        let (two, one) = shuffles32(f);
        assert_eq!((two.len(), one), (2 * fields.len() * parts, fields.len() * parts), "{fields:?}\n{f}");
        for lanes in two {
            // All lanes but one stay where they are: an `ins`, not a `tbl` of
            // two vectors.
            assert_eq!((0..4).filter(|&k| lanes[k as usize] != k).count(), 1, "{fields:?} {lanes:?}\n{f}");
        }
    }
}

#[test]
fn f32x3_length_vectorizes_and_refines() {
    for fields in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
        let opt = Records { fields: &fields, ..Default::default() }.check(false, 0..=25);
        let f = kernel_of(&opt);
        let sqrt = |d: &InstData| matches!(d, InstData::VUnary { op: UnaryOp::Sqrt, shape: VecShape::F32x4, .. });
        assert_eq!(count(f, sqrt), 2, "{f}");
        assert_eq!(v128_load_flags(f).len(), 6, "two parts of three vectors\n{f}");
        assert_eq!(count(f, |d| matches!(d, InstData::Shuffle { .. })), 18, "nine shuffles a part\n{f}");
        // Every byte is read by the scalar loop too: no iteration is held back.
        assert_eq!(count(f, |d| matches!(d, InstData::Binary { op: BinaryOp::Isub, .. })), 1, "{f}");
    }
    let opt = Records::default().check(true, 0..=25);
    let f = kernel_of(&opt);
    assert_eq!(shuffles32(f).0.len() * 3, v128_load_flags(f).len() * 5, "five shuffles a part\n{f}");
}

#[test]
fn aarch64_f32x3_keeps_portable_deinterleave_ir_and_refines() {
    // The AArch64 LD3 fast path lives in lowering, not in the optimizer: the
    // portable three-load/nine-shuffle IR must stay and refine.
    let src = Records::default().source();
    let (orig, opt, changed) = run_loop_vec_for_arch(&src, "aarch64", OptLevel::O3);
    assert!(changed, "aarch64 f32x3 record loop should vectorize:\n{opt}");
    let f = kernel_of(&opt);
    assert_eq!(v128_load_flags(f).len(), 6, "two parts of three vectors\n{f}");
    assert_eq!(count(f, |d| matches!(d, InstData::Shuffle { .. })), 18, "{f}");
    let mut full = orig.clone();
    crate::optimize_module_hooked_for_target(&mut full, OptLevel::O3, None, "aarch64-unknown-linux-gnu", crate::InlinePolicy::Default);
    verify_module(&full).unwrap();
    let drv = orig.decls.func_by_name("drive").unwrap();
    for n in [0i64, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 25] {
        let args = [Val::i64(n), Val::i64(n)];
        let before = run_outcome(&orig, drv, &args, 200_000);
        assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
        for (what, m) in [("loop", &opt), ("O3", &full)] {
            let drv = m.decls.func_by_name("drive").unwrap();
            check_refines(&before, &run_outcome(m, drv, &args, 200_000)).unwrap_or_else(|e| panic!("{what} n={n}: {e}"));
        }
    }
}

#[test]
fn f64x3_length_vectorizes_and_refines() {
    for fields in [[0, 1, 2], [2, 0, 1]] {
        let opt = Records { ty: "f64", fields: &fields, ..Default::default() }.check(false, 0..=15);
        let f = kernel_of(&opt);
        let sqrt = |d: &InstData| matches!(d, InstData::VUnary { op: UnaryOp::Sqrt, shape: VecShape::F64x2, .. });
        assert_eq!(count(f, sqrt), 2, "{f}");
        assert_eq!(count(f, |d| matches!(d, InstData::Shuffle { .. })), 6, "one shuffle a field\n{f}");
    }
}

#[test]
fn f32x3_ordered_dot_product_vectorizes_and_refines() {
    for x86_64 in [false, true] {
        let opt = Records { compute: DOT3, sum: true, ..Default::default() }.check(x86_64, 0..=25);
        let f = kernel_of(&opt);
        assert!(count(f, |d| matches!(d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. })) > 0, "{f}");
        // The sum keeps its order: no vector accumulator.
        assert_eq!(count(f, |d| matches!(d, InstData::VReduce { .. })), 0, "{f}");
    }
}

#[test]
fn records_of_four_vectorize_and_refine() {
    let fields = [0, 1, 2, 3];
    for (ty, shuffles) in [("f32", 8), ("f64", 4)] {
        let opt = Records { ty, factor: 4, fields: &fields, compute: NORM4, ..Default::default() }.check(false, 0..=25);
        let f = kernel_of(&opt);
        assert_eq!(count(f, |d| matches!(d, InstData::Shuffle { .. })), 2 * shuffles, "{f}");
    }
    // An alpha nobody reads, and a colour without its green.
    Records { factor: 4, ..Default::default() }.check(false, 0..=25);
    Records { factor: 4, fields: &[3, 0, 2], ..Default::default() }.check(false, 0..=25);
    Records { ty: "f64", factor: 4, fields: &[1, 3, 0], ..Default::default() }.check(false, 0..=15);
    // `b` of two records is in two of the four vectors.
    let opt = Records { ty: "f64", factor: 4, fields: &[1], compute: "r = fmul f0, f0", ..Default::default() }.check(false, 0..=15);
    assert_eq!(v128_load_flags(kernel_of(&opt)).len(), 4);
}

#[test]
fn integer_records_and_avx2_vectorize_and_refine() {
    let mix = "a = imul f0, f1\n  b = bxor f2, f0\n  r = iadd a, b";
    let mix64 = "a = iadd f0, f1\n  b = bxor f2, f0\n  c = isub b, a\n  d = bor c, f1\n  e = iadd d, f2\n  r = bxor e, a";
    let avx2 = " target_features \"avx2\"";
    Records { ty: "i32", compute: mix, ..Default::default() }.check(true, 0..=25);
    Records { ty: "i64", compute: mix64, ..Default::default() }.check(true, 0..=15);
    for (ty, factor, fields) in [("f32", 3, [0, 1, 2]), ("f32", 4, [2, 0, 1]), ("f64", 3, [1, 2, 0]), ("f64", 4, [3, 0, 2])] {
        let opt = Records { ty, factor, fields: &fields, feat: avx2, ..Default::default() }.check(true, 0..=33);
        assert!(has_v256(&opt, "kernel"), "{ty} {factor}");
    }
}

#[test]
fn partial_records_never_read_past_the_last_field() {
    // The vector loads of `x, y` cover the `z` of their last record, which the
    // block handed to the kernel does not have.
    let product = "a = fmul f0, f1\n  r = fadd a, f0";
    let mul_add = "a = fmul f0, f0\n  b = fmul f1, f1\n  c = fadd a, b\n  d = fsub c, f0\n  r = sqrt.T d";
    for (ty, factor, fields, compute) in [
        ("f32", 3, [0, 1], product),
        ("f32", 3, [1, 2], product),
        ("f32", 3, [1, 0], product),
        ("f32", 4, [0, 1], product),
        ("f32", 4, [1, 2], product),
        ("f64", 3, [0, 1], mul_add),
        ("f64", 4, [1, 2], mul_add),
    ] {
        for checked in [false, true] {
            let records = Records { ty, factor, fields: &fields, compute, checked, ..Default::default() };
            for x86_64 in [false, true] {
                let opt = records.check(x86_64, 0..=25);
                let f = kernel_of(&opt);
                assert!(count(f, |d| matches!(d, InstData::Binary { op: BinaryOp::Umax, .. })) >= 2, "{f}");
            }
        }
    }
    // The last field is there, the one before it is not: nothing to hold back.
    let opt = Records { fields: &[0, 2], compute: product, ..Default::default() }.check(false, 0..=25);
    let f = kernel_of(&opt);
    assert_eq!(count(f, |d| matches!(d, InstData::Binary { op: BinaryOp::Umax, .. })), 1, "{f}");
}

#[test]
fn neighbouring_records_are_two_groups() {
    // The length of `v[i + 1] - v[i]`.
    let compute = "x = fsub f3, f0\n  y = fsub f4, f1\n  w = fsub f5, f2\n  a = fmul x, x\n  b = fmul y, y\n  c = fmul w, w\n  ab = fadd a, b\n  s = fadd ab, c\n  r = sqrt.T s";
    let opt = Records { fields: &[0, 1, 2, 3, 4, 5], compute, ..Default::default() }.check(false, 0..=25);
    assert_eq!(v128_load_flags(kernel_of(&opt)).len(), 12);
    // Without the last `z` the second group is partial.
    let partial = "x = fsub f3, f0\n  y = fsub f4, f1\n  a = fmul x, x\n  b = fmul y, y\n  ab = fadd a, b\n  s = fadd ab, f2\n  r = sqrt.T s";
    Records { fields: &[0, 1, 2, 3, 4], compute: partial, ..Default::default() }.check(false, 0..=25);
}

#[test]
fn records_overlapping_the_output_run_scalar() {
    let product = "a = fmul f0, f1\n  r = fadd a, f0";
    for (ty, factor, fields, compute) in
        [("f32", 3, &[0, 1, 2][..], NORM3), ("f32", 3, &[0, 1][..], product), ("f64", 3, &[2, 0, 1][..], NORM3), ("f32", 4, &[0, 1, 2][..], NORM3)]
    {
        let records = Records { ty, factor, fields, compute, noalias: "", ..Default::default() };
        records.check(false, 0..=25);
        let src = records.source();
        let (orig, opt, changed) = run_loop_vec_for_target(&src, true, OptLevel::O3);
        assert!(changed);
        let b = records.bytes();
        let drv = orig.decls.func_by_name("overlap").unwrap();
        for n in [0, 1, 2, 4, 5, 8, 9, 12, 16, 17, 20] {
            // Around both ends of what the loop reads: `n * factor * b` bytes.
            let ends = [0, n * b, n * factor * b, -n * b];
            for d in ends.iter().flat_map(|e| (-5..=5).map(move |k| e + k * b)) {
                let args = [Val::i64(n), Val::i64(d)];
                let before = run_outcome(&orig, drv, &args, 200_000);
                assert!(before.result.is_ok(), "n={n} d={d}: {:?}", before.result);
                check_refines(&before, &run_outcome(&opt, drv, &args, 200_000))
                    .unwrap_or_else(|e| panic!("n={n} d={d}: {e}\n{}", kernel_of(&opt)));
            }
        }
    }
}

#[test]
fn wide_record_loads_keep_only_the_flags_they_can() {
    let flags_of = |fields: &[i64], flags: &str| {
        let opt = Records { fields, flags, compute: if fields.len() == 3 { NORM3 } else { "a = fmul f0, f1\n  r = fadd a, f0" }, ..Default::default() }
            .check(false, 0..=9);
        v128_load_flags(kernel_of(&opt))
    };
    // `[f32; 3]` is aligned to 4 bytes, and even a record aligned to 16 says
    // nothing about the vectors after the first.
    for flags in flags_of(&[0, 1, 2], "notrap aligned align16 readonly") {
        assert_eq!(flags, MemFlags::NOTRAP.with(MemFlags::READONLY));
    }
    for flags in flags_of(&[0, 1, 2], "aligned") {
        assert_eq!(flags, MemFlags::default());
    }
    // Somebody else may write the fields in between.
    for flags in flags_of(&[0, 1], "notrap aligned readonly") {
        assert_eq!(flags, MemFlags::NOTRAP);
    }
    // One load that may trap makes the whole record one that may.
    let src = Records::default().source().replace("f1 = load.f32 notrap aligned", "f1 = load.f32 aligned");
    let (_, opt, changed) = run_loop_vec_for_target(&src, true, OptLevel::O3);
    assert!(changed);
    assert!(v128_load_flags(kernel_of(&opt)).iter().all(|&flags| flags == MemFlags::default()));
}

#[test]
fn wasm32_record_loops_bound_the_checked_length() {
    // `dst` may overlap `src`: the guard compares lengths of `12 * K` bytes,
    // which must not wrap 32 bits.
    let src = r#"
ptr32
wasm_simd
data @buf local data align 16 zero 1024
func @kernel(i32, i32, i32) local {
block0(dst: i32, src: i32, n: i32):
  z = iconst.i32 0
  one = iconst.i32 1
  size = iconst.i32 4
  record = iconst.i32 12
  jump block1(z)
block1(i: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = imul i, record
  p = iadd src, off
  f0 = load.f32 notrap aligned p
  f1 = load.f32 notrap aligned p+4
  a = fmul f0, f1
  r = fadd a, f1
  q4 = imul i, size
  q = iadd dst, q4
  store notrap aligned r, q
  ni = iadd i, one
  jump block1(ni)
block3:
  return
}
func @drive(i32, i32) export {
block0(n: i32, d: i32):
  z = iconst.i32 0
  one = iconst.i32 1
  size = iconst.i32 4
  elems = iconst.i32 256
  mid = iconst.i32 256
  buf = symbol_addr @buf
  jump block1(z)
block1(i: i32):
  go = icmp ult i, elems
  brif go, block2, block3
block2:
  v = utof.f32 i
  off = imul i, size
  q = iadd buf, off
  store v, q
  ni = iadd i, one
  jump block1(ni)
block3:
  src = iadd buf, mid
  dst = iadd src, d
  call @kernel(dst, src, n)
  return
}
"#;
    let (orig, opt, changed) = run_loop_vec_for_target(src, false, OptLevel::O3);
    assert!(changed);
    let f = kernel_of(&opt);
    assert_eq!(v128_load_flags(f).len(), 6, "{f}");
    let is_limit = |d: &InstData| matches!(*d, InstData::Iconst { imm, .. } if imm as u32 == u32::MAX / 12);
    assert_eq!(count(f, is_limit), 1, "{f}");
    assert!(f.layout_insts().all(|(_, i)| crate::vectorize::wasm_simd_ok(f.inst(i))), "{f}");
    let drv = orig.decls.func_by_name("drive").unwrap();
    for n in [0, 1, 8, 9, 16, 17, 20] {
        for d in (-96..=256).step_by(4) {
            let args = [Val::i32(n), Val::i32(d)];
            let before = run_outcome(&orig, drv, &args, 50_000);
            assert!(before.result.is_ok(), "n={n} d={d}: {:?}", before.result);
            check_refines(&before, &run_outcome(&opt, drv, &args, 50_000)).unwrap_or_else(|e| panic!("n={n} d={d}: {e}\n{f}"));
        }
    }
}

#[test]
fn unprofitable_record_loops_stay_scalar() {
    let copy = "a = bitcast.i32 f0\n  r = bitcast.f32 a";
    let scale = "r = fmul f0, f0";
    let product = "r = fmul f0, f1";
    let add3 = "a = fadd f0, f1\n  r = fadd a, f2";
    let on = |records: Records| [true, false].map(|x86_64| records.vectorizes(x86_64));
    // One field of four takes four loads and three shuffles for four lanes.
    // A shuffle counts twice on x86-64.
    assert_eq!(on(Records { factor: 4, fields: &[1], compute: copy, ..Default::default() }), [false, false]);
    assert_eq!(on(Records { factor: 4, fields: &[1], compute: scale, ..Default::default() }), [false, true]);
    assert_eq!(on(Records { fields: &[1], compute: copy, ..Default::default() }), [false, true]);
    assert_eq!(on(Records { ty: "f64", fields: &[0, 1], compute: product, ..Default::default() }), [false, true]);
    assert_eq!(on(Records { fields: &[0, 1], compute: product, ..Default::default() }), [true, true]);
    assert_eq!(on(Records { compute: add3, ..Default::default() }), [true, true]);
    assert_eq!(on(Records::default()), [true, true]);
    // An ordered sum takes its lanes apart again.
    assert_eq!(on(Records { fields: &[0, 1], compute: product, sum: true, ..Default::default() }), [false, false]);
    assert_eq!(on(Records { ty: "f64", fields: &[1], compute: scale, sum: true, ..Default::default() }), [false, false]);
    // Longer records.
    assert_eq!(on(Records { factor: 5, ..Default::default() }), [false, false]);
    assert_eq!(on(Records { factor: 6, ..Default::default() }), [false, false]);
}

#[test]
fn records_next_to_a_widening_product_stay_scalar() {
    // `acc += x[i] as i64 * y[i] as i64` takes vectors that fill whole parts,
    // which a sum of the fields of records in the same loop does not give it.
    // Either of the two may be classified first.
    let kernel = |params: &str, init: &str, next: &str, records: bool| {
        let stride = if records { 12 } else { 4 };
        format!(
            r#"
func @kernel(i64, i64, i64, i64) -> i64 local {{
block0(a: i64, b: i64, src: i64, n: i64):
  z = iconst.i64 0
  z32 = iconst.i32 0
  one = iconst.i64 1
  four = iconst.i64 4
  record = iconst.i64 {stride}
  jump block1(z, {init})
block1(i: i64, {params}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = imul i, four
  pa = iadd a, off
  pb = iadd b, off
  x = load.i32 notrap aligned pa
  y = load.i32 notrap aligned pb
  wx = sext.i64 x
  wy = sext.i64 y
  prod = imul wx, wy
  acc2 = iadd acc, prod
  roff = imul i, record
  p = iadd src, roff
  f0 = load.i32 notrap aligned p
  f1 = load.i32 notrap aligned p+4
  f2 = load.i32 notrap aligned p+8
  s01 = iadd f0, f1
  s = iadd s01, f2
  sum2 = iadd sum, s
  ni = iadd i, one
  jump block1(ni, {next})
block3:
  t = sext.i64 sum
  r = iadd acc, t
  return r
}}
"#
        )
    };
    for (params, init, next) in [("acc: i64, sum: i32", "z, z32", "acc2, sum2"), ("sum: i32, acc: i64", "z32, z", "sum2, acc2")] {
        for records in [false, true] {
            let src = kernel(params, init, next, records);
            let changed = run_loop_vec_for_arch(&src, "aarch64", OptLevel::O3).2;
            // Contiguous loads instead of the records do vectorize.
            assert_eq!(changed, !records, "{src}");
        }
    }
}

#[test]
fn avx2_joins_the_halves_of_records_only_when_it_pays() {
    let feat = " target_features \"avx2\"";
    let is_join = |d: &InstData| matches!(d, InstData::VConcat { .. });
    // Seven operations on three fields: 256-bit vectors save more than the
    // three joins cost.
    let opt = Records { feat, ..Default::default() }.check(true, 0..=33);
    let f = kernel_of(&opt);
    assert!(has_v256(&opt, "kernel"), "{f}");
    assert_eq!(count(f, is_join) * 6, v128_load_flags(f).len() * 3, "a join a field\n{f}");
    // Two additions and a store do not: 128-bit vectors.
    let opt = Records { compute: "a = fadd f0, f1\n  r = fadd a, f2", feat, ..Default::default() }.check(true, 0..=33);
    let f = kernel_of(&opt);
    assert!(!has_v256(&opt, "kernel"), "{f}");
    assert_eq!(count(f, is_join), 0, "{f}");
}

#[test]
fn fuzz_record_loops() {
    let mut vectorized = 0;
    for seed in 0..150u64 {
        let mut rng = Rng::new(seed ^ 0x3a05);
        let ty = ["f32", "f64", "i32", "i64"][rng.below(4) as usize];
        let factor = 3 + rng.below(2) as i64;
        // Any fields in any order, some of the next record, some twice.
        let reach = if rng.chance(1, 4) { 2 * factor } else { factor };
        let fields: Vec<i64> = (0..2 + rng.below(4)).map(|_| rng.below(reach as u64) as i64).collect();
        let ops: &[&str] = if ty.starts_with('f') { &["fadd", "fsub", "fmul"] } else { &["iadd", "isub", "bxor", "umin"] };
        let mut compute = String::from("t0 = ") + ops[0] + " f0, f1\n";
        let steps = 4 + rng.below(6);
        for k in 1..=steps {
            let op = ops[rng.below(ops.len() as u64) as usize];
            let f = rng.below(fields.len() as u64);
            writeln!(compute, "  t{k} = {op} t{}, f{f}", k - 1).unwrap();
        }
        write!(compute, "  r = {} t{steps}, f0", ops[1]).unwrap();
        let records = Records {
            ty,
            factor,
            fields: &fields,
            compute: &compute,
            sum: ty.starts_with('f') && rng.chance(1, 4),
            feat: if rng.chance(1, 3) { " target_features \"avx2\"" } else { "" },
            noalias: if rng.chance(1, 2) { NOALIAS } else { "" },
            checked: rng.chance(1, 3),
            ..Default::default()
        };
        // It may decline: `umin` of 64-bit lanes has no x86-64 form.
        let x86_64 = rng.chance(1, 2);
        if records.vectorizes(x86_64) {
            vectorized += 1;
            records.check(x86_64, 0..=20);
        }
    }
    assert!(vectorized >= 75, "only {vectorized} of 150 record loops vectorized");
}
