//! Bounded, deterministic differential fuzzers and negative controls for Wave 29
//! `coiv`, `eqprop`, `hoist`, and `search_vec` rewrites.
//!
//! Default counts keep `cargo test -p forge-opt` fast; override with
//! `FORGE_LCP_FUZZ_N=<count>` (and `FORGE_LCP_FUZZ_SEED=<seed>`) for long runs.

use crate::{OptLevel, PassCtx};
use forge_interp::{Interpreter, Trap, Val, run_outcome};
use forge_ir::{parse::parse_module, verify::verify_module, *};
use std::collections::BTreeMap;
use std::fmt::Write;

struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Self {
        Rng(s.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn n(&mut self, n: usize) -> usize {
        ((self.next() >> 33) as usize) % n
    }
    fn p(&mut self, pct: usize) -> bool {
        self.n(100) < pct
    }
}

fn env_n(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn val(ty: Type, x: u64) -> Val {
    let mask = if ty.bits() >= 64 { u64::MAX as u128 } else { (1u128 << ty.bits()) - 1 };
    Val::new(ty, (x as u128) & mask)
}

fn refines(o: &forge_interp::Outcome, n: &forge_interp::Outcome) -> Result<(), String> {
    if matches!(o.result, Err(Trap::StepLimit)) {
        for (a, b) in o.log.iter().zip(&n.log) {
            if a != b {
                return Err(format!("log prefix differs: {a:?} vs {b:?}"));
            }
        }
        return Ok(());
    }
    forge_interp::check_refines(o, n)
}

fn show(m: &Module, id: FuncId) -> String {
    forge_ir::print::function_to_string(m.bodies[id.index()].as_ref().unwrap(), None)
}

fn coiv_run(src: &str) -> Result<(Module, Module, FuncId, bool), String> {
    let orig = parse_module(src).map_err(|e| format!("parse {e}\n{src}"))?;
    verify_module(&orig).map_err(|e| format!("gen verify {e}\n{src}"))?;
    let mut m = orig.clone();
    m.decls.x86_64 = true;
    let id = m.decls.func_by_name("f").unwrap();
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
    let ch = crate::run_pass("coiv", m.bodies[id.index()].as_mut().unwrap(), &cx);
    Ok((orig, m, id, ch))
}

fn put_slice(it: &mut Interpreter, buf: &[u8], len: usize) -> u64 {
    let p = it.mem.malloc(buf.len() as u64).unwrap();
    if !buf.is_empty() {
        it.mem.slice_mut(p, buf.len() as u64).unwrap().copy_from_slice(buf);
    }
    let s = it.mem.malloc(16).unwrap();
    it.mem.write_uint(s, 8, p as u128).unwrap();
    it.mem.write_uint(s + 8, 8, len as u128).unwrap();
    s
}

// ---------------------------------------------------------------------------
// eqprop arbitrary CFG fuzzer
// ---------------------------------------------------------------------------

fn gen_cfg(r: &mut Rng, ty: Type, log: bool) -> String {
    let t = format!("{ty}");
    let nb = 2 + r.n(8);
    let np: Vec<usize> = (0..nb).map(|b| if b == 0 { 3 } else { [0, 1, 1, 2, 2, 3][r.n(6)] }).collect();
    let mut succ: Vec<Vec<usize>> = vec![];
    for b in 0..nb {
        let k = r.n(100);
        let tgt = |r: &mut Rng| -> usize {
            if r.p(70) && b + 1 < nb { b + 1 + r.n((nb - b - 1).min(3)) } else { 1 + r.n(nb - 1) }
        };
        if b == nb - 1 || (k < 8 && b > 0) {
            if b == nb - 1 && r.p(50) {
                let x = tgt(r);
                succ.push(vec![x]);
            } else {
                succ.push(vec![]);
            }
        } else if k < 30 {
            let x = tgt(r);
            succ.push(vec![x]);
        } else {
            let (x, y) = (tgt(r), tgt(r));
            succ.push(vec![x, y]);
        }
    }
    if !succ.iter().any(|s| s.is_empty()) {
        succ[nb - 1] = vec![];
    }
    let mut reach = vec![false; nb];
    let mut st = vec![0];
    reach[0] = true;
    while let Some(b) = st.pop() {
        for &s in &succ[b] {
            if !reach[s] {
                reach[s] = true;
                st.push(s);
            }
        }
    }
    let full = (1u32 << nb) - 1;
    let mut dom = vec![full; nb];
    dom[0] = 1;
    loop {
        let mut ch = false;
        for b in 1..nb {
            if !reach[b] {
                dom[b] = 1 << b;
                continue;
            }
            let mut d = full;
            for p in 0..nb {
                if reach[p] && succ[p].contains(&b) {
                    d &= dom[p];
                }
            }
            let d = d | (1 << b);
            if d != dom[b] {
                dom[b] = d;
                ch = true;
            }
        }
        if !ch {
            break;
        }
    }
    let hot = r.p(75);
    let mut order: Vec<usize> = (0..nb).collect();
    order.sort_by_key(|&b| dom[b].count_ones());
    let mut avail: Vec<Vec<String>> = vec![vec![]; nb];
    let mut cmps: Vec<Vec<(String, String, String)>> = vec![vec![]; nb];
    let mut text: Vec<String> = vec![String::new(); nb];
    let mut nv = 0usize;
    let maxv = if ty.bits() == 64 { u64::MAX } else { (1u64 << ty.bits()) - 1 };
    for &b in &order {
        let mut own: Vec<String> = (0..np[b]).map(|i| format!("p{b}_{i}")).collect();
        let doms: Vec<usize> = (0..nb).filter(|&d| d != b && ((dom[b] >> d) & 1 == 1) && reach[b]).collect();
        let mut out = String::new();
        let mut acc = format!("acc{b}");
        let mut mycmps = vec![];
        let pick = |r: &mut Rng, own: &[String], avail: &[Vec<String>]| -> String {
            if !own.is_empty() && (doms.is_empty() || r.p(55)) {
                return own[r.n(own.len())].clone();
            }
            let all: Vec<&String> = doms.iter().flat_map(|&d| avail[d].iter()).collect();
            if all.is_empty() {
                return own.first().cloned().unwrap_or_default();
            }
            all[r.n(all.len())].clone()
        };
        let mut fresh = || {
            nv += 1;
            format!("v{nv}")
        };
        if (!reach[b] && own.is_empty()) || (own.is_empty() && doms.iter().all(|&d| avail[d].is_empty())) {
            let v = fresh();
            writeln!(out, "  {v} = iconst.{t} 1").unwrap();
            own.push(v);
        }
        let ni = 1 + r.n(5);
        for _ in 0..ni {
            let a = pick(r, &own, &avail);
            let c = pick(r, &own, &avail);
            let v = fresh();
            match r.n(16) {
                0 | 1 => {
                    let k = fresh();
                    let kv = [0, 1, 1, 2, 3, 7, 8, maxv][r.n(8)];
                    writeln!(out, "  {k} = iconst.{t} {}", kv as i64).unwrap();
                    writeln!(out, "  {v} = iadd {a}, {k}").unwrap();
                    own.push(k);
                }
                2 => {
                    let k = fresh();
                    let kv = [1, 1, 2, 3, 8][r.n(5)];
                    writeln!(out, "  {k} = iconst.{t} {kv}").unwrap();
                    writeln!(out, "  {v} = isub {a}, {k}").unwrap();
                    own.push(k);
                }
                3..=5 => writeln!(out, "  {v} = umin {a}, {c}").unwrap(),
                6 => writeln!(out, "  {v} = band {a}, {c}").unwrap(),
                7 => writeln!(out, "  {v} = isub {a}, {c}").unwrap(),
                8 | 9 => {
                    let q = fresh();
                    let cc = ["ult", "ule", "ugt", "uge", "slt"][r.n(5)];
                    writeln!(out, "  {q} = icmp {cc} {a}, {c}").unwrap();
                    let (x, y) = if r.p(50) { (&a, &c) } else { (&c, &a) };
                    writeln!(out, "  {v} = select {q}, {x}, {y}").unwrap();
                }
                10 => {
                    let q = fresh();
                    let k = fresh();
                    let kv = [1, 2, 3][r.n(3)];
                    writeln!(out, "  {q} = ctz.{t} {a}\n  {k} = iconst.{t} {kv}\n  {v} = ushr {q}, {k}").unwrap();
                    own.push(q);
                }
                11 => writeln!(out, "  {v} = umax {a}, {c}").unwrap(),
                12 => writeln!(out, "  {v} = iadd {a}, {c}").unwrap(),
                13 => {
                    let kv = [0, 1, 2, 4, 8, 16, maxv][r.n(7)];
                    writeln!(out, "  {v} = iconst.{t} {}", kv as i64).unwrap();
                }
                _ => {
                    let cc = ["ult", "ule", "ugt", "uge"][r.n(4)];
                    writeln!(out, "  {v} = icmp {cc} {a}, {c}").unwrap();
                    mycmps.push((v.clone(), a, c));
                }
            }
            if mycmps.last().is_none_or(|m: &(String, String, String)| m.0 != v) {
                own.push(v);
            }
        }
        let prior: Vec<(String, String)> = doms.iter().flat_map(|&d| cmps[d].iter().map(|m| (m.1.clone(), m.2.clone()))).collect();
        for _ in 0..1 + r.n(3) {
            let (mut a, mut c) = (pick(r, &own, &avail), pick(r, &own, &avail));
            if hot && np[b] >= 2 && r.p(45) {
                let i = r.n(np[b]);
                let j = r.n(np[b]);
                a = format!("p{b}_{i}");
                if i != j {
                    c = format!("p{b}_{j}");
                }
            } else if hot && !prior.is_empty() && r.p(60) {
                let x = prior[r.n(prior.len())].clone();
                a = x.0;
                c = x.1;
            }
            let v = fresh();
            let cc = ["ult", "ule", "ugt", "uge", "ule", "ult", "eq", "ne"][r.n(8)];
            writeln!(out, "  {v} = icmp {cc} {a}, {c}").unwrap();
            mycmps.push((v, a, c));
        }
        for (v, _, _) in &mycmps {
            let (e, m, k, s) = (fresh(), fresh(), fresh(), fresh());
            writeln!(out, "  {e} = uext.i64 {v}\n  {k} = iconst.i64 3\n  {m} = imul {acc}, {k}\n  {s} = iadd {m}, {e}").unwrap();
            if log {
                writeln!(out, "  call @obs({e})").unwrap();
            }
            acc = s;
        }
        let mut extra = String::new();
        let mut args = |r: &mut Rng, s: usize, own: &[String], avail: &[Vec<String>]| -> String {
            let mut v = vec![acc.clone()];
            for i in 0..np[s] {
                let back = reach[b] && ((dom[b] >> s) & 1 == 1);
                if hot && back && r.p(80) {
                    let q = format!("p{s}_{i}");
                    let (k, w) = (fresh(), fresh());
                    match r.n(6) {
                        0 => v.push(q),
                        1 | 2 => {
                            writeln!(extra, "  {k} = iconst.{t} 1\n  {w} = iadd {q}, {k}").unwrap();
                            v.push(w);
                        }
                        3 | 4 => {
                            let kv = [1, 2, 3][r.n(3)];
                            writeln!(extra, "  {k} = iconst.{t} {kv}\n  {w} = isub {q}, {k}").unwrap();
                            v.push(w);
                        }
                        _ => {
                            let o = pick(r, own, avail);
                            writeln!(extra, "  {w} = umin {q}, {o}").unwrap();
                            v.push(w);
                        }
                    }
                } else if hot && r.p(40) {
                    let k = fresh();
                    writeln!(extra, "  {k} = iconst.{t} {}", [0, 0, 0, 1][r.n(4)]).unwrap();
                    v.push(k);
                } else {
                    v.push(pick(r, own, avail));
                }
            }
            format!("block{s}({})", v.join(", "))
        };
        match succ[b].len() {
            0 => writeln!(out, "  return {acc}").unwrap(),
            1 => {
                let a = args(r, succ[b][0], &own, &avail);
                out += &extra;
                writeln!(out, "  jump {a}").unwrap();
            }
            _ => {
                let (a0, a1) = (args(r, succ[b][0], &own, &avail), args(r, succ[b][1], &own, &avail));
                out += &extra;
                let mut pool: Vec<String> = mycmps.iter().map(|m| m.0.clone()).collect();
                for &d in &doms {
                    pool.extend(cmps[d].iter().map(|m| m.0.clone()));
                }
                if r.p(10) {
                    pool.push(pick(r, &own, &avail));
                }
                let c = if r.p(70) { mycmps[r.n(mycmps.len())].0.clone() } else { pool[r.n(pool.len())].clone() };
                writeln!(out, "  brif {c}, {a0}, {a1}").unwrap();
            }
        }
        text[b] = out;
        avail[b] = own;
        cmps[b] = mycmps;
    }
    let mut s = format!("decl @obs(i64) import\nfunc @f({t}, {t}, {t}) -> i64 export {{\n");
    for &b in &order {
        let ps: Vec<String> = (0..np[b]).map(|i| format!("p{b}_{i}: {t}")).collect();
        if b == 0 {
            writeln!(s, "block0({}):\n  acc0 = iconst.i64 7", ps.join(", ")).unwrap();
        } else {
            let mut v = vec![format!("acc{b}: i64")];
            v.extend(ps);
            writeln!(s, "block{b}({}):", v.join(", ")).unwrap();
        }
        s += &text[b];
    }
    s + "}\n"
}

fn eqfuzz(ty: Type, count: usize, seed: u64, full: bool, max_fail: usize) -> (usize, usize, Vec<String>) {
    let (mut changed_n, mut cmp_n, mut fails) = (0, 0, vec![]);
    let mut bad_gen = 0;
    for i in 0..count {
        let mut r = Rng::new(seed + i as u64);
        let log = r.p(50);
        let src = gen_cfg(&mut r, ty, log);
        let orig = parse_module(&src).unwrap_or_else(|e| panic!("gen parse: {e}\n{src}"));
        if let Err(e) = verify_module(&orig) {
            bad_gen += 1;
            if bad_gen > 5 {
                panic!("gen verify: {e}\n{src}");
            }
            continue;
        }
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let ch = {
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            if full { crate::eqprop::run(f, &cx) } else { crate::eqprop::run_ule_and_nowrap(f) }
        };
        if !ch {
            continue;
        }
        changed_n += 1;
        if let Err(e) = verify_module(&m) {
            fails.push(format!("seed {} verify: {e}\n{src}", seed + i as u64));
            continue;
        }
        let pool = [0u64, 1, 2, 3, 4, 7, 8, 9, 100, 126, 127, 128, 129, 248, 253, 254, 255, u64::MAX, u64::MAX - 1, 1 << 63];
        for _ in 0..20 {
            let a: Vec<Val> = (0..3).map(|_| val(ty, if r.p(75) { pool[r.n(pool.len())] } else { r.next() })).collect();
            let o = run_outcome(&orig, id, &a, 3000);
            let n = run_outcome(&m, id, &a, 3500);
            cmp_n += 1;
            if let Err(e) = refines(&o, &n) {
                fails.push(format!("seed {} args {a:?}: {e}\n--- original\n{src}\n--- optimized\n{}", seed + i as u64, show(&m, id)));
                break;
            }
        }
        if fails.len() >= max_fail {
            break;
        }
    }
    (changed_n, cmp_n, fails)
}

#[test]
fn eqprop_cfg_fuzz() {
    let n = env_n("FORGE_LCP_FUZZ_N", 200);
    let seed = env_n("FORGE_LCP_FUZZ_SEED", 1) as u64 * 1_000_000_007;
    let mut bad = 0;
    for (ty, full) in [(Type::I8, false), (Type::I8, true), (Type::I64, false), (Type::I16, true), (Type::I32, false)] {
        let k = if ty == Type::I8 { n } else { (n / 3).max(40) };
        let (c, cmp, fails) = eqfuzz(ty, k, seed + (ty.bits() as u64) * 77_777_777, full, 3);
        eprintln!("eqprop_cfg {ty} full={full}: {k} fns, {c} changed, {cmp} runs, {} fails", fails.len());
        for f in &fails {
            eprintln!("FAIL {f}");
        }
        bad += fails.len();
    }
    assert_eq!(bad, 0);
}

// ---------------------------------------------------------------------------
// eqprop structured loop fuzzer
// ---------------------------------------------------------------------------

fn gen_loop(r: &mut Rng, ty: Type) -> String {
    let t = format!("{ty}");
    let mut nv = 0;
    let mut f = || {
        nv += 1;
        format!("t{nv}")
    };
    let mut s = format!(
        "decl @obs(i64) import\nfunc @f({t}, {t}, {t}) -> i64 export {{\nblock0(a: {t}, b: {t}, c: {t}):\n  z = iconst.{t} 0\n  one = iconst.{t} 1\n  two = iconst.{t} 2\n  k8 = iconst.{t} 8\n  acc0 = iconst.i64 7\n"
    );
    let inv = ["a", "b", "c", "k8", "z", "one"];
    let ccs = ["ult", "ule", "ugt", "uge"];
    let obs = |s: &mut String, f: &mut dyn FnMut() -> String, acc: &str, c: &str| -> String {
        let (e, k, m, o) = (f(), f(), f(), f());
        writeln!(s, "  {e} = uext.i64 {c}\n  {k} = iconst.i64 3\n  {m} = imul {acc}, {k}\n  {o} = iadd {m}, {e}").unwrap();
        o
    };
    let i0 = ["z", "z", "z", "one", "a"][r.n(5)];
    let j0 = inv[r.n(4)];
    let k0 = inv[r.n(6)];
    let irr = r.p(15);
    let inner = r.p(45);
    if irr {
        writeln!(s, "  gi = icmp ult a, b\n  brif gi, block1(acc0, {i0}, {j0}, {k0}), block2(acc0, {}, {}, {})", inv[r.n(6)], inv[r.n(6)], inv[r.n(6)]).unwrap();
    } else if r.p(40) {
        let x = inv[r.n(4)];
        writeln!(s, "  gi = icmp {} {i0}, {x}\n  brif gi, block1(acc0, {i0}, {j0}, {k0}), block9(acc0, {i0}, {j0}, {k0})", ccs[r.n(4)]).unwrap();
    } else {
        writeln!(s, "  jump block1(acc0, {i0}, {j0}, {k0})").unwrap();
    }
    writeln!(s, "block1(acc1: i64, i: {t}, j: {t}, k: {t}):").unwrap();
    let u = match r.n(9) {
        0..=2 => "j".to_string(),
        3 => {
            let x = inv[r.n(6)];
            writeln!(s, "  u = umin j, {x}").unwrap();
            "u".into()
        }
        4 => {
            writeln!(s, "  u = isub j, {}", ["one", "two"][r.n(2)]).unwrap();
            "u".into()
        }
        5 => {
            writeln!(s, "  u = umin j, k").unwrap();
            "u".into()
        }
        6 => {
            writeln!(s, "  u = band j, {}", inv[r.n(6)]).unwrap();
            "u".into()
        }
        7 => "k".into(),
        _ => inv[r.n(4)].to_string(),
    };
    let l = if r.p(75) {
        "i".to_string()
    } else {
        writeln!(s, "  l = iadd i, {}", ["one", "two"][r.n(2)]).unwrap();
        "l".into()
    };
    let cc = ccs[r.n(4)];
    let (x, y) = if cc.starts_with("ul") { (&l, &u) } else { (&u, &l) };
    writeln!(s, "  hc = icmp {cc} {x}, {y}").unwrap();
    let mut acc1 = "acc1".to_string();
    if r.p(40) {
        let c = f();
        writeln!(s, "  {c} = icmp {} i, {u}", ccs[r.n(4)]).unwrap();
        acc1 = obs(&mut s, &mut f, &acc1, &c);
    }
    writeln!(s, "  brif hc, block2({acc1}, i, j, k), block9({acc1}, i, j, k)").unwrap();
    writeln!(s, "block2(acc2: i64, m: {t}, n: {t}, o: {t}):").unwrap();
    let (bi, bj, bk, bu) = if irr {
        ("m", "n", "o", "n".to_string())
    } else {
        (["i", "m"][r.n(2)], ["j", "n"][r.n(2)], ["k", "o"][r.n(2)], u)
    };
    let upd = |r: &mut Rng, s: &mut String, f: &mut dyn FnMut() -> String, v: &str, others: &[&str], down: bool| -> String {
        let q = f();
        match r.n(12) {
            0..=4 => {
                writeln!(s, "  {q} = {} {v}, {}", if down { "isub" } else { "iadd" }, ["one", "two"][r.n(2)]).unwrap();
                q
            }
            5 | 6 => v.to_string(),
            7 => {
                writeln!(s, "  {q} = umin {v}, {}", others[r.n(others.len())]).unwrap();
                q
            }
            8 => {
                let w = f();
                writeln!(s, "  {w} = iadd {v}, one\n  {q} = umin {w}, {}", others[r.n(others.len())]).unwrap();
                q
            }
            9 => others[r.n(others.len())].to_string(),
            10 => {
                writeln!(s, "  {q} = {} {v}, one", if down { "iadd" } else { "isub" }).unwrap();
                q
            }
            _ => {
                writeln!(s, "  {q} = isub {v}, {}", others[r.n(others.len())]).unwrap();
                q
            }
        }
    };
    let mut acc = "acc2".to_string();
    let oth: Vec<&str> = vec![bi, bj, bk, &bu, "a", "b", "one"];
    let cmp = |r: &mut Rng, s: &mut String, f: &mut dyn FnMut() -> String, pool: &[&str]| -> String {
        let c = f();
        let (x, y) = if r.p(60) {
            (pool[0], pool[1 + r.n(pool.len() - 1)])
        } else {
            (pool[r.n(pool.len())], pool[r.n(pool.len())])
        };
        writeln!(s, "  {c} = icmp {} {x}, {y}", ccs[r.n(4)]).unwrap();
        c
    };
    if r.p(60) {
        let c = cmp(r, &mut s, &mut f, &oth);
        acc = obs(&mut s, &mut f, &acc, &c);
    }
    let (mut ii, mut jj) = (bi.to_string(), bj.to_string());
    if inner {
        let p0 = [bi, "z", "z"][r.n(3)];
        let q0 = [bj, &bu, "a"][r.n(3)];
        writeln!(s, "  jump block3({acc}, {p0}, {q0})\nblock3(acc3: i64, p: {t}, q: {t}):").unwrap();
        let w = ["q", &bu, bj][r.n(3)];
        writeln!(s, "  ic = icmp {} p, {w}\n  brif ic, block4, block5\nblock4:", ["ult", "ule"][r.n(2)]).unwrap();
        let mut o4: Vec<&str> = vec!["p", "q", w];
        o4.extend(&oth);
        let c = cmp(r, &mut s, &mut f, &o4);
        let a4 = obs(&mut s, &mut f, "acc3", &c);
        let p1 = upd(r, &mut s, &mut f, "p", &o4, false);
        let q1 = upd(r, &mut s, &mut f, "q", &o4, true);
        writeln!(s, "  jump block3({a4}, {p1}, {q1})\nblock5:").unwrap();
        let c = cmp(r, &mut s, &mut f, &o4);
        acc = obs(&mut s, &mut f, "acc3", &c);
        if r.p(40) {
            ii = "p".into();
        }
        if r.p(30) {
            jj = "q".into();
        }
    }
    let i1 = upd(r, &mut s, &mut f, &ii, &oth, false);
    let j1 = upd(r, &mut s, &mut f, &jj, &oth, true);
    let k1 = upd(r, &mut s, &mut f, bk, &oth, r.0 & 64 != 0);
    let po: Vec<&str> = vec![&i1, &j1, &bu, &k1, bi, bj];
    if r.p(50) {
        let c = cmp(r, &mut s, &mut f, &po);
        acc = obs(&mut s, &mut f, &acc, &c);
    }
    match r.n(4) {
        0 => {
            let c = cmp(r, &mut s, &mut f, &po);
            writeln!(s, "  brif {c}, block1({acc}, {i1}, {j1}, {k1}), block9({acc}, {i1}, {j1}, {k1})").unwrap();
        }
        1 => {
            let c = cmp(r, &mut s, &mut f, &po);
            writeln!(s, "  brif {c}, block1({acc}, {i1}, {j1}, {k1}), block1({acc}, {i1}, {bj}, {bk})").unwrap();
        }
        _ => writeln!(s, "  jump block1({acc}, {i1}, {j1}, {k1})").unwrap(),
    }
    writeln!(s, "block9(acc9: i64, xi: {t}, xj: {t}, xk: {t}):").unwrap();
    let mut acc = "acc9".to_string();
    for _ in 0..3 {
        let c = cmp(r, &mut s, &mut f, &["xi", "xj", "xk", "a", "b", "one"]);
        acc = obs(&mut s, &mut f, &acc, &c);
    }
    s + &format!("  return {acc}\n}}\n")
}

fn loopfuzz(ty: Type, count: usize, seed: u64, full: bool, max_fail: usize) -> (usize, usize, Vec<String>) {
    let (mut ch_n, mut runs, mut fails) = (0, 0, vec![]);
    for i in 0..count {
        let mut r = Rng::new(seed + i as u64);
        let src = gen_loop(&mut r, ty);
        let orig = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&orig).unwrap_or_else(|e| panic!("gen {e}\n{src}"));
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let ch = {
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            if i % 2 == 0 {
                crate::run_pass("cfg_simplify", f, &cx);
            }
            if full { crate::eqprop::run(f, &cx) } else { crate::eqprop::run_ule_and_nowrap(f) }
        };
        if !ch {
            continue;
        }
        ch_n += 1;
        if let Err(e) = verify_module(&m) {
            fails.push(format!("seed {} verify {e}\n{src}", seed + i as u64));
            continue;
        }
        let pool = [0u64, 1, 2, 3, 4, 5, 7, 8, 9, 127, 128, 253, 254, 255, u64::MAX];
        for _ in 0..25 {
            let a: Vec<Val> = (0..3).map(|_| val(ty, if r.p(85) { pool[r.n(pool.len())] } else { r.next() })).collect();
            let o = run_outcome(&orig, id, &a, 3000);
            let n = run_outcome(&m, id, &a, 3500);
            runs += 1;
            if let Err(e) = refines(&o, &n) {
                fails.push(format!("seed {} args {a:?}: {e}\n{src}\n--- opt\n{}", seed + i as u64, show(&m, id)));
                break;
            }
        }
        if fails.len() >= max_fail {
            break;
        }
    }
    (ch_n, runs, fails)
}

#[test]
fn eqprop_structured_loop_fuzz() {
    let n = env_n("FORGE_LCP_FUZZ_N", 200);
    let seed = env_n("FORGE_LCP_FUZZ_SEED", 1) as u64 * 1_000_000_009;
    let mut bad = 0;
    for (ty, full) in [(Type::I8, false), (Type::I8, true), (Type::I64, false), (Type::I16, false)] {
        let (c, runs, fails) = loopfuzz(ty, n, seed + (ty.bits() as u64) * 1_000_003, full, 3);
        eprintln!("eqprop_loops {ty} full={full}: {n} fns, {c} changed, {runs} runs, {} fails", fails.len());
        for f in &fails {
            eprintln!("FAIL {f}");
        }
        bad += fails.len();
    }
    assert_eq!(bad, 0);
}

// ---------------------------------------------------------------------------
// coiv: P0 & P1-1 direct repros + fuzzers + full O2/O3 pipeline fuzzers
// ---------------------------------------------------------------------------

#[test]
fn coiv_p0_exit_reads_join_param_directly() {
    // Exact IR shape of `p0_wrong_result.rs`: `block4(tag, val)` has a single
    // `brif stop, block6, block5`, while `block6` reads `val` directly.
    let src = r#"
func @f(i64, i64, i8) -> i64 export {
block0(n: i64, x: i64, stop: i8):
  z = iconst.i64 0
  k0 = iconst.i8 0
  k1 = iconst.i8 1
  jump block1(z, x)
block1(i: i64, a: i64):
  one = iconst.i64 1
  lt = icmp ult i, n
  brif lt, block2, block3
block2:
  i1 = iadd i, one
  jump block4(k1, n)
block3:
  jump block4(k0, a)
block4(tag: i8, val: i64):
  brif stop, block6, block5
block5:
  switch tag, block7 [0: block6, 1: block1(i, val)]
block6:
  eleven = iconst.i64 11
  m = imul val, eleven
  r = iadd m, one
  return r
block7: cold
  trap 1
}
"#;
    let (o, m, id, ch) = coiv_run(src).unwrap();
    assert!(!ch, "coiv must refuse break-redirect when join param is read directly in exit");
    verify_module(&m).unwrap();
    for (n, x) in [(0u64, 1u64), (3, 1), (3, 5)] {
        for stop in [0u64, 1] {
            let args = [Val::u64(n), Val::u64(x), Val::i8(stop as i8)];
            let a = run_outcome(&o, id, &args, 10_000);
            let b = run_outcome(&m, id, &args, 10_000);
            forge_interp::check_refines(&a, &b).unwrap();
        }
    }
}

#[test]
fn coiv_p1_rem_next_used_in_other_back_edge_slot() {
    let src = r#"
func @f(i64, i64) -> i64 export {
block0(n: i64, len: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  m1 = iconst.i64 -1
  brif n, block1(z, n, z), block4(z)
block1(idx: i64, rem: i64, last: i64):
  ok = icmp ult idx, len
  brif ok, block2, block4(last)
block2:
  idx1 = iadd idx, one
  rem1 = iadd rem, m1
  brif rem1, block1(idx1, rem1, rem1), block4(rem1)
block4(out: i64):
  return out
}
"#;
    let (o, m, id, _ch) = coiv_run(src).unwrap();
    verify_module(&m).unwrap();
    for n in 0..6u64 {
        for l in 0..6u64 {
            let a = [Val::u64(n), Val::u64(l)];
            forge_interp::check_refines(&run_outcome(&o, id, &a, 10_000), &run_outcome(&m, id, &a, 10_000)).unwrap();
        }
    }
}

fn gen_take(r: &mut Rng, ty: Type) -> String {
    let t = format!("{ty}");
    let mut s = format!("decl @obs(i64) import\nfunc @f({t}, {t}, {t}, i64) -> i64 export {{\nblock0(n: {t}, len: {t}, x: {t}, seed: i64):\n");
    let kind = |r: &mut Rng, good: usize, pct: usize, n: usize| if r.p(pct) { r.n(n) } else { good };
    writeln!(s, "  z = iconst.{t} 0\n  one = iconst.{t} 1\n  two = iconst.{t} 2\n  m1 = iconst.{t} -1\n  z64 = iconst.i64 0\n  one64 = iconst.i64 1").unwrap();
    let extra = r.p(50);
    let mut slots = vec![0, 1, 2];
    if extra {
        slots.push(3);
    }
    for i in (1..slots.len()).rev() {
        let j = r.n(i + 1);
        slots.swap(i, j);
    }
    let join = |v: &dyn Fn(usize) -> String, slots: &[usize]| slots.iter().map(|&k| v(k)).collect::<Vec<_>>().join(", ");
    let idx0 = ["z", "one", "x"][kind(r, 0, 12, 3)];
    let rem0 = ["n", "len", "x"][kind(r, 0, 15, 3)];
    let ex0 = ["z", "n", "x", "len"][r.n(4)];
    let init = join(&|k| [idx0, rem0, "seed", ex0][k].to_string(), &slots);
    let ety = r.p(60);
    let ex = |a: &str, b: &str| if ety { format!("block9({a}, {b})") } else { format!("block9({a})") };
    let e0 = ["z", "n", "x"][r.n(3)];
    let pre = r.p(35);
    let tgt = if pre { format!("block8({init})") } else { format!("block1({init})") };
    match kind(r, (r.0 as usize) % 5, 15, 8) {
        0 => writeln!(s, "  brif n, {tgt}, {}", ex("seed", e0)).unwrap(),
        1 => writeln!(s, "  g = icmp ne n, z\n  brif g, {tgt}, {}", ex("seed", e0)).unwrap(),
        2 => writeln!(s, "  g = icmp eq n, z\n  brif g, {}, {tgt}", ex("seed", e0)).unwrap(),
        3 => writeln!(s, "  g = icmp ult z, n\n  brif g, {tgt}, {}", ex("seed", e0)).unwrap(),
        4 => writeln!(s, "  g = icmp ule n, z\n  brif g, {}, {tgt}", ex("seed", e0)).unwrap(),
        5 => writeln!(s, "  jump {tgt}").unwrap(),
        6 => writeln!(s, "  g = icmp ne n, one\n  brif g, {tgt}, {}", ex("seed", e0)).unwrap(),
        _ => writeln!(s, "  g = icmp ule z, n\n  brif g, {tgt}, {}", ex("seed", e0)).unwrap(),
    }
    let pty = |k: usize| if k == 2 { "i64".to_string() } else { t.clone() };
    if pre {
        writeln!(s, "block8({}):", join(&|k| format!("q{k}: {}", pty(k)), &slots)).unwrap();
        writeln!(s, "  jump block1({})", join(&|k| format!("q{k}"), &slots)).unwrap();
    }
    writeln!(s, "block1({}):", join(&|k| format!("{}: {}", ["i", "rem", "acc", "ex"][k], pty(k)), &slots)).unwrap();
    if r.p(20) {
        writeln!(s, "  hx = {} i, len", ["iadd", "band", "umin", "bxor"][r.n(4)]).unwrap();
    }
    if r.p(5) {
        writeln!(s, "  call @obs(acc)").unwrap();
    }
    let bound = ["len", "x", "rem"][kind(r, 0, 10, 3)];
    let he = |r: &mut Rng, acc: &str, i: &str, exv: &str| -> (String, String) {
        let a = if r.p(85) { acc.to_string() } else { "seed".into() };
        let b = match r.n(10) {
            0..=4 => i.to_string(),
            5 => "len".into(),
            6 => "n".into(),
            7 => exv.to_string(),
            8 => "one".into(),
            _ => "x".into(),
        };
        (a, b)
    };
    let (ha, hb) = he(r, "acc", "i", if extra { "ex" } else { "i" });
    let hexit = ex(&ha, &hb);
    match r.n(5) {
        0 | 1 => writeln!(s, "  c = icmp ult i, {bound}\n  brif c, block2, {hexit}").unwrap(),
        2 => writeln!(s, "  c = icmp ugt {bound}, i\n  brif c, block2, {hexit}").unwrap(),
        3 => writeln!(s, "  c = icmp uge i, {bound}\n  brif c, {hexit}, block2").unwrap(),
        _ => writeln!(s, "  c = icmp ule {bound}, i\n  brif c, {hexit}, block2").unwrap(),
    }
    let wd = |v: &str| if ty == Type::I64 { format!("bor {v}, {v}") } else { format!("uext.i64 {v}") };
    writeln!(s, "block2:\n  w = {}\n  a1 = imul acc, seed\n  a2 = bxor a1, w", wd("i")).unwrap();
    if r.p(30) {
        writeln!(s, "  call @obs(a2)").unwrap();
    }
    let split = r.p(35);
    if split {
        let bt = if r.p(50) { ex("a2", "i") } else { "block7(i)".into() };
        writeln!(s, "  q = icmp eq i, x\n  brif q, {bt}, block3\nblock7(k: {t}):\n  kk = {}\n  return kk\nblock3:", wd("k")).unwrap();
    }
    let exn = match r.n(6) {
        0 => "rem1",
        1 => "i1",
        2 => "ex2",
        3 => "rem",
        4 => "i",
        _ => "x",
    };
    let ig = r.n(2);
    writeln!(s, "  i1 = {}", ["iadd i, one", "iadd one, i", "iadd i, two"][kind(r, ig, 6, 3)]).unwrap();
    let rg = r.n(3);
    writeln!(s, "  rem1 = {}", ["iadd rem, m1", "isub rem, one", "iadd m1, rem", "isub rem, two"][kind(r, rg, 6, 4)]).unwrap();
    if extra {
        writeln!(s, "  ex2 = iadd ex, i").unwrap();
    }
    if r.p(6) {
        writeln!(s, "  rw = {}\n  call @obs(rw)", wd("rem1")).unwrap();
    }
    let exv = if extra { exn } else { "i1" };
    let back = join(&|k| ["i1", "rem1", "a2", exv][k].to_string(), &slots);
    let step = |v: &str| -> String {
        match v {
            "acc" => "a2".into(),
            "i" => "i1".into(),
            "ex" => exv.to_string(),
            o => o.to_string(),
        }
    };
    let (la, lb) = if r.p(85) {
        (step(&ha), step(&hb))
    } else {
        (["a2", "acc", "seed"][r.n(3)].to_string(), ["i1", "i", "n", "len", "rem1", "x"][r.n(6)].to_string())
    };
    let lexit = ex(&la, &lb);
    let lg = r.n(3);
    match kind(r, lg, 6, 5) {
        0 => writeln!(s, "  brif rem1, block1({back}), {lexit}").unwrap(),
        1 => writeln!(s, "  lc = icmp ne rem1, z\n  brif lc, block1({back}), {lexit}").unwrap(),
        2 => writeln!(s, "  lc = icmp eq rem1, z\n  brif lc, {lexit}, block1({back})").unwrap(),
        3 => writeln!(s, "  brif rem1, {lexit}, block1({back})").unwrap(),
        _ => writeln!(s, "  lc = icmp ugt rem1, one\n  brif lc, block1({back}), {lexit}").unwrap(),
    }
    if ety {
        writeln!(s, "block9(o: i64, p: {t}):\n  pw = {}\n  m3 = iconst.i64 1000003\n  o2 = imul o, m3\n  o3 = bxor o2, pw", wd("p")).unwrap();
    } else {
        writeln!(s, "block9(o: i64):\n  o3 = iadd o, one64").unwrap();
    }
    s + "  return o3\n}\n"
}

#[test]
fn coiv_take_countdown_fuzz() {
    let n = env_n("FORGE_LCP_FUZZ_N", 300);
    let (mut folded, mut ch_n, mut runs) = (0, 0, 0usize);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut first: BTreeMap<String, String> = BTreeMap::new();
    for i in 0..n {
        let mut r = Rng::new(777 + i as u64);
        let ty = [Type::I8, Type::I8, Type::I64, Type::I32][r.n(4)];
        let src = gen_take(&mut r, ty);
        let (o, m, id, ch) = coiv_run(&src).unwrap();
        if !ch {
            continue;
        }
        ch_n += 1;
        let txt = show(&m, id);
        if txt.contains("umin") && !src.contains("umin") {
            folded += 1;
        }
        if let Err(e) = verify_module(&m) {
            let k = "VERIFY".to_string();
            *kinds.entry(k.clone()).or_default() += 1;
            first.entry(k).or_insert_with(|| format!("{e}\n{src}\n--- opt\n{txt}"));
            continue;
        }
        let grid: &[u64] = if ty == Type::I8 { &[0, 1, 2, 3, 5, 127, 255] } else { &[0, 1, 2, 3, 5, 17] };
        'g: for &a in grid {
            for &b in grid {
                for &c in &[0u64, 1, 4, u64::MAX] {
                    let args = [val(ty, a), val(ty, b), val(ty, c), Val::i64(0x1234_5678_9abc_def1)];
                    runs += 1;
                    if let Err(e) = refines(&run_outcome(&o, id, &args, 8000), &run_outcome(&m, id, &args, 9000)) {
                        let k = "DIFF".to_string();
                        *kinds.entry(k.clone()).or_default() += 1;
                        first.entry(k).or_insert_with(|| format!("args {args:?}: {e}\n{src}\n--- opt\n{txt}"));
                        break 'g;
                    }
                }
            }
        }
    }
    eprintln!("coiv_take_countdown: {n} loops, {ch_n} changed ({folded} folded), {runs} runs, fails {kinds:?}");
    for (k, v) in &first {
        eprintln!("== first {k}\n{v}");
    }
    assert!(kinds.is_empty(), "failures: {kinds:?}");
}

fn gen_tag(r: &mut Rng) -> String {
    let np = 2 + r.n(3);
    let mut s = String::from(
        "decl @obs(i64) import\nfunc @f(i64, i64, i8) -> i64 export {\nblock0(n: i64, x: i64, sel: i8):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  k0 = iconst.i8 0\n  k1 = iconst.i8 1\n  k2 = iconst.i8 2\n  jump block1(z, x)\n",
    );
    writeln!(s, "block1(i: i64, a: i64):\n  i1 = iadd i, one\n  a1 = imul a, i1\n  a2 = bxor a1, x\n  three = iconst.i64 3\n  m = urem i, three\n  mt = trunc.i8 m\n  lt = icmp ult i, n").unwrap();
    let direct = r.p(35);
    let exparams = if direct { r.n(2) } else { 1 + r.n(2) };
    match np {
        2 => writeln!(s, "  brif lt, block20, block21").unwrap(),
        3 => writeln!(s, "  brif lt, block10, block22\nblock10:\n  brif mt, block20, block21").unwrap(),
        _ => writeln!(s, "  brif lt, block10, block22\nblock10:\n  switch mt, block20 [1: block21, 2: block23]").unwrap(),
    }
    let vals = ["i", "i1", "a", "a1", "a2", "x", "n", "one"];
    let tags = ["k0", "k1", "k0", "k1", "k2", "sel", "mt"];
    let order_tag_first = r.p(70);
    let nv = 1 + r.n(2);
    for p in 0..np {
        let tn = if r.p(85) { 4 } else { 7 };
        let t = tags[r.n(tn)];
        let mut v: Vec<String> = (0..nv).map(|_| vals[r.n(8)].to_string()).collect();
        if order_tag_first {
            v.insert(0, t.into());
        } else {
            v.push(t.into());
        }
        writeln!(s, "block{}:\n  jump block4({})", 20 + p, v.join(", ")).unwrap();
    }
    let mut ps: Vec<String> = (0..nv).map(|k| format!("v{k}: i64")).collect();
    if order_tag_first {
        ps.insert(0, "tag: i8".into());
    } else {
        ps.push("tag: i8".into());
    }
    let jv = |r: &mut Rng| -> String {
        match r.n(8) {
            0..=4 => format!("v{}", r.n(nv)),
            5 => "i".into(),
            6 => "a2".into(),
            _ => "x".into(),
        }
    };
    let c = match r.n(6) {
        0 => "lt",
        1 => "sel",
        2 => "tag",
        3 => "mt",
        4 => "v0",
        _ => "lt",
    };
    let exargs: Vec<String> = (0..exparams).map(|_| jv(r)).collect();
    let exb = if exparams == 0 { "block6".to_string() } else { format!("block6({})", exargs.join(", ")) };
    writeln!(s, "block4({}):", ps.join(", ")).unwrap();
    if r.p(50) {
        writeln!(s, "  brif {c}, block5, {exb}").unwrap();
    } else {
        writeln!(s, "  brif {c}, {exb}, block5").unwrap();
    }
    let back = {
        let p = jv(r);
        format!("block1(i1, {p})")
    };
    let exb2 = if r.p(85) {
        exb
    } else if exparams == 0 {
        "block7".into()
    } else {
        format!("block6({})", (0..exparams).map(|_| jv(r)).collect::<Vec<_>>().join(", "))
    };
    let (c0, c1) = if r.p(50) { (back.clone(), exb2) } else { (exb2, back.clone()) };
    let dflt = ["block7", "block7", "block7", &back][r.n(4)].to_string();
    writeln!(s, "block5:\n  switch tag, {dflt} [0: {c0}, 1: {c1}]").unwrap();
    let eps: Vec<String> = (0..exparams).map(|k| format!("e{k}: i64")).collect();
    if exparams == 0 {
        writeln!(s, "block6:").unwrap();
    } else {
        writeln!(s, "block6({}):", eps.join(", ")).unwrap();
    }
    writeln!(s, "  o0 = iconst.i64 11").unwrap();
    let mut o = "o0".to_string();
    for k in 0..exparams {
        writeln!(s, "  m{k} = imul {o}, e{k}\n  o{} = iadd m{k}, one", k + 1).unwrap();
        o = format!("o{}", k + 1);
    }
    if direct {
        writeln!(s, "  od = iadd {o}, v0").unwrap();
        o = "od".into();
    }
    writeln!(s, "  return {o}\nblock7:\n  trap 1\n}}").unwrap();
    s
}

#[test]
fn coiv_tagged_switch_fuzz() {
    let n = env_n("FORGE_LCP_FUZZ_N", 300);
    let (mut ch_n, mut runs) = (0, 0usize);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut first: BTreeMap<String, String> = BTreeMap::new();
    for i in 0..n {
        let mut r = Rng::new(31337 + i as u64);
        let src = gen_tag(&mut r);
        let direct = src.contains("od = iadd");
        let (o, m, id, ch) = coiv_run(&src).unwrap();
        if !ch {
            continue;
        }
        ch_n += 1;
        let txt = show(&m, id);
        let tag = if direct { "direct-use" } else { "args-only" };
        if let Err(e) = verify_module(&m) {
            let k = format!("VERIFY {tag}");
            *kinds.entry(k.clone()).or_default() += 1;
            first.entry(k).or_insert_with(|| format!("{e}\n{src}\n--- opt\n{txt}"));
            continue;
        }
        'g: for a in [0u64, 1, 2, 3, 4, 7] {
            for b in [0u64, 1, 5, u64::MAX] {
                for c in [0u64, 1, 2, 3, 255] {
                    let args = [Val::u64(a), Val::u64(b), val(Type::I8, c)];
                    runs += 1;
                    if let Err(e) = refines(&run_outcome(&o, id, &args, 3000), &run_outcome(&m, id, &args, 3500)) {
                        let k = format!("DIFF {tag}");
                        *kinds.entry(k.clone()).or_default() += 1;
                        first.entry(k).or_insert_with(|| format!("args {args:?}: {e}\n{src}\n--- opt\n{txt}"));
                        break 'g;
                    }
                }
            }
        }
    }
    eprintln!("coiv_tagged_switch: {n} fns, {ch_n} changed, {runs} runs, fails {kinds:?}");
    for (k, v) in &first {
        eprintln!("== first {k}\n{v}");
    }
    assert!(kinds.is_empty(), "failures: {kinds:?}");
}

fn pipe_fuzz(which: usize, n: usize, seed: u64, level: OptLevel) -> (usize, usize, Vec<String>) {
    let (mut runs, mut bad_n, mut fails) = (0, 0, vec![]);
    for i in 0..n {
        let mut r = Rng::new(seed + i as u64);
        let ty = [Type::I8, Type::I64][r.n(2)];
        let src = if which == 0 { gen_take(&mut r, ty) } else { gen_tag(&mut r) };
        let Ok(orig) = parse_module(&src) else { continue };
        if verify_module(&orig).is_err() {
            continue;
        }
        let mut m = orig.clone();
        m.decls.x86_64 = true;
        if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::optimize_module(&mut m, level))) {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string())).unwrap_or_default();
            bad_n += 1;
            if fails.len() < 3 {
                fails.push(format!("seed {}: PANIC {msg}\n{src}", seed + i as u64));
            }
            continue;
        }
        let id = orig.decls.func_by_name("f").unwrap();
        let Some(id2) = m.decls.func_by_name("f") else { continue };
        let mut bad = verify_module(&m).err().map(|e| format!("verify {e}"));
        if bad.is_none() {
            'g: for a in [0u64, 1, 2, 3, 5, 9] {
                for b in [0u64, 1, 2, 4, 200] {
                    for c in [0u64, 1, 2, 255] {
                        let args: Vec<Val> = if which == 0 {
                            vec![val(ty, a), val(ty, b), val(ty, c), Val::i64(0x1234_5678_9abc_def1)]
                        } else {
                            vec![Val::u64(a), Val::u64(b), val(Type::I8, c)]
                        };
                        runs += 1;
                        if let Err(e) = refines(&run_outcome(&orig, id, &args, 4000), &run_outcome(&m, id2, &args, 9000)) {
                            bad = Some(format!("args {args:?}: {e}"));
                            break 'g;
                        }
                    }
                }
            }
        }
        if let Some(b) = bad {
            bad_n += 1;
            if fails.len() < 3 {
                fails.push(format!("seed {}: {b}\n{src}\n--- opt\n{}", seed + i as u64, show(&m, id2)));
            }
        }
    }
    (runs, bad_n, fails)
}

#[test]
fn coiv_pipeline_o2_o3_fuzz() {
    let n = env_n("FORGE_LCP_PIPE_N", 120);
    let seed = env_n("FORGE_LCP_FUZZ_SEED", 1) as u64 * 5_000_000;
    let mut total_bad = 0;
    for (which, name) in [(0usize, "take"), (1usize, "tag")] {
        for (lv, lname) in [(OptLevel::O2, "O2"), (OptLevel::O3, "O3")] {
            let (runs, bad, fails) = pipe_fuzz(which, n, seed, lv);
            eprintln!("pipeline {name} {lname}: {n} fns, {runs} runs, bad {bad}");
            for f in &fails {
                eprintln!("FAIL {name} {lname}: {f}");
            }
            total_bad += bad;
        }
    }
    assert_eq!(total_bad, 0);
}

// ---------------------------------------------------------------------------
// hoist + search_vec + ro_slice_loads interaction tests
// ---------------------------------------------------------------------------

#[test]
fn hoist_drops_ro_slice_loads_when_merging_tagged_and_untagged_arms() {
    let src = r#"
func @f(i64, i64, i8) -> i64 export {
block0(slot_a: i64, slot_b: i64, is_slice: i8):
  brif is_slice, block5, block2
block5:
  pa5 = load.i64 notrap aligned slot_a
  la5 = load.i64 notrap aligned slot_a+8
  pb5 = load.i64 notrap aligned slot_b
  lb5 = load.i64 notrap aligned slot_b+8
  s1 = iadd pa5, la5
  s2 = iadd pb5, lb5
  s3 = bxor s1, s2
  return s3
block2:
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  lim = umin la, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block3, block4(i)
block3:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block4(i)
block4(res: i64):
  return res
  ro_slice_loads pa5 la5 1 pb5 lb5 1
}
"#;
    let mut orig = parse_module(src).unwrap();
    orig.decls.x86_64 = true;
    verify_module(&orig).unwrap();
    let mut m = orig.clone();
    let id = m.decls.func_by_name("f").unwrap();
    let (hoisted, vec_changed) = {
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        let h = crate::run_pass("hoist", f, &cx);
        let v = crate::search_vec::run(f, &cx, true);
        (h, v)
    };
    verify_module(&m).unwrap();
    assert!(hoisted, "prefix loads should hoist to block0");
    assert!(!vec_changed, "hoist must drop ro_slice_loads when merging tagged & untagged arms");
    let run = |m: &Module| {
        let mut it = Interpreter::new(m);
        let a = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut b = a;
        b[3] = 9;
        let sa = put_slice(&mut it, &a, 1000);
        let sb = put_slice(&mut it, &b, 1000);
        it.call(id, &[Val::u64(sa), Val::u64(sb), Val::i8(0)])
    };
    assert_eq!(run(&orig), Ok(vec![Val::u64(3)]));
    assert_eq!(run(&m), Ok(vec![Val::u64(3)]));
}

#[test]
fn ro_slice_loads_ptr_len_different_memory_states() {
    let mk = |mid: &str, tail: &str, pre: &str| {
        format!(
            r#"
decl @g(i64) import
func @f(i64, i64, i64, i64) -> i64 export {{
block0(slot_a: i64, slot_b: i64, other: i64, k: i64):
{pre}  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  pa = load.i64 notrap aligned slot_a
{mid}  la = load.i64 notrap aligned slot_a+8
{tail}  lim = umin la, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block3, block4(i)
block3:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block4(i)
block4(res: i64):
  return res
  ro_slice_loads pa la 1 pb lb 1
}}
"#
        )
    };
    // `expect_after_cse`: whether vectorizing AFTER CSE is sound (`false` means
    // `search_vec` must reject after CSE/compact; `expect_raw` is before CSE).
    let cases: Vec<(&str, String, bool, bool)> = vec![
        ("control", mk("", "", ""), true, true),
        ("store len between ptr and len", mk("  store k, slot_a+8\n", "", ""), false, false),
        ("store other between", mk("  store k, other\n", "", ""), false, false),
        ("store after", mk("", "  store k, other\n", ""), false, false),
        ("early ptr, store len, tagged pair", mk("", "", "  p0 = load.i64 notrap aligned slot_a\n  store k, slot_a+8\n"), true, false),
        ("early len, store ptr, tagged pair", mk("", "", "  l0 = load.i64 notrap aligned slot_a+8\n  store k, slot_a\n"), true, false),
        ("early ptr, call, tagged pair", mk("", "", "  p0 = load.i64 notrap aligned slot_a\n  call @g(k)\n"), true, true),
        ("volatile between", mk("  vv = load.i64 volatile other\n", "", ""), false, false),
    ];
    for (name, src, expect_raw, expect_after_cse) in cases {
        let mut m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        m.decls.x86_64 = true;
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        for passes in [&[][..], &["cse"][..], &["cse", "compact"][..], &["compact", "cse", "dse", "dce", "compact"][..]] {
            let mut c = m.clone();
            let cx = PassCtx { decls: &c.decls, level: OptLevel::O3, attrs: None };
            let f = c.bodies[id.index()].as_mut().unwrap();
            for p in passes {
                crate::run_pass(p, f, &cx);
            }
            let got = crate::search_vec::run(f, &cx, true);
            verify_module(&c).unwrap();
            let expect = if passes.is_empty() { expect_raw } else { expect_after_cse };
            if !expect {
                assert!(!got, "{name} ({passes:?}) must NOT vectorize");
            } else if passes.is_empty() {
                assert!(got, "{name} control must vectorize");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// P2 guard-removal negative controls (each fails if its guard is removed)
// ---------------------------------------------------------------------------

#[test]
fn guard_compact_same_block_and_unaliased() {
    // 1. Same-block guard: `pa` in block0, `la` in block1 (both unaliased);
    //    `dce` removes `dead` so `compact` runs `rebuild` and tests its same-block filter.
    let split = r#"
func @f(i64) -> i64 export {
block0(slot: i64):
  dead = iconst.i64 42
  pa = load.i64 notrap aligned slot
  jump block1
block1:
  la = load.i64 notrap aligned slot+8
  s = iadd pa, la
  return s
  ro_slice_loads pa la 1
}
"#;
    let mut m = parse_module(split).unwrap();
    let id = m.decls.func_by_name("f").unwrap();
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
    let f = m.bodies[id.index()].as_mut().unwrap();
    crate::run_pass("dce", f, &cx);
    crate::run_pass("compact", f, &cx);
    verify_module(&m).unwrap();
    assert!(m.body(id).unwrap().ro_slice_loads.is_empty(), "compact must drop split-block ro_slice_loads");

    // 2. Unaliased guard: both `pa1, la1` in block2 CSE-aliased to `pa0, la0` in block0.
    let both_aliased = r#"
func @f(i64, i8) -> i64 export {
block0(slot: i64, flag: i8):
  pa0 = load.i64 notrap aligned slot
  la0 = load.i64 notrap aligned slot+8
  brif flag, block1, block2
block1:
  s0 = iadd pa0, la0
  return s0
block2:
  pa1 = load.i64 notrap aligned slot
  la1 = load.i64 notrap aligned slot+8
  s1 = bxor pa1, la1
  return s1
  ro_slice_loads pa1 la1 1
}
"#;
    let mut m2 = parse_module(both_aliased).unwrap();
    let id2 = m2.decls.func_by_name("f").unwrap();
    let cx2 = PassCtx { decls: &m2.decls, level: OptLevel::O3, attrs: None };
    let f2 = m2.bodies[id2.index()].as_mut().unwrap();
    crate::run_pass("cse", f2, &cx2);
    crate::run_pass("compact", f2, &cx2);
    verify_module(&m2).unwrap();
    assert!(m2.body(id2).unwrap().ro_slice_loads.is_empty(), "compact must drop both-aliased ro_slice_loads");
}

#[test]
fn guard_inline_unaliased_and_same_block() {
    let inline_once = |m: &mut Module| {
        let callee_id = m.decls.func_by_name("callee").unwrap();
        let caller_id = m.decls.func_by_name("caller").unwrap();
        let callee = m.body(callee_id).unwrap().clone();
        let caller = m.bodies[caller_id.index()].as_mut().unwrap();
        let b = caller.layout[0];
        let call = caller.block_insts(b)[0];
        let (cloned, cont) = crate::inline::inline_call(caller, b, 0, call, &callee);
        caller.layout.extend(cloned);
        caller.layout.push(cont);
        caller_id
    };

    // Control: same-block unaliased ro_slice_loads survives inlining.
    let ctrl = r#"
func @callee(i64) -> i64 local {
block0(slot: i64):
  pa = load.i64 notrap aligned slot
  la = load.i64 notrap aligned slot+8
  s = iadd pa, la
  return s
  ro_slice_loads pa la 1
}
func @caller(i64) -> i64 export {
block0(slot: i64):
  r = call.i64 @callee(slot)
  return r
}
"#;
    let mut mc = parse_module(ctrl).unwrap();
    let cid = inline_once(&mut mc);
    verify_module(&mc).unwrap();
    assert_eq!(mc.body(cid).unwrap().ro_slice_loads.len(), 1, "control inline must preserve same-block unaliased ro_slice_loads");

    // 1. Inline same-block check: `pa` in block0, `la` in block1 of callee.
    let split = r#"
func @callee(i64) -> i64 local {
block0(slot: i64):
  pa = load.i64 notrap aligned slot
  jump block1
block1:
  la = load.i64 notrap aligned slot+8
  s = iadd pa, la
  return s
  ro_slice_loads pa la 1
}
func @caller(i64) -> i64 export {
block0(slot: i64):
  r = call.i64 @callee(slot)
  return r
}
"#;
    let mut ms = parse_module(split).unwrap();
    let sid = inline_once(&mut ms);
    verify_module(&ms).unwrap();
    assert!(ms.body(sid).unwrap().ro_slice_loads.is_empty(), "inline must drop split-block ro_slice_loads");

    // 2. Inline unaliased check: CSE aliases BOTH `pa1, la1` in callee's block2 to `pa0, la0` in block0.
    let aliased = r#"
func @callee(i64, i8) -> i64 local {
block0(slot: i64, flag: i8):
  pa0 = load.i64 notrap aligned slot
  la0 = load.i64 notrap aligned slot+8
  brif flag, block1, block2
block1:
  s0 = iadd pa0, la0
  return s0
block2:
  pa1 = load.i64 notrap aligned slot
  la1 = load.i64 notrap aligned slot+8
  s1 = bxor pa1, la1
  return s1
  ro_slice_loads pa1 la1 1
}
func @caller(i64, i8) -> i64 export {
block0(slot: i64, flag: i8):
  r = call.i64 @callee(slot, flag)
  return r
}
"#;
    let mut ma = parse_module(aliased).unwrap();
    let callee_id = ma.decls.func_by_name("callee").unwrap();
    {
        let cx = PassCtx { decls: &ma.decls, level: OptLevel::O3, attrs: None };
        crate::run_pass("cse", ma.bodies[callee_id.index()].as_mut().unwrap(), &cx);
    }
    let aid = inline_once(&mut ma);
    verify_module(&ma).unwrap();
    assert!(ma.body(aid).unwrap().ro_slice_loads.is_empty(), "inline must drop both-aliased ro_slice_loads");
}

#[test]
fn guard_licm_and_util_ro_slice_loads_drops() {
    // 1. LICM tag drop (`licm.rs:534`): hoisting a guaranteed-in-header `notrap`
    //    load (not `stack_proof`, `guaranteed == true`) out of a loop must drop
    //    its `ro_slice_loads` witness.
    let licm_src = r#"
func @f(i64, i64) -> i64 export {
block0(slot: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  pa = load.i64 notrap aligned slot
  la = load.i64 notrap aligned slot+8
  lt = icmp ult i, n
  brif lt, block2, block3(acc)
block2:
  s = iadd pa, la
  acc1 = iadd acc, s
  i1 = iadd i, one
  jump block1(i1, acc1)
block3(res: i64):
  return res
  ro_slice_loads pa la 1
}
"#;
    let mut ml = parse_module(licm_src).unwrap();
    let lid = ml.decls.func_by_name("f").unwrap();
    let lcx = PassCtx { decls: &ml.decls, level: OptLevel::O3, attrs: None };
    let lch = crate::run_pass("licm", ml.bodies[lid.index()].as_mut().unwrap(), &lcx);
    verify_module(&ml).unwrap();
    assert!(lch, "licm must hoist the loop-invariant notrap loads");
    assert!(ml.body(lid).unwrap().ro_slice_loads.is_empty(), "licm must drop ro_slice_loads for hoisted loads");

    // 2. `util::drop_speculation_unsafe_flags` tag drop (`util.rs`):
    let util_src = r#"
func @f(i64) -> i64 export {
block0(slot: i64):
  pa = load.i64 notrap aligned slot
  la = load.i64 notrap aligned slot+8
  s = iadd pa, la
  return s
  ro_slice_loads pa la 1
}
"#;
    let mut mu = parse_module(util_src).unwrap();
    let uid = mu.decls.func_by_name("f").unwrap();
    let uf = mu.bodies[uid.index()].as_mut().unwrap();
    let pa_inst = uf.block_insts(uf.layout[0])[0];
    crate::util::drop_speculation_unsafe_flags(uf, &[pa_inst]);
    verify_module(&mu).unwrap();
    assert!(mu.body(uid).unwrap().ro_slice_loads.is_empty(), "drop_speculation_unsafe_flags must drop ro_slice_loads");
}

#[test]
fn guard_coiv_rem_ok_param_escapes_exit_agreement_and_cfg_cache() {
    // 1. `coiv` `rem_ok`: extra side-effect use of `rem1` must block `fold_take_countdown`.
    let rem_used = r#"
decl @obs(i64) import
func @f(i64, i64) -> i64 export {
block0(n: i64, len: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  m1 = iconst.i64 -1
  brif n, block1(z, n), block3(z)
block1(i: i64, rem: i64):
  lt = icmp ult i, len
  brif lt, block2, block3(i)
block2:
  i1 = iadd i, one
  rem1 = iadd rem, m1
  call @obs(rem1)
  brif rem1, block1(i1, rem1), block3(i1)
block3(res: i64):
  return res
}
"#;
    let (o1, m1, id1, ch1) = coiv_run(rem_used).unwrap();
    assert!(!ch1, "coiv must refuse fold_take_countdown when rem1 has another use");
    verify_module(&m1).unwrap();
    for n in 0..5u64 {
        for l in 0..5u64 {
            let args = [Val::u64(n), Val::u64(l)];
            forge_interp::check_refines(&run_outcome(&o1, id1, &args, 5000), &run_outcome(&m1, id1, &args, 5000)).unwrap();
        }
    }

    // 2. `coiv` `param_escapes` on single-const fold into Jump predecessor:
    //    `redirect` is empty (sole pred passes tag=1 -> backedge), `block6` reads `val` directly.
    let single_const_escape = r#"
func @f(i64, i64, i8) -> i64 export {
block0(n: i64, x: i64, stop: i8):
  z = iconst.i64 0
  k1 = iconst.i8 1
  jump block1(z, x)
block1(i: i64, a: i64):
  one = iconst.i64 1
  i1 = iadd i, one
  a1 = iadd a, i1
  c = icmp uge i, n
  jump block4(k1, a1)
block4(tag: i8, val: i64):
  brif c, block6, block5
block5:
  switch tag, block7 [1: block1(i1, val)]
block6:
  return val
block7: cold
  trap 1
}
"#;
    let (o2, m2, id2, ch2) = coiv_run(single_const_escape).unwrap();
    assert!(ch2, "single_const_sw must rewrite switch arm while preserving block4 for direct exit use");
    verify_module(&m2).unwrap();
    for n in 0..5u64 {
        let args = [Val::u64(n), Val::u64(3), Val::i8(0)];
        forge_interp::check_refines(&run_outcome(&o2, id2, &args, 5000), &run_outcome(&m2, id2, &args, 5000)).unwrap();
    }

    // 3. `coiv` exit agreement: header exit passes `i` while latch exit passes `len`.
    let mismatch_exit = r#"
func @f(i64, i64) -> i64 export {
block0(n: i64, len: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  m1 = iconst.i64 -1
  brif n, block1(z, n), block3(z)
block1(i: i64, rem: i64):
  lt = icmp ult i, len
  brif lt, block2, block3(i)
block2:
  i1 = iadd i, one
  rem1 = iadd rem, m1
  brif rem1, block1(i1, rem1), block3(len)
block3(res: i64):
  return res
}
"#;
    let (o3, m3, id3, ch3) = coiv_run(mismatch_exit).unwrap();
    assert!(!ch3, "coiv must refuse fold_take_countdown when header and latch exit args disagree");
    verify_module(&m3).unwrap();
    for n in 0..6u64 {
        for l in 0..6u64 {
            let args = [Val::u64(n), Val::u64(l)];
            forge_interp::check_refines(&run_outcome(&o3, id3, &args, 5000), &run_outcome(&m3, id3, &args, 5000)).unwrap();
        }
    }

    // 4. P1-2: `coiv` must NOT be registered `cfg_preserving`, and seed 5000002
    //    (args-only tagged switch miscompiled at O3 under stale CFG) must agree at O3.
    let coiv_idx = crate::pass_index("coiv");
    assert!(!crate::options().steps[coiv_idx].cfg_preserving, "coiv modifies CFG and must not be cfg_preserving");
    let stale_cfg_repro = r#"
func @f(i64, i64, i8) -> i64 export {
block0(n: i64, x: i64, sel: i8):
  z = iconst.i64 0
  one = iconst.i64 1
  k0 = iconst.i8 0
  k1 = iconst.i8 1
  jump block1(z, x)
block1(i: i64, a: i64):
  i1 = iadd i, one
  a1 = imul a, i1
  a2 = bxor a1, x
  three = iconst.i64 3
  m = urem i, three
  mt = trunc.i8 m
  lt = icmp ult i, n
  brif lt, block20, block21
block20:
  jump block4(i1, k1)
block21:
  jump block4(a2, k0)
block4(v0: i64, tag: i8):
  brif mt, block6(v0), block5
block5:
  switch tag, block7 [0: block6(v0), 1: block1(i1, v0)]
block6(e0: i64):
  o0 = iconst.i64 11
  m0 = imul o0, e0
  o1 = iadd m0, one
  return o1
block7:
  trap 1
}
"#;
    let orig = parse_module(stale_cfg_repro).unwrap();
    let mut opt = orig.clone();
    opt.decls.x86_64 = true;
    crate::optimize_module(&mut opt, OptLevel::O3);
    verify_module(&opt).unwrap();
    let oid = orig.decls.func_by_name("f").unwrap();
    let nid = opt.decls.func_by_name("f").unwrap();
    for a in [0u64, 1, 2, 3, 5] {
        for b in [0u64, 1, 4] {
            let args = [Val::u64(a), Val::u64(b), Val::i8(0)];
            forge_interp::check_refines(&run_outcome(&orig, oid, &args, 5000), &run_outcome(&opt, nid, &args, 5000)).unwrap();
        }
    }
}

// ---------------------------------------------------------------------------
// Round 4: extended coiv (`tag2`/`take2`), `nowrap` O2/O3 pipeline fuzzer,
// `dom_ok` / `tag_exit_is_join` / block-merge `ro_slice_loads` / pred-local
// dominance tests.
// ---------------------------------------------------------------------------

fn gen_tag2(r: &mut Rng) -> String {
    let nj = 1 + r.n(3);
    let mut s = String::from(
        "decl @obs(i64) import\nfunc @f(i64, i64, i8) -> i64 export {\nblock0(n: i64, x: i64, sel: i8):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  k0 = iconst.i8 0\n  k1 = iconst.i8 1\n  k2 = iconst.i8 2\n  k3 = iconst.i8 3\n  three = iconst.i64 3\n  jump block1(z, x)\n",
    );
    writeln!(
        s,
        "block1(i: i64, a: i64):\n  i1 = iadd i, one\n  a1 = imul a, i1\n  a2 = bxor a1, x\n  m = urem i, three\n  mt = trunc.i8 m\n  lt = icmp ult i, n\n  odd = band mt, k1\n  jump block100"
    )
    .unwrap();
    let vals = ["i", "i1", "a", "a1", "a2", "x", "n", "one"];
    let tags = ["k0", "k1", "k0", "k1", "k2", "k3", "sel", "mt"];
    let conds = ["lt", "sel", "mt", "odd", "lt", "odd"];
    let exparams = r.n(3);
    let exk = r.n(3);
    for j in 0..nj {
        let b = 100 * (j + 1);
        let nv = 1 + r.n(2);
        let tagpos = r.n(nv + 1);
        let mut pool: Vec<String> = vals.iter().map(|v| (*v).to_string()).collect();
        for q in 0..j {
            pool.push(format!("v{q}_0"));
            pool.push(format!("v{q}_0"));
        }
        let arg = |r: &mut Rng| -> String {
            let t = tags[{
                let l = if r.p(88) { 6 } else { 8 };
                r.n(l)
            }];
            let mut v: Vec<String> = (0..nv).map(|_| pool[r.n(pool.len())].clone()).collect();
            v.insert(tagpos, t.into());
            format!("block{}({})", b + 4, v.join(", "))
        };
        writeln!(s, "block{b}:").unwrap();
        let c = conds[r.n(6)];
        match r.n(6) {
            0 => {
                let (p, q) = (arg(r), arg(r));
                writeln!(s, "  brif {c}, {p}, {q}").unwrap();
            }
            1 => {
                let (p, q, t) = (arg(r), arg(r), arg(r));
                writeln!(s, "  switch mt, {p} [0: {q}, 1: {t}]").unwrap();
            }
            2 => {
                let (p, q) = (arg(r), arg(r));
                writeln!(s, "  brif {c}, {p}, block{}\nblock{}:\n  jump {q}", b + 1, b + 1).unwrap();
            }
            3 => {
                let p = arg(r);
                writeln!(s, "  jump {p}").unwrap();
            }
            4 => {
                let (p, q, t) = (arg(r), arg(r), arg(r));
                writeln!(s, "  brif {c}, block{}, block{}\nblock{}:\n  jump {p}\nblock{}:\n  brif odd, {q}, {t}", b + 1, b + 2, b + 1, b + 2).unwrap();
            }
            _ => {
                let (p, q) = (arg(r), arg(r));
                writeln!(s, "  brif {c}, block{}, block{}\nblock{}:\n  jump {p}\nblock{}:\n  w{j} = imul a2, i1\n  call @obs(w{j})\n  jump {q}", b + 1, b + 2, b + 1, b + 2).unwrap();
            }
        }
        let mut ps: Vec<String> = (0..nv).map(|k| format!("v{j}_{k}: i64")).collect();
        ps.insert(tagpos, format!("t{j}: i8"));
        writeln!(s, "block{}({}):", b + 4, ps.join(", ")).unwrap();
        let jc = match r.n(7) {
            0 | 1 => "lt".to_string(),
            2 => "sel".into(),
            3 => format!("t{j}"),
            4 => "odd".into(),
            5 => format!("v{j}_0"),
            _ => "mt".into(),
        };
        let jv = |r: &mut Rng| -> String {
            match r.n(8) {
                0..=4 => format!("v{j}_{}", r.n(nv)),
                5 => "i".into(),
                6 => "a2".into(),
                _ => "x".into(),
            }
        };
        let exargs: Vec<String> = (0..exparams).map(|_| jv(r)).collect();
        let next = if j + 1 < nj {
            format!("block{}", b + 100)
        } else {
            let p = jv(r);
            format!("block1(i1, {p})")
        };
        let exb = match r.n(12) {
            0 => next.clone(),
            1 if j + 1 < nj => format!("block{}", b + 100),
            _ => {
                if exparams == 0 {
                    "block6".to_string()
                } else {
                    format!("block6({})", exargs.join(", "))
                }
            }
        };
        if r.p(50) {
            writeln!(s, "  brif {jc}, block{}, {exb}", b + 5).unwrap();
        } else {
            writeln!(s, "  brif {jc}, {exb}, block{}", b + 5).unwrap();
        }
        let exb2 = if r.p(80) {
            exb
        } else if exparams == 0 {
            "block7".into()
        } else {
            format!("block6({})", (0..exparams).map(|_| jv(r)).collect::<Vec<_>>().join(", "))
        };
        let (c0, c1) = if r.p(50) { (next.clone(), exb2.clone()) } else { (exb2.clone(), next.clone()) };
        let d = match r.n(5) {
            0 => next.clone(),
            1 => exb2.clone(),
            _ => "block7".into(),
        };
        let c2 = match r.n(4) {
            0 => format!(", 2: {next}"),
            1 => format!(", 2: {exb2}"),
            _ => String::new(),
        };
        writeln!(s, "block{}:\n  switch t{j}, {d} [0: {c0}, 1: {c1}{c2}]", b + 5).unwrap();
    }
    let eps: Vec<String> = (0..exparams).map(|k| format!("e{k}: i64")).collect();
    if exparams == 0 {
        writeln!(s, "block6:").unwrap();
    } else {
        writeln!(s, "block6({}):", eps.join(", ")).unwrap();
    }
    writeln!(s, "  o0 = iconst.i64 11").unwrap();
    let mut o = "o0".to_string();
    for k in 0..exparams {
        writeln!(s, "  mm{k} = imul {o}, e{k}\n  o{} = iadd mm{k}, one", k + 1).unwrap();
        o = format!("o{}", k + 1);
    }
    let dr = |r: &mut Rng| -> String {
        match r.n(6) {
            0 | 1 => "v0_0".into(),
            2 => "a2".into(),
            3 => "i".into(),
            4 => "z".into(),
            _ => "a".into(),
        }
    };
    if r.p(30) {
        let v = dr(r);
        writeln!(s, "  od = iadd {o}, {v}").unwrap();
        o = "od".into();
    }
    match exk {
        0 => writeln!(s, "  return {o}").unwrap(),
        1 => {
            writeln!(s, "  lx = icmp ult i, three\n  ix = iadd i, three\n  brif lx, block1(ix, {o}), block8").unwrap();
            let v = dr(r);
            writeln!(s, "block8:\n  oy = bxor {o}, {v}\n  return oy").unwrap();
        }
        _ => {
            let v = dr(r);
            writeln!(s, "  jump block8\nblock8:\n  oy = bxor {o}, {v}\n  return oy").unwrap();
        }
    }
    writeln!(s, "block7:\n  trap 1\n}}").unwrap();
    s
}

fn gen_take2(r: &mut Rng, ty: Type) -> String {
    let t = format!("{ty}");
    let wd = |v: &str| if ty == Type::I64 { format!("bor {v}, {v}") } else { format!("uext.i64 {v}") };
    let mut s = format!(
        "decl @obs(i64) import\nfunc @f({t}, {t}, {t}, i64) -> i64 export {{\nblock0(n: {t}, len: {t}, x: {t}, seed: i64):\n  z = iconst.{t} 0\n  one = iconst.{t} 1\n  m1 = iconst.{t} -1\n  z64 = iconst.i64 0\n  one64 = iconst.i64 1\n  two64 = iconst.i64 2\n"
    );
    let nest = r.p(45);
    let two = r.p(35);
    let dec_in_h = r.p(20);
    let ety = r.p(60);
    let nn = ["n", "n", "n", "x", "len"][r.n(5)];
    let (pre_acc, exit) = if nest {
        writeln!(s, "  jump block20(z64, seed)\nblock20(oi: i64, oacc: i64):").unwrap();
        ("oacc", "block21")
    } else {
        ("seed", "block9")
    };
    let lim = if r.p(25) {
        let o = ["umin", "umax", "band", "iadd"][r.n(4)];
        writeln!(s, "  lim = {o} len, x").unwrap();
        "lim"
    } else {
        "len"
    };
    let ex = |a: &str, b: &str| if ety { format!("{exit}({a}, {b})") } else { format!("{exit}({a})") };
    let init = |two: bool| {
        let mut v = vec!["z".to_string(), nn.to_string(), pre_acc.to_string()];
        if two {
            v.push("n".to_string());
        }
        v.join(", ")
    };
    let e0 = ["z", "n", "x"][r.n(3)];
    let tgt = format!("block1({})", init(two));
    match r.n(6) {
        0 | 1 => writeln!(s, "  brif {nn}, {tgt}, {}", ex(pre_acc, e0)).unwrap(),
        2 => writeln!(s, "  g = icmp ugt {nn}, z\n  brif g, {tgt}, {}", ex(pre_acc, e0)).unwrap(),
        3 => writeln!(s, "  g = icmp eq {nn}, z\n  brif g, {}, block8\nblock8:\n  call @obs({pre_acc})\n  jump {tgt}", ex(pre_acc, e0)).unwrap(),
        4 => writeln!(s, "  g = icmp ne z, {nn}\n  brif g, block8, {}\nblock8:\n  jump {tgt}", ex(pre_acc, e0)).unwrap(),
        _ => writeln!(s, "  g = icmp uge {nn}, one\n  brif g, {tgt}, {}", ex(pre_acc, e0)).unwrap(),
    }
    writeln!(s, "block1(i: {t}, rem: {t}, acc: i64{}):", if two { format!(", rb: {t}") } else { String::new() }).unwrap();
    if dec_in_h {
        writeln!(s, "  rem1 = {}", ["iadd rem, m1", "isub rem, one"][r.n(2)]).unwrap();
    }
    if r.p(15) {
        writeln!(s, "  hx = {} i, x", ["iadd", "bxor", "umin", "umax", "isub"][r.n(5)]).unwrap();
    } else {
        writeln!(s, "  hx = band i, x").unwrap();
    }
    let hexb = ["i", "i", "i", "hx", "n", "x", "rem"][r.n(7)];
    let hexit = ex("acc", hexb);
    match r.n(4) {
        0 => writeln!(s, "  c = icmp ult i, {lim}\n  brif c, block2, {hexit}").unwrap(),
        1 => writeln!(s, "  c = icmp ugt {lim}, i\n  brif c, block2, {hexit}").unwrap(),
        2 => writeln!(s, "  c = icmp uge i, {lim}\n  brif c, {hexit}, block2").unwrap(),
        _ => writeln!(s, "  c = icmp ule {lim}, i\n  brif c, {hexit}, block2").unwrap(),
    }
    writeln!(s, "block2:\n  w = {}\n  a1 = imul acc, two64\n  a2 = iadd a1, w", wd("i")).unwrap();
    let mut a = "a2".to_string();
    if r.p(25) {
        writeln!(s, "  cw = uext.i64 c\n  a3 = bxor {a}, cw").unwrap();
        a = "a3".into();
    }
    if r.p(25) {
        writeln!(s, "  hw = {}\n  a4 = iadd {a}, hw", wd("hx")).unwrap();
        a = "a4".into();
    }
    if r.p(25) {
        writeln!(s, "  call @obs({a})").unwrap();
    }
    match r.n(5) {
        0 => {
            let v = ["i", "hx", "x"][r.n(3)];
            writeln!(s, "  q = icmp eq i, x\n  brif q, {}, block3\nblock3:", ex(&a, v)).unwrap();
        }
        1 => {
            let v = ["i", "rem", "x"][r.n(3)];
            writeln!(s, "  q = icmp eq i, x\n  brif q, block7, block3\nblock7:\n  kk = {}\n  return kk\nblock3:", wd(v)).unwrap();
        }
        2 => writeln!(s, "  q = icmp ult i, x\n  brif q, block4, block3\nblock4:\n  call @obs(acc)\n  jump block3\nblock3:").unwrap(),
        _ => {}
    }
    writeln!(s, "  i1 = iadd i, one").unwrap();
    if !dec_in_h {
        writeln!(s, "  rem1 = {}", ["iadd rem, m1", "isub rem, one", "iadd m1, rem"][r.n(3)]).unwrap();
    }
    if two {
        writeln!(s, "  rb1 = isub rb, one").unwrap();
    }
    let rslot = match r.n(12) {
        0 => "rem",
        1 => "n",
        _ => "rem1",
    };
    let back = format!(
        "block1(i1, {rslot}, {a}{})",
        if two { format!(", {}", ["rb1", "rb1", "rem1", "rb"][r.n(4)]) } else { String::new() }
    );
    let lb = match hexb {
        "i" => ["i1", "i1", "i1", "i", "rem1"][r.n(5)],
        "rem" => "rem1",
        o => o,
    };
    let lexit = ex(&a, lb);
    let dv = if two && r.p(30) { "rb1" } else { "rem1" };
    match r.n(7) {
        0..=2 => writeln!(s, "  brif {dv}, {back}, {lexit}").unwrap(),
        3 | 4 => writeln!(s, "  lc = icmp ne {dv}, z\n  brif lc, {back}, {lexit}").unwrap(),
        5 => writeln!(s, "  lc = icmp eq z, {dv}\n  brif lc, {lexit}, {back}").unwrap(),
        _ => writeln!(s, "  lc = icmp ne {dv}, z\n  brif lc, {back}, {}", ex(&a, "x")).unwrap(),
    }
    if nest {
        writeln!(s, "block21(o: i64{}):", if ety { format!(", p: {t}") } else { String::new() }).unwrap();
        if ety {
            writeln!(s, "  pw = {}\n  o2 = bxor o, pw", wd("p")).unwrap();
        } else {
            writeln!(s, "  o2 = iadd o, one64").unwrap();
        }
        writeln!(s, "  oi1 = iadd oi, one64\n  lx = icmp ult oi1, two64\n  brif lx, block20(oi1, o2), block22\nblock22:\n  return o2\n}}").unwrap();
    } else {
        writeln!(s, "block9(o: i64{}):", if ety { format!(", p: {t}") } else { String::new() }).unwrap();
        if ety {
            writeln!(s, "  pw = {}\n  o2 = bxor o, pw\n  return o2\n}}", wd("p")).unwrap();
        } else {
            writeln!(s, "  return o\n}}").unwrap();
        }
    }
    s
}

/// `i + k <=u limit` + wrap-check loop template (exercises `eqprop::nowrap_add_bound_once`
/// followed by post-exit compares of `limit` and recomputed expressions in full O2/O3).
fn gen_nowrap(r: &mut Rng, ty: Type) -> String {
    let t = format!("{ty}");
    let wd = |v: &str| if ty == Type::I64 { format!("bor {v}, {v}") } else { format!("uext.i64 {v}") };
    let mut s = format!("decl @obs(i64) import\nfunc @f({t}, {t}, {t}) -> i64 export {{\nblock0(limit: {t}, x: {t}, y: {t}):\n  z = iconst.{t} 0\n");
    let k = [1u64, 2, 4, 8, 8, 16, 100][r.n(7)];
    let kin = r.p(70);
    if kin {
        writeln!(s, "  k = iconst.{t} {k}\n  px = bxor x, k").unwrap();
    } else {
        writeln!(s, "  px = bxor x, y").unwrap();
    }
    let nest = r.p(35);
    if r.p(30) {
        writeln!(s, "  ps = isub limit, x").unwrap();
    } else {
        writeln!(s, "  ps = umin limit, x").unwrap();
    }
    let lim = ["limit", "limit", "limit", "ps", "x"][r.n(5)];
    if nest {
        writeln!(s, "  oz = iconst.i64 0\n  jump block20(oz)\nblock20(oi: i64):\n  jump block30\nblock30:").unwrap();
    }
    let i0 = ["z", "z", "z", "y", "px"][r.n(5)];
    let j0 = ["z", "x", "limit"][r.n(3)];
    writeln!(s, "  s0 = iconst.i64 7\n  jump block1({i0}, {j0}, s0)\nblock1(i: {t}, j: {t}, acc: i64):").unwrap();
    if !kin {
        writeln!(s, "  k = iconst.{t} {k}").unwrap();
    }
    writeln!(s, "  r = iadd i, k").unwrap();
    if r.p(50) {
        writeln!(s, "  hq = {} {lim}, x", ["iadd", "bxor", "imul"][r.n(3)]).unwrap();
    } else {
        writeln!(s, "  hq = bxor x, y").unwrap();
    }
    let ep = r.n(3);
    let eargs = ["", "(acc)", "(acc, i)"][ep];
    let eargs = if ep == 2 && r.p(40) { "(acc, x)" } else { eargs };
    let exit = format!("block9{eargs}");
    match r.n(4) {
        0 => writeln!(s, "  c = icmp ule r, {lim}\n  brif c, block2, {exit}").unwrap(),
        1 => writeln!(s, "  c = icmp uge {lim}, r\n  brif c, block2, {exit}").unwrap(),
        2 => writeln!(s, "  c = icmp ult {lim}, r\n  brif c, {exit}, block2").unwrap(),
        _ => writeln!(s, "  c = icmp ugt r, {lim}\n  brif c, {exit}, block2").unwrap(),
    }
    match r.n(4) {
        0 => writeln!(s, "block2:\n  d = icmp ugt i, r\n  brif d, {exit}, block3").unwrap(),
        1 => writeln!(s, "block2:\n  d = icmp ult r, i\n  brif d, {exit}, block3").unwrap(),
        2 => writeln!(s, "block2:\n  d = icmp ule i, r\n  brif d, block3, {exit}").unwrap(),
        _ => writeln!(s, "block2:\n  d = icmp uge r, i\n  brif d, block3, {exit}").unwrap(),
    }
    writeln!(s, "block3:\n  three = iconst.i64 3\n  iw = {}\n  a1 = imul acc, three\n  a2 = iadd a1, iw", wd("i")).unwrap();
    writeln!(
        s,
        "  bc = icmp {} r, {}\n  bw = uext.i64 bc\n  a3 = bxor a2, bw",
        ["ult", "ule", "ugt", "uge"][r.n(4)],
        ["limit", lim, "x"][r.n(3)]
    )
    .unwrap();
    if r.p(50) {
        writeln!(s, "  call @obs(a3)").unwrap();
    }
    if r.p(35) {
        writeln!(s, "  mq = icmp eq i, y\n  brif mq, block5, block4\nblock5:\n  return a3\nblock4:").unwrap();
    }
    let jn = ["j", "i", "r", "hq"][r.n(4)];
    writeln!(s, "  jump block1(r, {jn}, a3)").unwrap();
    writeln!(s, "block9{}:", ["", "(e0: i64)", &format!("(e0: i64, e1: {t})")][ep]).unwrap();
    let mut o = if ep == 0 {
        writeln!(s, "  q0 = iconst.i64 5").unwrap();
        "q0".to_string()
    } else {
        "e0".into()
    };
    if ep == 2 {
        writeln!(s, "  e1w = {}\n  q1 = bxor {o}, e1w", wd("e1")).unwrap();
        o = "q1".into();
    }
    if !kin || r.p(30) {
        writeln!(s, "  kk = iconst.{t} {}", [k, k, k + 1, k.wrapping_sub(1)][r.n(4)]).unwrap();
    } else {
        writeln!(s, "  kk = bor k, z").unwrap();
    }
    let kk = if kin && r.p(60) { "k" } else { "kk" };
    for q in 0..2 {
        let (p1, p2) = match r.n(5) {
            0 | 1 => (lim, kk),
            2 => (kk, lim),
            3 => ("limit", kk),
            _ => (lim, "x"),
        };
        writeln!(s, "  tc{q} = icmp {} {p1}, {p2}", ["ult", "ule", "ugt", "uge"][r.n(4)]).unwrap();
        if r.p(50) {
            writeln!(s, "  tw{q} = uext.i64 tc{q}\n  tk{q} = iconst.i64 {}\n  tm{q} = imul {o}, tk{q}\n  ta{q} = iadd tm{q}, tw{q}", 5 + 2 * q).unwrap();
            o = format!("ta{q}");
        } else {
            writeln!(s, "  brif tc{q}, block4{q}, block5{q}\nblock4{q}:\n  call @obs({o})\n  jump block5{q}\nblock5{q}:").unwrap();
        }
    }
    if r.p(50) {
        writeln!(s, "  hr = {} {lim}, x\n  hv = {}\n  oh = bxor {o}, hv", ["iadd", "bxor", "imul"][r.n(3)], wd("hr")).unwrap();
        o = "oh".into();
    }
    if nest {
        writeln!(s, "  o1 = iconst.i64 1\n  o2 = iconst.i64 2\n  oi1 = iadd oi, o1\n  ol = icmp ult oi1, o2\n  call @obs({o})\n  brif ol, block20(oi1), block22\nblock22:\n  return {o}\n}}").unwrap();
    } else {
        writeln!(s, "  return {o}\n}}").unwrap();
    }
    s
}

fn pipe_fuzz_nowrap(n: usize, seed: u64, level: OptLevel) -> (usize, usize, Vec<String>) {
    let (mut runs, mut bad_n, mut fails) = (0, 0, vec![]);
    let pool = [0u64, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 99, 100, 101, 200, 248, 254, 255, u64::MAX];
    for i in 0..n {
        let mut r = Rng::new(seed + i as u64);
        let ty = [Type::I8, Type::I64, Type::I32][r.n(3)];
        let src = gen_nowrap(&mut r, ty);
        let Ok(orig) = parse_module(&src) else { continue };
        if verify_module(&orig).is_err() {
            continue;
        }
        let mut m = orig.clone();
        m.decls.x86_64 = true;
        if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::optimize_module(&mut m, level))) {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string())).unwrap_or_default();
            bad_n += 1;
            if fails.len() < 3 {
                fails.push(format!("seed {}: PANIC {msg}\n{src}", seed + i as u64));
            }
            continue;
        }
        let id = orig.decls.func_by_name("f").unwrap();
        let Some(id2) = m.decls.func_by_name("f") else { continue };
        let mut bad = verify_module(&m).err().map(|e| format!("verify {e}"));
        if bad.is_none() {
            'g: for &a in &pool[..10] {
                for _ in 0..3 {
                    let args = vec![val(ty, a), val(ty, pool[r.n(pool.len())]), val(ty, pool[r.n(pool.len())])];
                    runs += 1;
                    if let Err(e) = refines(&run_outcome(&orig, id, &args, 4000), &run_outcome(&m, id2, &args, 9000)) {
                        bad = Some(format!("args {args:?}: {e}"));
                        break 'g;
                    }
                }
            }
        }
        if let Some(b) = bad {
            bad_n += 1;
            if fails.len() < 3 {
                fails.push(format!("seed {}: {b}\n{src}\n--- opt\n{}", seed + i as u64, show(&m, id2)));
            }
        }
    }
    (runs, bad_n, fails)
}

#[test]
fn nowrap_pipeline_o2_o3_fuzz() {
    let n = env_n("FORGE_LCP_PIPE_N", 120);
    let seed = env_n("FORGE_LCP_FUZZ_SEED", 1) as u64 * 9_300_000;
    let mut total_bad = 0;
    for (lv, lname) in [(OptLevel::O2, "O2"), (OptLevel::O3, "O3")] {
        let (runs, bad, fails) = pipe_fuzz_nowrap(n, seed, lv);
        eprintln!("pipeline nowrap {lname}: {n} fns, {runs} runs, bad {bad}");
        for f in &fails {
            eprintln!("FAIL nowrap {lname}: {f}");
        }
        total_bad += bad;
    }
    assert_eq!(total_bad, 0);
}

#[test]
fn coiv_tag2_and_take2_fuzz() {
    let n = env_n("FORGE_LCP_FUZZ_N", 200);
    let seed = env_n("FORGE_LCP_FUZZ_SEED", 1) as u64 * 9_100_000;
    let (mut bad, mut runs) = (0usize, 0usize);
    for (kind, name) in [(0usize, "tag2"), (1usize, "take2")] {
        let mut ch_n = 0usize;
        let mut fails: Vec<String> = vec![];
        for i in 0..n {
            let mut r = Rng::new(seed + (kind as u64) * 100_000 + i as u64);
            let ty = [Type::I8, Type::I64, Type::I32, Type::I16][r.n(4)];
            let src = if kind == 0 { gen_tag2(&mut r) } else { gen_take2(&mut r, ty) };
            let (o, m, id, ch) = coiv_run(&src).unwrap();
            if !ch {
                continue;
            }
            ch_n += 1;
            if let Err(e) = verify_module(&m) {
                bad += 1;
                if fails.len() < 3 {
                    fails.push(format!("seed {}: verify {e}\n{src}\n--- opt\n{}", i, show(&m, id)));
                }
                continue;
            }
            if kind == 0 {
                'g0: for a in [0u64, 1, 2, 3, 5] {
                    for b in [0u64, 1, 5, u64::MAX] {
                        for c in [0u64, 1, 2, 3] {
                            let args = [Val::u64(a), Val::u64(b), val(Type::I8, c)];
                            runs += 1;
                            if let Err(e) = refines(&run_outcome(&o, id, &args, 4000), &run_outcome(&m, id, &args, 8000)) {
                                bad += 1;
                                if fails.len() < 3 {
                                    fails.push(format!("seed {i} args {args:?}: {e}\n{src}\n--- opt\n{}", show(&m, id)));
                                }
                                break 'g0;
                            }
                        }
                    }
                }
            } else {
                let g: &[u64] = if ty == Type::I8 { &[0, 1, 2, 3, 5, 255] } else { &[0, 1, 2, 3, 5, 17] };
                'g1: for &a in g {
                    for &b in g {
                        for &c in &[0u64, 1, 4, u64::MAX] {
                            let args = [val(ty, a), val(ty, b), val(ty, c), Val::i64(0x1234_5678_9abc_def1)];
                            runs += 1;
                            if let Err(e) = refines(&run_outcome(&o, id, &args, 4000), &run_outcome(&m, id, &args, 8000)) {
                                bad += 1;
                                if fails.len() < 3 {
                                    fails.push(format!("seed {i} args {args:?}: {e}\n{src}\n--- opt\n{}", show(&m, id)));
                                }
                                break 'g1;
                            }
                        }
                    }
                }
            }
        }
        eprintln!("coiv_{name}: {n} fns, {ch_n} changed, {runs} runs, fails {}", fails.len());
        for f in &fails {
            eprintln!("FAIL {name}: {f}");
        }
    }
    assert_eq!(bad, 0);
}

#[test]
fn nowrap_exit_reads_i_and_r_refused_by_dom_ok() {
    let cases = [
        (
            "nowrap_exit_reads_i",
            r#"
func @f(i64, i64) -> i64 export {
block0(limit: i64, x: i64):
  k = iconst.i64 8
  jump block1(x)
block1(i: i64):
  r = iadd i, k
  c = icmp ule r, limit
  brif c, block2, block4
block2:
  d = icmp ugt i, r
  brif d, block4, block3
block3:
  jump block1(r)
block4:
  return i
}
"#,
        ),
        (
            "nowrap_exit_reads_r",
            r#"
func @f(i64, i64) -> i64 export {
block0(limit: i64, x: i64):
  k = iconst.i64 8
  jump block1(x)
block1(i: i64):
  r = iadd i, k
  c = icmp ule r, limit
  brif c, block2, block4
block2:
  d = icmp ugt i, r
  brif d, block4, block3
block3:
  jump block1(r)
block4:
  return r
}
"#,
        ),
    ];
    let g = [0u64, 1, 2, 7, 8, 9, 16, 40, u64::MAX - 7, u64::MAX];
    for (name, src) in cases {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();

        // Single-pass eqprop must refuse `nowrap_add_bound_once` via `dom_ok` (eqprop.rs:326).
        let mut m1 = orig.clone();
        let ch = {
            let f = m1.bodies[id.index()].as_mut().unwrap();
            crate::eqprop::run_ule_and_nowrap(f)
        };
        assert!(!ch, "{name}: dom_ok must refuse nowrap_add_bound_once when exit reads loop-header def directly");
        verify_module(&m1).unwrap();

        // Full O2 and O3 pipelines must also preserve exact semantics.
        for lv in [OptLevel::O2, OptLevel::O3] {
            let mut mp = orig.clone();
            mp.decls.x86_64 = true;
            crate::optimize_module(&mut mp, lv);
            verify_module(&mp).unwrap();
            let nid = mp.decls.func_by_name("f").unwrap();
            for &lim in &g {
                for &x in &g {
                    let args = [Val::u64(lim), Val::u64(x)];
                    refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&mp, nid, &args, 9000))
                        .unwrap_or_else(|e| panic!("{name} [{lv:?}] ({lim}, {x}): {e}"));
                }
            }
        }
    }
}

#[test]
fn coiv_tag_exit_is_join_preserves_semantics() {
    let src = r#"
func @f(i64, i64, i8) -> i64 export {
block0(n: i64, x: i64, s: i8):
  k0 = iconst.i8 0
  k1 = iconst.i8 1
  brif s, block4(k0, x, k1), block4(k1, n, s)
block4(t: i8, v: i64, c: i8):
  brif c, block5, block4(k0, v, k1)
block5:
  switch t, block7 [0: block6, 1: block4(k0, v, k1)]
block6:
  return v
block7:
  trap 1
}
"#;
    let orig = parse_module(src).unwrap();
    verify_module(&orig).unwrap();
    let id = orig.decls.func_by_name("f").unwrap();
    let (_, m1, _, _) = coiv_run(src).unwrap();
    verify_module(&m1).unwrap();
    for lv in [None, Some(OptLevel::O2), Some(OptLevel::O3)] {
        let mut m = orig.clone();
        m.decls.x86_64 = true;
        if let Some(level) = lv {
            crate::optimize_module(&mut m, level);
        } else {
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            crate::run_pass("coiv", m.bodies[id.index()].as_mut().unwrap(), &cx);
        }
        verify_module(&m).unwrap();
        let nid = m.decls.func_by_name("f").unwrap();
        for n in [0u64, 1, 7] {
            for x in [0u64, 2, 9] {
                for s in [0i8, 1] {
                    let args = [Val::u64(n), Val::u64(x), Val::i8(s)];
                    refines(&run_outcome(&orig, id, &args, 4000), &run_outcome(&m, nid, &args, 8000)).unwrap();
                }
            }
        }
    }
}

#[test]
fn block_merges_drop_ro_slice_loads() {
    let arm = |p: &str| {
        format!(
            "  p{p} = load.i64 notrap aligned slot_a\n  l{p} = load.i64 notrap aligned slot_a+8\n  q{p} = load.i64 notrap aligned slot_b\n  m{p} = load.i64 notrap aligned slot_b+8\n"
        )
    };
    let tail = "block9(pa: i64, la: i64, pb: i64, lb: i64):\n  lim = umin la, lb\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z)\nblock1(i: i64):\n  lt = icmp ult i, lim\n  brif lt, block3, block4(i)\nblock3:\n  aa = iadd pa, i\n  ba = iadd pb, i\n  xa = load.i8 notrap aligned aa\n  xb = load.i8 notrap aligned ba\n  eq = icmp eq xa, xb\n  i2 = iadd i, one\n  brif eq, block1(i2), block4(i)\nblock4(res: i64):\n  return res\n";
    let seqs: &[&[&str]] = &[
        &["cfg_simplify"],
        &["merge_ends", "cfg_simplify"],
        &["merge_tails", "cfg_simplify"],
        &["jump_thread", "cfg_simplify"],
        &["hoist", "cfg_simplify"],
        &["ifconv", "cfg_simplify"],
        &["hoist", "cfg_simplify", "cse", "dce", "compact"],
        &["sink", "cfg_simplify", "instcombine", "cse"],
    ];
    for first in [false, true] {
        let (x, y) = if first { ("5", "2") } else { ("2", "5") };
        let src = format!(
            "func @f(i64, i64, i8) -> i64 export {{\nblock0(slot_a: i64, slot_b: i64, s: i8):\n  brif s, block{x}, block{y}\nblock{x}:\n{}  jump block9(p{x}, l{x}, q{x}, m{x})\nblock{y}:\n{}  jump block9(p{y}, l{y}, q{y}, m{y})\n{tail}  ro_slice_loads p5 l5 1 q5 m5 1\n}}\n",
            arm(x),
            arm(y)
        );
        for &seq in seqs {
            let mut m = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
            m.decls.x86_64 = true;
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let v = {
                let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
                let f = m.bodies[id.index()].as_mut().unwrap();
                for &p in seq {
                    crate::run_pass(p, f, &cx);
                }
                crate::search_vec::run(f, &cx, true)
            };
            verify_module(&m).unwrap();
            assert!(!v, "block merge (tagged_first={first}, seq={seq:?}) must NOT vectorize when one arm is untagged");
        }
    }
}

#[test]
fn eqprop_acyclic_join_rejects_pred_local_bound() {
    // At acyclic join `block3(v)`, `block1` defines `u_local` (which does NOT
    // dominate `block3`) and passes `a <=u u_local` on `block1 -> block3`;
    // `block2` passes `b` with no relation to `u_local`. The dominance guard at
    // `eqprop.rs:929-938` must reject `u_local` as a candidate bound at `block3`.
    let src = r#"
func @f(i64, i64, i8) -> i64 export {
block0(a: i64, b: i64, s: i8):
  brif s, block1, block2
block1:
  one = iconst.i64 1
  u_local = iadd a, one
  lt = icmp ult a, u_local
  brif lt, block3(a), block4
block2:
  jump block3(b)
block3(v: i64):
  return v
block4:
  z = iconst.i64 0
  return z
}
"#;
    let orig = parse_module(src).unwrap();
    verify_module(&orig).unwrap();
    let mut m = orig.clone();
    let id = m.decls.func_by_name("f").unwrap();
    let _ = crate::eqprop::run_ule_and_nowrap(m.bodies[id.index()].as_mut().unwrap());
    verify_module(&m).unwrap();
    for a in [0u64, 5, u64::MAX] {
        for b in [0u64, 7] {
            for s in [0i8, 1] {
                let args = [Val::u64(a), Val::u64(b), Val::i8(s)];
                refines(&run_outcome(&orig, id, &args, 2000), &run_outcome(&m, id, &args, 2000)).unwrap();
            }
        }
    }
}

#[test]
fn eqprop_p0_nowrap_stale_cfg_and_debug_cfg_guard() {
    // 1. `eqprop` mutates the CFG and must NOT be registered `cfg_preserving`.
    let eq_idx = crate::pass_index("eqprop");
    assert!(!crate::options().steps[eq_idx].cfg_preserving, "eqprop modifies CFG and must not be cfg_preserving");

    // 2. Direct IR repro of `p0_eqprop_stale_cfg.rs::h1` across O2 and O3:
    //    `limit = 0` must return `7` (NOT `100` from stale domtree after `nowrap_add_bound_once`).
    let src = r#"
func @f(i64) -> i64 export {
block0(limit: i64):
  z = iconst.i64 0
  k8 = iconst.i64 8
  jump block1(z)
block1(i: i64):
  r = iadd i, k8
  c = icmp ule r, limit
  brif c, block2, block4
block2:
  d = icmp ugt i, r
  brif d, block4, block3
block3:
  jump block1(r)
block4:
  ge = icmp uge limit, k8
  c100 = iconst.i64 100
  c7 = iconst.i64 7
  res = select ge, c100, c7
  return res
}
"#;
    let orig = parse_module(src).unwrap();
    verify_module(&orig).unwrap();
    let oid = orig.decls.func_by_name("f").unwrap();
    for lv in [OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        m.decls.x86_64 = true;
        crate::optimize_module(&mut m, lv);
        verify_module(&m).unwrap();
        let nid = m.decls.func_by_name("f").unwrap();
        for lim in [0u64, 1, 7, 8, 9, 16, 40] {
            let expected = if lim >= 8 { 100 } else { 7 };
            let got = run_outcome(&m, nid, &[Val::u64(lim)], 5000);
            assert_eq!(got.result, Ok(vec![Val::u64(expected)]), "lv={lv:?} lim={lim}");
            refines(&run_outcome(&orig, oid, &[Val::u64(lim)], 5000), &got).unwrap();
        }
    }

    // 3. Pass-runner debug check (`util::pipe_fast_after_pass`): if a pass
    //    marked `cfg_preserving` mutates a terminator without calling
    //    `pipe_fast_mark_cfg_dirty()`, `pipe_fast_after_pass` panics immediately.
    let mut m_bad = orig.clone();
    let f_bad = m_bad.bodies[oid.index()].as_mut().unwrap();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = crate::util::pipe_fast_enter(f_bad, false);
        let _ = crate::util::analyses_dom(f_bad);
        crate::util::pipe_fast_before_pass(true, false);
        let b1 = f_bad.layout[1];
        let term = f_bad.terminator(b1).unwrap();
        let b4 = f_bad.layout[4];
        *f_bad.inst_mut(term) = InstData::Jump { dest: BlockCall { block: b4, args: ValueList::EMPTY } };
        crate::util::pipe_fast_after_pass(f_bad, "synthetic_stale_cfg", true, true, false);
    }));
    assert!(caught.is_err(), "pipe_fast_after_pass must panic when a cfg_preserving pass mutates the CFG");

    // 4. Nested `run_pass` inside a non-`cfg_preserving` outer pass (e.g. `ifconv`
    //    mutating CFG then calling `run_pass("cfg_simplify")` which returns `false`):
    //    `run_pass` must invalidate the outer pass's pre-mutation cached CFG so the
    //    no-op sub-pass cannot promote stale `cached=true` into `fast=true`.
    let mut m_nested = orig.clone();
    let cx_nested = PassCtx { decls: &m_nested.decls, level: OptLevel::O3, attrs: None };
    let f_nested = m_nested.bodies[oid.index()].as_mut().unwrap();
    {
        let _guard = crate::util::pipe_fast_enter(f_nested, false);
        let _ = crate::util::analyses_dom(f_nested);
        crate::util::pipe_fast_before_pass(false, false);
        // Simulate outer non-`cfg_preserving` CFG edit followed by a no-op nested `run_pass`.
        let b1 = f_nested.layout[1];
        let term = f_nested.terminator(b1).unwrap();
        let b4 = f_nested.layout[4];
        *f_nested.inst_mut(term) = InstData::Jump { dest: BlockCall { block: b4, args: ValueList::EMPTY } };
        let _ = crate::run_pass("dce", f_nested, &cx_nested);
        // A subsequent `analyses_dom` inside the outer pass must see the NEW CFG, not the stale one.
        let ana = crate::util::analyses_dom(f_nested);
        assert_eq!(ana.cfg.succs(b1), &[b4], "nested run_pass must not leave stale CFG cached");
    }
}

#[test]
fn pipe_fast_guard_drop_invalidates_outer_cfg_cache_on_nested_run_passes() {
    // Repro from pr34/r3/stale.fir: `cse` caches ANALYSES, then `heap2stack`
    // invokes nested `run_passes` (which creates/drops an inner `PipeFastGuard`
    // and modifies the CFG). On return from `heap2stack`, `PipeFastGuard::drop`
    // must NOT restore `cached = true` / `fast = true` for the outer pipeline,
    // or a subsequent pass (or `analyses_dom`) observes a stale CFG.
    let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @sink(i64) import
func @f(i64, i64) -> i64 export {
block0(i: i64, x: i64):
  c64 = iconst.i64 64
  c16 = iconst.i64 16
  c8 = iconst.i64 8
  c7 = iconst.i64 7
  c3 = iconst.i64 3
  outer = call @__rust_alloc(c16, c8)
  brif outer, block1, block9
block1:
  inner = call @__rust_alloc(c64, c8)
  brif inner, block2, block9
block2:
  store inner, outer
  store x, outer+8
  brif x, block3, block4
block3:
  call @sink(x)
  jump block5
block4:
  call @sink(i)
  jump block5
block5:
  p = load.i64 outer
  store x, p
  store i, p+8
  store x, p+16
  store i, p+24
  store x, p+32
  store i, p+40
  store x, p+48
  store i, p+56
  j = band i, c7
  o = ishl j, c3
  q = iadd p, o
  r = load.i64 q
  call @__rust_dealloc(p, c64, c8)
  call @__rust_dealloc(outer, c16, c8)
  return r
block9:
  trap 1
}
"#;
    let mut m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let id = m.decls.func_by_name("f").unwrap();
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
    let f = m.bodies[id.index()].as_mut().unwrap();
    // Run `cse` then `heap2stack` then `dce` (a no-op/cfg_preserving pass)
    // inside one `run_passes` pipeline, then assert `analyses_dom(f)` matches
    // fresh `Cfg::compute(f)` (and does not panic under `FORGE_VERIFY_EACH_PASS=1`).
    crate::run_passes(&["cse", "heap2stack", "cse"], f, &cx);
    verify_module(&m).unwrap();
    let f = m.body(id).unwrap();
    let fresh = forge_ir::analysis::Cfg::compute(f);
    let ana = crate::util::analyses_dom(f);
    for &b in &f.layout {
        assert_eq!(ana.cfg.succs(b), fresh.succs(b), "stale cached CFG at {b}");
    }
}
