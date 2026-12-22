//! Loop passes on random loops: closed forms, bit loops, conditional stores,
//! invariant switches, bounds-checked loops, searches and reductions, each
//! optimized by its own pass and by the whole pipelines and compared with the
//! original in the interpreter. Same seeds on every run. Before its fixes the
//! review of these passes found two miscompiles this way; both shapes are also
//! here as fixed programs.

use forge_interp::{Interpreter, LogEntry, Trap, Val};
use forge_ir::{Module, TargetFeatures, Type, parse::parse_module, verify::verify_module};
use std::fmt::Write;

use crate::inline::InlinePolicy;
use crate::*;

/// A deterministic generator (splitmix64).
struct R(u64);
impl R {
    fn n(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn b(&mut self, n: u64) -> u64 {
        self.n() % n
    }
    fn p<'a>(&mut self, xs: &[&'a str]) -> &'a str {
        xs[self.b(xs.len() as u64) as usize]
    }
    fn c(&mut self, a: u64, b: u64) -> bool {
        self.b(b) < a
    }
}

/// An argument: an integer, or a pointer to memory of its own holding these bytes.
#[derive(Clone, Debug)]
enum A {
    I(Type, u64),
    P(Vec<u8>),
    /// The same pointer as an earlier argument, plus an offset.
    Same(usize, u64),
}
struct Case {
    src: String,
    args: Vec<Vec<A>>,
}

const IT: [&str; 4] = ["i8", "i16", "i32", "i64"];
fn ty(s: &str) -> Type {
    Type::from_name(s).unwrap()
}
fn mask(t: &str, v: u64) -> u64 {
    match ty(t).bits() {
        64 => v,
        b => v & ((1 << b) - 1),
    }
}
fn konst(s: &mut String, name: &str, t: &str, v: u64) {
    let v = mask(t, v);
    writeln!(s, "  {name} = iconst.{t} {}", if t == "i64" { (v as i64).to_string() } else { v.to_string() }).unwrap();
}

/// Counted loops with polynomial sums: every counter width, step, compare, and guard form.
fn closed(r: &mut R) -> Case {
    let t = r.p(&IT);
    let at = if r.c(1, 4) { r.p(&IT) } else { t };
    let step: i64 = [1, 1, 1, -1, -1, 2, 3, -2, 4, 5, -3][r.b(11) as usize];
    let up = step > 0;
    let cc = if r.c(1, 3) {
        "ne"
    } else if up {
        r.p(&["ult", "slt", "ule", "sle", "ne"])
    } else {
        r.p(&["ugt", "sgt", "uge", "sge", "ne"])
    };
    let start = [0i64, 0, 0, 1, 2, 7, -1, -5, 100][r.b(9) as usize];
    let start_arg = r.c(1, 3);
    let mut s = format!(
        "decl @sink(i64) import\nfunc @f({t}, {t}, {at}, {at}) -> {at}, {t}, {at} export {{\nblock0(s: {t}, e: {t}, c: {at}, a0: {at}):\n"
    );
    konst(&mut s, "st0", t, start as u64);
    konst(&mut s, "k", t, step as u64);
    konst(&mut s, "k2", at, [1u64, 3, 5, 100, u64::MAX, 0][r.b(6) as usize]);
    konst(&mut s, "js", at, [1u64, 2, 0, u64::MAX, 9][r.b(5) as usize]);
    let st = if start_arg { "s" } else { "st0" };
    let mut body = String::new();
    // `i` in the accumulator's type.
    let cv = |body: &mut String, i: &str, o: &str| {
        let (a, b) = (ty(t).bits(), ty(at).bits());
        if a == b {
            return i.to_string();
        }
        writeln!(body, "  {o} = {}.{at} {i}", if a < b { "uext" } else { "trunc" }).unwrap();
        o.to_string()
    };
    let bottom = r.c(1, 2);
    let use_next = r.c(1, 4);
    let order = r.c(1, 2);
    if order {
        writeln!(body, "  ni = iadd i, k").unwrap();
    }
    let iv = if use_next && order { "ni" } else { "i" };
    let x = cv(&mut body, iv, "x");
    let term = |r: &mut R, body: &mut String, o: &str, x: &str| match r.b(9) {
        0 => {
            writeln!(body, "  {o} = imul {x}, {x}").unwrap();
            o.to_string()
        }
        1 => {
            writeln!(body, "  {o} = imul {x}, k2").unwrap();
            o.to_string()
        }
        2 => {
            writeln!(body, "  {o} = imul {x}, c").unwrap();
            o.to_string()
        }
        3 => "c".into(),
        4 => "k2".into(),
        5 => {
            writeln!(body, "  {o} = iadd {x}, c").unwrap();
            o.to_string()
        }
        6 => "j".into(),
        7 => {
            writeln!(body, "  {o} = imul j, {x}").unwrap();
            o.to_string()
        }
        _ => x.to_string(),
    };
    let t1 = term(r, &mut body, "t1", &x);
    let t2 = term(r, &mut body, "t2", &x);
    let (o1, o2) = (if r.c(1, 9) { "bxor" } else { r.p(&["iadd", "iadd", "isub"]) }, r.p(&["iadd", "isub", "iadd"]));
    writeln!(body, "  na = {o1} a, {t1}\n  nq = {o2} q, {t2}\n  nj = iadd j, js").unwrap();
    if r.c(1, 16) {
        writeln!(body, "  sk = uext.i64 {}", if t == "i64" { "c8" } else { "i" }).unwrap();
        if t == "i64" {
            body = body.replace("  sk = uext.i64 c8\n", "  sk = iadd i, i\n");
        }
        body.push_str("  call @sink(sk)\n");
    }
    if !order {
        writeln!(body, "  ni = iadd i, k").unwrap();
    }
    let swap = r.c(1, 4);
    let cmp = |a: &str| if swap { format!("icmp {} e, {a}", sw(cc)) } else { format!("icmp {cc} {a}, e") };
    let inv = r.c(1, 5);
    let br = |c: &str, y: &str, n: &str| {
        if inv { format!("  z = iconst.i8 0\n  nc = icmp eq {c}, z\n  brif nc, {n}, {y}\n") } else { format!("  brif {c}, {y}, {n}\n") }
    };
    if bottom {
        let guard = r.b(4);
        let test = if r.c(1, 4) { "i" } else { "ni" };
        let g = match guard {
            0 => "  jump block1(ST, a0, c, k2)\n".to_string(),
            1 => format!("  g = icmp {cc} ST, e\n  brif g, block1(ST, a0, c, k2), block3(a0, ST, c)\n"),
            2 => "  g = icmp eq ST, e\n  brif g, block3(a0, ST, c), block1(ST, a0, c, k2)\n".to_string(),
            _ => format!("  g = icmp {} ST, e\n  brif g, block1(ST, a0, c, k2), block3(a0, ST, c)\n", if up { "ult" } else { "ugt" }),
        };
        s += &g.replace("ST", st);
        write!(
            s,
            "block1(i: {t}, a: {at}, q: {at}, j: {at}):\n{body}  go = {}\n{}",
            cmp(test),
            br("go", "block1(ni, na, nq, nj)", "block3(na, ni, nq)")
        )
        .unwrap();
    } else {
        write!(s, "  jump block1({st}, a0, c, k2)\nblock1(i: {t}, a: {at}, q: {at}, j: {at}):\n  go = {}\n{}block2:\n{body}  jump block1(ni, na, nq, nj)\n", cmp("i"), br("go", "block2", "block3(a, i, q)")).unwrap();
    }
    write!(s, "block3(ra: {at}, ri: {t}, rq: {at}):\n  return ra, ri, rq\n}}\n").unwrap();
    let mut args = Vec::new();
    for i in 0..28u64 {
        let s0 = match r.b(6) {
            0 => 0,
            1 => r.b(20),
            2 => 0u64.wrapping_sub(r.b(9)),
            3 => (1u64 << (ty(t).bits() - 1)).wrapping_sub(r.b(4)),
            4 => (1u64 << (ty(t).bits() - 1)).wrapping_add(r.b(4)),
            _ => r.n(),
        };
        let base = if start_arg { s0 } else { start as u64 };
        let e = match i {
            0 => base,
            1 => base.wrapping_add(step as u64),
            2 => base.wrapping_sub(1),
            3 => 0,
            4 => u64::MAX,
            5 => 1 << (ty(t).bits() - 1),
            6 => (1 << (ty(t).bits() - 1)) - 1,
            _ => {
                let m = r.b(300);
                base.wrapping_add((step as u64).wrapping_mul(m)).wrapping_add(if r.c(1, 4) { r.b(3) } else { 0 })
            }
        };
        let v = |r: &mut R| if r.c(1, 2) { r.b(9) } else { r.n() };
        args.push(vec![A::I(ty(t), mask(t, s0)), A::I(ty(t), mask(t, e)), A::I(ty(at), mask(at, v(r))), A::I(ty(at), mask(at, v(r)))]);
    }
    Case { src: s, args }
}
fn sw(cc: &str) -> &'static str {
    match cc {
        "ult" => "ugt",
        "ugt" => "ult",
        "ule" => "uge",
        "uge" => "ule",
        "slt" => "sgt",
        "sgt" => "slt",
        "sle" => "sge",
        "sge" => "sle",
        "eq" => "eq",
        _ => "ne",
    }
}

/// Loops that shift or clear bits of a word until a condition fails.
fn bits(r: &mut R) -> Case {
    let t = r.p(&IT);
    let at = r.p(&IT);
    let mut s = format!("func @f({t}, {at}, {at}) -> {at}, {t} export {{\nblock0(x0: {t}, a0: {at}, sp: {at}):\n");
    for (n, v) in [("z", 0), ("one", 1), ("two", 2), ("three", 3), ("m1", u64::MAX)] {
        konst(&mut s, n, t, v);
    }
    konst(&mut s, "ak", at, [1u64, 1, 2, 7, 255][r.b(5) as usize]);
    let mut c = String::new();
    // An even test, a nonzero test, as 0/1 values.
    let even = match r.b(4) {
        0 => "  lo = band x, one\n  ev = icmp eq lo, z\n",
        1 => "  lo = band one, x\n  ev = icmp ne lo, one\n",
        2 => "  lo = band x, one\n  ev = icmp ult lo, one\n",
        _ => "  nxb = bnot.T x\n  lo = band nxb, one\n  ev = icmp ne lo, z\n",
    };
    let even = &even.replace("bnot.T", &format!("bnot.{t}"));
    let even = even.as_str();
    let nz = match r.b(3) {
        0 => "  nz = icmp ne x, z\n",
        1 => "  nz = icmp ugt x, z\n",
        _ => "  nz = icmp ne z, x\n",
    };
    let ext = |c: &mut String, v: &str, o: &str| {
        if t == "i8" {
            v.to_string()
        } else {
            writeln!(c, "  {o} = uext.{t} {v}").unwrap();
            o.to_string()
        }
    };
    let kind = r.b(12);
    let mut split = None;
    let cond: String = match kind {
        0 => {
            c += nz;
            "nz".into()
        }
        1 => {
            c += "  g1 = icmp ugt x, one\n";
            "g1".into()
        }
        2 => {
            c += even;
            "ev".into()
        }
        3 | 4 => {
            let (a, b) = if kind == 3 { (nz, even) } else { (even, nz) };
            split = Some((a.to_string(), b.to_string(), if kind == 3 { "nz" } else { "ev" }, if kind == 3 { "ev" } else { "nz" }));
            String::new()
        }
        5 => {
            c += nz;
            c += even;
            c += "  both = band nz, ev\n";
            "both".into()
        }
        6 => {
            c += even;
            let e = ext(&mut c, "ev", "eve");
            writeln!(c, "  w = band x, {e}\n  cw = icmp ne w, z").unwrap();
            "cw".into()
        }
        7 => {
            c += even;
            let e = ext(&mut c, "ev", "eve");
            writeln!(c, "  w = band {e}, x\n  cw = icmp ne w, z").unwrap();
            "cw".into()
        }
        8 => {
            c += "  iz = icmp eq x, z\n  lo = band x, one\n  od = icmp ne lo, z\n  ei = bor iz, od\n  z8 = iconst.i8 0\n  cw = icmp eq ei, z8\n";
            "cw".into()
        }
        9 => {
            c += even;
            let e = ext(&mut c, "ev", "eve");
            if t == "i8" {
                writeln!(c, "  w = band x, {e}").unwrap();
                "w".into()
            } else {
                writeln!(c, "  w = band x, {e}\n  cw = icmp ne w, z").unwrap();
                "cw".into()
            }
        }
        10 => {
            c += "  iz = icmp eq x, z\n";
            c += "  lo = band x, one\n";
            let e = ext(&mut c, "iz", "ize");
            writeln!(c, "  ei = bor {e}, lo\n  cw = icmp eq ei, z").unwrap();
            "cw".into()
        }
        _ => {
            c += "  lo = band x, one\n  od = icmp eq lo, one\n  z8 = iconst.i8 0\n  cw = icmp eq od, z8\n";
            "cw".into()
        }
    };
    let step = match if kind >= 2 { r.b(5).max(2) } else { r.b(6) } {
        0 => "  xm = isub x, one\n  nx = band x, xm\n",
        1 => "  xm = iadd x, m1\n  nx = band xm, x\n",
        2 | 3 => "  nx = ushr x, one\n",
        4 => "  nx = ushr x, two\n",
        _ => "  nx = ishl x, one\n",
    };
    let sp = r.p(&["ak", "ak", "sp"]);
    let acc = format!("  na = {} a, {sp}\n", r.p(&["iadd", "iadd", "isub"]));
    let body = if r.c(1, 2) { format!("{step}{acc}") } else { format!("{acc}{step}") };
    let guard = match r.b(4) {
        0 => "  g = icmp ne x0, z\n  brif g, block1(x0, a0), block9(a0, x0)\n",
        1 => "  g = icmp eq x0, z\n  brif g, block9(a0, x0), block1(x0, a0)\n",
        _ => "  jump block1(x0, a0)\n",
    };
    s += guard;
    if let Some((a, b, ca, cb)) = split {
        write!(s, "block1(x: {t}, a: {at}):\n{a}  brif {ca}, block2, block9(a, x)\nblock2:\n{b}  brif {cb}, block3, block9(a, x)\nblock3:\n{body}  jump block1(nx, na)\n").unwrap();
    } else if r.c(2, 3) {
        write!(s, "block1(x: {t}, a: {at}):\n{c}  brif {cond}, block2, block9(a, x)\nblock2:\n{body}  jump block1(nx, na)\n").unwrap();
    } else {
        // Bottom-tested: the condition is on the shifted word.
        let c = c.replace(" x\n", " nx\n").replace(" x,", " nx,");
        write!(s, "block1(x: {t}, a: {at}):\n{body}{c}  brif {cond}, block1(nx, na), block9(na, nx)\n").unwrap();
    }
    write!(s, "block9(ra: {at}, rx: {t}):\n  return ra, rx\n}}\n").unwrap();
    let mut args = Vec::new();
    for i in 0..40u64 {
        let x = match i {
            0 => 0,
            1..=9 => i,
            10 => u64::MAX,
            11 => 1 << (ty(t).bits() - 1),
            12 => 128,
            13 => 96,
            _ => match r.b(3) {
                0 => 1 << r.b(64),
                1 => r.n() << r.b(64),
                _ => r.n(),
            },
        };
        let a = if r.c(1, 2) { 0 } else { r.n() };
        args.push(vec![A::I(ty(t), mask(t, x)), A::I(ty(at), mask(at, a)), A::I(ty(at), mask(at, r.n()))]);
    }
    Case { src: s, args }
}

fn bytes(r: &mut R, n: usize, pat: u64) -> Vec<u8> {
    (0..n)
        .map(|i| match pat {
            0 => r.n() as u8,
            1 => r.b(4) as u8,
            2 => i as u8,
            3 => {
                if r.c(1, 16) {
                    r.b(9) as u8
                } else {
                    1
                }
            }
            4 => [0, 0, 0xc0, 0x7f, 0, 0, 0, 0x80, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0xff][(i + (r.b(2) as usize) * 4) % 16],
            _ => 200,
        })
        .collect()
}

/// Conditional stores in loops over arrays, with the parameter facts rustc would state.
fn condstore(r: &mut R) -> Case {
    let t = r.p(&["i8", "i16", "i32", "i64", "f32"]);
    let sz = ty(t).bytes() as u64;
    let sh = sz.trailing_zeros();
    let len = [4u64, 8, 16][r.b(3) as usize];
    let na = r.c(3, 4);
    let ds = r.c(2, 3);
    let slot = r.c(1, 4);
    let mut s = "decl @sink(i64) import\nfunc @f(ptr, ptr, i64, i64) -> i64 export {\n".to_string();
    if na {
        s += "  noalias_args 0 1\n";
    }
    if ds {
        writeln!(s, "  deref_args 0 {0} 1 {0}", len * sz).unwrap();
    }
    if na && r.c(1, 2) {
        writeln!(s, "  ro_args 1 {}", len * sz).unwrap();
    }
    if slot {
        writeln!(s, "  ss0 = slot {} align 8", len * sz).unwrap();
    }
    s += "block0(pa: ptr, b: ptr, n: i64, m: i64):\n";
    if slot {
        s += "  a = stack_addr ss0\n";
        for k in 0..len {
            writeln!(s, "  w{k} = load.{t} pa+{}\n  store w{k}, a+{}", k * sz, k * sz).unwrap();
        }
    }
    for (n, v) in [("z", 0), ("one", 1), ("sh", sh as u64), ("lim", len), ("ax", len - 1), ("two", 2)] {
        konst(&mut s, n, "i64", v);
    }
    if t == "f32" {
        s += "  k = fconst.f32 0x3f800000\n  k2 = fconst.f32 0x0\n";
    } else {
        konst(&mut s, "k", t, [1u64, 3, 0, 200][r.b(4) as usize]);
        konst(&mut s, "k2", t, 77);
    }
    s += "  jump block1(z, z)\nblock1(i: i64, t: i64):\n";
    let end = if r.c(1, 3) { "lim" } else { "n" };
    writeln!(s, "  go = icmp ult i, {end}\n  brif go, block2, block9\nblock2:\n  ix = band i, ax\n  off = ishl ix, sh\n  p = iadd a, off\n  q = iadd b, off").unwrap();
    let early = r.b(4);
    if early != 0 {
        writeln!(s, "  x = load.{t} p").unwrap();
    }
    writeln!(s, "  y = load.{t} q").unwrap();
    match r.b(6) {
        0 => writeln!(s, "  store y, p").unwrap(),
        1 => {
            s += "  ix2 = bxor ix, one\n  off2 = ishl ix2, sh\n  p2 = iadd a, off2\n";
            writeln!(s, "  store y, p2").unwrap();
        }
        2 => s += "  call @sink(i)\n",
        3 => s += "  store k2, a\n",
        _ => {}
    }
    let cmp = |r: &mut R, v: &str| {
        if t == "f32" {
            format!("fcmp {} {v}, k", r.p(&["lt", "gt", "eq", "ne", "le", "ge"]))
        } else {
            format!("icmp {} {v}, k", r.p(&["ult", "ugt", "eq", "ne", "sgt", "sle"]))
        }
    };
    match r.b(4) {
        0 if early != 0 => writeln!(s, "  c = {}", cmp(r, "x")).unwrap(),
        1 => s += "  c = icmp ult i, m\n",
        _ => writeln!(s, "  c = {}", cmp(r, "y")).unwrap(),
    }
    let live = r.b(3);
    let (ta, ea) = match live {
        0 => ("block4(t)", "block4(t)"),
        1 => ("block4(i)", "block4(t)"),
        _ => ("block4(tn)", "block4(t)"),
    };
    if r.c(1, 2) {
        writeln!(s, "  brif c, block3, {ea}").unwrap();
    } else {
        writeln!(s, "  zz = iconst.i8 0\n  cn = icmp eq c, zz\n  brif cn, {ea}, block3").unwrap();
    }
    s += "block3:\n";
    if live == 2 {
        s += "  tn = iadd t, one\n";
    }
    let add = if t == "f32" { "fadd" } else { "iadd" };
    let sp = match r.b(8) {
        0 => {
            s += "  ix3 = bxor ix, two\n  of3 = ishl ix3, sh\n  p3 = iadd a, of3\n";
            "p3"
        }
        1 => "a",
        _ => "p",
    };
    match r.b(5) {
        0 => writeln!(s, "  store k2, {sp}").unwrap(),
        1 => writeln!(s, "  store y, {sp}").unwrap(),
        2 => writeln!(s, "  u = load.{t} {sp}\n  v = {add} u, y\n  store v, {sp}").unwrap(),
        3 if early != 0 => writeln!(s, "  v = {add} x, k\n  store v, {sp}").unwrap(),
        _ => writeln!(s, "  u = load.{t} p\n  v = {add} u, k\n  store v, {sp}").unwrap(),
    }
    writeln!(s, "  jump {ta}\nblock4(tt: i64):").unwrap();
    if r.c(1, 3) {
        writeln!(s, "  rr = load.{t} p\n  store rr, a").unwrap();
    }
    s += "  ni = iadd i, one\n  jump block1(ni, tt)\nblock9:\n";
    if slot {
        for k in 0..len {
            writeln!(s, "  v{k} = load.{t} a+{0}\n  store v{k}, pa+{0}", k * sz).unwrap();
        }
    }
    s += "  return t\n}\n";
    if !slot {
        s = s.replace("block0(pa: ptr", "block0(a: ptr");
    }
    let mut args = Vec::new();
    for _ in 0..16 {
        let (pa, pb) = (r.b(6), r.b(6));
        let n = (len * sz) as usize;
        // Without `deref_args` the arrays may be short: only the elements the loop reaches exist.
        let b = if !na && r.c(1, 2) { A::Same(0, 0) } else { A::P(bytes(r, n, pb)) };
        args.push(vec![A::P(bytes(r, n, pa)), b, A::I(Type::I64, r.b(len * 2 + 2)), A::I(Type::I64, r.b(20))]);
    }
    Case { src: s, args }
}

/// Loops with an invariant switch or branch whose arms share destinations, exits and live-outs.
fn kswitch(r: &mut R) -> Case {
    let st = r.p(&["i8", "i32", "i64", "i64"]);
    let k = 2 + r.b(6);
    let nb = 2 + r.b(4);
    let mut s = format!(
        "decl @sink(i64) import\nfunc @f({st}, i64, ptr, i64) -> i64, i64 export {{\nblock0(sel: {st}, n: i64, p: ptr, k: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  five = iconst.i64 5\n  three = iconst.i64 3\n"
    );
    let nest = r.c(1, 4);
    if nest {
        s += "  jump block20(z, k)\nblock20(o: i64, ot: i64):\n  og = icmp ult o, three\n  brif og, block21, block22\nblock22:\n  return ot, o\nblock21:\n  jump block1(z, ot, z)\n";
    } else {
        s += "  jump block1(z, k, z)\n";
    }
    s += "block1(i: i64, t: i64, u: i64):\n  go = icmp ult i, n\n  brif go, block2, block15(t)\nblock2:\n  q = iadd p, i\n  x8 = load.i8 q\n  x = uext.i64 x8\n";
    if r.c(1, 3) {
        s += "  cz = icmp ugt x, five\n  brif cz, block3, block14(t, u)\nblock3:\n";
    } else {
        s += "  jump block3\nblock3:\n";
    }
    let call = |r: &mut R| {
        let b = 4 + r.b(nb);
        format!("block{b}({})", r.p(&["t", "x", "i", "k"]))
    };
    let mut cases = Vec::new();
    for v in 0..k {
        if r.c(5, 6) {
            let c = call(r);
            cases.push(format!("{v}: {c}"));
        }
    }
    let def = call(r);
    if r.c(1, 5) {
        let (a, b) = (call(r), call(r));
        writeln!(s, "  z{st} = iconst.{st} 1\n  cs = icmp eq sel, z{st}\n  brif cs, {a}, {b}").unwrap();
    } else {
        writeln!(s, "  switch sel, {def} [{}]", cases.join(", ")).unwrap();
    }
    for b in 0..nb {
        writeln!(s, "block{}(v{b}: i64):", 4 + b).unwrap();
        match r.b(8) {
            0 => writeln!(s, "  r{b} = iadd v{b}, x\n  jump block14(r{b}, u)"),
            1 => writeln!(s, "  r{b} = bxor t, v{b}\n  w{b} = iadd u, one\n  jump block14(r{b}, w{b})"),
            2 => writeln!(s, "  c{b} = icmp eq x, five\n  brif c{b}, block15(v{b}), block14(t, x)"),
            3 => writeln!(s, "  store x8, p\n  jump block14(v{b}, u)"),
            4 => writeln!(s, "  call @sink(x)\n  jump block14(t, u)"),
            5 => writeln!(s, "  r{b} = imul t, three\n  jump block14(r{b}, i)"),
            6 => writeln!(s, "  c{b} = icmp ult x, three\n  brif c{b}, block14(v{b}, u), block14(t, x)"),
            _ => writeln!(s, "  jump block14(t, u)"),
        }
        .unwrap();
    }
    s += "block14(nt: i64, nu: i64):\n  ni = iadd i, one\n  jump block1(ni, nt, nu)\nblock15(e: i64):\n";
    let out = r.p(&["  re = iadd e, i\n", "  re = iadd e, z\n", "  re = bxor e, u\n"]);
    s += out;
    if nest {
        s += "  no = iadd o, one\n  jump block20(no, re)\n}\n";
    } else {
        s += "  return re, u\n}\n";
    }
    let mut args = Vec::new();
    for i in 0..18u64 {
        let pat = r.b(6);
        let n = r.b(12);
        args.push(vec![
            A::I(ty(st), if i < 10 { i } else { mask(st, r.n()) }),
            A::I(Type::I64, n),
            A::P(bytes(r, n.max(1) as usize, pat)),
            A::I(Type::I64, r.b(99)),
        ]);
    }
    Case { src: s, args }
}

/// Loops with bounds checks that panic, exits before and after them, and stores already made.
fn rangev(r: &mut R) -> Case {
    let t = r.p(&["i64", "i64", "i32", "i16"]);
    let step = [1u64, 1, 1, 2, 3, 4][r.b(6) as usize];
    let down = r.c(1, 5);
    let cc = if down { "ne" } else { r.p(&["ult", "ult", "slt", "ne", "ule"]) };
    let mut s = format!(
        "decl @panic_bounds(i64, i64) import cold noreturn\nfunc @f({t}, {t}, ptr, i64, ptr, i64, i64) -> i64 export {{\nblock0(st: {t}, e: {t}, a: ptr, la: i64, b: ptr, lb: i64, m: i64):\n"
    );
    konst(&mut s, "z", "i64", 0);
    konst(&mut s, "zt", t, 0);
    konst(&mut s, "k", t, if down { 1 } else { step });
    konst(&mut s, "off1", "i64", [0u64, 1, 2, 5][r.b(4) as usize]);
    konst(&mut s, "off2", "i64", [0u64, 1, 3][r.b(3) as usize]);
    konst(&mut s, "sc", "i64", [1u64, 2, 3, 4][r.b(4) as usize]);
    let start = if down {
        "e"
    } else if r.c(1, 2) {
        "zt"
    } else {
        "st"
    };
    writeln!(
        s,
        "  jump block1({start}, z)\nblock1(i: {t}, t: i64):\n  go = icmp {cc} i, {}\n  brif go, block2, block9(t)\nblock2:",
        if down { "zt" } else { "e" }
    )
    .unwrap();
    if down {
        s += "  ni = isub i, k\n";
    } else {
        s += "  ni = iadd i, k\n";
    }
    let iv = if down { "ni" } else { "i" };
    if t == "i64" {
        writeln!(s, "  w = iadd {iv}, z").unwrap();
    } else {
        writeln!(s, "  w = {}.i64 {iv}", r.p(&["uext", "uext", "sext"])).unwrap();
    }
    let nchk = 1 + r.b(3);
    let mut cold = String::new();
    s += "  jump block20(t)\n";
    for c in 0..nchk {
        let (p, l) = if r.c(1, 2) { ("a", "la") } else { ("b", "lb") };
        writeln!(s, "block{}(t{c}: i64):", 20 + c * 3).unwrap();
        match r.b(6) {
            0 => writeln!(s, "  x{c} = iadd w, off1"),
            1 => writeln!(s, "  x{c} = imul w, sc"),
            2 => writeln!(s, "  y{c} = imul w, sc\n  x{c} = iadd y{c}, off2"),
            3 => writeln!(s, "  x{c} = iadd m, w"),
            4 => writeln!(s, "  y{c} = iadd {l}, off1\n  x{c} = isub y{c}, w"),
            _ => writeln!(s, "  x{c} = iadd w, z"),
        }
        .unwrap();
        let next = 20 + (c + 1) * 3;
        match r.b(3) {
            0 => writeln!(s, "  ok{c} = icmp ult x{c}, {l}\n  brif ok{c}, block{}, block{}", 21 + c * 3, 40 + c),
            1 => writeln!(s, "  ok{c} = icmp uge x{c}, {l}\n  brif ok{c}, block{}, block{}", 40 + c, 21 + c * 3),
            _ => writeln!(s, "  ok{c} = icmp ugt {l}, x{c}\n  brif ok{c}, block{}, block{}", 21 + c * 3, 40 + c),
        }
        .unwrap();
        writeln!(cold, "block{}: cold\n  call @panic_bounds(x{c}, {l})\n  trap 1", 40 + c).unwrap();
        writeln!(s, "block{}:\n  p{c} = iadd {p}, x{c}", 21 + c * 3).unwrap();
        match r.b(4) {
            0 => writeln!(s, "  tr{c} = trunc.i8 t{c}\n  store tr{c}, p{c}\n  u{c} = iadd t{c}, w"),
            1 => writeln!(
                s,
                "  v{c} = load.i8 p{c}\n  one{c} = iconst.i8 1\n  vv{c} = iadd v{c}, one{c}\n  store vv{c}, p{c}\n  u{c} = iadd t{c}, z"
            ),
            _ => writeln!(s, "  v{c} = load.i8 p{c}\n  vv{c} = uext.i64 v{c}\n  u{c} = iadd t{c}, vv{c}"),
        }
        .unwrap();
        if r.c(1, 4) {
            writeln!(s, "  cf{c} = iconst.i64 63\n  lo{c} = band u{c}, cf{c}\n  ex{c} = icmp eq lo{c}, off1\n  brif ex{c}, block9(u{c}), block{next}(u{c})").unwrap();
        } else {
            writeln!(s, "  jump block{next}(u{c})").unwrap();
        }
    }
    writeln!(s, "block{}(tl: i64):\n  jump block1(ni, tl)\nblock9(res: i64):\n  return res\n{cold}}}", 20 + nchk * 3).unwrap();
    let mut args = Vec::new();
    for i in 0..26 {
        let (la, lb) = (r.b(48), r.b(48));
        let st = match r.b(7) {
            0..=3 => r.b(4),
            4 => 0u64.wrapping_sub(r.b(5)),
            5 => (1u64 << (ty(t).bits() - 1)).wrapping_sub(r.b(6)),
            _ => r.b(60),
        };
        let e = match r.b(8) {
            0 => la,
            1 => lb,
            2 => la.min(lb),
            3 => la / 2,
            4 => la / 4,
            5 => r.b(70),
            6 => st.wrapping_add(step * r.b(20)),
            _ => {
                if i % 5 == 0 {
                    r.n()
                } else {
                    lb / 3
                }
            }
        };
        let m = if r.c(1, 6) { 0u64.wrapping_sub(r.b(9)) } else { r.b(6) };
        args.push(vec![
            A::I(ty(t), mask(t, st)),
            A::I(ty(t), mask(t, e)),
            A::P(bytes(r, la as usize, 0)),
            A::I(Type::I64, la),
            A::P(bytes(r, lb as usize, 1)),
            A::I(Type::I64, lb),
            A::I(Type::I64, m),
        ]);
    }
    Case { src: s, args }
}

/// Searches: needle sets, classes, float compares, forward and reverse, subslices, counts.
fn search(r: &mut R) -> Case {
    let t = r.p(&["i8", "i8", "i8", "i16", "i32", "i64", "f32", "f64"]);
    let fl = t.starts_with('f');
    let sz = ty(t).bytes() as u64;
    let facts = r.c(4, 5);
    let sub = r.b(7);
    let mut s = "func @f(ptr, i64, i64, i64) -> i64 export {\n".to_string();
    if facts && !fl {
        writeln!(s, "  ro_slices 0 1 {sz}").unwrap();
    } else if facts {
        s += "  noalias_args 0\n  ro_args 0 0\n";
        if r.c(1, 2) {
            writeln!(s, "  ro_slices 0 1 {sz}").unwrap();
        }
    }
    s += "block0(p: ptr, len: i64, m: i64, h: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n";
    writeln!(s, "  sh = iconst.i64 {}\n  hh = iconst.i64 {}", sz.trailing_zeros(), 1 + r.b(3)).unwrap();
    let rev = r.c(1, 4);
    let count = r.c(1, 6);
    let mut ks = String::new();
    // The loop's bounds: the whole slice, or a subslice behind the checks rustc emits.
    let (lo, hi) = match sub {
        0 => {
            s += "  g = icmp ule m, len\n  brif g, block30, block31\nblock31: cold\n  trap 2\nblock30:\n";
            ("m", "len")
        }
        1 => {
            s += "  g = icmp ule m, len\n  brif g, block30, block31\nblock31: cold\n  trap 2\nblock30:\n";
            ("z", "m")
        }
        2 => {
            s += "  g = icmp ule m, len\n  brif g, block30, block31\nblock31: cold\n  trap 2\nblock30:\n  g2 = icmp ule h, m\n  brif g2, block32, block31\nblock32:\n";
            ("h", "m")
        }
        3 => {
            s += "  g = icmp ule m, len\n  brif g, block30, block31\nblock31: cold\n  trap 2\nblock30:\n  en = isub m, hh\n";
            ("z", "en")
        }
        // No check that `h <= m`: the count `m - h` may wrap, and a match inside the slice still ends the loop.
        4 if r.c(2, 3) => {
            s += "  mm = umin m, len\n";
            ("h", "mm")
        }
        4 => {
            s += "  g = icmp ule m, len\n  brif g, block30, block31\nblock31: cold\n  trap 2\nblock30:\n";
            ("h", "m")
        }
        _ => ("z", "len"),
    };
    // The subslice as a pointer and a length instead of an index from `lo`.
    let ptrform = sub == 4 || sub <= 3 && r.c(1, 2);
    let (base, lo, hi) = if ptrform {
        writeln!(s, "  bo = ishl {lo}, sh\n  bp = iadd p, bo\n  bl = isub {hi}, {lo}").unwrap();
        ("bp", "z", "bl")
    } else {
        ("p", lo, hi)
    };
    let na = 1 + r.b(if t == "i8" { 8 } else { 4 });
    let join = r.p(&["bor", "band", "bor"]);
    let mut pred = String::new();
    let mut acc = String::new();
    let lone = r.b(8);
    for j in 0..na {
        let v = if fl {
            match r.b(6) {
                0 => 0u64,
                1 => 1 << (sz * 8 - 1),
                2 => {
                    if t == "f32" {
                        0x3f80_0000
                    } else {
                        0x3ff0_0000_0000_0000
                    }
                }
                3 => {
                    if t == "f32" {
                        0x7fc0_0000
                    } else {
                        0x7ff8_0000_0000_0000
                    }
                }
                4 => {
                    if t == "f32" {
                        0xff80_0000
                    } else {
                        0xfff0_0000_0000_0000
                    }
                }
                _ => mask(if t == "f32" { "i32" } else { "i64" }, r.n()),
            }
        } else {
            mask(t, [0u64, 1, 2, 3, 7, 9, 10, 32, 127, 128, 200, 255, u64::MAX][r.b(13) as usize])
        };
        if fl {
            writeln!(ks, "  k{j} = fconst.{t} {v:#x}").unwrap();
            writeln!(pred, "  c{j} = fcmp {} x, k{j}", r.p(&["eq", "ne", "lt", "gt", "le", "ge"])).unwrap();
        } else {
            konst(&mut ks, &format!("k{j}"), t, v);
            konst(&mut ks, &format!("s{j}"), t, r.b(3));
            match r.b(6) {
                0 => writeln!(pred, "  d{j} = isub x, k{j}\n  c{j} = icmp ult d{j}, k0"),
                1 => writeln!(pred, "  d{j} = band x, k{j}\n  c{j} = icmp ne d{j}, s{j}"),
                2 => writeln!(pred, "  d{j} = ushr x, s{j}\n  c{j} = icmp eq d{j}, k{j}"),
                3 if lone > 4 => writeln!(pred, "  c{j} = icmp {} x, k{j}", r.p(&["ult", "ugt", "slt", "sge", "ne"])),
                _ => writeln!(pred, "  c{j} = icmp eq x, k{j}"),
            }
            .unwrap();
        }
        acc = if j == 0 {
            "c0".into()
        } else {
            writeln!(pred, "  o{j} = {join} {acc}, c{j}").unwrap();
            format!("o{j}")
        };
    }
    s += &ks;
    let chain = !count && join == "bor" && r.c(1, 3);
    let addr = |i: &str| format!("  of = ishl {i}, sh\n  q = iadd {base}, of\n  x = load.{t} q\n");
    let (yes, no) = if r.c(3, 4) { ("block8", "blockN") } else { ("blockN", "block8") };
    if rev {
        writeln!(s, "  jump block1({hi}, z)\nblock1(i: i64, n: i64):\n  go = icmp ne i, {lo}\n  brif go, block2, block9\nblock2:\n  ni = isub i, one\n{}{pred}", addr("ni")).unwrap();
    } else {
        writeln!(s, "  jump block1({lo}, z)\nblock1(i: i64, n: i64):\n  go = icmp {} i, {hi}\n  brif go, block2, block9\nblock2:\n  ni = iadd i, one\n{}{pred}", r.p(&["ult", "ne"]), addr("i")).unwrap();
    }
    let hit = if rev { "ni" } else { "i" };
    if count {
        writeln!(s, "  w = uext.i64 {acc}\n  nn = iadd n, w\n  jump block1(ni, nn)\nblock9:\n  return n\n}}").unwrap();
    } else if chain && na > 1 {
        // One branch per needle, all to the same exit.
        let only: Vec<String> = pred.lines().filter(|l| !l.trim_start().starts_with('o')).map(String::from).collect();
        s.truncate(s.len() - pred.len() - 1);
        for l in only {
            writeln!(s, "{l}").unwrap();
            if let Some(c) = l.trim().strip_prefix('c') {
                let j: u64 = c.split(' ').next().unwrap().parse().unwrap();
                if j + 1 < na {
                    writeln!(s, "  brif c{j}, block8, block{}\nblock{}:", 40 + j, 40 + j).unwrap();
                } else {
                    writeln!(s, "  brif c{j}, block8, block1(ni, z)").unwrap();
                }
            }
        }
        writeln!(s, "block8:\n  return {hit}\nblock9:\n  d9 = iconst.i64 -1\n  return d9\n}}").unwrap();
    } else {
        writeln!(
            s,
            "  brif {acc}, {}, {}\nblock8:\n  return {hit}\nblock9:\n  d9 = iconst.i64 -1\n  return d9\n}}",
            yes.replace("blockN", "block1(ni, z)"),
            no.replace("blockN", "block1(ni, z)")
        )
        .unwrap();
    }
    let mut args = Vec::new();
    for _ in 0..40 {
        let len = [0u64, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 40, 63, 64, 65, 100][r.b(16) as usize];
        let pat = r.b(6);
        let m = if r.c(5, 6) { r.b(len + 1) } else { r.b(70) };
        let h = if sub == 4 && r.c(1, 2) { r.b(len + 1) } else { r.b(m + 1) };
        args.push(vec![A::P(bytes(r, (len * sz) as usize, pat)), A::I(Type::I64, len), A::I(Type::I64, m), A::I(Type::I64, h)]);
    }
    Case { src: s, args }
}

/// Reductions `runroll` unrolls: nine operations, any width, wrapping counters, live partials.
fn reduc(r: &mut R) -> Case {
    let (t, it) = (r.p(&IT), r.p(&IT));
    let step = [1u64, 1, 1, 2, 3, 4, 8][r.b(7) as usize];
    let cc = r.p(&["ult", "ne", "ne", "slt", "ule"]);
    let n = 1 + r.b(3);
    let mut s = format!("func @f({it}, {it}, ptr, {t}, i64) -> i64 export {{\nblock0(st: {it}, e: {it}, p: ptr, c: {t}, m: i64):\n");
    konst(&mut s, "k", it, step);
    konst(&mut s, "s0", it, [0u64, 0, 1, 240][r.b(4) as usize]);
    konst(&mut s, "k3", t, 3);
    konst(&mut s, "one", t, 1);
    s += "  z64 = iconst.i64 0\n  seven = iconst.i64 31\n";
    let start = r.p(&["st", "s0"]);
    let conv = |i: &str, o: &str, to: &str| {
        let (a, b) = (ty(it).bits(), ty(to).bits());
        if a == b {
            format!("  z{o} = iconst.{to} 0\n  {o} = iadd {i}, z{o}\n")
        } else {
            format!("  {o} = {}.{to} {i}\n", if a < b { "uext" } else { "trunc" })
        }
    };
    let mut body = conv("i", "w", "i64") + &conv("i", "x", t);
    let mut ps = String::new();
    let mut init = String::new();
    let mut nx = String::new();
    let mut cur = String::new();
    for j in 0..n {
        write!(ps, ", a{j}: {t}").unwrap();
        write!(init, ", c").unwrap();
        write!(nx, ", b{j}").unwrap();
        write!(cur, ", a{j}").unwrap();
        match r.b(5) {
            0 => writeln!(body, "  v{j} = imul x, k3"),
            1 => writeln!(
                body,
                "  ma{j} = band w, seven\n  q{j} = iadd p, ma{j}\n  l{j} = load.i8 q{j}\n  lw{j} = {}",
                if t == "i8" { format!("iadd l{j}, l{j}") } else { format!("uext.{t} l{j}") }
            )
            .and_then(|_| writeln!(body, "  v{j} = bxor lw{j}, c")),
            2 => writeln!(body, "  v{j} = bxor x, c"),
            3 => writeln!(body, "  y{j} = imul x, c\n  v{j} = bor y{j}, one"),
            _ => writeln!(body, "  v{j} = iadd x, one"),
        }
        .unwrap();
        writeln!(
            body,
            "  b{j} = {} {}",
            r.p(&["iadd", "imul", "bxor", "band", "bor", "umin", "umax", "smin", "smax", "isub"]),
            if r.c(1, 4) { format!("v{j}, a{j}") } else { format!("a{j}, v{j}") }
        )
        .unwrap();
    }
    body = body.replace("isub v", "iadd v");
    match r.b(5) {
        0 => {
            body +=
                "  ms = band w, seven\n  qs = iadd p, ms\n  lsm = load.i8 qs\n  k1m = iconst.i8 1\n  nsm = iadd lsm, k1m\n  store nsm, qs\n"
        }
        1 => body += "  store b0, p+32\n",
        _ => {}
    }
    let split = r.c(1, 2);
    if split {
        write!(s, "  jump block1({start}{init})\nblock1(i: {it}{ps}):\n  go = icmp {cc} i, e\n  brif go, block2, block3(i{cur})\nblock2:\n{body}  ni = iadd i, k\n  jump block1(ni{nx})\n").unwrap();
    } else {
        let g = if r.c(1, 2) {
            format!("  g = icmp {cc} {start}, e\n  brif g, block1({start}{init}), block3({start}{init})\n")
        } else {
            format!("  jump block1({start}{init})\n")
        };
        write!(s, "{g}block1(i: {it}{ps}):\n{body}  ni = iadd i, k\n  go = icmp {cc} ni, e\n  brif go, block1(ni{nx}), block3(ni{nx})\n")
            .unwrap();
    }
    writeln!(s, "block3(ri: {it}{}):", ps.replace(" a", " r")).unwrap();
    s += &conv("ri", "h", "i64");
    let mut h = "h".to_string();
    for j in 0..n {
        if t == "i64" {
            writeln!(s, "  e{j} = iadd r{j}, z64").unwrap();
        } else {
            writeln!(s, "  e{j} = uext.i64 r{j}").unwrap();
        }
        writeln!(s, "  f{j} = imul {h}, seven\n  h{j} = bxor f{j}, e{j}").unwrap();
        h = format!("h{j}");
    }
    writeln!(s, "  return {h}\n}}").unwrap();
    let mut args = Vec::new();
    for i in 0..24u64 {
        let top = 1u64 << (ty(it).bits() - 1);
        let st = match r.b(6) {
            0..=2 => r.b(9),
            3 => 0u64.wrapping_sub(r.b(40)),
            4 => top.wrapping_sub(r.b(40)),
            _ => r.n(),
        };
        let b = if start == "st" { st } else { 0 };
        let e = match i {
            0 => b,
            1 => 0,
            2 => u64::MAX,
            3 => top,
            _ => b.wrapping_add(step * r.b(70)).wrapping_add(if r.c(1, 5) { 1 } else { 0 }),
        };
        args.push(vec![
            A::I(ty(it), mask(it, st)),
            A::I(ty(it), mask(it, e)),
            A::P(bytes(r, 40, 0)),
            A::I(ty(t), mask(t, r.n())),
            A::I(Type::I64, 0),
        ]);
    }
    Case { src: s, args }
}

type Out = (Result<Vec<Val>, Trap>, Vec<LogEntry>, Vec<Vec<u8>>);
fn exec(m: &Module, args: &[A], steps: u64) -> Out {
    let id = m.decls.func_by_name("f").unwrap();
    let mut vm = Interpreter::new(m);
    vm.step_limit = steps;
    let mut ptrs: Vec<(u64, usize)> = vec![(0, 0); args.len()];
    let vals: Vec<Val> = args
        .iter()
        .enumerate()
        .map(|(i, a)| match a {
            A::I(t, v) => Val::new(*t, *v as u128),
            A::P(b) => {
                let p = vm.mem.malloc(b.len() as u64).unwrap();
                if !b.is_empty() {
                    vm.mem.slice_mut(p, b.len() as u64).unwrap().copy_from_slice(b);
                }
                ptrs[i] = (p, b.len());
                Val::ptr(p)
            }
            A::Same(j, o) => Val::ptr(ptrs[*j].0 + o),
        })
        .collect();
    let res = vm.call(id, &vals);
    let mem = ptrs.iter().map(|&(p, n)| if n == 0 { vec![] } else { vm.mem.slice(p, n as u64).unwrap().to_vec() }).collect();
    (res, vm.log, mem)
}

/// The pipelines every case goes through, next to the pass it is made for.
const CONFIGS: [&str; 6] = ["O2", "O3", "O3v3", "Oz", "Os", "O3a64"];

fn optimize(m: &Module, cfg: &str) -> Module {
    let mut m = m.clone();
    let x86 = "x86_64-unknown-linux-gnu";
    let (level, target, policy) = match cfg {
        "O2" => (OptLevel::O2, x86, InlinePolicy::Default),
        "O3" | "O3v3" => (OptLevel::O3, x86, InlinePolicy::Default),
        "O3a64" => (OptLevel::O3, "aarch64-unknown-linux-gnu", InlinePolicy::Default),
        "Oz" => (OptLevel::O2, x86, InlinePolicy::MinSize),
        "Os" => (OptLevel::O2, x86, InlinePolicy::Size),
        passes => {
            m.decls.x86_64 = true;
            let mut bodies = std::mem::take(&mut m.bodies);
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            for f in bodies.iter_mut().flatten() {
                for p in passes.split('+') {
                    run_pass(p, f, &cx);
                }
            }
            m.bodies = bodies;
            return m;
        }
    };
    if cfg == "O3v3" {
        for d in &mut m.decls.funcs {
            d.target_features = TargetFeatures::new(["avx2", "bmi1", "bmi2", "lzcnt", "popcnt"].map(String::from).to_vec());
        }
    }
    optimize_module_hooked_for_target(&mut m, level, None, target, policy);
    m
}

/// Checks `case` under `configs`; returns how many of its inputs are defined.
fn check(what: &str, case: &Case, configs: &[&str]) -> usize {
    let m = parse_module(&case.src).unwrap_or_else(|e| panic!("{what}: {e}\n{}", case.src));
    verify_module(&m).unwrap_or_else(|e| panic!("{what}: {e}\n{}", case.src));
    let undefined = |o: &Out| matches!(&o.0, Err(t) if t.is_ub() || matches!(t, Trap::StepLimit | Trap::StackOverflow));
    let orig: Vec<Out> = case.args.iter().map(|x| exec(&m, x, 40_000)).collect();
    for cfg in configs {
        let o = optimize(&m, cfg);
        verify_module(&o).unwrap_or_else(|e| panic!("{what} {cfg}: {e}\n{}\n=== after\n{o}", case.src));
        for (want, args) in orig.iter().zip(&case.args).filter(|(want, _)| !undefined(want)) {
            let got = exec(&o, args, 2_000_000);
            assert!(*want == got, "{what} {cfg}: {args:?}\nwant {want:?}\ngot  {got:?}\n{}\n=== after\n{o}", case.src);
        }
    }
    orig.iter().filter(|o| !undefined(o)).count()
}

/// `seeds` cases of `make`, in the pipelines and in `pass` alone and after the
/// clean-up passes that come before it.
fn fuzz(name: &str, make: fn(&mut R) -> Case, pass: &str, seeds: std::ops::Range<u64>) {
    let chain = format!("licm+instcombine+cse+dce+cfg_simplify+{pass}");
    let configs: Vec<&str> = CONFIGS.into_iter().chain([pass, &chain]).collect();
    let (mut live, mut fired, count) = (0, 0, (seeds.end - seeds.start) as usize);
    for seed in seeds {
        // The review's seeds: a failure there has the same number here.
        let case = make(&mut R(seed.wrapping_mul(0x1000_0001) ^ name.len() as u64));
        live += check(&format!("{name} seed {seed}"), &case, &configs);
        let m = parse_module(&case.src).unwrap();
        fired += usize::from(optimize(&m, pass).to_string() != m.to_string());
    }
    // The cases have to reach what they are for.
    assert!(live >= 4 * count, "{name}: only {live} defined inputs in {count} cases");
    assert!(20 * fired >= count, "{name}: `{pass}` changed only {fired} of {count} cases");
}

#[test]
fn closed_loops_keep_their_results() {
    fuzz("closed", closed, "deadloop", 1..401);
}

#[test]
fn bits_loops_keep_their_results() {
    fuzz("bits", bits, "loop_idiom", 1..401);
}

#[test]
fn condstore_loops_keep_their_results() {
    fuzz("condstore", condstore, "ifconv", 1..401);
}

#[test]
fn kswitch_loops_keep_their_results() {
    fuzz("kswitch", kswitch, "loop_unswitch", 1..401);
}

#[test]
fn rangev_loops_keep_their_results() {
    fuzz("rangev", rangev, "range_version", 1..401);
}

#[test]
fn search_loops_keep_their_results() {
    fuzz("search", search, "loop_vectorize", 1..401);
}

#[test]
fn reduc_loops_keep_their_results() {
    fuzz("reduc", reduc, "runroll", 1..401);
}

/// `cond` holds for no even `x`: `x & (x & 1 == 0)` keeps bit 0 of `x`, which
/// is 0 then (`ctz_band_bare_word_counterexample`). The loop never runs, and
/// must not become the `ctz` that strips the low zeros.
#[test]
fn ctz_loop_on_a_bare_word_under_band_stays() {
    let src = |w: &str| {
        format!(
            "func @f(i8, i16) -> i16, i8 export {{
block0(x0: i8, a0: i16):
  z = iconst.i8 0
  one = iconst.i8 1
  ak = iconst.i16 7
  g = icmp ne x0, z
  brif g, block1(x0, a0), block9(a0, x0)
block1(x: i8, a: i16):
  lo = band x, one
  ev = icmp eq lo, z
  nz = icmp ne x, z
  w = band {w}
  brif w, block2, block9(a, x)
block2:
  nx = ushr x, one
  na = isub a, ak
  jump block1(nx, na)
block9(ra: i16, rx: i8):
  return ra, rx
}}
"
        )
    };
    let args = || (0..=255).map(|x| vec![A::I(Type::I8, x), A::I(Type::I16, 1000)]).collect();
    let ctz = |src: &str| optimize(&parse_module(src).unwrap(), "loop_idiom").to_string().contains("ctz");
    for (w, folds) in [("x, ev", false), ("ev, x", false), ("nz, ev", true), ("ev, nz", true)] {
        let src = src(w);
        assert_eq!(ctz(&src), folds, "{src}");
        check(w, &Case { src, args: args() }, &["loop_idiom", "O2", "O3", "Oz"]);
    }
}

/// A subslice search `p[k..m]` with `m <= len` but nothing about `k <= m`: the
/// count `m - k` wraps, and the scalar loop then ends at a match inside the
/// slice, past `m`, or before it for a search from the end. Reading whole
/// vectors there leaves the slice (`subslice_wrapped_count_counterexample`).
#[test]
fn subslice_search_with_a_wrapped_count_stays_in_the_slice() {
    // The count and what the loops run on, then the loop: `q` is the address.
    let pre = "func @f(ptr, i64, i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(p: ptr, len: i64, m: i64, k: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  nine = iconst.i8 9
  miss = iconst.i64 -1
  mm = umin m, len
  bp = iadd p, k
  bl = isub mm, k
  ep = iadd p, mm
";
    let post = "block8(r: i64):\n  return r\n}\n";
    let shapes = [
        (
            "forward index",
            "  jump block1(z)
block1(i: i64):
  go = icmp ult i, bl
  brif go, block2, block8(miss)
block2:
  ni = iadd i, one
  q = iadd bp, i
  x = load.i8 q
  hit = icmp eq x, nine
  brif hit, block8(i), block1(ni)
",
        ),
        (
            "backward index",
            "  jump block1(bl)
block1(i: i64):
  go = icmp ne i, z
  brif go, block2, block8(miss)
block2:
  ni = isub i, one
  q = iadd bp, ni
  x = load.i8 q
  hit = icmp eq x, nine
  brif hit, block8(ni), block1(ni)
",
        ),
        (
            "forward pointer",
            "  jump block1(bp)
block1(q: ptr):
  go = icmp ne q, ep
  brif go, block2, block8(miss)
block2:
  nq = iadd q, one
  x = load.i8 q
  hit = icmp eq x, nine
  brif hit, block3, block1(nq)
block3:
  at = isub q, p
  jump block8(at)
",
        ),
        (
            "backward pointer",
            "  jump block1(ep)
block1(e: ptr):
  go = icmp ne e, bp
  brif go, block2, block8(miss)
block2:
  q = isub e, one
  x = load.i8 q
  hit = icmp eq x, nine
  brif hit, block3, block1(q)
block3:
  at = isub q, p
  jump block8(at)
",
        ),
    ];
    for (name, body) in shapes {
        let mut args = Vec::new();
        // A slice of each length with one 9 in it, and every `k` near `m`.
        for len in [1usize, 5, 16, 17, 40, 70] {
            for at in [0, len / 2, len - 1] {
                for m in [0, len / 3, len - 1, len, len + 3] {
                    for k in [0, 1, m.saturating_sub(1), m, m + 1, m + 17, len] {
                        let mut b = vec![1; len];
                        b[at] = 9;
                        args.push(vec![A::P(b), A::I(Type::I64, len as u64), A::I(Type::I64, m as u64), A::I(Type::I64, k as u64)]);
                    }
                }
            }
        }
        let case = Case { src: format!("{pre}{body}{post}"), args };
        let vectorized = optimize(&parse_module(&case.src).unwrap(), "O3").to_string().contains("vbitmask");
        assert!(vectorized, "{name}: the search is still vectorized, behind the check");
        check(name, &case, &["loop_vectorize", "O2", "O3", "O3v3", "O3a64"]);
    }
}
