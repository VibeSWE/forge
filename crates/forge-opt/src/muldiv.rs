//! Constant-fraction reduction for the `mul_div64` wrapping idiom.
//!
//! The canonical source shape is
//! `q = num / C; rem = num % C; return q * M + (rem * M) / C` in wrapping
//! 64-bit arithmetic (obs-core's `util_mul_div64` on non-MSVC targets). When
//! `M` and `C` are constants with `0 < M < C <= 2^32`, both products fit in
//! 64 bits, so the wrapping result is the exact `floor(num * M / C)`.
//! Reducing `M/C` by `gcd(M, C)` to `m/c` makes the remainder product small:
//! `rem' < c`, so `rem' * m < c * m` and the second division can be computed
//! with a low-product reciprocal (`magic::low_product`) or a shift when `c`
//! is a power of two. This removes one full-width magic multiply from every
//! inlined instance where the rate is a compile-time constant (the Criterion
//! benchmark calls `time_to_frames` with `RATE = 48_000`).
//!
//! The rewrite is local to one basic block: it inserts the reduced chain just
//! before the final `iadd` and rewrites that instruction's operands, keeping
//! its result value, block layout and all side effects unchanged. Non-constant
//! multipliers, non-64-bit targets, `-Os`/`-Oz`, dead/aliased or externally
//! used intermediates are left untouched.

use forge_ir::*;

use crate::magic;
use crate::util::{make1, use_counts};
use crate::PassCtx;

fn const_of(f: &Function, v: Value) -> Option<u64> {
    let v = f.resolve(v);
    (f.value_type(v) == Type::I64).then(|| f.iconst_value(v)).flatten().map(|x| x as u64)
}

fn imul_const(f: &Function, v: Value) -> Option<(Value, u64)> {
    let v = f.resolve(v);
    if f.value_type(v) != Type::I64 {
        return None;
    }
    let InstData::Binary { op: BinaryOp::Imul, args: [a, b] } = *f.value_inst_data(v)? else {
        return None;
    };
    if let Some(k) = const_of(f, a) {
        Some((f.resolve(b), k))
    } else {
        const_of(f, b).map(|k| (f.resolve(a), k))
    }
}

fn udiv_const(f: &Function, v: Value) -> Option<(Value, u64)> {
    let v = f.resolve(v);
    if f.value_type(v) != Type::I64 {
        return None;
    }
    let InstData::Binary { op: BinaryOp::Udiv, args: [a, b] } = *f.value_inst_data(v)? else {
        return None;
    };
    let c = const_of(f, b)?;
    (c != 0).then_some((f.resolve(a), c))
}

/// Whether `v` is `num % c` in either the raw `urem` form or the already
/// folded `num - q*c` form. Returns whether the latter form uses `q`
/// explicitly (so its expected use count includes that operand).
fn rem_of(f: &Function, v: Value, num: Value, q: Value, c: u64) -> Option<bool> {
    let v = f.resolve(v);
    if f.value_type(v) != Type::I64 {
        return None;
    }
    match *f.value_inst_data(v)? {
        InstData::Binary { op: BinaryOp::Urem, args: [a, b] }
            if f.resolve(a) == num && const_of(f, b) == Some(c) =>
        {
            Some(false)
        }
        InstData::Binary { op: BinaryOp::Isub, args: [a, b] } if f.resolve(a) == num => {
            let (qq, cc) = imul_const(f, b)?;
            (qq == q && cc == c).then_some(true)
        }
        _ => None,
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn iconst_i64(f: &mut Function, bits: u64) -> (Inst, Value) {
    let i = f.make_inst(InstData::Iconst { ty: Type::I64, imm: bits as i64 }, &[Type::I64]);
    (i, f.first_result(i))
}

#[derive(Clone, Copy)]
struct Candidate {
    block: Block,
    result: Inst,
    num: Value,
    mul: u64,
    div: u64,
}

#[derive(Clone, Copy)]
struct ShapeMatch {
    num: Value,
    mul: u64,
    div: u64,
    q: Value,
    rem: Value,
    a_val: Value,
    b: Value,
    q2_val: Value,
    rem_uses_q: bool,
}

fn match_iadd_shape(f: &Function, inst: Inst, [x, y]: [Value; 2]) -> Option<ShapeMatch> {
    let res = f.first_result(inst);
    if f.resolve(res) != res {
        return None;
    }
    let x = f.resolve(x);
    let y = f.resolve(y);
    for (a_val, q2_val) in [(x, y), (y, x)] {
        let Some((q, m_a)) = imul_const(f, a_val) else { continue };
        let Some((b, c)) = udiv_const(f, q2_val) else { continue };
        if c <= 1 || c > (1u64 << 32) || c.is_power_of_two() {
            continue;
        }
        if m_a == 0 || m_a >= c {
            continue;
        }
        let Some((rem, m_b)) = imul_const(f, b) else { continue };
        if m_b != m_a {
            continue;
        }
        let Some((num, c_q)) = udiv_const(f, q) else { continue };
        if c_q != c {
            continue;
        }
        let Some(rem_uses_q) = rem_of(f, rem, num, q, c) else { continue };
        return Some(ShapeMatch { num, mul: m_a, div: c, q, rem, a_val, b, q2_val, rem_uses_q });
    }
    None
}

fn check_uses(f: &Function, uses: &[u32], inst: Inst, m: ShapeMatch) -> bool {
    // Only the final result may be shared with the rest of the function;
    // every intermediate must be consumed solely by this pattern so the
    // old chain becomes dead and the rewrite is not a code-size wash.
    let count = |v: Value| uses.get(f.resolve(v).index()).copied().unwrap_or(0);
    let expected_q = 1 + u32::from(m.rem_uses_q);
    count(m.q) == expected_q
        && count(m.rem) == 1
        && count(m.a_val) == 1
        && count(m.b) == 1
        && count(m.q2_val) == 1
        && count(f.first_result(inst)) != 0
}

/// Reduce a matched constant `mul_div64`. Returns false if the reduced
/// constants have no profitable bounded second division.
fn rewrite(f: &mut Function, c: Candidate) -> bool {
    let Candidate { block, result, num, mul, div } = c;
    let g = gcd(mul, div);
    let m = mul / g;
    let c = div / g;
    if m == 0 || m >= c {
        return false;
    }

    // `m == 1` with a power-of-two `c` collapses to a single right shift.
    if m == 1 && c.is_power_of_two() {
        let shift = c.trailing_zeros() as u64;
        let (ki, kv) = iconst_i64(f, shift);
        let insts = &mut f.blocks[block.index()].insts;
        let pos = insts.iter().position(|&i| i == result).expect("matched block");
        insts.insert(pos, ki);
        *f.inst_mut(result) = InstData::Binary { op: BinaryOp::Ushr, args: [num, kv] };
        return true;
    }

    let (comb, shift) = if c.is_power_of_two() {
        (m, c.trailing_zeros())
    } else {
        let max = (u128::from(c) - 1) * u128::from(m);
        let Some((recip, shift)) = magic::low_product(u128::from(c), 64, max) else {
            return false;
        };
        let combined = u128::from(m) * recip;
        if combined > u128::from(u64::MAX) || max * recip >= (1u128 << 64) {
            return false;
        }
        (combined as u64, shift)
    };

    let c_inst = iconst_i64(f, c);
    let m_inst = iconst_i64(f, m);
    let comb_inst = if comb == m { None } else { Some(iconst_i64(f, comb)) };
    let shift_inst = iconst_i64(f, u64::from(shift));

    let (qi, q) = make1(f, InstData::Binary { op: BinaryOp::Udiv, args: [num, c_inst.1] }, Type::I64);
    let (qci, qc) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [q, c_inst.1] }, Type::I64);
    let (ri, rem) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [num, qc] }, Type::I64);
    let (qmi, qm) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [q, m_inst.1] }, Type::I64);
    let (comb_inst, comb_val) = match comb_inst {
        Some((i, v)) => (Some(i), v),
        None => (None, m_inst.1),
    };
    let (pi, prod) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [rem, comb_val] }, Type::I64);
    let (q2i, q2) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [prod, shift_inst.1] }, Type::I64);

    let mut new_insts = vec![c_inst.0, m_inst.0];
    new_insts.extend(comb_inst);
    new_insts.extend([shift_inst.0, qi, qci, ri, qmi, pi, q2i]);
    let insts = &mut f.blocks[block.index()].insts;
    let pos = insts.iter().position(|&i| i == result).expect("matched block");
    insts.splice(pos..pos, new_insts);
    *f.inst_mut(result) = InstData::Binary { op: BinaryOp::Iadd, args: [qm, q2] };
    true
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Size-focused pipelines already have the compact magic-division form.
    if f.opt_size.level() != 0 || cx.decls.ptr_32 || !(cx.decls.x86_64 || cx.decls.aarch64) {
        return false;
    }
    let mut uses: Option<Vec<u32>> = None;
    let mut candidates = Vec::new();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(i) else { continue };
            if f.value_type(f.first_result(i)) != Type::I64 {
                continue;
            }
            let Some(m) = match_iadd_shape(f, i, args) else { continue };
            let uses = uses.get_or_insert_with(|| use_counts(f));
            if check_uses(f, uses, i, m) {
                candidates.push(Candidate { block: b, result: i, num: m.num, mul: m.mul, div: m.div });
            }
        }
    }
    let mut changed = false;
    for c in candidates {
        changed |= rewrite(f, c);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::print::function_to_string;
    use forge_ir::verify::{verify_function, verify_module};

    const TTF: &str = r#"
func @ttf(i64) -> i64 export {
block0(x: i64):
  c = iconst.i64 1000000000
  m = iconst.i64 48000
  q = udiv x, c
  rem = urem x, c
  a = imul q, m
  b = imul rem, m
  q2 = udiv b, c
  r = iadd a, q2
  return r
}
"#;

    fn parse(src: &str) -> Module {
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
        verify_module(&m).unwrap_or_else(|e| panic!("verify: {e}\n{src}"));
        m
    }

    fn apply(m: &mut Module) -> bool {
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        let mut changed = false;
        for b in m.bodies.iter_mut().flatten() {
            let did = run(b, &cx);
            if did {
                crate::dce::run(b, &cx);
            }
            changed |= did;
            verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("verify after muldiv: {e}\n{b}"));
        }
        changed
    }

    fn text(m: &Module, name: &str) -> String {
        let id = m.decls.func_by_name(name).unwrap();
        function_to_string(m.body(id).unwrap(), Some(&m.decls))
    }

    fn check(src: &str, name: &str, xs: &[u64], expected: impl Fn(u64) -> u64) {
        let orig = parse(src);
        let mut m = orig.clone();
        m.decls.x86_64 = true;
        assert!(apply(&mut m), "pattern did not transform\n{src}");
        let orig_id = orig.decls.func_by_name(name).unwrap();
        let opt_id = m.decls.func_by_name(name).unwrap();
        for &x in xs {
            let args = [Val::i64(x as i64)];
            let before = run_outcome(&orig, orig_id, &args, 1_000_000);
            assert!(before.result.is_ok(), "original trapped: {:?}", before.result);
            let after = run_outcome(&m, opt_id, &args, 1_000_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("x={x}: {e}\n{m}"));
            let want = Val::i64(expected(x) as i64);
            assert_eq!(after.result, Ok(vec![want]), "x={x}\n{m}");
        }
    }



    #[test]
    fn reduces_ttf_fraction_and_preserves_boundaries() {
        let xs = [
            0,
            1,
            62_499,
            62_500,
            62_501,
            999_999_999,
            1_000_000_000,
            1_000_000_001,
            (1 << 32) - 1,
            1 << 63,
            u64::MAX - 1,
            u64::MAX,
        ];
        check(TTF, "ttf", &xs, |x| ((u128::from(x) * 48_000) / 1_000_000_000) as u64);
        let mut m = parse(TTF);
        m.decls.x86_64 = true;
        assert!(apply(&mut m));
        let t = text(&m, "ttf");
        assert!(t.contains("62500") && t.contains("412317"), "{t}");
    }

    #[test]
    fn reduced_power_of_two_fraction_uses_shift() {
        let src = r#"
func @ttf(i64) -> i64 export {
block0(x: i64):
  c = iconst.i64 12
  m = iconst.i64 3
  q = udiv x, c
  rem = urem x, c
  a = imul q, m
  b = imul rem, m
  q2 = udiv b, c
  r = iadd a, q2
  return r
}
"#;
        let xs = [0, 1, 2, 3, 4, 11, 12, 13, 1 << 63, u64::MAX];
        check(src, "ttf", &xs, |x| x / 4);
        let mut m = parse(src);
        m.decls.x86_64 = true;
        assert!(apply(&mut m));
        let t = text(&m, "ttf");
        assert!(t.contains("ushr") && !t.contains("udiv"), "{t}");
    }

    #[test]
    fn folded_remainder_and_multiple_final_uses() {
        let src = r#"
func @ttf(i64) -> i64 export {
block0(x: i64):
  c = iconst.i64 1000000000
  m = iconst.i64 48000
  q = udiv x, c
  qc = imul q, c
  rem = isub x, qc
  a = imul q, m
  b = imul rem, m
  q2 = udiv b, c
  r = iadd a, q2
  z = iadd r, r
  return z
}
"#;
        let xs = [0, 1, 999_999_999, 1_000_000_000, 1 << 63, u64::MAX];
        check(src, "ttf", &xs, |x| (((u128::from(x) * 48_000) / 1_000_000_000) as u64).wrapping_mul(2));
    }

    #[test]
    fn skips_non_profitable_or_non_matching_shapes() {
        let cases = [
            TTF.replace("1000000000", "4294967297"), // C > 2^32
            TTF.replace("1000000000", "1073741824"), // power-of-two C
            TTF.replace("48000", "1000000000"),      // M >= C
            TTF.replace("48000", "0"),               // M = 0
            TTF.replace("1000000000", "0"),          // C = 0
            TTF.replace("1000000000", "1"),          // C = 1
            TTF.replace("udiv x, c", "udiv x, x"),   // non-constant divisor
        ];
        for (i, src) in cases.iter().enumerate() {
            let mut m = parse(src);
            m.decls.x86_64 = true;
            assert!(!apply(&mut m), "case {i} unexpectedly changed:\n{}", text(&m, "ttf"));
        }
        // M = 1 is eligible and profitable when low_product finds a reciprocal.
        let mut m = parse(&TTF.replace("48000", "1"));
        m.decls.x86_64 = true;
        assert!(apply(&mut m));
    }

    #[test]
    fn skips_other_targets_ptr32_size_and_extra_uses() {
        let mut m = parse(TTF);
        m.decls.x86_64 = false;
        assert!(!apply(&mut m)); // non-x86/aarch64

        let mut m = parse(TTF);
        m.decls.aarch64 = true;
        m.decls.x86_64 = false;
        assert!(apply(&mut m)); // AArch64 is in scope

        let mut m = parse(TTF);
        m.decls.x86_64 = true;
        m.decls.ptr_32 = true;
        for b in m.bodies.iter_mut().flatten() {
            b.ptr_32 = true;
        }
        assert!(!apply(&mut m));

        let mut m = parse(TTF);
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("ttf").unwrap();
        m.bodies[id.index()].as_mut().unwrap().opt_size = forge_ir::OptSize::Size;
        assert!(!apply(&mut m));

        // Extra use of an intermediate keeps the original chain intact.
        let extra = TTF.replace("  return r\n", "  y = iadd r, rem\n  return y\n");
        let mut m = parse(&extra);
        m.decls.x86_64 = true;
        assert!(!apply(&mut m), "{}", text(&m, "ttf"));

        // An aliased result value must not be rewritten.
        let mut m = parse(TTF);
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("ttf").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let (_, r_inst) = f.layout_insts().find(|(_, i)| matches!(f.inst(*i), InstData::Binary { op: BinaryOp::Iadd, .. })).unwrap();
        let r = f.first_result(r_inst);
        let x = f.block_params(f.entry_block().unwrap())[0];
        f.replace_uses(r, x);
        assert!(!apply(&mut m));
    }

    #[test]
    fn reduces_many_constant_fractions_exactly() {
        let pairs = [
            (1_000_000_000u64, 1u64),
            (1_000_000_000, 48_000),
            (12, 9),
            (1000, 37),
            (4_294_967_295, 3),
            (999_999_937, 123_456_789),
        ];
        let mut transformed = 0;
        for (c, m) in pairs {
            let src = format!(
                "func @ttf(i64) -> i64 export {{\nblock0(x: i64):\n  c = iconst.i64 {c}\n  m = iconst.i64 {m}\n  q = udiv x, c\n  rem = urem x, c\n  a = imul q, m\n  b = imul rem, m\n  q2 = udiv b, c\n  r = iadd a, q2\n  return r\n}}\n"
            );
            let orig = parse(&src);
            let mut opt = orig.clone();
            opt.decls.x86_64 = true;
            if !apply(&mut opt) {
                continue;
            }
            transformed += 1;
            let orig_id = orig.decls.func_by_name("ttf").unwrap();
            let opt_id = opt.decls.func_by_name("ttf").unwrap();
            for x in [0, 1, c - 1, c, c + 1, 1 << 63, u64::MAX] {
                let args = [Val::i64(x as i64)];
                let before = run_outcome(&orig, orig_id, &args, 1_000_000);
                assert!(before.result.is_ok(), "{c}/{m} x={x}: {:?}", before.result);
                let after = run_outcome(&opt, opt_id, &args, 1_000_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{c}/{m} x={x}: {e}\n{opt}"));
                let want = ((u128::from(x) * u128::from(m)) / u128::from(c)) as u64;
                assert_eq!(after.result, Ok(vec![Val::i64(want as i64)]), "{c}/{m} x={x}\n{opt}");
            }
        }
        assert!(transformed >= 4, "only {transformed} pairs transformed");
    }

    #[test]
    fn full_o2_pipeline_matches_ttf_identity() {
        let orig = parse(TTF);
        let mut m = orig.clone();
        crate::optimize_module_hooked_for_target(
            &mut m,
            crate::OptLevel::O2,
            None,
            "x86_64-unknown-linux-gnu",
            crate::InlinePolicy::Default,
        );
        verify_module(&m).unwrap();
        let orig_id = orig.decls.func_by_name("ttf").unwrap();
        let opt_id = m.decls.func_by_name("ttf").unwrap();
        for x in [0, 1, 999_999_999, 1_000_000_000, 1 << 63, u64::MAX] {
            let args = [Val::i64(x as i64)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            assert!(a.result.is_ok());
            let b = run_outcome(&m, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("x={x}: {e}\n{m}"));
        }
        let t = text(&m, "ttf");
        assert!(t.contains("62500") || t.contains("412317"), "{t}");
    }

    #[test]
    fn prefilter_skips_no_udiv_and_plain_udiv_and_keeps_o1_transform() {
        let no_udiv = r#"
func @add_only(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  r = iadd a, b
  return r
}
"#;
        let mut m0 = parse(no_udiv);
        m0.decls.x86_64 = true;
        let before0 = text(&m0, "add_only");
        assert!(!apply(&mut m0));
        assert_eq!(text(&m0, "add_only"), before0);

        let plain_udiv = r#"
func @plain_div(i64) -> i64 export {
block0(x: i64):
  c = iconst.i64 1000
  q = udiv x, c
  r = iadd q, x
  return r
}
"#;
        let mut m1 = parse(plain_udiv);
        m1.decls.x86_64 = true;
        let before1 = text(&m1, "plain_div");
        assert!(!apply(&mut m1));
        assert_eq!(text(&m1, "plain_div"), before1);

        // Full O1 pipeline still runs muldiv on matching functions.
        let mut m2 = parse(TTF);
        crate::optimize_module_hooked_for_target(
            &mut m2,
            crate::OptLevel::O1,
            None,
            "x86_64-unknown-linux-gnu",
            crate::InlinePolicy::Default,
        );
        verify_module(&m2).unwrap();
        let t = text(&m2, "ttf");
        assert!(t.contains("62500") || t.contains("412317"), "{t}");
    }
}
