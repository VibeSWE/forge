//! Lowering of the canonical fully used four-field 32-bit deinterleave:
//! LD4.4S only in a size-optimized function, pairwise arithmetic on the
//! row loads for common consumers, and the generic shuffles for everything
//! else.
use std::collections::HashSet;

use forge_aarch64::abi::Platform;
use forge_aarch64::inst::{LoadOp, MInst, VecOp3};
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_codegen::{CodegenContext, OperandKind, Reg, Triple};
use forge_ir::parse::parse_module;

fn shuffle(lanes: [u8; 4]) -> String {
    (0..16).map(|b| (4 * lanes[b / 4] + (b % 4) as u8).to_string()).collect::<Vec<_>>().join(", ")
}

fn at(base: &str, off: usize) -> String {
    if off == 0 { base.to_string() } else { format!("{base}+{off}") }
}

/// `parts` groups of four rows at `p`, each deinterleaved into the fields
/// `o{u}_0..o{u}_{fields}`. `consume(u, fields)` returns the lines that use
/// them and store results at `q`.
fn module(parts: usize, fields: usize, flags: &str, header: &str, consume: impl Fn(usize) -> String) -> String {
    let mut s = format!("func @f(i64, i64) export {{\n{header}block0(p: i64, q: i64):\n");
    for u in 0..parts {
        for k in 0..4 {
            s.push_str(&format!("  l{u}_{k} = load.v128 {flags} {}\n", at("p", 64 * u + 16 * k)));
        }
        for (j, pick) in [[0, 4, 1, 5], [2, 6, 3, 7]].into_iter().enumerate() {
            let idx = shuffle(pick);
            s.push_str(&format!("  l{u}_lo{j} = shuffle l{u}_0, l{u}_1, [{idx}]\n"));
            s.push_str(&format!("  l{u}_hi{j} = shuffle l{u}_2, l{u}_3, [{idx}]\n"));
        }
        for k in 0..fields {
            let idx = shuffle(if k % 2 == 0 { [0, 1, 4, 5] } else { [2, 3, 6, 7] });
            s.push_str(&format!("  o{u}_{k} = shuffle l{u}_lo{}, l{u}_hi{}, [{idx}]\n", k / 2, k / 2));
        }
        s.push_str(&consume(u));
    }
    s.push_str("  return\n}\n");
    s
}

/// Store each field (an AoS to SoA split).
fn split(fields: usize) -> impl Fn(usize) -> String {
    move |u| (0..fields).map(|k| format!("  store notrap o{u}_{k}, {}\n", at("q", 64 * u + 16 * k))).collect()
}

/// Lines `body` with `X`, `Y`, `Z`, `W` for the fields and `R` for the
/// stored result; other names get the part as a suffix.
fn per_part(body: &'static str) -> impl Fn(usize) -> String {
    move |u| {
        let mut s = String::new();
        for line in body.lines() {
            let mut out = Vec::new();
            for tok in line.split(' ') {
                let (name, comma) = tok.strip_suffix(',').map_or((tok, ""), |t| (t, ","));
                let name = match name {
                    "X" => format!("o{u}_0"),
                    "Y" => format!("o{u}_1"),
                    "Z" => format!("o{u}_2"),
                    "W" => format!("o{u}_3"),
                    "R" => format!("r_{u}"),
                    n if n.len() <= 2 && n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()) => format!("{n}_{u}"),
                    n => n.to_string(),
                };
                out.push(format!("{name}{comma}"));
            }
            s.push_str(&format!("  {}\n", out.join(" ")));
        }
        s.push_str(&format!("  store notrap r_{u}, {}\n", at("q", 16 * u)));
        s
    }
}

fn lower_ctx(src: &str, platform: Platform, fast: bool) -> LowerCtx {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    c.fast = fast;
    Lower { f, decls: &m.decls, c: &mut c, platform, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    c
}

fn lower_with(src: &str, platform: Platform, fast: bool) -> Vec<MInst> {
    std::mem::take(&mut lower_ctx(src, platform, fast).insts)
}

fn lower(src: &str) -> Vec<MInst> {
    lower_with(src, Platform::Darwin, false)
}

fn ld4_count(insts: &[MInst]) -> usize {
    insts.iter().filter(|i| matches!(i, MInst::VecLdSt { word: 0x4c40_0800, first: 28, .. })).count()
}

/// Instructions `op` on lanes of `size`.
fn count(insts: &[MInst], op: VecOp3, size: u8) -> usize {
    insts.iter().filter(|i| matches!(i, MInst::VecRRR { op: o, size: s, .. } if *o == op && *s == size)).count()
}

fn shuffles(insts: &[MInst]) -> usize {
    insts
        .iter()
        .filter(|i| {
            matches!(i,
                MInst::VecRRR { op: VecOp3::Zip1 | VecOp3::Zip2 | VecOp3::Uzp1 | VecOp3::Uzp2 | VecOp3::Trn1 | VecOp3::Trn2 | VecOp3::Tbl, .. }
                    | MInst::VecTbl2 { .. } | MInst::VecExt { .. } | MInst::VecInsElem { .. })
        })
        .count()
}

fn zips(insts: &[MInst]) -> usize {
    insts.iter().filter(|i| matches!(i, MInst::VecRRR { op: VecOp3::Zip1 | VecOp3::Zip2, .. })).count()
}

fn q_loads(insts: &[MInst]) -> usize {
    insts
        .iter()
        .map(|i| match i {
            MInst::Load { op: LoadOp::Q128, .. } => 1,
            MInst::LoadPair { op: LoadOp::Q128, .. } => 2,
            _ => 0,
        })
        .sum()
}

const FMAP: &str = "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 Z, W\nR = vfadd.f32x4 a, b";
const FSUB: &str = "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 Z, W\nR = vfsub.f32x4 a, b";
const UMAP: &str = "a = vimul.i32x4 X, Y\nb = vimul.i32x4 Z, W\nR = viadd.i32x4 a, b";
const FSUM: &str = "a = vfadd.f32x4 X, Y\nb = vfadd.f32x4 a, Z\nR = vfadd.f32x4 b, W";
const FPAIRS: &str = "a = vfadd.f32x4 X, Y\nb = vfadd.f32x4 Z, W\nR = vfadd.f32x4 a, b";
const USUM: &str = "a = viadd.i32x4 X, Y\nb = viadd.i32x4 Z, a\nR = viadd.i32x4 W, b";
const UPAIRS: &str = "a = viadd.i32x4 Y, X\nb = viadd.i32x4 W, Z\nR = viadd.i32x4 b, a";
const UMAX: &str = "a = vumax.i32x4 X, Z\nb = vumax.i32x4 a, W\nR = vumax.i32x4 Y, b";

/// The record order of a rows plan: the four loads stay plain Q loads.
fn rows_plan(insts: &[MInst], parts: usize) {
    assert_eq!(ld4_count(insts), 0, "{insts:?}");
    assert_eq!(zips(insts), 0, "{insts:?}");
    assert_eq!(q_loads(insts), 4 * parts, "{insts:?}");
}

const SIZE: &str = "  opt_size s\n";

#[test]
fn size_optimized_split_selects_one_ld4_per_group() {
    for parts in [1, 2, 16] {
        for platform in [Platform::Darwin, Platform::Linux, Platform::Windows] {
            let insts = lower_with(&module(parts, 4, "notrap", SIZE, split(4)), platform, false);
            assert_eq!(ld4_count(&insts), parts, "{platform:?}: {insts:?}");
            assert_eq!(shuffles(&insts), 0, "{insts:?}");
            assert_eq!(q_loads(&insts), 0, "{insts:?}");
            // For speed the transpose costs no more than LD4.
            let insts = lower_with(&module(parts, 4, "notrap", "", split(4)), platform, false);
            assert_eq!((ld4_count(&insts), zips(&insts), q_loads(&insts)), (0, 8 * parts, 4 * parts), "{platform:?}: {insts:?}");
        }
    }
}

#[test]
fn size_optimized_functions_select_ld4_for_any_consumer() {
    for header in [SIZE, "  opt_size z\n"] {
        for body in [FMAP, USUM, FSUM] {
            let insts = lower(&module(2, 4, "notrap", header, per_part(body)));
            assert_eq!(ld4_count(&insts), 2, "{header}{body}: {insts:?}");
            assert_eq!(shuffles(&insts), 0, "{insts:?}");
        }
    }
}

#[test]
fn products_combine_with_faddp_and_addp() {
    for parts in [1, 2, 9] {
        let insts = lower(&module(parts, 4, "notrap", "", per_part(FMAP)));
        rows_plan(&insts, parts);
        assert_eq!(count(&insts, VecOp3::Uzp1, 2), 2 * parts, "{insts:?}");
        assert_eq!(count(&insts, VecOp3::Uzp2, 2), 2 * parts, "{insts:?}");
        assert_eq!(count(&insts, VecOp3::Fmul, 2), 2 * parts, "{insts:?}");
        assert_eq!(count(&insts, VecOp3::Faddp, 2), parts, "{insts:?}");
        assert_eq!(count(&insts, VecOp3::Fadd, 2), 0, "{insts:?}");
        // Products of the even fields first: `fmul(uzp1, uzp2)`.
        let even = insts.iter().find_map(|i| match i {
            MInst::VecRRR { op: VecOp3::Uzp1, rd, .. } => Some(*rd),
            _ => None,
        });
        assert!(insts.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Fmul, rn, .. } if Some(*rn) == even)), "{insts:?}");

        let insts = lower(&module(parts, 4, "notrap", "", per_part(UMAP)));
        rows_plan(&insts, parts);
        assert_eq!(shuffles(&insts), 4 * parts, "{insts:?}");
        assert_eq!(count(&insts, VecOp3::Mul, 2), 2 * parts, "{insts:?}");
        assert_eq!(count(&insts, VecOp3::Addp, 2), parts, "{insts:?}");
    }
}

#[test]
fn difference_of_products_keeps_its_operand_order() {
    let insts = lower(&module(2, 4, "notrap", "", per_part(FSUB)));
    rows_plan(&insts, 2);
    // uzp1/uzp2 of the rows, then of the products.
    assert_eq!(count(&insts, VecOp3::Uzp1, 2), 6, "{insts:?}");
    assert_eq!(count(&insts, VecOp3::Uzp2, 2), 6, "{insts:?}");
    assert_eq!(count(&insts, VecOp3::Fsub, 2), 2, "{insts:?}");
    for i in &insts {
        if let MInst::VecRRR { op: VecOp3::Fsub, rn, rm, .. } = i {
            let def = |r| insts.iter().find_map(|d| match d {
                MInst::VecRRR { op, rd, .. } if *rd == r => Some(*op),
                _ => None,
            });
            assert_eq!((def(*rn), def(*rm)), (Some(VecOp3::Uzp1), Some(VecOp3::Uzp2)), "{insts:?}");
        }
    }
}

#[test]
fn ordered_float_sum_adds_the_first_pair_with_faddp() {
    let insts = lower(&module(2, 4, "notrap", "", per_part(FSUM)));
    rows_plan(&insts, 2);
    // x + y from the low halves, z and w from the high halves.
    assert_eq!(count(&insts, VecOp3::Uzp1, 3), 4, "{insts:?}");
    assert_eq!(count(&insts, VecOp3::Uzp2, 3), 4, "{insts:?}");
    assert_eq!(count(&insts, VecOp3::Faddp, 2), 2, "{insts:?}");
    assert_eq!(count(&insts, VecOp3::Uzp1, 2), 2, "{insts:?}");
    assert_eq!(count(&insts, VecOp3::Uzp2, 2), 2, "{insts:?}");
    // ((x + y) + z) + w: two ordered adds, never reassociated.
    assert_eq!(count(&insts, VecOp3::Fadd, 2), 4, "{insts:?}");
    let faddp: Vec<_> = insts.iter().filter_map(|i| match i {
        MInst::VecRRR { op: VecOp3::Faddp, rd, .. } => Some(*rd),
        _ => None,
    }).collect();
    let z: Vec<_> = insts.iter().filter_map(|i| match i {
        MInst::VecRRR { op: VecOp3::Uzp1, size: 2, rd, .. } => Some(*rd),
        _ => None,
    }).collect();
    let firsts = insts.iter().filter(|i| matches!(i, MInst::VecRRR { op: VecOp3::Fadd, rn, rm, .. } if faddp.contains(rn) && z.contains(rm))).count();
    assert_eq!(firsts, 2, "{insts:?}");
}

#[test]
fn balanced_float_sum_needs_no_shuffle() {
    let insts = lower(&module(2, 4, "notrap", "", per_part(FPAIRS)));
    rows_plan(&insts, 2);
    assert_eq!(shuffles(&insts), 0, "{insts:?}");
    assert_eq!(count(&insts, VecOp3::Faddp, 2), 6, "{insts:?}");
    assert_eq!(count(&insts, VecOp3::Fadd, 2), 0, "{insts:?}");
}

#[test]
fn wrapping_integer_sums_are_a_pairwise_tree() {
    for (body, op) in [(USUM, VecOp3::Addp), (UPAIRS, VecOp3::Addp), (UMAX, VecOp3::Umaxp)] {
        for parts in [1, 2, 16] {
            let insts = lower(&module(parts, 4, "notrap", "", per_part(body)));
            rows_plan(&insts, parts);
            assert_eq!(shuffles(&insts), 0, "{body}: {insts:?}");
            assert_eq!(count(&insts, op, 2), 3 * parts, "{body}: {insts:?}");
        }
    }
}

#[test]
fn other_consumers_keep_the_generic_shuffles() {
    let generic = |src: &str| {
        let insts = lower(src);
        assert_eq!(ld4_count(&insts), 0, "{src}");
        assert_eq!(zips(&insts), 8, "{src}\n{insts:?}");
        assert_eq!(count(&insts, VecOp3::Faddp, 2) + count(&insts, VecOp3::Addp, 2), 0, "{src}\n{insts:?}");
    };
    // A field read twice, a node read twice, field orders without one
    // first-level shuffle (floats do not commute), float sums whose first
    // pair is not in one, arithmetic the recipes do not cover, and a
    // partial split.
    for body in [
        "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 Z, W\nc = vfadd.f32x4 a, b\nR = vfadd.f32x4 c, X",
        "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 Z, W\nc = vfadd.f32x4 a, b\nR = vfadd.f32x4 c, a",
        "a = vfmul.f32x4 X, W\nb = vfmul.f32x4 Y, Z\nR = vfadd.f32x4 a, b",
        "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 Z, W\nR = vfadd.f32x4 b, a",
        "a = vfadd.f32x4 X, W\nb = vfadd.f32x4 a, Z\nR = vfadd.f32x4 b, Y",
        "a = vfadd.f32x4 Y, X\nb = vfadd.f32x4 a, Z\nR = vfadd.f32x4 b, W",
        "a = vfmin.f32x4 X, Y\nb = vfmin.f32x4 Z, W\nR = vfmin.f32x4 a, b",
        "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 a, Z\nR = vfmul.f32x4 b, W",
    ] {
        generic(&module(1, 4, "notrap", "", per_part(body)));
    }
    let partial = module(1, 4, "notrap", "", |u| {
        format!("{}  a_{u} = vfmul.f32x4 o{u}_2, o{u}_3\n  store notrap a_{u}, q+64\n", split(2)(u))
    });
    generic(&partial);
}

#[test]
fn integer_trees_commute_their_operands() {
    // `y * x + w * z` and `(w * z) + (y * x)` reach the same uzp pairs.
    for body in [
        "a = vimul.i32x4 Y, X\nb = vimul.i32x4 W, Z\nR = viadd.i32x4 a, b",
        "a = vimul.i32x4 X, Y\nb = vimul.i32x4 Z, W\nR = viadd.i32x4 b, a",
        "a = vimul.i32x4 X, Z\nb = vimul.i32x4 Y, W\nR = viadd.i32x4 a, b",
    ] {
        let insts = lower(&module(1, 4, "notrap", "", per_part(body)));
        rows_plan(&insts, 1);
        assert_eq!(shuffles(&insts), 4, "{body}: {insts:?}");
        assert_eq!(count(&insts, VecOp3::Addp, 2), 1, "{body}: {insts:?}");
    }
    // y * x + w * z: the odd fields first.
    let insts = lower(&module(1, 4, "notrap", "", per_part("a = vfmul.f32x4 Y, X\nb = vfmul.f32x4 W, Z\nR = vfadd.f32x4 a, b")));
    rows_plan(&insts, 1);
    assert_eq!(count(&insts, VecOp3::Uzp1, 2) + count(&insts, VecOp3::Uzp2, 2), 4, "{insts:?}");
    assert_eq!(count(&insts, VecOp3::Faddp, 2), 1, "{insts:?}");
    // x * z + y * w pairs fields through the 64-bit halves.
    let insts = lower(&module(1, 4, "notrap", "", per_part("a = vfmul.f32x4 X, Z\nb = vfmul.f32x4 Y, W\nR = vfadd.f32x4 a, b")));
    rows_plan(&insts, 1);
    assert_eq!(count(&insts, VecOp3::Uzp1, 3) + count(&insts, VecOp3::Uzp2, 3), 4, "{insts:?}");
    assert_eq!(count(&insts, VecOp3::Faddp, 2), 1, "{insts:?}");
}

#[test]
fn one_pairwise_pair_with_other_consumers() {
    // z + w is pairwise; x * y and the other users stay generic vector code.
    for body in [
        "a = vimul.i32x4 X, Y\nb = viadd.i32x4 Z, W\nR = viadd.i32x4 a, b",
        "a = vfadd.f32x4 Z, W\nb = vfmul.f32x4 X, Y\nR = vfmul.f32x4 a, b",
    ] {
        let insts = lower(&module(2, 4, "notrap", "", per_part(body)));
        rows_plan(&insts, 2);
        assert_eq!(shuffles(&insts), 12, "{body}: {insts:?}");
        assert_eq!(count(&insts, VecOp3::Addp, 2) + count(&insts, VecOp3::Faddp, 2), 2, "{body}: {insts:?}");
    }
}

#[test]
fn four_fields_reject_partial_permuted_volatile_escaping_and_narrow_cones() {
    let base = module(1, 4, "notrap", SIZE, split(4));
    assert_eq!(ld4_count(&lower(&base)), 1);
    let wrong = base.replace(
        &format!("o0_3 = shuffle l0_lo1, l0_hi1, [{}]", shuffle([2, 3, 6, 7])),
        &format!("o0_3 = shuffle l0_lo1, l0_hi1, [{}]", shuffle([2, 6, 3, 7])),
    );
    assert_ne!(base, wrong);
    let escape = base.replace("  return", "  store notrap l0_lo0, q+80\n  return");
    let barrier = base.replace("  l0_1 =", "  z = iconst.i64 0\n  store notrap z, q+80\n  l0_1 =");
    let gap = base.replace("load.v128 notrap p+48", "load.v128 notrap p+64");
    for src in [module(1, 3, "notrap", SIZE, split(3)), module(1, 4, "volatile notrap", SIZE, split(4)), wrong, escape, barrier, gap] {
        assert_eq!(ld4_count(&lower(&src)), 0, "{src}");
    }
    assert_eq!(ld4_count(&lower_with(&base, Platform::Darwin, true)), 0);
    for body in [FMAP, USUM, FSUM] {
        let fast = lower_with(&module(1, 4, "notrap", "", per_part(body)), Platform::Darwin, true);
        assert_eq!(count(&fast, VecOp3::Faddp, 2) + count(&fast, VecOp3::Addp, 2), 0, "{fast:?}");
        for src in [
            format!("ptr32\n{}", module(1, 4, "notrap", "", per_part(body)).replace("i64", "i32")),
            module(1, 4, "volatile notrap", "", per_part(body)),
            module(1, 4, "notrap", "", per_part(body)).replace("load.v128 notrap p+48", "load.v128 notrap p+64"),
        ] {
            let insts = lower(&src);
            assert_eq!(ld4_count(&insts), 0, "{src}");
            assert_eq!(count(&insts, VecOp3::Faddp, 2) + count(&insts, VecOp3::Addp, 2), 0, "{src}\n{insts:?}");
        }
    }
}

/// Virtual registers read without a definition anywhere.
fn undefined_vregs(c: &LowerCtx) -> Vec<Reg> {
    let mut defs = HashSet::new();
    for i in &c.insts {
        i.visit_operands_ref(&c.call_infos, |r, k| {
            if k != OperandKind::Use && r.is_virtual() {
                defs.insert(r);
            }
        });
    }
    let mut missing = Vec::new();
    for i in &c.insts {
        i.visit_operands_ref(&c.call_infos, |r, k| {
            if k == OperandKind::Use && r.is_virtual() && !defs.contains(&r) {
                missing.push(r);
            }
        });
    }
    missing
}

#[test]
fn a_plain_field_anchor_is_never_fused_into_its_consumer() {
    // zip1/zip2.4s of rows (0, 2) and (1, 3), then of those. `z + w` is
    // the pair, so `x`, the first field shuffle and the plan's anchor,
    // stays plain. `(x >> 32) * k` would fuse `x` into an `smull` of the
    // removed `t2`, and the plan would never define `y` or `z + w`.
    let zip = |hi: bool| shuffle(if hi { [2, 6, 3, 7] } else { [0, 4, 1, 5] });
    let (lo, hi) = (zip(false), zip(true));
    let src = format!(
        "func @f(i64, i64) export {{
block0(p: i64, q: i64):
  l0 = load.v128 notrap p
  l1 = load.v128 notrap p+16
  l2 = load.v128 notrap p+32
  l3 = load.v128 notrap p+48
  t0 = shuffle l0, l2, [{lo}]
  t1 = shuffle l0, l2, [{hi}]
  t2 = shuffle l1, l3, [{lo}]
  t3 = shuffle l1, l3, [{hi}]
  x = shuffle t0, t2, [{lo}]
  y = shuffle t0, t2, [{hi}]
  z = shuffle t1, t3, [{lo}]
  w = shuffle t1, t3, [{hi}]
  c32 = vconst 0x20, 0x20
  s = vsshr.i64x2 x, c32
  k = vconst 0x7, 0x3
  m = vimul.i64x2 s, k
  pz = viadd.i32x4 z, w
  store notrap m, q
  store notrap pz, q+16
  store notrap y, q+32
  return
}}
"
    );
    for platform in [Platform::Darwin, Platform::Linux, Platform::Windows] {
        let c = lower_ctx(&src, platform, false);
        assert_eq!(undefined_vregs(&c), [], "{platform:?}: {:?}", c.insts);
        rows_plan(&c.insts, 1);
        assert_eq!(count(&c.insts, VecOp3::Addp, 2), 1, "{:?}", c.insts);
    }
    let m = parse_module(&src).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    assert!(!isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code.is_empty());
}
