//! AArch64 `ld3.4s` lowering for the canonical fully-used factor-3 f32x3
//! deinterleave cone.

mod common;

use forge_aarch64::abi::Platform;
use forge_aarch64::inst::*;
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_ir::parse::parse_module;

const STEPS: [([usize; 3], [[u8; 4]; 3]); 3] = [
    ([0, 1, 2], [[0, 1, 6, 3], [0, 5, 2, 3], [0, 3, 2, 1]]),
    ([1, 0, 2], [[0, 5, 2, 3], [0, 1, 6, 3], [1, 0, 3, 2]]),
    ([2, 1, 0], [[0, 5, 2, 3], [0, 1, 6, 3], [2, 1, 0, 3]]),
];

fn lane_shuffle(lanes: [u8; 4]) -> [u8; 16] {
    std::array::from_fn(|b| lanes[b / 4] * 4 + (b % 4) as u8)
}

fn idx_list(idx: [u8; 16]) -> String {
    idx.iter().map(u8::to_string).collect::<Vec<_>>().join(", ")
}

fn canonical_with(fields: &[usize], flags: &str, parts: usize) -> String {
    let mut s = String::from("func @f(i64, i64) export {\nblock0(p: i64, q: i64):\n");
    for u in 0..parts {
        let base = 48 * u;
        for k in 0..3 {
            let off = base + 16 * k;
            let addr = if off == 0 { "p".to_string() } else { format!("p+{off}") };
            s.push_str(&format!("  l{u}_{k} = load.v128 {flags} {addr}\n"));
        }
        for (k, &([a, b, c], steps)) in STEPS.iter().enumerate() {
            if !fields.contains(&k) {
                continue;
            }
            let [s0, s1, s2] = steps.map(lane_shuffle);
            let qa = format!("l{u}_{a}");
            let qb = format!("l{u}_{b}");
            let qc = format!("l{u}_{c}");
            s.push_str(&format!("  t{u}_{k}_0 = shuffle {qa}, {qb}, [{}]\n", idx_list(s0)));
            s.push_str(&format!("  t{u}_{k}_1 = shuffle t{u}_{k}_0, {qc}, [{}]\n", idx_list(s1)));
            s.push_str(&format!("  o{u}_{k} = shuffle t{u}_{k}_1, t{u}_{k}_1, [{}]\n", idx_list(s2)));
            let out = base + 16 * k;
            let dst = if out == 0 { "q".to_string() } else { format!("q+{out}") };
            s.push_str(&format!("  store notrap o{u}_{k}, {dst}\n"));
        }
    }
    s.push_str("  return\n}\n");
    s
}

fn canonical(parts: usize) -> String {
    canonical_with(&[0, 1, 2], "notrap", parts)
}

fn lower_with(src: &str, platform: Platform, fast: bool) -> Vec<MInst> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    c.fast = fast;
    Lower { f, decls: &m.decls, c: &mut c, platform, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    std::mem::take(&mut c.insts)
}

fn lower(src: &str) -> Vec<MInst> {
    lower_with(src, Platform::Darwin, false)
}

fn ld3_ops(insts: &[MInst]) -> Vec<u32> {
    insts
        .iter()
        .filter_map(|i| match *i {
            MInst::VecLdSt { word, first: 28, .. } if word == 0x4c40_4800 => Some(word),
            _ => None,
        })
        .collect()
}

fn generic_shuffle_ops(insts: &[MInst]) -> usize {
    insts
        .iter()
        .filter(|i| {
            matches!(
                i,
                MInst::VecTbl2 { .. }
                    | MInst::VecExt { .. }
                    | MInst::VecInsElem { .. }
                    | MInst::VecRR { .. }
                    | MInst::VecRRR {
                        op: VecOp3::Tbl | VecOp3::Zip1 | VecOp3::Zip2 | VecOp3::Uzp1 | VecOp3::Uzp2 | VecOp3::Trn1 | VecOp3::Trn2,
                        ..
                    }
            )
        })
        .count()
}

#[test]
fn canonical_fully_used_f32x3_lowers_to_ld3_per_part() {
    for part_count in [1usize, 2, 16] {
        let src = canonical(part_count);
        for platform in [Platform::Darwin, Platform::Linux, Platform::Windows] {
            let insts = lower_with(&src, platform, false);
            assert_eq!(ld3_ops(&insts).len(), part_count, "parts={part_count} {platform:?}: {insts:?}");
            assert_eq!(generic_shuffle_ops(&insts), 0, "parts={part_count} {platform:?}: {insts:?}");
            let moves = insts.iter().filter(|i| matches!(i, MInst::VMov { .. })).count();
            assert_eq!(moves, 3 * part_count, "one move from each fixed lane register: {insts:?}");
        }
    }
    // Swapping the inputs of a shuffle and flipping its selector bits is equivalent.
    let swapped = canonical(1).replace(
        &format!("shuffle t0_0_0, l0_2, [{}]", idx_list(lane_shuffle(STEPS[0].1[1]))),
        &format!("shuffle l0_2, t0_0_0, [{}]", idx_list(lane_shuffle(STEPS[0].1[1]).map(|i| i ^ 16))),
    );
    assert_ne!(swapped, canonical(1));
    assert_eq!(ld3_ops(&lower(&swapped)), [0x4c40_4800]);

    // Pure instructions between the loads do not block the fold; extra uses
    // of a final field output are fine (its defining shuffle is still skipped
    // and the output value is defined by the anchor's move).
    let with_pure = canonical(1).replacen("  l0_2 =", "  k = iconst.i64 7\n  l0_2 =", 1);
    assert_eq!(ld3_ops(&lower(&with_pure)), [0x4c40_4800], "{with_pure}");
    let extra_out_use = canonical(1).replacen("  return", "  store notrap o0_2, q+32\n  return", 1);
    assert_eq!(ld3_ops(&lower(&extra_out_use)), [0x4c40_4800], "{extra_out_use}");
}

#[test]
fn partial_or_noncanonical_cones_use_the_generic_path() {
    let base = canonical_with(&[0, 1, 2], "notrap", 1);
    let partial = [
        canonical_with(&[0, 1], "notrap", 1),
        canonical_with(&[0, 2], "notrap", 1),
        canonical_with(&[1, 2], "notrap", 1),
        canonical_with(&[0], "notrap", 1),
    ];
    for src in &partial {
        assert!(ld3_ops(&lower(src)).is_empty(), "{src}");
    }
    let call_src = format!("decl @g() import\n{}", base.replacen("  l0_1 =", "  call @g()\n  l0_1 =", 1));
    let gap: String = (0..64).map(|k| format!("  gap{k} = iconst.i64 {k}\n")).collect();
    let wrapped = base.replace("notrap p\n", "notrap p+2147483616\n").replace("p+16", "p+2147483632").replace("p+32", "p-2147483648");
    let negatives = [
        ("outside the search window", base.replace("  t0_0_0 =", &format!("{gap}  t0_0_0 ="))),
        ("wrapped third offset", wrapped),
        ("32-bit pointers", format!("ptr32\n{}", base.replace("i64", "i32"))),
        ("permuted lanes", base.replacen("0, 1, 2, 3, 12, 13, 14, 15,", "12, 13, 14, 15, 0, 1, 2, 3,", 1)),
        ("wrong lane index", base.replacen(", 13, 14, 15]", ", 13, 14, 13]", 1)),
        ("non-contiguous offsets", base.replace("p+16", "p+17")),
        ("different base", base.replace("p+16", "q+16")),
        ("missing notrap", canonical_with(&[0, 1, 2], "", 1)),
        ("volatile", canonical_with(&[0, 1, 2], "notrap volatile", 1)),
        ("mixed flags", base.replace("notrap p+16", "notrap aligned p+16")),
        (
            "intervening store",
            base.replacen("  l0_1 =", "  store notrap p, q\n  l0_1 =", 1),
        ),
        (
            "intervening load",
            base.replacen("  l0_1 =", "  x = load.i64 notrap q\n  l0_1 =", 1),
        ),
        ("fence", base.replacen("  l0_1 =", "  fence seqcst\n  l0_1 =", 1)),
        ("atomic", base.replacen("  l0_1 =", "  x = atomic_load.i64 relaxed q\n  l0_1 =", 1)),
        ("may trap", base.replacen("  l0_1 =", "  x = udiv p, q\n  l0_1 =", 1)),
        ("call between loads", call_src),
        ("extra load use", base.replacen("  return", "  store notrap l0_0, q\n  return", 1)),
        (
            "extra intermediate use",
            base.replacen("  return", "  store notrap t0_0_0, q\n  return", 1),
        ),
        (
            "extra second-shuffle use",
            base.replacen("  return", "  store notrap t0_0_1, q\n  return", 1),
        ),
    ];
    for (name, src) in negatives {
        assert_ne!(base, src, "{name}");
        assert!(ld3_ops(&lower(&src)).is_empty(), "{name}:\n{src}");
    }
    assert!(ld3_ops(&lower_with(&base, Platform::Darwin, true)).is_empty(), "fast mode must fall back");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn ld3_kernel_executes_with_misaligned_vectors_and_exact_lane_order() {
    use common::guards::Jit;
    // Store all fields independently: a commutative product would hide an x/y swap.
    let ir = canonical(1)
        .replace("(i64, i64) export", "(i64, i64, i64, i64) -> i64 export")
        .replace("q: i64)", "q: i64, a: i64, b: i64)")
        .replace("  return\n", "  return a\n")
        .replace("notrap p\n", "notrap p+4\n")
        .replace("p+16", "p+20")
        .replace("p+32", "p+36");
    let words = common::narrow::compile(&ir);
    assert_eq!(words.iter().filter(|&&w| w & 0xffff_fc1f == 0x4c40_481c).count(), 1, "{words:08x?}");
    let jit = Jit::new(&words);
    #[repr(align(16))]
    struct Buffer([u32; 16]);
    let bits = [0x8000_0000, 0x7fc1_2345, 1, 0, 0x7f80_0000, 0xff80_0000, 3, 4, 5, 6, 7, 0x7f80_0001];
    for shift in 0..4 {
        let mut src = Buffer([0; 16]);
        src.0[shift + 1..shift + 13].copy_from_slice(&bits);
        let mut dst = Buffer([42; 16]);
        let p = src.0[shift..].as_ptr() as u64;
        let q = dst.0[shift..].as_mut_ptr() as u64;
        assert_eq!(jit.call([p, q, 123, 0]), 123);
        let mut want = [42; 16];
        for j in 0..12 {
            want[shift + j] = bits[3 * (j % 4) + j / 4];
        }
        assert_eq!(dst.0, want);
    }
}
