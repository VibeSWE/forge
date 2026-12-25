//! AArch64 vector bit reversal: `RBIT.16B` on byte lanes, preceded by
//! `REV16`/`REV32` for 16- and 32-bit word lanes.

mod common;

use common::narrow::compile;
use forge_aarch64::abi::Platform;
use forge_aarch64::inst::*;
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_ir::parse::parse_module;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const INPUT: [u8; 16] = [
    0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x01, 0x80, 0x7f, 0xff, 0x00, 0x55, 0xaa, 0x37,
];

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[repr(align(16))]
struct AlignedInput([u8; 16]);

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[repr(align(16))]
struct AlignedOutput([u8; 48]);

fn lower(src: &str) -> Vec<MInst> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: true, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    std::mem::take(&mut c.insts)
}

/// `REV16`/`REV32`/`REV64` byte mask reversing bytes within each lane.
fn reverse_mask(w: usize) -> [u8; 16] {
    std::array::from_fn(|i| i as u8 ^ (w as u8 - 1))
}

fn mask_list(mask: &[u8; 16]) -> String {
    mask.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(", ")
}

/// Value-only kernel: compose the byte-reversal shuffle for `w` with `vbitrev.i8x16`.
fn vector_ir(w: usize) -> String {
    let body = if w == 1 {
        "  r = vbitrev.i8x16 v\n".to_string()
    } else {
        format!("  s = shuffle v, v, [{}]\n  r = vbitrev.i8x16 s\n", mask_list(&reverse_mask(w)))
    };
    format!("func @f(v128) -> v128 export {{\nblock0(v: v128):\n{body}  return r\n}}\n")
}

/// Memory kernel with the same operation, runnable through the JIT.
fn memory_ir(w: usize) -> String {
    let body = if w == 1 {
        "  r = vbitrev.i8x16 v\n".to_string()
    } else {
        format!("  s = shuffle v, v, [{}]\n  r = vbitrev.i8x16 s\n", mask_list(&reverse_mask(w)))
    };
    format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(src: i64, dst: i64):\n  v = load.v128 notrap src\n{body}  store notrap r, dst\n  zero = iconst.i64 0\n  return zero\n}}\n"
    )
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn expected_bytes(w: usize) -> [u8; 16] {
    let mut out = [0u8; 16];
    for lane in 0..16 / w {
        for b in 0..w {
            out[lane * w + b] = INPUT[lane * w + (w - 1 - b)].reverse_bits();
        }
    }
    out
}

fn is_rbit(w: u32) -> bool {
    w & 0xffff_fc00 == 0x6e60_5800
}

#[test]
fn bitrev_lowers_to_rbit_and_composes_with_byte_reversals() {
    let insts = lower(&vector_ir(1));
    let rr: Vec<(VecOp2, u8)> = insts
        .iter()
        .filter_map(|i| match *i {
            MInst::VecRR { op, size, .. } => Some((op, size)),
            _ => None,
        })
        .collect();
    assert_eq!(rr, [(VecOp2::Rbit, 0)], "{insts:?}");
    let words = compile(&vector_ir(1));
    assert_eq!(words.iter().filter(|&&w| is_rbit(w)).count(), 1, "{words:08x?}");
    assert!(!insts.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Tbl, .. })), "{insts:?}");

    for (w, reverse) in [(2usize, VecOp2::Rev16), (4, VecOp2::Rev32)] {
        let insts = lower(&vector_ir(w));
        let rr: Vec<(VecOp2, u8)> = insts
            .iter()
            .filter_map(|i| match *i {
                MInst::VecRR { op, size, .. } => Some((op, size)),
                _ => None,
            })
            .collect();
        assert_eq!(rr, [(reverse, 0), (VecOp2::Rbit, 0)], "width {w}: {insts:?}");
        let words = compile(&vector_ir(w));
        assert_eq!(words.iter().filter(|&&w| is_rbit(w)).count(), 1, "{words:08x?}");
        assert!(!insts.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Tbl, .. })), "{insts:?}");
    }
}

#[test]
fn bitrev_on_other_shapes_is_rejected_by_aarch64_lowering() {
    for (shape, needle) in [
        ("i16x8", "vbitrev.i16x8"),
        ("i32x4", "vbitrev.i32x4"),
        ("i64x2", "vbitrev.i64x2"),
        ("f32x4", "vbitrev.f32x4"),
        ("i8x32", "not supported on aarch64"),
        ("i8x64", "not supported on aarch64"),
    ] {
        let src = format!(
            "func @f(v128) -> v128 export {{\nblock0(v: v128):\n  r = vbitrev.{shape} v\n  return r\n}}\n"
        );
        let m = parse_module(&src).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = LowerCtx::default();
        let err = Lower {
            f,
            decls: &m.decls,
            c: &mut c,
            platform: Platform::Darwin,
            lse: true,
            crc: true,
            dotprod: true,
            fp16: true,
            x18: false,
            cur_block: 0,
        }
        .run()
        .unwrap_err();
        assert!(err.to_string().contains(needle), "{shape}: {err}");
    }
}

#[test]
fn bitrev_executes_asymmetric_bytes_with_sentinels() {
    for w in [1usize, 2, 4] {
        let ir = memory_ir(w);
        let words = compile(&ir);
        assert_eq!(words.iter().filter(|&&x| is_rbit(x)).count(), 1, "w={w}: {words:08x?}");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use common::guards::Jit;
            let input = AlignedInput(INPUT);
            let mut out = AlignedOutput([0xa5u8; 48]);
            let src = input.0.as_ptr() as u64;
            let dst = out.0[16..].as_mut_ptr() as u64;
            let jit = Jit::new(&words);
            let ret = jit.call([src, dst, 0, 0]);
            assert_eq!(ret, 0, "w={w}");
            assert_eq!(&out.0[..16], &[0xa5; 16], "w={w} leading sentinel");
            assert_eq!(&out.0[16..32], &expected_bytes(w), "w={w} code={words:08x?}");
            assert_eq!(&out.0[32..], &[0xa5; 16], "w={w} trailing sentinel");
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (&ir, &words);
            eprintln!("skipping native execution of width {w}: requires AArch64 macOS");
        }
    }
}
