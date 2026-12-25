//! One SBFM extracts the shifted narrow field and sign extends it.
mod common;
use common::narrow::{compile, count};

#[test]
fn sign_extend_arithmetic_shift() {
    for (from, to) in [(8, 32), (8, 64), (16, 32), (16, 64), (32, 64)] {
        for (amount, k) in [(1, 1), (from + 3, 3), (from, 0)] {
            for multi in [false, true] {
                let store = if multi { "  store shifted, p\n" } else { "" };
                let target = if to == 64 { 0x9340_0000 } else { 0x1300_0000 };
                let extract = |w: u32| w & 0xffff_fc00 == target | (k << 16) | ((from - 1) << 10);
                let w = compile(&format!(
                    "func @f(i{from}, i64) -> i{to} export {{\nblock0(x: i{from}, p: i64):\n  n = iconst.i{from} {amount}\n  shifted = sshr x, n\n  result = sext.i{to} shifted\n{store}  return result\n}}"
                ));
                // When source and result both use W operands, a shared
                // shift has the same SBFM encoding, but retains another
                // instruction for the explicit sign extension.
                if multi && to == 32 && k != 0 {
                    let sext = |w: u32| w & 0xffff_fc00 == target | ((from - 1) << 10);
                    assert_eq!(count(&w, sext), 1, "{from}->{to}, {amount}, shared: {w:08x?}");
                } else {
                    assert_eq!(count(&w, extract), usize::from(!multi || k == 0), "{from}->{to}, {amount}, shared={multi}: {w:08x?}");
                }
            }
        }
    }
}
