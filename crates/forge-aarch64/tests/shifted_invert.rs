//! The shifted-register forms of BIC/ORN/EON shift before inversion.
mod common;
use common::narrow::{compile, count};

#[test]
fn inverted_shift_can_be_folded() {
    for ty in ["i32", "i64"] {
        for (logic, base) in [("band", 0x0a20_0000), ("bor", 0x2a20_0000), ("bxor", 0x4a20_0000)] {
            for (shift, kind) in [("ishl", 0), ("ushr", 1), ("sshr", 2), ("rotr", 3)] {
                let is_folded = |w: u32| w & 0x7fe0_fc00 == base | (kind << 22) | (5 << 10);
                for multi in [false, true] {
                    let store = if multi { "  store shifted, p\n" } else { "" };
                    let w = compile(&format!(
                        "func @f({ty}, {ty}, i64) -> {ty} export {{\nblock0(x: {ty}, y: {ty}, p: i64):\n  k = iconst.{ty} 5\n  shifted = {shift} y, k\n  inverse = bnot.{ty} shifted\n  result = {logic} inverse, x\n{store}  return result\n}}"
                    ));
                    assert_eq!(count(&w, is_folded), usize::from(!multi), "{ty} {logic} {shift} shared={multi}: {w:08x?}");
                }
            }
        }
    }
}
