//! Typed unary negation can fold the producer into the same integer instruction.
mod common;
use common::narrow::{compile, count};

fn code(ty: &str, op: &str, multi: bool) -> Vec<u32> {
    let store = if multi { "  store v, p\n" } else { "" };
    compile(&format!(
        "func @f({ty}, {ty}, i64) -> {ty} export {{\nblock0(x: {ty}, y: {ty}, p: i64):\n  k = iconst.{ty} 5\n  v = {op}\n  r = ineg.{ty} v\n{store}  return r\n}}"
    ))
}

#[test]
fn neg_shift_and_multiply() {
    for ty in ["i32", "i64"] {
        for (op, kind) in [("ishl", 0), ("ushr", 1), ("sshr", 2)] {
            let is_neg_shift = |w: u32| w & 0x7fe0_ffe0 == 0x4b00_17e0 | (kind << 22);
            let w = code(ty, &format!("{op} x, k"), false);
            assert_eq!(count(&w, is_neg_shift), 1, "{ty} {op}: {w:08x?}");
            let w = code(ty, &format!("{op} x, k"), true);
            assert_eq!(count(&w, is_neg_shift), 0, "{ty} {op}, shared: {w:08x?}");
        }
        let is_mneg = |w: u32| w & 0x7fe0_fc00 == 0x1b00_fc00;
        let w = code(ty, "imul x, y", false);
        assert_eq!(count(&w, is_mneg), 1, "{ty}: {w:08x?}");
        let w = code(ty, "imul x, y", true);
        assert_eq!(count(&w, is_mneg), 0, "{ty}, shared: {w:08x?}");
        let w = code(ty, "imul x, k", false);
        assert_eq!(count(&w, is_mneg), 0, "{ty}, constant: {w:08x?}");
    }
}

#[test]
fn widening_negated_products_keep_the_long_form() {
    for (ext, opcode) in [("sext", 0x9b20_fc00), ("uext", 0x9ba0_fc00)] {
        for rhs in ["a", "b"] {
            let w = compile(&format!(
                "func @f(i32, i32) -> i64 export {{\nblock0(x: i32, y: i32):\n  a = {ext}.i64 x\n  b = {ext}.i64 y\n  product = imul a, {rhs}\n  r = ineg.i64 product\n  return r\n}}"
            ));
            assert_eq!(count(&w, |w| w & 0xffe0_fc00 == opcode), 1, "{ext} {rhs}: {w:08x?}");
        }
    }
}

#[test]
fn existing_madd_fold_is_preserved() {
    let w = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  one = iconst.i64 1\n  b = iadd y, one\n  product = imul x, b\n  r = ineg.i64 product\n  return r\n}"
    );
    assert_eq!(count(&w, |w| w & 0xffe0_8000 == 0x9b00_0000 && (w >> 10) & 31 != 31), 1, "{w:08x?}");
}
