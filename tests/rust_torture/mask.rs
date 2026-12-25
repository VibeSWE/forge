// Wide low masks, `x & (2^n - 1)` for 32 < n < 64 (NaN-boxed payloads):
// with the source read again (its tag), read only before or in another
// block, under register pressure and across calls, and with the masked
// value's flags consumed right away (zero tests, unsigned/signed compares
// feeding a branch or a select).

use std::hint::black_box as bb;
include!("common.rs");

#[inline(never)]
fn mix(a: u64, b: u64) -> u64 {
    a.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23) ^ b
}

macro_rules! masks {
    ($($name:ident = $n:expr;)*) => {
        $(mod $name {
            use super::{bb, mix};
            pub const M: u64 = (1u64 << $n) - 1;

            #[inline(never)]
            pub fn tag_again(x: u64) -> u64 {
                (x & M).wrapping_add(x >> 48)
            }
            #[inline(never)]
            pub fn tag_before(x: u64) -> u64 {
                let t = bb(x >> 47);
                (x & M) ^ t
            }
            #[inline(never)]
            pub fn other_block(x: u64, c: bool) -> u64 {
                let p = x & M;
                if c { p ^ x.rotate_left(7) } else { p }
            }
            #[inline(never)]
            pub fn zero_test(x: u64) -> u64 {
                let p = x & M;
                if p == 0 { x } else { p.wrapping_add(1) }
            }
            #[inline(never)]
            pub fn ult_select(x: u64, y: u64) -> u64 {
                let p = x & M;
                if p < y { p } else { x }
            }
            #[inline(never)]
            pub fn sgt_select(x: u64, y: u64) -> u64 {
                let p = x & M;
                if (p as i64) > 0 { x } else { y }
            }
            #[inline(never)]
            pub fn ule_branch(x: u64, y: u64) -> u64 {
                let p = x & M;
                if p <= y { mix(p, x) } else { mix(x, y) }
            }
            #[inline(never)]
            pub fn pressure(x: u64, v: &[u64; 6]) -> u64 {
                let [a, b, c, d, e, f] = *v;
                let p = x & M;
                let mut r = mix(p, a);
                r = mix(r, x) ^ b;
                r = mix(r, x) ^ c;
                let q = (r ^ x) & M;
                r = mix(r, q) ^ d;
                let s = if q < e { x } else { p };
                r = mix(r ^ s, x) ^ f;
                r ^ p ^ q ^ x ^ a ^ b ^ c ^ d ^ e ^ f
            }
            #[inline(never)]
            pub fn looped(v: &[u64]) -> u64 {
                let mut acc = 0u64;
                for &x in v {
                    let p = x & M;
                    acc = acc.wrapping_add(p) ^ (x >> 48);
                    if p == 0 {
                        acc = acc.rotate_left(5);
                    }
                }
                acc
            }
        })*

        fn main() {
            let xs: Vec<u64> = inputs(7, 400).into_iter().flat_map(|v| [v as u64, (v >> 64) as u64]).collect();
            let xs = bb(xs);
            $({
                let mut h = Hash::new(stringify!($name));
                for (k, &x) in xs.iter().enumerate() {
                    let y = xs[(k * 7 + 3) % xs.len()];
                    h.add($name::tag_again(bb(x)) as u128);
                    h.add($name::tag_before(bb(x)) as u128);
                    h.add($name::other_block(bb(x), bb(k % 2 == 0)) as u128);
                    h.add($name::zero_test(bb(x)) as u128);
                    h.add($name::ult_select(bb(x), bb(y)) as u128);
                    h.add($name::ult_select(bb(x), bb(x & $name::M)) as u128);
                    h.add($name::sgt_select(bb(x), bb(y)) as u128);
                    h.add($name::ule_branch(bb(x), bb(y)) as u128);
                    h.add($name::ule_branch(bb(x), bb(x & $name::M)) as u128);
                    let v = bb([y, x ^ y, y.rotate_left(13), !x, x.wrapping_mul(3), y >> 3]);
                    h.add($name::pressure(bb(x), &v) as u128);
                }
                h.add($name::looped(bb(&xs)) as u128);
            })*
        }
    };
}

masks! {
    m32 = 32;
    m33 = 33;
    m47 = 47;
    m48 = 48;
    m56 = 56;
    m62 = 62;
    m63 = 63;
}
