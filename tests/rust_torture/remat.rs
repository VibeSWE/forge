// Rematerialization torture: values cheap to recompute from another live
// value (`i << s`, `i + c`) kept live across calls and register pressure,
// then read between a compare and the `cmov`/branch that consumes it, so a
// recomputation that clobbers the flags shows up as a wrong selection.

use std::hint::black_box as bb;
include!("common.rs");

#[inline(never)]
fn mix(a: u64, b: u64) -> u64 {
    a.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23) ^ b
}

macro_rules! pick {
    ($name:ident, $t:ty, |$i:ident| $derive:expr) => {
        #[inline(never)]
        fn $name($i: $t, v: &[u64; 6]) -> u64 {
            let [a, b, c, d, e, f] = *v;
            let s = ($derive) as u64;
            let i = $i as u64;
            let mut r = mix(s, a);
            r = mix(r, i) ^ b;
            r = mix(r, i) ^ c;
            r = mix(r, i) ^ d;
            r = mix(r, i) ^ e;
            let x = if r < f { s } else { a };
            r = mix(r ^ x, i);
            let y = if r < b { s } else { c };
            r = mix(r ^ y, i);
            let z = if r < d { e } else { s };
            r ^ x ^ y.rotate_left(9) ^ z.rotate_left(18) ^ a ^ b ^ c ^ d ^ e ^ f
        }
    };
}

pick!(shl3, u64, |i| i << 3);
pick!(shl2, u64, |i| i << 2);
pick!(shl1, u64, |i| i << 1);
pick!(shl3_u32, u32, |i| i << 3);
pick!(add24, u64, |i| i.wrapping_add(24));
pick!(sub24, u64, |i| i.wrapping_sub(24));

fn run(name: &'static str, f: fn(u64, &[u64; 6]) -> u64) {
    let mut h = Hash::new(name);
    for k in 0..1000u64 {
        let w = |n: u64| (k * 6 + n).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        let v = bb([w(0), w(1), w(2), w(3), w(4), w(5)]);
        h.add(f(bb(k + 1), &v) as u128);
    }
}

fn main() {
    run("shl3", shl3);
    run("shl2", shl2);
    run("shl1", shl1);
    run("shl3_u32", |i, v| shl3_u32(i as u32, v));
    run("add24", add24);
    run("sub24", sub24);
}
