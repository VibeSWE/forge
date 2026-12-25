// Wide-constant address torture: objects of an arena at a fixed address
// beyond a 32-bit displacement (`BASE + i * 24`), read and written field by
// field, with negative field offsets, so a base kept apart from its field
// offsets that lands on the wrong field shows up. And the same sums as plain
// integers, `(x + W) + k` for `W` and `k` at the edges of a signed 32-bit
// displacement and of i64, which must wrap as one addition.

use std::hint::black_box as bb;
include!("common.rs");

const BASE: usize = 0x4001_0000_0000u64 as usize;
const LEN: usize = 1 << 20;
const N: usize = LEN / 24 - 2;

#[cfg(target_pointer_width = "64")]
extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
}
// `BASE` does not fit a 32-bit pointer, and wasm32-wasip1 has no `mmap`: fail
// there (`MAP_FAILED`), so the arena goes through its run-time base.
#[cfg(not(target_pointer_width = "64"))]
unsafe fn mmap(_: *mut u8, _: usize, _: i32, _: i32, _: i32, _: i64) -> *mut u8 {
    !0usize as *mut u8
}

#[cfg(target_os = "macos")]
const MAP_ANON: i32 = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANON: i32 = 0x20;

macro_rules! visit {
    ($name:ident, |$b:ident| $base:expr) => {
        #[inline(never)]
        fn $name($b: usize, i: usize, v: u64) -> u64 {
            let _ = $b;
            let p = $base.wrapping_add(i.wrapping_mul(24));
            let at = |k: usize| p.wrapping_add(k);
            let (a, b, c, d, e) = unsafe {
                (*(at(0) as *const u64), *(at(8) as *const u32), *(at(12) as *const u16), *(at(14) as *const u8), *(at(16) as *const i64))
            };
            let r = a ^ (b as u64) << 1 ^ (c as u64) << 7 ^ (d as u64) << 13 ^ e as u64;
            unsafe {
                *(at(0) as *mut u64) = a.wrapping_add(v);
                *(at(12) as *mut u16) = c.wrapping_mul(3) ^ v as u16;
                *(at(16) as *mut i64) = e.wrapping_sub(r as i64);
            }
            // The last word of the object before, and the first of the next.
            let prev = unsafe { *(p.wrapping_sub(8) as *const u64) };
            let next = unsafe { *(at(24) as *const u64) };
            r.rotate_left(17) ^ prev ^ next.rotate_left(29)
        }
    };
}

visit!(visit_fixed, |base| BASE);
visit!(visit_any, |base| base);

macro_rules! sums {
    ($name:ident, $w:expr, $k:expr) => {
        #[inline(never)]
        fn $name(x: u64) -> (u64, u64) {
            let p = (x << 3).wrapping_add($w as u64);
            (p, p.wrapping_add($k as u64))
        }
    };
}

sums!(s_just_wide, 0x8000_0000u64, 8);
sums!(s_neg_wide, -0x8000_0001i64, -8i64);
sums!(s_max, i64::MAX - 3, 8);
sums!(s_min, i64::MIN, -1i64);
sums!(s_disp_min, 0x8000_0000u64, i32::MIN);
sums!(s_disp_max, -0x8000_0001i64, i32::MAX);
sums!(s_fits, 0x7fff_ffffu64, 8);
sums!(s_both_wide, 0x4001_0000_0000u64, 0x8000_0000u64);

fn arena() {
    let at = unsafe { mmap(BASE as *mut u8, LEN, 3, 2 | MAP_ANON, -1, 0) };
    // Anywhere else, the same objects through a base only known at run time.
    let (base, f): (usize, fn(usize, usize, u64) -> u64) =
        if at as usize == BASE { (BASE, visit_fixed) } else { (vec![0u64; LEN / 8].leak().as_mut_ptr() as usize, visit_any) };
    let mut r = Rng::new(7);
    for k in 0..LEN / 8 {
        unsafe { *((base as *mut u64).add(k)) = r.next() };
    }
    let mut h = Hash::new("arena");
    for k in 0..20000usize {
        let i = 1 + (r.next() as usize) % N;
        h.add(f(bb(base), bb(i), k as u64) as u128);
    }
    let mut s = 0u64;
    for k in 0..LEN / 8 {
        s = s.rotate_left(5) ^ unsafe { *((base as *const u64).add(k)) };
    }
    h.add(s as u128);
}

fn run(name: &'static str, f: fn(u64) -> (u64, u64)) {
    let mut h = Hash::new(name);
    for &v in inputs(11, 200).iter() {
        for x in [v as u64, (v >> 64) as u64, (v as u64) >> 3, ((v as u64) >> 3).wrapping_neg()] {
            let (p, q) = f(bb(x));
            h.add((p as u128) << 64 | q as u128);
        }
    }
}

fn main() {
    arena();
    run("just_wide", s_just_wide);
    run("neg_wide", s_neg_wide);
    run("max", s_max);
    run("min", s_min);
    run("disp_min", s_disp_min);
    run("disp_max", s_disp_max);
    run("fits", s_fits);
    run("both_wide", s_both_wide);
}
