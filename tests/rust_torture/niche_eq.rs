// `opt == Some(p)` for options with a zero niche: a zero test followed by
// an equality with `p`. `p` is nonzero by type, by a constant, or only
// under the test (built with `new_unchecked` from a value that may be zero
// when the option is `None`, which is defined), including in loops where
// the construction is loop-invariant.

use std::hint::black_box as bb;
use std::num::{NonZeroI32, NonZeroU128, NonZeroU16, NonZeroU32, NonZeroU64, NonZeroU8};
use std::ptr::NonNull;
include!("common.rs");

#[derive(Clone, Copy, PartialEq, Debug)]
struct Handle(NonZeroU32);

#[derive(Clone, Copy, PartialEq, Debug)]
struct Wide(NonZeroU64);

#[inline(never)]
fn handle_eq(opt: Option<Handle>, p: Handle) -> bool {
    opt == Some(p)
}

#[inline(never)]
fn handle_ne(opt: Option<Handle>, p: Handle) -> u32 {
    if opt != Some(p) { 3 } else { 11 }
}

#[inline(never)]
fn handle_call(opt: Option<Handle>, p: Handle, f: fn(u32) -> u32) -> u32 {
    if opt == Some(p) { f(1) } else { f(2) }
}

#[inline(never)]
fn handle_match(opt: Option<Handle>, p: Handle, f: fn(u32) -> u32) -> u32 {
    match opt {
        Some(o) if o == p => f(3),
        _ => f(4),
    }
}

fn step(x: u32) -> u32 {
    bb(x).wrapping_mul(13)
}

#[inline(never)]
fn handle_const(opt: Option<Handle>) -> u32 {
    if opt == Some(Handle(NonZeroU32::new(77).unwrap())) { 1 } else { 2 }
}

#[inline(never)]
fn none_first(opt: Option<Wide>, p: Wide) -> u64 {
    match opt {
        None => 5,
        Some(w) if w == p => 6,
        Some(_) => 5,
    }
}

#[inline(never)]
fn ref_eq(opt: Option<&u64>, p: &u64) -> bool {
    opt == Some(p)
}

#[inline(never)]
fn ptr_eq(opt: Option<NonNull<u8>>, p: NonNull<u8>) -> bool {
    match opt {
        Some(q) => q == p,
        None => false,
    }
}

#[inline(never)]
fn small_eq(a: Option<NonZeroU8>, pa: NonZeroU8, b: Option<NonZeroU16>, pb: NonZeroU16) -> u32 {
    (a.map(|v| v == pa).unwrap_or(false) as u32) | ((b.map(|v| v == pb).unwrap_or(false) as u32) << 1)
}

#[inline(never)]
fn wide_eq(opt: Option<NonZeroU128>, p: NonZeroU128, s: Option<NonZeroI32>, q: NonZeroI32) -> u32 {
    (matches!(opt, Some(v) if v == p) as u32) | ((matches!(s, Some(v) if v == q) as u32) << 1)
}

/// `p` is only built (and only nonzero) when `raw` is set.
#[inline(never)]
fn guarded_new_unchecked(raw: u32, h: u32) -> u32 {
    if raw != 0 {
        let p = unsafe { NonZeroU32::new_unchecked(h) };
        if raw == p.get() {
            return 1;
        }
    }
    0
}

/// As above, in a loop over a loop-invariant `h`: the construction may be
/// hoisted out of its guard, but `h` may be zero when the guard fails.
#[inline(never)]
fn looped_new_unchecked(raws: &[u32], h: u32) -> u32 {
    let mut n = 0u32;
    for &raw in raws {
        if let Some(opt) = NonZeroU32::new(raw) {
            let p = unsafe { NonZeroU32::new_unchecked(h) };
            if opt == p {
                n = n.wrapping_mul(3).wrapping_add(1);
                continue;
            }
        }
        n = n.wrapping_mul(5).wrapping_add(2);
    }
    n
}

#[inline(never)]
fn looped_handle(opts: &[Option<Handle>], h: u32) -> u32 {
    let mut n = 0u32;
    for &opt in opts {
        let hit = match opt {
            Some(o) => o == Handle(unsafe { NonZeroU32::new_unchecked(h) }),
            None => false,
        };
        n = n.wrapping_mul(7).wrapping_add(hit as u32 + 1);
    }
    n
}

#[inline(never)]
fn looped_ptr(opts: &[Option<NonNull<u8>>], raw: *mut u8) -> u32 {
    let mut n = 0u32;
    for &opt in opts {
        if let Some(q) = opt {
            if q == unsafe { NonNull::new_unchecked(raw) } {
                n += 3;
                continue;
            }
        }
        n += 1;
    }
    n
}

/// `p` is read as a `Handle` from `raw` only when the option is `Some`;
/// `raw` may hold zero when every option is `None`.
#[inline(never)]
fn looped_read(opts: &[Option<Handle>], raw: &u32) -> u32 {
    let mut n = 0u32;
    for &opt in opts {
        if let Some(o) = opt {
            let p = unsafe { *(raw as *const u32 as *const Handle) };
            if o == p {
                n = n.wrapping_mul(3).wrapping_add(1);
                continue;
            }
        }
        n = n.wrapping_mul(5).wrapping_add(2);
    }
    n
}

/// As above with a length the optimizer knows: the loop is unrolled, and
/// no cycle is left around the test.
#[inline(never)]
fn looped_read_array(opts: &[Option<Handle>; 4], raw: &u32) -> u32 {
    let mut n = 0u32;
    for &opt in opts {
        if let Some(o) = opt {
            let p = unsafe { *(raw as *const u32 as *const Handle) };
            if o == p {
                n = n.wrapping_mul(3).wrapping_add(1);
                continue;
            }
        }
        n = n.wrapping_mul(5).wrapping_add(2);
    }
    n
}

struct Out {
    tag: u32,
    a: u32,
    b: u32,
}

/// Same code as [`merged_b_ptr`], for a `p` that is never null: the two
/// share one body, which must keep the null test. On wasm32 the result is
/// returned in registers after that, and the test and the comparison, no
/// longer separated by a store, are simplified again.
#[cold]
fn merged_a_ref(x: *const u32, p: &u32) -> Out {
    let p = p as *const u32;
    let mut o = Out { tag: 0, a: 0, b: 0 };
    if !x.is_null() {
        o.tag = 1;
        if x == p {
            return o;
        }
    }
    o.tag = 2;
    o.a = 3;
    o.b = 5;
    o
}

#[cold]
fn merged_b_ptr(x: *const u32, p: *const u32) -> Out {
    let mut o = Out { tag: 0, a: 0, b: 0 };
    if !x.is_null() {
        o.tag = 1;
        if x == p {
            return o;
        }
    }
    o.tag = 2;
    o.a = 3;
    o.b = 5;
    o
}

static CELLS: [u64; 4] = [0, 7, 7, 9];

fn main() {
    let xs = [0u32, 1, 2, 77, 0x8000_0000, u32::MAX];
    let mut h = Hash::new("handle_eq_ne");
    for &a in &xs {
        for &b in &xs[1..] {
            let opt = NonZeroU32::new(bb(a)).map(Handle);
            let p = Handle(NonZeroU32::new(bb(b)).unwrap());
            h.add(handle_eq(bb(opt), bb(p)) as u128);
            h.add(handle_ne(bb(opt), bb(p)) as u128);
            h.add(handle_const(bb(opt)) as u128);
            h.add(handle_call(bb(opt), bb(p), bb(step as fn(u32) -> u32)) as u128);
            h.add(handle_match(bb(opt), bb(p), bb(step as fn(u32) -> u32)) as u128);
        }
    }
    drop(h);

    let mut h = Hash::new("none_first");
    for &a in &[0u64, 1, 6, u64::MAX] {
        for &b in &[1u64, 6, u64::MAX] {
            let opt = NonZeroU64::new(bb(a)).map(Wide);
            h.add(none_first(bb(opt), bb(Wide(NonZeroU64::new(b).unwrap()))) as u128);
        }
    }
    drop(h);

    let mut h = Hash::new("ref_ptr");
    for i in 0..4 {
        for j in 0..4 {
            let opt = if i == 0 { None } else { Some(&CELLS[i]) };
            h.add(ref_eq(bb(opt), bb(&CELLS[j])) as u128);
            let base = CELLS.as_ptr() as *mut u8;
            let q = if i == 0 { None } else { NonNull::new(base.wrapping_add(i)) };
            h.add(ptr_eq(bb(q), bb(NonNull::new(base.wrapping_add(j + 1)).unwrap())) as u128);
        }
    }
    drop(h);

    let mut h = Hash::new("widths");
    for v in inputs(0x5eed, 64) {
        for w in [1u128, v | 1, v.wrapping_add(1).max(1)] {
            let a = NonZeroU8::new(bb(v as u8));
            let b = NonZeroU16::new(bb(v as u16));
            h.add(small_eq(a, NonZeroU8::new(w as u8).unwrap_or(NonZeroU8::MIN), b, NonZeroU16::new(w as u16).unwrap_or(NonZeroU16::MIN)) as u128);
            let s = NonZeroI32::new(bb(v as i32));
            let q = NonZeroI32::new(w as i32).unwrap_or(NonZeroI32::new(-1).unwrap());
            h.add(wide_eq(NonZeroU128::new(bb(v)), NonZeroU128::new(w).unwrap(), s, q) as u128);
        }
    }
    drop(h);

    let mut h = Hash::new("unchecked_guarded");
    for &raw in &xs {
        for &hv in &xs {
            // `hv == 0` only reaches `new_unchecked` when `raw == 0` skips it.
            if hv == 0 && raw != 0 {
                continue;
            }
            h.add(guarded_new_unchecked(bb(raw), bb(hv)) as u128);
        }
    }
    drop(h);

    let mut h = Hash::new("unchecked_looped");
    let zeros = [0u32; 9];
    let mixed = [0u32, 5, 0, 5, 7, 0];
    h.add(looped_new_unchecked(bb(&zeros), bb(0)) as u128);
    h.add(looped_new_unchecked(bb(&zeros), bb(5)) as u128);
    h.add(looped_new_unchecked(bb(&mixed), bb(5)) as u128);
    h.add(looped_new_unchecked(bb(&mixed), bb(7)) as u128);
    let nones = [None::<Handle>; 6];
    let some = [None, Some(Handle(NonZeroU32::new(4).unwrap())), None, Some(Handle(NonZeroU32::new(9).unwrap()))];
    h.add(looped_handle(bb(&nones), bb(0)) as u128);
    h.add(looped_handle(bb(&some), bb(4)) as u128);
    h.add(looped_handle(bb(&some), bb(9)) as u128);
    h.add(looped_read(bb(&nones), bb(&0)) as u128);
    h.add(looped_read(bb(&some), bb(&4)) as u128);
    h.add(looped_read(bb(&some), bb(&5)) as u128);
    h.add(looped_read_array(bb(&[None; 4]), bb(&0)) as u128);
    h.add(looped_read_array(bb(&some), bb(&4)) as u128);
    let pnones = [None::<NonNull<u8>>; 5];
    h.add(looped_ptr(bb(&pnones), bb(std::ptr::null_mut())) as u128);
    let base = CELLS.as_ptr() as *mut u8;
    let ps = [None, NonNull::new(base), None, NonNull::new(base.wrapping_add(8))];
    h.add(looped_ptr(bb(&ps), bb(base)) as u128);
    drop(h);

    let mut h = Hash::new("merged");
    let (v, w) = (bb(7u32), bb(9u32));
    let null = std::ptr::null::<u32>();
    for x in [null, &v, &w] {
        let Out { tag, a, b } = merged_a_ref(bb(x), bb(&v));
        h.add((tag * 100 + a * 10 + b) as u128);
        for p in [null, &v] {
            let Out { tag, a, b } = merged_b_ptr(bb(x), bb(p));
            h.add((tag * 100 + a * 10 + b) as u128);
        }
    }
    drop(h);
}
