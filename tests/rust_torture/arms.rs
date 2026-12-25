// Match arms that do the same thing: arms that load memory whose value is
// used past the arm (a restart that reloads, the other edge must not), arms
// of an enum that compute the same payload, and two-way enum matches.

use std::hint::black_box as bb;
include!("common.rs");

#[inline(never)]
fn restart(p: &mut u64, restart_at: u64, stop: u64) -> u64 {
    'outer: loop {
        let first = *p;
        let mut cur = first;
        loop {
            let old = *p;
            *p = old.wrapping_mul(3);
            if old >= stop {
                return first.wrapping_mul(1000).wrapping_add(cur);
            }
            if old == restart_at {
                continue 'outer;
            }
            cur = *p;
        }
    }
}

#[inline(never)]
fn restart_xor(p: &mut [u64; 2], restart_at: u64, stop: u64) -> u64 {
    let mut n = 0;
    'outer: loop {
        let first = p[0];
        loop {
            n += 1;
            let old = p[1];
            p[1] = old ^ (old << 1) ^ first;
            if old > stop || n > 200 {
                return first ^ old.rotate_left(17) ^ n;
            }
            if old % 7 == restart_at % 7 {
                p[0] = p[0].wrapping_add(old);
                continue 'outer;
            }
            let _ = p[0];
        }
    }
}

#[derive(Clone, Copy)]
enum Data {
    A(&'static u64),
    B(&'static u64),
    C(&'static u64),
    D(u32),
    E,
}

#[inline(never)]
fn upcast(d: Data) -> Option<&'static u64> {
    match d {
        Data::A(r) | Data::B(r) | Data::C(r) => Some(r),
        _ => None,
    }
}

#[inline(never)]
fn two_way(d: Data) -> u64 {
    match d {
        Data::B(_) | Data::C(_) | Data::D(_) => 7,
        Data::A(_) | Data::E => 9,
    }
}

static CELLS: [u64; 3] = [11, 22, 33];

fn main() {
    let mut h = Hash::new("restart");
    for start in 1..6u64 {
        for at in 0..30u64 {
            for stop in [1u64, 9, 27, 100, 5000] {
                let mut p = start;
                let r = restart(bb(&mut p), bb(at), bb(stop));
                h.add(r as u128 ^ (p as u128) << 64);
            }
        }
    }
    drop(h);
    let mut h = Hash::new("restart_xor");
    let mut rng = Rng::new(5);
    for _ in 0..400 {
        let mut p = [rng.next() >> 40, rng.next() >> 50];
        let r = restart_xor(bb(&mut p), bb(rng.next()), bb(rng.next() >> 20));
        h.add(r as u128 ^ (p[0] as u128) << 64 ^ (p[1] as u128) << 96);
    }
    drop(h);
    let mut h = Hash::new("upcast");
    for k in 0..15u32 {
        let c = &CELLS[(k % 3) as usize];
        let d = match k % 5 {
            0 => Data::A(c),
            1 => Data::B(c),
            2 => Data::C(c),
            3 => Data::D(k),
            _ => Data::E,
        };
        h.add(upcast(bb(d)).map_or(0, |r| *r as u128));
        h.add(two_way(bb(d)) as u128);
    }
    drop(h);
}
