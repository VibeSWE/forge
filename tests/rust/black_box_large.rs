//! A second 64 KiB slot per call would overflow the 8 MiB stack (#1741).
use std::hint::black_box;

const K: usize = 64 * 1024;

fn deep(depth: u8) -> u64 {
    let frame = black_box([depth; K]);
    let here = u64::from(frame[usize::from(depth)]);
    if depth == 0 {
        here
    } else {
        here + deep(depth - 1)
    }
}

// Keep both arrays live across the call and measure the distance between them.
#[inline(never)]
fn measure(parent: Option<usize>) {
    let frame = black_box([7u8; K]);
    let addr = frame.as_ptr() as usize;
    if let Some(parent) = parent {
        let delta = addr.abs_diff(parent);
        assert!((K..K + 4096).contains(&delta), "frame size {delta}");
    } else {
        measure(Some(addr));
    }
    black_box(&frame);
}

fn main() {
    measure(None);
    let a = [1u8; K];
    let mut b = black_box(a);
    black_box(&mut b)[K - 1] = 9;
    b = black_box(b);
    assert_eq!(black_box(&a)[K - 1], 1);
    assert_eq!(b[K - 1], 9);

    let n = std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(|| deep(80))
        .unwrap()
        .join()
        .unwrap();
    println!("{n}");
}
