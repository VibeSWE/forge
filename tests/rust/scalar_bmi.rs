#![no_std]

// The exact ordinary-Rust pattern from #1673, including the full-width case.
#[unsafe(no_mangle)]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
pub unsafe extern "C" fn bit_ops(x: u64, y: u64, s: u32, n: u32) -> u64 {
    let l = x << (s & 63);
    let r = y >> (n & 63);
    let a = (!x) & y;
    let m = if n < 64 { x & ((1u64 << n) - 1) } else { x };
    l ^ r ^ a ^ m ^ u64::from(l.leading_zeros()) ^ u64::from(r.trailing_zeros())
}

macro_rules! probes {
    ($name:ident, $t:ty, $s:ty, $($attrs:meta),*) => {
        #[unsafe(no_mangle)]
        $(#[$attrs])*
        pub unsafe extern "C" fn $name(x: $t, y: $t, n: u32, out: *mut $t) {
            let values = [
                x.wrapping_shl(n),
                x.wrapping_shr(n),
                (x as $s).wrapping_shr(n) as $t,
                !x & y,
                x & x.wrapping_neg(),
                x & x.wrapping_sub(1),
                x & (1 as $t).wrapping_shl(n).wrapping_sub(1),
                x.leading_zeros() as $t,
                x.trailing_zeros() as $t,
                x.count_ones() as $t,
                x.rotate_right(13),
            ];
            unsafe { core::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len()) };
        }
    };
}
probes!(enabled64, u64, i64, target_feature(enable = "bmi1,bmi2,lzcnt"));
probes!(enabled32, u32, i32, target_feature(enable = "bmi1,bmi2,lzcnt"));
probes!(enabled16, u16, i16, target_feature(enable = "bmi1,bmi2,lzcnt"));
probes!(enabled8, u8, i8, target_feature(enable = "bmi1,bmi2,lzcnt"));
probes!(disabled64, u64, i64,);
probes!(disabled32, u32, i32,);
probes!(disabled16, u16, i16,);
probes!(disabled8, u8, i8,);
