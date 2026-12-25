//! Compile and run with either Forge or LLVM; the test function is not
//! called unless the host advertises AVX2.

use std::arch::x86_64::*;
use std::hint::black_box;

macro_rules! gather {
    ($name:ident, $scale:literal) => {
        #[unsafe(no_mangle)]
        #[inline(never)]
        #[target_feature(enable = "avx2")]
        pub unsafe fn $name(base: *const i32, src: &[i32; 8], idx: &[i32; 8], mask: &[i32; 8]) -> [i32; 8] {
            unsafe {
                let s = _mm256_loadu_si256(src.as_ptr().cast());
                let i = _mm256_loadu_si256(idx.as_ptr().cast());
                let m = _mm256_loadu_si256(mask.as_ptr().cast());
                std::mem::transmute(_mm256_mask_i32gather_epi32::<$scale>(s, base, i, m))
            }
        }
    };
}

gather!(gather1, 1);
gather!(gather2, 2);
gather!(gather4, 4);
gather!(gather8, 8);

#[unsafe(no_mangle)]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe fn gather_twice(first: *const i32, second: *const i32, shared: &[i32; 8]) -> ([i32; 8], [i32; 8]) {
    unsafe {
        let v = _mm256_loadu_si256(shared.as_ptr().cast());
        let a = _mm256_mask_i32gather_epi32::<4>(v, first, v, v);
        let b = _mm256_mask_i32gather_epi32::<4>(v, second, v, v);
        (std::mem::transmute(a), std::mem::transmute(b))
    }
}

#[cfg(target_os = "linux")]
fn guard_page() {
    use std::ffi::c_void;
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
    unsafe {
        let page = getpagesize() as usize;
        let mapping = mmap(std::ptr::null_mut(), 3 * page, 3, 0x22, -1, 0);
        assert_ne!(mapping as usize, usize::MAX);
        assert_eq!(mprotect(mapping, page, 0), 0);
        assert_eq!(mprotect(mapping.byte_add(2 * page), page, 0), 0);
        let base = mapping.byte_add(page).cast::<i32>();
        let n = (page / 4) as i32;
        base.write(147);
        base.offset(n as isize - 1).write(211);
        let src = [5, 10, 15, 20, 25, 30, 35, 40];
        let idx = [-1, 0, n - 1, n, -2, n + 1, 0, n - 1];
        // Only the sign bit of each mask is significant.
        let mask = [1, -1, i32::MIN, 0, i32::MAX, 2, -7, 0];
        let got = gather4(base, black_box(&src), black_box(&idx), black_box(&mask));
        assert_eq!(got, [5, 147, 211, 20, 25, 30, 147, 40]);
        let got = gather4(mapping.cast(), &src, &[-1; 8], &[0; 8]);
        assert_eq!(got, src, "a wholly masked-off gather reads nothing");
        assert_eq!(munmap(mapping, 3 * page), 0);
    }
}

fn main() {
    if !is_x86_feature_detected!("avx2") {
        println!("no avx2");
        return;
    }
    let data: [u8; 1024] = std::array::from_fn(|i| (i * 101 + (i >> 4)) as u8);
    let base = unsafe { data.as_ptr().add(512).cast::<i32>() };
    for flags in 0..256 {
        let mask: [i32; 8] = std::array::from_fn(|i| if flags >> i & 1 != 0 { i32::MIN + i as i32 } else { i as i32 });
        let idx = [-13, -1, 0, 9, 7, 9, -3, 16];
        let src = [42, 754, -11, 17, 6, 91, -9, 1013];
        for (scale, gather) in [(1, gather1 as unsafe fn(_, _, _, _) -> _), (2, gather2), (4, gather4), (8, gather8)] {
            let expected = std::array::from_fn(|i| {
                if mask[i] < 0 {
                    unsafe { base.cast::<u8>().offset((scale * idx[i]) as isize).cast::<i32>().read_unaligned() }
                } else {
                    src[i]
                }
            });
            let actual = unsafe { gather(black_box(base), black_box(&src), black_box(&idx), black_box(&mask)) };
            assert_eq!(actual, expected, "flags={flags:#x}, scale={scale}");
        }
    }
    let lanes = [-13, -1, 0, 9, 7, 9, -3, 16];
    let other = unsafe { base.byte_add(128) };
    let (a, b) = unsafe { gather_twice(base, other, black_box(&lanes)) };
    let reference = |p: *const i32| {
        lanes.map(|i| if i < 0 { unsafe { p.offset(i as isize).read_unaligned() } } else { i })
    };
    assert_eq!((a, b), (reference(base), reference(other)));
    #[cfg(target_os = "linux")]
    guard_page();
    println!("gather checks passed");
}
