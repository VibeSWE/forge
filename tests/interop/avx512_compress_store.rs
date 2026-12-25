use std::arch::x86_64::{_mm512_cmpgt_epi32_mask, _mm512_loadu_si512, _mm512_mask_compressstoreu_epi32, _mm512_setzero_si512};
use std::ffi::{c_int, c_long, c_void};
use std::hint::black_box;

unsafe extern "C" {
    fn sysconf(name: c_int) -> c_long;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

#[unsafe(no_mangle)]
#[inline(never)]
#[target_feature(enable = "avx512f")]
pub unsafe fn compress_block(dst: *mut i32, src: *const i32, k: u16) {
    unsafe { _mm512_mask_compressstoreu_epi32(dst.cast(), k, _mm512_loadu_si512(src.cast())) };
}

#[unsafe(no_mangle)]
#[inline(never)]
#[target_feature(enable = "avx512f")]
pub unsafe fn compress_positive(dst: *mut i32, src: *const i32) -> u32 {
    unsafe {
        let v = _mm512_loadu_si512(src.cast());
        let k = _mm512_cmpgt_epi32_mask(v, _mm512_setzero_si512());
        _mm512_mask_compressstoreu_epi32(dst.cast(), k, v);
        k.count_ones()
    }
}

fn main() {
    unsafe {
        let page = sysconf(30) as usize; // Linux _SC_PAGESIZE.
        assert!(page >= 4096);
        let map = mmap(std::ptr::null_mut(), 2 * page, 3, 0x22, -1, 0);
        assert_ne!(map as isize, -1);
        let boundary = map.cast::<u8>().add(page);
        assert_eq!(mprotect(boundary.cast(), page, 0), 0);
        let src: [i32; 16] = std::array::from_fn(|i| 37 * i as i32 - 93);
        let mut positives = [0i32; 16];
        assert_eq!(compress_positive(positives.as_mut_ptr(), src.as_ptr()), 13);
        assert_eq!(&positives[..13], &src[3..]);
        for k in 0..=u16::MAX {
            let n = k.count_ones() as usize;
            let dst = boundary.cast::<i32>().sub(n);
            *dst.sub(1) = 88888;
            compress_block(black_box(dst), black_box(src.as_ptr()), black_box(k));
            assert_eq!(*dst.sub(1), 88888);
            let mut j = 0;
            for (i, v) in src.iter().enumerate() {
                if k & (1 << i) != 0 {
                    assert_eq!(*dst.add(j), *v);
                    j += 1;
                }
            }
            assert_eq!(j, n);
        }
        assert_eq!(munmap(map, 2 * page), 0);
    }
}
