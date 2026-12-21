// Masked loads and stores of vectors whose lanes do not fill the register: a
// `#[repr(simd)]` struct of three lanes is 16 bytes, and its fourth lane is
// padding, in the vector and in the mask. The masks here set that padding, so
// a four-lane masked move writes past the slice or reads the guard page.
// tests/run_x86_masked.sh compares the output with LLVM's, and checks the
// AVX-512 forms (`evex_*`) in the disassembly.
#![feature(repr_simd, core_intrinsics)]
#![allow(dead_code, internal_features, clippy::missing_safety_doc)]

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::hint::black_box;
    use std::intrinsics::simd::{SimdAlign, simd_masked_load, simd_masked_store};

    #[repr(simd)]
    #[derive(Copy)]
    pub struct V3<T>([T; 3]);

    // A derived `Clone` would project into the generic vector (MCP 838).
    impl<T: Copy> Clone for V3<T> {
        fn clone(&self) -> Self {
            *self
        }
    }

    /// A 16- or 32-byte buffer with the alignment of the vector it stands for.
    #[repr(C, align(32))]
    struct Raw<T, const N: usize>([T; N]);

    macro_rules! moves {
        ($($load:ident $store:ident $elem:ty, $mask:ty, $feat:literal;)*) => { $(
            #[unsafe(no_mangle)]
            #[target_feature(enable = $feat)]
            #[inline(never)]
            pub unsafe fn $load(m: &V3<$mask>, p: *const $elem, d: &V3<$elem>, out: &mut V3<$elem>) {
                unsafe { *out = simd_masked_load::<_, _, _, { SimdAlign::Element }>(*m, p, *d) }
            }
            #[unsafe(no_mangle)]
            #[target_feature(enable = $feat)]
            #[inline(never)]
            pub unsafe fn $store(m: &V3<$mask>, p: *mut $elem, v: &V3<$elem>) {
                unsafe { simd_masked_store::<_, _, _, { SimdAlign::Element }>(*m, p, *v) }
            }
        )* };
    }
    moves! {
        vex_load_i32 vex_store_i32 i32, i32, "avx2";
        vex_load_f32 vex_store_f32 f32, i32, "avx2";
        vex_load_i64 vex_store_i64 i64, i64, "avx2";
        vex_load_f64 vex_store_f64 f64, i64, "avx2";
        // Compiled and disassembled, never called.
        evex_load_i32 evex_store_i32 i32, i32, "avx512f,avx512vl,avx512bw,avx512dq";
        evex_load_f64 evex_store_f64 f64, i64, "avx512f,avx512vl,avx512bw,avx512dq";
    }

    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }
    const MAP_PRIVATE_ANON: i32 = if cfg!(target_os = "macos") { 0x1002 } else { 0x22 };
    const PAGE: usize = 16384;

    macro_rules! check {
        ($name:literal, $load:ident, $store:ident, $elem:ty, $mask:ty) => {
            for set in 0..8u32 {
                // Lane 3, the padding, is always set.
                let mask = black_box(Raw::<$mask, 4>(std::array::from_fn(|i| if i == 3 || set >> i & 1 == 1 { -1 } else { 0 })));
                let vals = black_box(Raw::<$elem, 4>([1 as $elem, 2 as $elem, 3 as $elem, 99 as $elem]));
                let mut page = unsafe { mmap(std::ptr::null_mut(), 2 * PAGE, 3, MAP_PRIVATE_ANON, -1, 0) };
                assert!(!page.is_null() && page as isize != -1);
                assert_eq!(unsafe { mprotect(page.add(PAGE), PAGE, 0) }, 0);
                // Three lanes that end where the guard page starts.
                let p = unsafe { page.add(PAGE - 3 * size_of::<$elem>()) }.cast::<$elem>();
                for i in 0..3 {
                    unsafe { p.add(i).write((i + 10) as $elem) };
                }
                let mut out = Raw::<$elem, 4>([7 as $elem; 4]);
                unsafe {
                    $load(&*(&raw const mask).cast(), black_box(p), &*(&raw const vals).cast(), &mut *(&raw mut out).cast());
                    $store(&*(&raw const mask).cast(), black_box(p), &*(&raw const vals).cast());
                }
                let kept: Vec<$elem> = (0..3).map(|i| unsafe { p.add(i).read() }).collect();
                // The same store into a longer slice: element 3 stays 7.
                let mut long = [7 as $elem; 4];
                unsafe { $store(&*(&raw const mask).cast(), black_box(long.as_mut_ptr()), &*(&raw const vals).cast()) };
                assert_eq!(long[3], 7 as $elem, "{} wrote past its three lanes, mask {set:#05b}", $name);
                println!("{} {set:#05b}: load {:?} store {kept:?} {long:?}", $name, &out.0[..3]);
                assert_eq!(unsafe { munmap(page, 2 * PAGE) }, 0);
                page = std::ptr::null_mut();
                black_box(page);
            }
        };
    }

    pub fn run() {
        if !is_x86_feature_detected!("avx2") {
            println!("skipped: no AVX2");
            return;
        }
        check!("i32x3", vex_load_i32, vex_store_i32, i32, i32);
        check!("f32x3", vex_load_f32, vex_store_f32, f32, i32);
        check!("i64x3", vex_load_i64, vex_store_i64, i64, i64);
        check!("f64x3", vex_load_f64, vex_store_f64, f64, i64);
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
