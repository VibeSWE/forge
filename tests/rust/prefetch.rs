#![feature(link_llvm_intrinsics, core_intrinsics, hint_prefetch)]
#![allow(internal_features)]
use std::hint::{self, Locality, black_box};
unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.prefetch.p0"]
    fn prefetch(p: *const u8, write: i32, locality: i32, cache: i32);
}
#[inline(never)]
unsafe fn hints(p: *const u8) {
    macro_rules! all { ($w:expr,$c:expr) => {
        prefetch(p,$w,0,$c); prefetch(p,$w,1,$c);
        prefetch(p,$w,2,$c); prefetch(p,$w,3,$c);
    }; }
    all!(0,0); all!(0,1); all!(1,1);
    macro_rules! core_all { ($f:ident) => {
        core::intrinsics::$f::<u8, 0>(p);
        core::intrinsics::$f::<u8, 1>(p);
        core::intrinsics::$f::<u8, 2>(p);
        core::intrinsics::$f::<u8, 3>(p);
    }; }
    core_all!(prefetch_read_data);
    core_all!(prefetch_write_data);
    core_all!(prefetch_read_instruction);
    core_all!(prefetch_write_instruction);
    for loc in [Locality::L3, Locality::L2, Locality::L1] {
        hint::prefetch_read(p, loc);
        hint::prefetch_read_non_temporal(p, loc);
        hint::prefetch_write(p.cast_mut(), loc);
        hint::prefetch_write_non_temporal(p, loc);
        hint::prefetch_read_instruction(p, loc);
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::_mm_prefetch;
        _mm_prefetch::<0>(p.cast()); _mm_prefetch::<1>(p.cast());
        _mm_prefetch::<2>(p.cast()); _mm_prefetch::<3>(p.cast());
        _mm_prefetch::<4>(p.cast()); _mm_prefetch::<5>(p.cast());
        _mm_prefetch::<6>(p.cast()); _mm_prefetch::<7>(p.cast());
    }
}
#[inline(never)]
fn address(calls: &mut usize, p: *const u8) -> *const u8 { *calls += 1; black_box(p) }
fn main() {
    let data = [17u8; 128];
    let mut calls = 0;
    for p in [std::ptr::null(), 1usize as *const u8, usize::MAX as *const u8, data.as_ptr(), unsafe { data.as_ptr().add(63) }] {
        unsafe { hints(address(&mut calls, p)) };
    }
    assert_eq!(calls, 5);
    assert_eq!(data.iter().copied().map(u64::from).sum::<u64>(), 2176);
    println!("prefetch {calls} 2176");
}
