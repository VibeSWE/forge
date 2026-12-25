// Deliberately no function-level target_feature: -Ctarget-feature is
// sufficient for the stdarch wrapper to inline into this caller.
#![no_std]

use core::arch::x86_64::*;
use core::mem::transmute;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn forge_test_bf16_dot(acc: *const f32, a: *const u16, b: *const u16, out: *mut f32) {
    unsafe {
        let c = _mm512_loadu_ps(acc);
        let x: __m512bh = transmute(_mm512_loadu_si512(a.cast()));
        let y: __m512bh = transmute(_mm512_loadu_si512(b.cast()));
        _mm512_storeu_ps(out, _mm512_dpbf16_ps(c, x, y));
    }
}
