# x86-64 CPU features and run-time detection

Forge compiles the code behind `is_x86_feature_detected!`, and the `cpuid`
instruction that `std_detect`, `memchr`, `portable-atomic` and the like read.
It reports a CPU feature only when it lowers every intrinsic and instruction
that the feature gates: natively, with an exact model, or as a compile-time
error, never as a run-time `abort()`. It masks every other feature, the way a
hypervisor does: Forge's `cpuid` clears the bit, and `is_x86_feature_detected!`
returns false, so dispatching code takes its fallback path.

Both views come from one table, `X86_KEPT` in
`crates/rustc_codegen_forge/src/simd.rs`. The unit tests check that the raw
`cpuid` bits and `std_detect` agree for every feature, every
`FORGE_X86_EXPOSE` setting and every OS-saved state (`x86_cpuid_tests`,
`x86_cpuid_gate_tests`).

## Exposed by default

| Features | `FORGE_X86_EXPOSE` group | OS state check |
|---|---|---|
| SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, PCLMULQDQ, AES, SHA, BMI1, BMI2, LZCNT (and the leaf 1 `edx` baseline) | always | none |
| AVX, XSAVE, XSAVEOPT, XSAVEC, XSAVES, VPCLMULQDQ, F16C | `avx` | AVX: `std_detect` checks the OS saves the `ymm` state |
| AVX2 | `avx2` | as AVX |
| FMA | `fma` | as AVX |
| CMPXCHG16B, MOVBE, RDRAND, RDSEED, ADX, ERMSB, GFNI | `ext` | none |
| VAES, AVX-VNNI | `ext` with `avx2` | AVX-VNNI: as AVX |
| AVX-512 F, DQ, IFMA, BW, VL | `avx512` | OSXSAVE, then `XCR0 & 0xE6 == 0xE6` (opmask and `zmm` state), in `cpuid` and in `std_detect` |

The raw `cpuid` bits do not depend on `XCR0` except for the AVX-512 group,
like the hardware's. F16C, GFNI and VAES come from their `cpuid` bit alone,
as `std_detect` reports them.

### The extensions and F16C

| Feature | What Forge lowers |
|---|---|
| CMPXCHG16B | `core::arch::x86_64::cmpxchg16b`: a `lock cmpxchg16b` helper, with no `libatomic` call, at `-O0` too. Inline assembly is passed to the assembler as written. |
| MOVBE | No intrinsic. Inline `movbe` is passed to the assembler as written. |
| RDRAND, RDSEED | `_rdrand{16,32,64}_step` and `_rdseed{16,32,64}_step`: the instructions. |
| ADX | `_addcarryx_u{32,64}`. |
| ERMSB | No instruction of its own; it makes `rep movsb` fast. |
| F16C | `_mm{,256}_cvtph_ps` and half-to-`f32` SIMD casts with `vcvtph2ps`; `_mm{,256}_cvtps_ph` and `f32`-to-half casts with `vcvtps2ph`, all in line. Without the feature, half-to-`f32` casts use an exact model that quiets a signaling NaN as `vcvtph2ps` does. |
| GFNI | `gf2p8mul`, `gf2p8affine` and `gf2p8affineinv`, exact, at 128 and 256 bits. The 512-bit and masked forms need AVX-512 F, BW or VL as well. |
| VAES | `_mm256_aes{enc,enclast,dec,declast}_epi128` and the 512-bit forms: AES-NI on each 128-bit lane. |
| AVX-VNNI | `_mm{,256}_dpbusd_avx_epi32` natively with VEX `vpdpbusd`; `_mm{,256}_dp{busds,wssd,wssds}_avx_epi32`, exact. |

`tests/run_x86_cpu_extensions.sh` runs each of these that the CPU has and
compares the results of LLVM's and Forge's builds at `-O0` to `-O3`.
`tests/rust/x86_cmpxchg16b.rs` calls `core::arch::x86_64::cmpxchg16b`.

Before #1158, F16C was in the AVX-512 group. `std_detect` reported it on any
CPU with the bit, but the raw `cpuid` bit was cleared where the OS saved no
AVX-512 state, so the two disagreed. F16C now follows AVX.

## Still masked

| Features | Why |
|---|---|
| AVX512CD, VBMI, VBMI2, BITALG, FP16, VP2INTERSECT | Intrinsics not lowered: 6, 9, 24, 3, 164 and 6 `llvm.x86.*` link names. With AVX512CD masked, `x86-64-v4` code is not selected at run time. |
| AVX512-VNNI, AVX512-BF16, AVX512-VPOPCNTDQ | Outside the AVX-512 group. VNNI and BF16 have exact models, but they are not yet checked against hardware next to the group. |
| AVX-VNNI-INT8, AVX-VNNI-INT16, AVX-IFMA, AVX-NE-CONVERT, SHA512, SM3, SM4 | Emulated and checked against scalar models (`--emulated` runs), but not yet against a CPU that has them. |
| SSE4A | AMD only; `extrq` and `insertq` leave part of their result undefined. |
| TBM, XOP, RTM, CLFLUSHOPT, MOVDIRI, MOVDIR64B, MOVRS, KL, WIDEKL, AMX, APX, AVX10 | Not lowered. |

## `FORGE_X86_EXPOSE`

Unset, Forge exposes everything in the first table. Set, it exposes the
always group plus the groups the comma-separated list names:

| Token | Exposes |
|---|---|
| `avx` | AVX, XSAVE, XSAVEOPT, XSAVEC, XSAVES, VPCLMULQDQ, F16C |
| `avx2` | AVX2, and `avx` |
| `fma` | FMA, and `avx` |
| `avx512` | AVX-512 F, DQ, IFMA, BW and VL, and `avx`, `avx2`, `fma` |
| `ext` | CMPXCHG16B, MOVBE, RDRAND, RDSEED, ADX, ERMSB, GFNI; VAES and AVX-VNNI when `avx2` is exposed too |
| `none`, or any other value | nothing beyond the always group |

- `FORGE_X86_EXPOSE=avx,avx2,fma,ext` masks the AVX-512 group.
  Before #1158 the rollback was `avx,avx2,fma`; that value now masks the
  extensions too.
- `FORGE_X86_EXPOSE=avx,avx2,fma,avx512` masks the extensions.
- `FORGE_X86_EXPOSE=none` keeps the always group only.

The backend reads the variable when it compiles a crate. `forge` keys its
store on every `FORGE_*` variable, so another value rebuilds. Plain `cargo`
with `-Zcodegen-backend` does not track it: run `cargo clean` before you build
with another value.

`tests/run_x86_cpuid_crypto.sh` checks both rollbacks, and
`tests/run_x86_cpu_extensions.sh` checks the extensions one.
