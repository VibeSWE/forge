//! # forge-aarch64
//!
//! The AArch64 backend of Forge (Apple arm64 / DarwinPCS first; AAPCS64
//! ELF targets share almost everything).
//!
//! Pipeline per function: (i128 legalization) -> instruction selection
//! ([`lower`]) -> register allocation (`forge_codegen::regalloc`) -> frame
//! layout and encoding ([`emit`]). See `README.md` for the invariants.

/// Shared registry of `__forge_a64_*` backend pseudo-op intrinsics and the
/// `__forge_a64_asm_` inline-assembly prefix.
///
/// Calls to imported functions with this prefix are single aarch64
/// instructions the backend emits in place of the call: CRC32 and crypto
/// extensions, raw encodings, vector load/stores, and inline assembly.
pub use forge_ir::a64_intrinsic::{A64_ASM_PREFIX, A64_INTRINSIC_PREFIX};

/// `FORGE_NO_NARROW_PEEPHOLE=1` turns off the narrow-operation cleanups:
/// the bit-width tracking that drops redundant `uxtb` / `uxth`
/// (`lower::Lower::known_width`), the merging of adjacent zero stores and
/// the `and` + `cbz` / `cbnz` to `tbz` / `tbnz` fold.
pub(crate) fn narrow_peephole() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_NO_NARROW_PEEPHOLE").is_ok_and(|v| v != "0"))
}

pub mod abi;
pub mod emit;
pub mod encode;
pub mod inst;
pub mod lower;
pub mod regs;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, RegEnv, TargetIsa, Triple};
use forge_codegen::regalloc::RaOptions;
use forge_ir::{Function, ModuleDecls};

/// Per-function AArch64 ISA feature set resolved from the target baseline,
/// declaration `target_features`, and explicit environment overrides.
///
/// The list on a declaration is not assumed to be closed under implication:
/// architecture tiers (`v8.1a`..`v9.5a`) and implying extensions (`lse128`,
/// `fhm`, `sve`, `sve2`) enable the features they imply. Explicit negative
/// entries (`-lse`, `-crc`, `-dotprod`, `-fp16`) always override both the
/// target default and positive entries for fail-safe codegen.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Aarch64Features {
    /// ARMv8.1 Large System Extensions (`ldadd*`, `cas*`, `swp*`).
    pub lse: bool,
    /// Hardware CRC32 instructions (`crc32*`, `crc32c*`).
    pub crc: bool,
    /// ARMv8.2 DotProd instructions (`udot`, `sdot`).
    pub dotprod: bool,
    /// ARMv8.2 half-precision floating-point (`fp16` / `FEAT_FP16`).
    pub fp16: bool,
}

impl Aarch64Features {
    /// Baseline features for a target: Apple Silicon guarantees ARMv8.4+
    /// (`lse`, `crc`, `dotprod`, `fp16`); Linux, Windows, and iOS/tvOS/watchOS
    /// device targets default to the ARMv8.0 baseline (`false`).
    #[inline]
    pub const fn baseline(apple_silicon: bool) -> Self {
        Self {
            lse: apple_silicon,
            crc: apple_silicon,
            dotprod: apple_silicon,
            fp16: apple_silicon,
        }
    }

    /// Resolves effective features starting from `base` with `names` from a
    /// function's `target_features` declaration.
    ///
    /// Order-independent: `TargetFeatures` is stored as a sorted set, so
    /// explicit negative tokens (`-lse`, `-crc`, `-dotprod`, `-fp16`) always
    /// take precedence over `base` and positive tokens to keep codegen
    /// fail-safe.
    pub fn from_names<'a>(base: Self, names: impl IntoIterator<Item = &'a str>) -> Self {
        let mut enabled = Self::default();
        let mut disabled = Self::default();
        for raw in names {
            if let Some(neg) = raw.strip_prefix('-') {
                match neg {
                    "lse" => disabled.lse = true,
                    "crc" => disabled.crc = true,
                    "dotprod" => disabled.dotprod = true,
                    "fp16" => disabled.fp16 = true,
                    _ => {}
                }
            } else {
                let pos = raw.strip_prefix('+').unwrap_or(raw);
                match pos {
                    "lse" | "lse128" => enabled.lse = true,
                    "crc" => enabled.crc = true,
                    "dotprod" => enabled.dotprod = true,
                    "fp16" | "fhm" | "sve" | "sve2" => enabled.fp16 = true,
                    // ARMv8.1-A .. ARMv8.3-A mandate FEAT_LSE and FEAT_CRC32.
                    "v8.1a" | "v8.2a" | "v8.3a" => {
                        enabled.lse = true;
                        enabled.crc = true;
                    }
                    // ARMv8.4-A+ and ARMv9-A+ mandate FEAT_LSE, FEAT_CRC32, and FEAT_DotProd.
                    "v8.4a" | "v8.5a" | "v8.6a" | "v8.7a" | "v8.8a" | "v8.9a" | "v9a" | "v9.1a"
                    | "v9.2a" | "v9.3a" | "v9.4a" | "v9.5a" => {
                        enabled.lse = true;
                        enabled.crc = true;
                        enabled.dotprod = true;
                    }
                    _ => {}
                }
            }
        }
        Self {
            lse: (base.lse || enabled.lse) && !disabled.lse,
            crc: (base.crc || enabled.crc) && !disabled.crc,
            dotprod: (base.dotprod || enabled.dotprod) && !disabled.dotprod,
            fp16: (base.fp16 || enabled.fp16) && !disabled.fp16,
        }
    }
}

/// The AArch64 ISA.
pub struct Aarch64Isa {
    triple: Triple,
    env: RegEnv,
    platform: abi::Platform,
    /// Targets guaranteed to run on 16 KiB-page Apple Silicon hardware
    /// (macOS, Catalyst, simulators, visionOS), excluding Armv8.0 iOS/tvOS
    /// device targets that may have 4 KiB pages.
    apple_silicon: bool,
    /// LSE atomics (ARMv8.1): enabled by default on Apple Silicon targets;
    /// other targets default to ARMv8.0. `FORGE_AARCH64_LSE=0/1` overrides.
    lse: bool,
    lse_override: Option<bool>,
    /// Hardware CRC32: enabled by default on Apple Silicon targets;
    /// other targets default to ARMv8.0. `FORGE_AARCH64_CRC=0/1` overrides.
    crc: bool,
    crc_override: Option<bool>,
    /// Dot product instructions (Armv8.2 DotProd, in every Apple Silicon
    /// core): on by default on Apple Silicon (Macs, simulators, visionOS).
    /// `FORGE_AARCH64_DOTPROD=0/1` overrides.
    dotprod: bool,
    dotprod_override: Option<bool>,
    fp16: bool,
    fp16_override: Option<bool>,
    /// x18 is free for the program: Linux, but not Android (shadow call
    /// stack); Darwin and Windows reserve it.
    x18: bool,
    ra_options: RaOptions,
}

#[derive(Default)]
struct Scratch {
    lower: lower::LowerCtx,
    emit: emit::EmitCtx,
}

fn env_override(name: &str) -> Option<bool> {
    std::env::var(name).ok().map(|v| v != "0")
}

impl Aarch64Isa {
    pub fn new(triple: Triple) -> Self {
        use forge_codegen::ApplePlatform::*;
        let platform = match triple.os {
            forge_codegen::OperatingSystem::Darwin => abi::Platform::Darwin,
            forge_codegen::OperatingSystem::Windows => abi::Platform::Windows,
            _ => abi::Platform::Linux,
        };
        let apple_silicon = matches!(triple.apple_platform, Some(MacOS | MacCatalyst | IOSSimulator | TvOSSimulator | WatchOSSimulator | VisionOS | VisionOSSimulator));
        // iOS, tvOS and watchOS device targets have an Armv8.0 baseline.
        // Apple Silicon Macs (including simulators) and Vision Pro have ARMv8.4+.
        let lse_override = env_override("FORGE_AARCH64_LSE");
        let crc_override = env_override("FORGE_AARCH64_CRC");
        let dotprod_override = env_override("FORGE_AARCH64_DOTPROD");
        let fp16_override = env_override("FORGE_AARCH64_FP16");
        let x18 = triple.os == forge_codegen::OperatingSystem::Linux && !triple.text.contains("android");
        Aarch64Isa {
            triple,
            env: regs::reg_env(x18),
            platform,
            apple_silicon,
            lse: lse_override.unwrap_or(apple_silicon),
            lse_override,
            crc: crc_override.unwrap_or(apple_silicon),
            crc_override,
            dotprod: dotprod_override.unwrap_or(apple_silicon),
            dotprod_override,
            fp16: fp16_override.unwrap_or(apple_silicon),
            fp16_override,
            x18,
            ra_options: RaOptions::default(),
        }
    }

    /// Overrides LSE atomics for all functions compiled by this ISA, taking
    /// precedence over both target defaults and per-function `target_features`.
    pub fn with_lse(mut self, enabled: bool) -> Self {
        self.lse = enabled;
        self.lse_override = Some(enabled);
        self
    }

    /// Overrides hardware CRC32 selection for all functions compiled by this ISA.
    pub fn with_crc(mut self, enabled: bool) -> Self {
        self.crc = enabled;
        self.crc_override = Some(enabled);
        self
    }

    /// Overrides DotProd (`udot`/`sdot`) selection for all functions compiled by this ISA.
    pub fn with_dotprod(mut self, enabled: bool) -> Self {
        self.dotprod = enabled;
        self.dotprod_override = Some(enabled);
        self
    }

    /// Overrides FP16 selection for all functions compiled by this ISA.
    pub fn with_fp16(mut self, enabled: bool) -> Self {
        self.fp16 = enabled;
        self.fp16_override = Some(enabled);
        self
    }

    /// Resolves effective AArch64 ISA features for `func` in `decls`.
    ///
    /// Precedence: explicit env/builder override (`Some(b)`) > explicit negative
    /// per-function feature (`-feat`) > per-function positive feature (`+feat`
    /// or `feat`, or `func.aarch64_fp16` for FP16) > target baseline.
    pub fn features_of(&self, decls: &ModuleDecls, func: &Function) -> Aarch64Features {
        let base = Aarch64Features::baseline(self.apple_silicon);
        let names = decls
            .func_by_name(&func.name)
            .map(|id| decls.func(id).target_features())
            .unwrap_or(&[]);
        let resolved = Aarch64Features::from_names(base, names.iter().map(String::as_str));
        let fp16_decl = match func.aarch64_fp16 {
            Some(b) => b && !names.iter().any(|n| n == "-fp16"),
            None => resolved.fp16,
        };
        Aarch64Features {
            lse: self.lse_override.unwrap_or(resolved.lse),
            crc: self.crc_override.unwrap_or(resolved.crc),
            dotprod: self.dotprod_override.unwrap_or(resolved.dotprod),
            fp16: self.fp16_override.unwrap_or(fp16_decl),
        }
    }

    /// The register allocator's opt-in choices.
    pub fn with_ra_options(mut self, options: RaOptions) -> Self {
        self.ra_options = options;
        self
    }
}

impl TargetIsa for Aarch64Isa {
    fn name(&self) -> &'static str {
        "aarch64"
    }
    fn triple(&self) -> &Triple {
        &self.triple
    }
    fn cache_features(&self) -> Option<u64> {
        // Per-function `decl.target_features` and `func.aarch64_fp16` are hashed
        // directly by `forge_ir::body_cache::FunctionCache`. Encode both the
        // baseline flags and whether each env/builder override is active so
        // `(override = None, base = false)` never collides with
        // `(override = Some(false))` on functions carrying `+lse`/`+crc`/`+dotprod`.
        Some(
            u64::from(self.lse)
                | (u64::from(self.crc) << 1)
                | (u64::from(self.x18) << 2)
                | (u64::from(self.fp16) << 3)
                | (u64::from(self.dotprod) << 4)
                | (u64::from(self.lse_override.is_some()) << 5)
                | (u64::from(self.crc_override.is_some()) << 6)
                | (u64::from(self.fp16_override.is_some()) << 7)
                | (u64::from(self.dotprod_override.is_some()) << 8)
                | (u64::from(self.apple_silicon) << 9)
                | (1u64 << 10)
                | (self.ra_options.cache_bits() << 11),
        )
    }
    fn dot_product(&self) -> bool {
        self.dotprod
    }
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        if func.uses_v256() {
            return Err(CodegenError::Unsupported(format!(
                "{}: 256-bit vectors (v256) are not supported on aarch64",
                func.name
            )));
        }
        if func.uses_v512() {
            return Err(CodegenError::Unsupported(format!(
                "{}: 512-bit vectors (v512) are not supported on aarch64",
                func.name
            )));
        }
        let features = self.features_of(decls, func);
        // Unwind edges in the form the lowering expects (already the case
        // for modules compiled through `forge::compile_module`).
        let split = forge_ir::unwind::needs_unwind_split(func).then(|| {
            let mut f = func.clone();
            forge_ir::unwind::split_unwind_edges(&mut f);
            f
        });
        let func = split.as_ref().unwrap_or(func);
        let legal = forge_codegen::legalize::legalize_i128(func, decls, &mut ctx.legalize)?;
        let func = legal.as_ref().unwrap_or(func);
        // Stack protector: the canary checks are ordinary IR from here on;
        // the guard load and the canary's place in the frame are ours.
        let fail = if self.platform == abi::Platform::Windows {
            forge_codegen::stack_protect::FailHandler::SecurityCheckCookie
        } else {
            forge_codegen::stack_protect::FailHandler::StackChkFail
        };
        let protected = forge_codegen::stack_protect::protect(func, fail);
        let canary_slot = protected.as_ref().map(|(_, slot)| slot.0);
        let func = protected.as_ref().map_or(func, |(f, _)| f);
        let mut s = ctx.take_isa_scratch::<Scratch>();
        s.emit.regalloc.set_options(self.ra_options);
        let r = (|| {
            s.lower.ms_frame = self.platform == abi::Platform::Windows;
            s.lower.darwin = self.apple_silicon;
            s.lower.canary_slot = canary_slot;
            s.lower.fast = ctx.fast;
            let mut l = lower::Lower {
                f: func,
                decls,
                c: &mut s.lower,
                platform: self.platform,
                lse: features.lse,
                crc: features.crc,
                dotprod: features.dotprod,
                fp16: features.fp16,
                x18: self.x18,
                cur_block: 0,
            };
            l.run()?;
            emit::finish(&mut s.lower, &mut s.emit, &self.env, func, decls)
        })();
        ctx.put_isa_scratch(s);
        r.map_err(|e| match e {
            CodegenError::Invalid(m) => CodegenError::Invalid(format!("{}: {m}", func.name)),
            CodegenError::Unsupported(m) => CodegenError::Unsupported(format!("{}: {m}", func.name)),
            CodegenError::RegAlloc(m) => CodegenError::RegAlloc(format!("{}: {m}", func.name)),
            CodegenError::Abi(m) => CodegenError::Abi(format!("{}: {m}", func.name)),
        })
    }
}

/// Creates the AArch64 ISA for `triple`.
pub fn isa(triple: Triple) -> Box<dyn TargetIsa> {
    Box::new(Aarch64Isa::new(triple))
}

/// `FORGE_NO_TAIL_CALLS=1` keeps calls in tail position as `bl` + `ret`.
pub(crate) fn no_tail_calls() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_NO_TAIL_CALLS").is_ok_and(|v| v != "0"))
}

#[cfg(test)]
mod bitwise_select_tests {
    use super::*;

    /// The vector `and`/`bic`/`orr` and `bsl`/`bit`/`bif` (16B) of the code
    /// of `src`'s function, without optimization.
    fn ops(src: &str) -> (usize, usize) {
        let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        let words: Vec<u32> = code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        // `mov` (`orr` of one register) is a copy, not logic.
        let mov = |w: u32| w & 0xffe0_fc00 == 0x4ea0_1c00 && (w >> 16) & 31 == (w >> 5) & 31;
        let logic = words.iter().filter(|&&w| matches!(w & 0xffe0_fc00, 0x4e20_1c00 | 0x4e60_1c00 | 0x4ea0_1c00) && !mov(w)).count();
        let select = words.iter().filter(|&&w| matches!(w & 0xffe0_fc00, 0x6e60_1c00 | 0x6ea0_1c00 | 0x6ee0_1c00)).count();
        (logic, select)
    }

    #[test]
    fn and_or_select_is_one_bsl() {
        // `vbslq_u8` as stdarch writes it (no instcombine at -O0), and the
        // other operand orders.
        for (t1, t2, or) in [
            ("vband.i8x16 m, a", "vband.i8x16 b, n", "vbor.i8x16 t1, t2"),
            ("vband.i32x4 a, m", "vband.i32x4 n, b", "vbor.i32x4 t2, t1"),
            ("vband.i64x2 m, a", "vband.i16x8 n, b", "vbor.i8x16 t2, t1"),
        ] {
            let src = format!(
                "func @f(v128, v128, v128) -> v128 export {{\nblock0(m: v128, a: v128, b: v128):\n  n = vbnot.i8x16 m\n  t1 = {t1}\n  t2 = {t2}\n  r = {or}\n  return r\n}}\n"
            );
            assert_eq!(ops(&src), (0, 1), "{src}");
        }
        // An AND that lives on keeps the three instructions.
        let src = "func @f(v128, v128, v128) -> v128 export {\nblock0(m: v128, a: v128, b: v128):\n  n = vbnot.i8x16 m\n  t1 = vband.i8x16 m, a\n  t2 = vband.i8x16 n, b\n  o = vbor.i8x16 t1, t2\n  r = vbxor.i8x16 o, t1\n  return r\n}\n";
        assert_eq!(ops(src).1, 0, "{src}");
    }

    /// The code words of `src`'s function.
    fn words(src: &str) -> Vec<u32> {
        let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    }

    /// `eor` (16B) words of `words`.
    fn eors(words: &[u32]) -> usize {
        words.iter().filter(|&&w| w & 0xffe0_fc00 == 0x6e20_1c00).count()
    }

    /// Runs `words` (16B `and`/`bic`/`orr`/`orn`/`eor`/`bsl`/`bit`/`bif`,
    /// then `ret`) on `v`: v0 at `ret`.
    fn run(words: &[u32], mut v: [u128; 32]) -> u128 {
        for &w in words {
            if w == 0xd65f_03c0 {
                return v[0];
            }
            let (d, n, m) = ((w & 31) as usize, ((w >> 5) & 31) as usize, ((w >> 16) & 31) as usize);
            let (vd, vn, vm) = (v[d], v[n], v[m]);
            v[d] = match w & 0xffe0_fc00 {
                0x4e20_1c00 => vn & vm,
                0x4e60_1c00 => vn & !vm,
                0x4ea0_1c00 => vn | vm,
                0x4ee0_1c00 => vn | !vm,
                0x6e20_1c00 => vn ^ vm,
                0x6e60_1c00 => (vd & vn) | (!vd & vm),
                0x6ea0_1c00 => (vn & vm) | (vd & !vm),
                0x6ee0_1c00 => (vd & vm) | (vn & !vm),
                _ => panic!("unexpected word {w:08x} in {words:08x?}"),
            };
        }
        panic!("no ret in {words:08x?}")
    }

    #[test]
    fn xor_masked_merge_is_one_bsl() {
        const RET: u32 = 0xd65f_03c0;
        // `y ^ (m & (x ^ y))` (`subtle`'s `conditional_select`) is `x` where
        // `m` is set and `y` elsewhere: one select, and the result is that
        // merge for whichever parameter the mask, `x` and `y` come in.
        let (mv, xv, yv) = (0x00ff_f0f0_1234_5678_9abc_def0_0f0f_ff00u128, 0x1111_2222_3333_4444_5555_6666_7777_8888u128, 0xaaaa_bbbb_cccc_dddd_eeee_ffff_0000_9999u128);
        for (params, d, a, r) in [
            ("m: v128, x: v128, y: v128", "vbxor.i8x16 x, y", "vband.i8x16 m, d", "vbxor.i8x16 y, a"),
            ("m: v128, x: v128, y: v128", "vbxor.i32x4 y, x", "vband.i64x2 d, m", "vbxor.i8x16 a, y"),
            ("x: v128, y: v128, m: v128", "vbxor.i8x16 y, x", "vband.i8x16 d, m", "vbxor.i8x16 a, y"),
            ("y: v128, x: v128, m: v128", "vbxor.i8x16 x, y", "vband.i8x16 m, d", "vbxor.i16x8 y, a"),
            ("y: v128, m: v128, x: v128", "vbxor.i8x16 y, x", "vband.i8x16 m, d", "vbxor.i8x16 a, y"),
        ] {
            let src = format!(
                "func @f(v128, v128, v128) -> v128 export {{\nblock0({params}):\n  d = {d}\n  a = {a}\n  r = {r}\n  return r\n}}\n"
            );
            let w = words(&src);
            assert_eq!(ops(&src), (0, 1), "{src}");
            assert_eq!(eors(&w), 0, "{src}");
            let mut regs = [0u128; 32];
            for (k, name) in params.split(", ").map(|p| &p[..1]).enumerate() {
                regs[k] = match name {
                    "m" => mv,
                    "x" => xv,
                    _ => yv,
                };
            }
            assert_eq!(run(&w, regs), (xv & mv) | (yv & !mv), "{src}\n{w:08x?}");
        }
        // With the mask in v0 the result is clang's (-O2) for the same NEON
        // source, `bsl.16b v0, v1, v2`.
        let src = "func @f(v128, v128, v128) -> v128 export {\nblock0(m: v128, x: v128, y: v128):\n  d = vbxor.i8x16 x, y\n  a = vband.i8x16 m, d\n  r = vbxor.i8x16 y, a\n  return r\n}\n";
        assert_eq!(words(src), [0x6e62_1c20, RET]);
    }

    #[test]
    fn xor_masked_merge_with_a_shared_part_stays() {
        // The inner XOR, or the AND, also read elsewhere: no select, and
        // the shared value is still computed.
        for extra in ["vbxor.i8x16 r, d", "vbxor.i8x16 r, a"] {
            let src = format!(
                "func @f(v128, v128, v128) -> v128 export {{\nblock0(m: v128, x: v128, y: v128):\n  d = vbxor.i8x16 x, y\n  a = vband.i8x16 m, d\n  r = vbxor.i8x16 y, a\n  s = {extra}\n  return s\n}}\n"
            );
            let w = words(&src);
            assert_eq!(ops(&src).1, 0, "{src}");
            assert!(eors(&w) >= 3, "{src}");
        }
        // The outer XOR reads neither side of the inner one: not a merge.
        let src = "func @f(v128, v128, v128, v128) -> v128 export {\nblock0(m: v128, x: v128, y: v128, z: v128):\n  d = vbxor.i8x16 x, y\n  a = vband.i8x16 m, d\n  r = vbxor.i8x16 z, a\n  return r\n}\n";
        assert_eq!(ops(src).1, 0, "{src}");
        assert_eq!(eors(&words(src)), 2, "{src}");
    }
}

#[cfg(test)]
mod link_register_tests {
    use super::*;

    /// `stp x29, x30, [sp...]` (`load` false) or `ldp x29, x30, [sp...]`,
    /// any offset and indexing: the frame record.
    fn fp_lr_pair(w: u32, load: bool) -> bool {
        w & 0x7fff == 0x7bfd && (w >> 24) & 0xfe == 0xa8 && (w >> 22) & 1 == u32::from(load)
    }

    fn words(src: &str) -> Vec<u32> {
        let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
        code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    }

    /// Words that write x30 as a data register: 64-bit loads (`ldr`, `ldp`
    /// first or second register) and data processing with Rd = 30.
    fn lr_defs(w: &[u32]) -> usize {
        w.iter()
            .filter(|&&w| {
                let ldr = w & 0xffc0_0000 == 0xf940_0000 && w & 31 == 30;
                let ldp = w & 0xfe40_0000 == 0xa840_0000 && (w & 31 == 30 || (w >> 10) & 31 == 30) && w & 31 != 29;
                let dp = matches!((w >> 25) & 15, 5 | 13) && w & 31 == 30 || (w >> 26) & 7 == 4 && w & 31 == 30;
                ldr || ldp || dp
            })
            .count()
    }

    /// Loads `n` words from `p`, then stores them to `q` in the opposite
    /// order: all `n` are live at once.
    fn reversed_copy(n: usize) -> String {
        let mut s = String::from("func @f(i64, i64) export {\nblock0(p: i64, q: i64):\n");
        for i in 0..n {
            s += &format!("  v{i} = load.i64 p+{}\n", 8 * i);
        }
        for i in (0..n).rev() {
            s += &format!("  v{i}x = imul v{i}, v{i}\n  store v{i}x, q+{}\n", 8 * (n - 1 - i));
        }
        s + "  return\n}\n"
    }

    #[test]
    fn lr_holds_a_value_under_pressure_and_the_frame_record_keeps_it() {
        let w = words(&reversed_copy(29));
        assert!(lr_defs(&w) > 0, "x30 unused under pressure: {w:08x?}");
        assert!(w.iter().any(|&w| fp_lr_pair(w, false)), "no frame record: {w:08x?}");
        assert!(w.iter().any(|&w| fp_lr_pair(w, true)), "x30 not restored: {w:08x?}");
    }

    #[test]
    fn a_leaf_with_free_registers_leaves_lr_and_the_frame_alone() {
        let w = words(&reversed_copy(8));
        assert_eq!(lr_defs(&w), 0, "{w:08x?}");
        assert!(!w.iter().any(|&w| fp_lr_pair(w, false) || fp_lr_pair(w, true)), "frame in a small leaf: {w:08x?}");
        assert_eq!(*w.last().unwrap(), 0xd65f_03c0);
    }

    #[test]
    fn lr_is_the_last_allocatable_register() {
        for x18 in [false, true] {
            let env = regs::reg_env(x18);
            assert_eq!(env.allocatable[0].last(), Some(&regs::LR));
            assert!(!env.callee_saved.contains(regs::LR));
            assert!(regs::caller_saved(x18).contains(regs::LR));
        }
        assert!(regs::is_ra_preg(regs::LR));
        assert!(!regs::is_ra_preg(regs::FP));
    }
}

#[cfg(test)]
mod wide_vector_tests {
    use super::*;

    #[test]
    fn v256_functions_return_unsupported() {
        let srcs = [
            "func @v256_param(v256) -> v256 export {\nblock0(v0: v256):\n  return v0\n}\n",
            "func @v256_concat(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
            "func @v256_wide_op(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x8 v0\n  v2 = viadd.i32x8 v1, v1\n  v3 = extractlane.i32x8 v2, 7\n  return v3\n}\n",
            "func @v256_mem(i64) export {\nblock0(p: i64):\n  v0 = load.v256 p\n  store v0, p\n  return\n}\n",
        ];
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let mut ctx = CodegenContext::default();
        for src in srcs {
            let m = forge_ir::parse::parse_module(src).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let err = isa.compile_function(&m.decls, f, &mut ctx).unwrap_err();
            assert!(matches!(err, CodegenError::Unsupported(_)), "expected Unsupported, got {err:?}");
        }
    }

    #[test]
    fn v512_functions_return_unsupported() {
        let srcs = [
            "func @v512_param(v512) -> v512 export {\nblock0(v0: v512):\n  return v0\n}\n",
            "func @v512_concat(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
            "func @v512_wide_op(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x16 v0\n  v2 = viadd.i32x16 v1, v1\n  v3 = extractlane.i32x16 v2, 15\n  return v3\n}\n",
            "func @v512_mask(i8) -> i64 export {\nblock0(v0: i8):\n  v1 = splat.i8x64 v0\n  v2 = vbitmask.i8x64 v1\n  return v2\n}\n",
            "func @v512_mem(i64) export {\nblock0(p: i64):\n  v0 = load.v512 p\n  store v0, p\n  return\n}\n",
        ];
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let mut ctx = CodegenContext::default();
        for src in srcs {
            let m = forge_ir::parse::parse_module(src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            match isa.compile_function(&m.decls, f, &mut ctx) {
                Err(CodegenError::Unsupported(why)) => assert!(why.contains("v512"), "{why}"),
                other => panic!("expected Unsupported, got {other:?}\n{src}"),
            }
        }
    }

    #[test]
    fn zero_operand_widen_shuffles_emit_zip_without_tbl() {
        let compile_words = |src: &str| -> Vec<u32> {
            let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
            let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
            code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
        };
        let is_tbl = |w: u32| w & 0xFFE0_FC00 == 0x4E00_0000;
        let is_zip1 = |w: u32, sz: u32| w & 0xFFE0_FC00 == (0x4E00_3800 | (sz << 22));
        let is_zip2 = |w: u32, sz: u32| w & 0xFFE0_FC00 == (0x4E00_7800 | (sz << 22));

        // 1. WIDEN_LOW_U32 (x, 0) -> zip1.4s (sz = 2), zero tbl
        let w = compile_words(
            "func @widen_lo_u32(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0, "unexpected tbl: {w:#x?}");
        assert_eq!(w.iter().filter(|&&x| is_zip1(x, 2)).count(), 1, "expected zip1.4s: {w:#x?}");

        // 2. WIDEN_HIGH_U32 (x, 0) -> zip2.4s (sz = 2), zero tbl
        let w = compile_words(
            "func @widen_hi_u32(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [8, 9, 10, 11, 16, 17, 18, 19, 12, 13, 14, 15, 16, 17, 18, 19]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0, "unexpected tbl: {w:#x?}");
        assert_eq!(w.iter().filter(|&&x| is_zip2(x, 2)).count(), 1, "expected zip2.4s: {w:#x?}");

        // 3. u8 -> u16 low/high and u16 -> u32 low with repeated zero byte 16
        let w = compile_words(
            "func @widen_u8_lo(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [0, 16, 1, 16, 2, 16, 3, 16, 4, 16, 5, 16, 6, 16, 7, 16]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0);
        assert_eq!(w.iter().filter(|&&x| is_zip1(x, 0)).count(), 1);

        let w = compile_words(
            "func @widen_u16_hi(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [8, 9, 16, 16, 10, 11, 16, 16, 12, 13, 16, 16, 14, 15, 16, 16]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0);
        assert_eq!(w.iter().filter(|&&x| is_zip2(x, 1)).count(), 1);

        // 4. Swapped operand order: (zero, x) -> zip1.4s without tbl
        let w = compile_words(
            "func @widen_lo_swapped(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle z, x, [16, 17, 18, 19, 0, 1, 2, 3, 20, 21, 22, 23, 0, 1, 2, 3]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0);
        assert_eq!(w.iter().filter(|&&x| is_zip1(x, 2)).count(), 1);

        // 5. Negative test: nonzero second operand MUST NOT falsely match zip1
        let w = compile_words(
            "func @nonzero_y_stays_tbl(v128, v128) -> v128 export {\n\
             block0(x: v128, y: v128):\n\
               r = shuffle x, y, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_zip1(x, 2)).count(), 0, "must not fold nonzero y into zip1");

        // 6. P2 coverage: zero-operand `uzp1.4s` and `trn1.4s` (no tbl!) + single-source zero.
        let is_uzp1 = |w: u32, sz: u32| w & 0xFFE0_FC00 == (0x4E00_1800 | (sz << 22));
        let is_trn1 = |w: u32, sz: u32| w & 0xFFE0_FC00 == (0x4E00_2800 | (sz << 22));
        let w = compile_words(
            "func @uzp1_zero(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [0, 1, 2, 3, 8, 9, 10, 11, 16, 16, 16, 16, 16, 16, 16, 16]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0, "unexpected tbl for uzp1_zero: {w:#x?}");
        assert_eq!(w.iter().filter(|&&x| is_uzp1(x, 2)).count(), 1, "expected uzp1.4s: {w:#x?}");

        let w = compile_words(
            "func @trn1_zero(v128) -> v128 export {\n\
             block0(x: v128):\n\
               z = vconst 0, 0\n\
               r = shuffle x, z, [0, 1, 2, 3, 16, 16, 16, 16, 8, 9, 10, 11, 16, 16, 16, 16]\n\
               return r\n\
             }\n",
        );
        assert_eq!(w.iter().filter(|&&x| is_tbl(x)).count(), 0, "unexpected tbl for trn1_zero: {w:#x?}");
        assert_eq!(w.iter().filter(|&&x| is_trn1(x, 2)).count(), 1, "expected trn1.4s: {w:#x?}");
    }
}
