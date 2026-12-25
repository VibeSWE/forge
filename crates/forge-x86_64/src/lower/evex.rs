//! Lowering of the AVX-512 `__forge_x86_*` pseudo-ops (the `Evex*` kinds of
//! [`crate::X86IntrinsicKind`]).
//!
//! Each pseudo-op is one `EVEX` instruction at the width of its name's
//! suffix. An integer mask operand is moved into the opmask scratch `k1`
//! by the same machine instruction (`MInst::EvexK`, `MInst::EvexMaskLoad`,
//! `MInst::EvexMaskStore`, or `MInst::EvexToGpr` for a compare that
//! produces one), so `k1` is never live between machine instructions and
//! no other opmask register is used.
//!
//! A pseudo-op is lowered only when the function enables every feature of
//! its registry entry (`X86IntrinsicSpec::req`) and of the instruction
//! itself; anything else is `CodegenError::Unsupported`, never an
//! instruction the CPU may lack.

use super::*;
use crate::encode::{KWidth, VecLen};
use crate::evex::{self, EvexOp};
use crate::{X86IntrinsicKind as K, X86IntrinsicSpec, X86Req};

/// The vector type of a width in bits.
fn vec_type(bits: u32) -> Type {
    match bits {
        128 => Type::V128,
        256 => Type::V256,
        _ => Type::V512,
    }
}

fn vec_len(bits: u32) -> VecLen {
    match bits {
        128 => VecLen::L128,
        256 => VecLen::L256,
        _ => VecLen::L512,
    }
}

/// The opmask width that carries a mask of `lanes` lanes: `kmovw` up to
/// 16 (an 8-bit mask travels zero-extended; the instruction ignores the
/// bits past its lanes), `kmovd` and `kmovq` (AVX512BW, which every
/// instruction with 32 or 64 lanes needs anyway) above.
fn mask_width(lanes: u32) -> KWidth {
    match lanes {
        0..=16 => KWidth::W,
        17..=32 => KWidth::D,
        _ => KWidth::Q,
    }
}

/// Lane size in bits of an element suffix (`b`, `w`, `d`, `q`, `ps`, `pd`).
fn elem_bits(suffix: &str) -> Option<u32> {
    Some(match suffix {
        "b" | "ub" | "epi8" => 8,
        "w" | "uw" | "epi16" => 16,
        "d" | "ud" | "ps" | "epi32" => 32,
        "q" | "uq" | "pd" | "epi64" => 64,
        _ => return None,
    })
}

/// How the operands of a pseudo-op map onto the instruction.
#[derive(Copy, Clone)]
struct Sel {
    op: &'static EvexOp,
    /// The pseudo-op's two vector operands go in swapped (`vperm*`: the
    /// instruction takes the index in `vvvv`, the pseudo-op first).
    swap: bool,
    /// Lane size in bits: what one mask bit covers.
    lane: u32,
}

const fn sel(op: &'static EvexOp, lane: u32) -> Option<Sel> {
    Some(Sel { op, swap: false, lane })
}

const fn swapped(op: &'static EvexOp, lane: u32) -> Option<Sel> {
    Some(Sel { op, swap: true, lane })
}

/// The instruction of an `Evex*` pseudo-op from its name without the
/// width suffix.
fn select(kind: K, base: &str) -> Option<Sel> {
    use evex::*;
    match kind {
        K::EvexBinary => match base {
            "vpshufb" => sel(&VPSHUFB, 8),
            "vpsadbw" => sel(&VPSADBW, 64),
            "vpmaddubsw" => sel(&VPMADDUBSW, 16),
            "vpmaddwd" => sel(&VPMADDWD, 32),
            "vpacksswb" => sel(&VPACKSSWB, 8),
            "vpackssdw" => sel(&VPACKSSDW, 16),
            "vpackuswb" => sel(&VPACKUSWB, 8),
            "vpackusdw" => sel(&VPACKUSDW, 16),
            "vpavgb" => sel(&VPAVGB, 8),
            "vpavgw" => sel(&VPAVGW, 16),
            "vpmulhw" => sel(&VPMULHW, 16),
            "vpmulhuw" => sel(&VPMULHUW, 16),
            "vpmulhrsw" => sel(&VPMULHRSW, 16),
            "vpunpcklbw" => sel(&VPUNPCKLBW, 8),
            "vpunpcklwd" => sel(&VPUNPCKLWD, 16),
            "vpunpckhbw" => sel(&VPUNPCKHBW, 8),
            "vpunpckhwd" => sel(&VPUNPCKHWD, 16),
            "vpunpckldq" => sel(&VPUNPCKLDQ, 32),
            "vpunpcklqdq" => sel(&VPUNPCKLQDQ, 64),
            "vpunpckhdq" => sel(&VPUNPCKHDQ, 32),
            "vpunpckhqdq" => sel(&VPUNPCKHQDQ, 64),
            "vpsllvw" => sel(&VPSLLVW, 16),
            "vpsllvd" => sel(&VPSLLVD, 32),
            "vpsllvq" => sel(&VPSLLVQ, 64),
            "vpsrlvw" => sel(&VPSRLVW, 16),
            "vpsrlvd" => sel(&VPSRLVD, 32),
            "vpsrlvq" => sel(&VPSRLVQ, 64),
            "vpsravw" => sel(&VPSRAVW, 16),
            "vpsravd" => sel(&VPSRAVD, 32),
            "vpsravq" => sel(&VPSRAVQ, 64),
            "vprolvd" => sel(&VPROLVD, 32),
            "vprolvq" => sel(&VPROLVQ, 64),
            "vprorvd" => sel(&VPRORVD, 32),
            "vprorvq" => sel(&VPRORVQ, 64),
            "vmaxps" => sel(&VMAXPS, 32),
            "vmaxpd" => sel(&VMAXPD, 64),
            "vminps" => sel(&VMINPS, 32),
            "vminpd" => sel(&VMINPD, 64),
            // `(a, control)`: the instruction takes `a` in `vvvv`.
            "vpermilvarps" => sel(&VPERMILPS_V, 32),
            "vpermilvarpd" => sel(&VPERMILPD_V, 64),
            // `(a, idx)`, LLVM's order; the instruction takes `idx` in `vvvv`.
            "vpermvard" => swapped(&VPERMD, 32),
            "vpermvarq" => swapped(&VPERMQ, 64),
            "vpermvarps" => swapped(&VPERMPS, 32),
            "vpermvarpd" => swapped(&VPERMPD, 64),
            "vpermvarw" => swapped(&VPERMW, 16),
            "vpermvarb" => swapped(&VPERMB, 8),
            // `(control, data)`: the instruction takes the control in `vvvv`.
            "vpmultishiftqb" => sel(&VPMULTISHIFTQB, 8),
            // GFNI: `(x, b)`, the data in `vvvv` and the multiplier in ModRM.rm.
            "gf2p8mulb" => sel(&VGF2P8MULB, 8),
            _ => None,
        },
        K::EvexBinaryImm => match base {
            "vshufi32x4" => sel(&VSHUFI32X4, 32),
            "vshufi64x2" => sel(&VSHUFI64X2, 64),
            "vshufps" => sel(&VSHUFPS, 32),
            "vshufpd" => sel(&VSHUFPD, 64),
            "vpalignr" => sel(&VPALIGNR, 8),
            "vpclmulqdq" => sel(&VPCLMULQDQ, 64),
            // GFNI: `(x, matrix)`, one 8x8 bit matrix per quadword in ModRM.rm.
            "gf2p8affineqb" => sel(&VGF2P8AFFINEQB, 64),
            "gf2p8affineinvqb" => sel(&VGF2P8AFFINEINVQB, 64),
            _ => None,
        },
        K::EvexUnary => match base {
            "vplzcntd" => sel(&VPLZCNTD, 32),
            "vplzcntq" => sel(&VPLZCNTQ, 64),
            _ => None,
        },
        K::EvexUnaryImm => match base {
            "vpshufd" => sel(&VPSHUFD, 32),
            "vpshufhw" => sel(&VPSHUFHW, 16),
            "vpshuflw" => sel(&VPSHUFLW, 16),
            "vpermqi" => sel(&VPERMQ_I, 64),
            "vpermpdi" => sel(&VPERMPD_I, 64),
            "vprold" => sel(&VPROLD_I, 32),
            "vprolq" => sel(&VPROLQ_I, 64),
            "vprord" => sel(&VPRORD_I, 32),
            "vprorq" => sel(&VPRORQ_I, 64),
            _ => None,
        },
        K::EvexInsert => match base {
            "vinserti32x4" => sel(&VINSERTI32X4, 32),
            _ => None,
        },
        K::EvexTernary => match base {
            "vpermi2b" => sel(&VPERMI2B, 8),
            "vpermi2w" => sel(&VPERMI2W, 16),
            "vpermi2d" => sel(&VPERMI2D, 32),
            "vpermi2q" => sel(&VPERMI2Q, 64),
            "vpermi2ps" => sel(&VPERMI2PS, 32),
            "vpermi2pd" => sel(&VPERMI2PD, 64),
            _ => None,
        },
        // `vfmadd231` adds to its destination, which starts as the addend.
        K::EvexFma => match base {
            "vfmaddps" => sel(&VFMADD231PS, 32),
            "vfmaddpd" => sel(&VFMADD231PD, 64),
            _ => None,
        },
        K::EvexTernaryImm => match base {
            "vpternlogd" => sel(&VPTERNLOGD, 32),
            "vpternlogq" => sel(&VPTERNLOGQ, 64),
            _ => None,
        },
        K::EvexDot if base == "vdpbf16ps" => sel(&VDPBF16PS, 32),
        K::EvexMadd52 => match base {
            "vpmadd52luq" => sel(&VPMADD52LUQ, 64),
            "vpmadd52huq" => sel(&VPMADD52HUQ, 64),
            // VNNI: `(acc, a, b)`, accumulating into the destination.
            "vpdpbusd" => sel(&VPDPBUSD, 32),
            "vpdpbusds" => sel(&VPDPBUSDS, 32),
            "vpdpwssd" => sel(&VPDPWSSD, 32),
            "vpdpwssds" => sel(&VPDPWSSDS, 32),
            _ => None,
        },
        K::EvexShiftCount => match base {
            "vpsllw" => sel(&VPSLLW, 16),
            "vpslld" => sel(&VPSLLD, 32),
            "vpsllq" => sel(&VPSLLQ, 64),
            "vpsrlw" => sel(&VPSRLW, 16),
            "vpsrld" => sel(&VPSRLD, 32),
            "vpsrlq" => sel(&VPSRLQ, 64),
            "vpsraw" => sel(&VPSRAW, 16),
            "vpsrad" => sel(&VPSRAD, 32),
            "vpsraq" => sel(&VPSRAQ, 64),
            _ => None,
        },
        K::EvexCmpMask => {
            let base = base.strip_suffix("_mask")?;
            let op: &'static EvexOp = match base {
                "vpcmpb" => &VPCMPB,
                "vpcmpub" => &VPCMPUB,
                "vpcmpw" => &VPCMPW,
                "vpcmpuw" => &VPCMPUW,
                "vpcmpd" => &VPCMPD,
                "vpcmpud" => &VPCMPUD,
                "vpcmpq" => &VPCMPQ,
                "vpcmpuq" => &VPCMPUQ,
                "vcmpps" => &VCMPPS,
                "vcmppd" => &VCMPPD,
                _ => return None,
            };
            sel(op, elem_bits(base.trim_start_matches("vpcmp").trim_start_matches("vcmp"))?)
        }
        K::EvexBlendMask => match base {
            "vpblendmb" => sel(&VPBLENDMB, 8),
            "vpblendmw" => sel(&VPBLENDMW, 16),
            "vpblendmd" => sel(&VPBLENDMD, 32),
            "vpblendmq" => sel(&VPBLENDMQ, 64),
            _ => None,
        },
        K::EvexCompress => match base {
            "vpcompressd" => sel(&VPCOMPRESSD, 32),
            "vpcompressq" => sel(&VPCOMPRESSQ, 64),
            "vcompressps" => sel(&VCOMPRESSPS, 32),
            "vcompresspd" => sel(&VCOMPRESSPD, 64),
            _ => None,
        },
        K::EvexExpand => match base {
            "vpexpandd" => sel(&VPEXPANDD, 32),
            "vpexpandq" => sel(&VPEXPANDQ, 64),
            "vexpandps" => sel(&VEXPANDPS, 32),
            "vexpandpd" => sel(&VEXPANDPD, 64),
            _ => None,
        },
        K::EvexPermuteZero => match base {
            "vpermb_zero" => sel(&VPERMB, 8),
            _ => None,
        },
        K::EvexUnaryMask => match base {
            "vpopcntd" => sel(&VPOPCNTD, 32),
            "vpopcntq" => sel(&VPOPCNTQ, 64),
            "vrcp14ps" => sel(&VRCP14PS, 32),
            "vrcp14pd" => sel(&VRCP14PD, 64),
            "vrsqrt14ps" => sel(&VRSQRT14PS, 32),
            "vrsqrt14pd" => sel(&VRSQRT14PD, 64),
            "vrndscaleps" => sel(&VRNDSCALEPS, 32),
            "vrndscalepd" => sel(&VRNDSCALEPD, 64),
            _ => None,
        },
        K::EvexNarrow => {
            let op: &'static EvexOp = match base {
                "vpmovqb" => &VPMOVQB,
                "vpmovqw" => &VPMOVQW,
                "vpmovqd" => &VPMOVQD,
                "vpmovdb" => &VPMOVDB,
                "vpmovdw" => &VPMOVDW,
                "vpmovwb" => &VPMOVWB,
                "vpmovsqb" => &VPMOVSQB,
                "vpmovsqw" => &VPMOVSQW,
                "vpmovsqd" => &VPMOVSQD,
                "vpmovsdb" => &VPMOVSDB,
                "vpmovsdw" => &VPMOVSDW,
                "vpmovswb" => &VPMOVSWB,
                "vpmovusqb" => &VPMOVUSQB,
                "vpmovusqw" => &VPMOVUSQW,
                "vpmovusqd" => &VPMOVUSQD,
                "vpmovusdb" => &VPMOVUSDB,
                "vpmovusdw" => &VPMOVUSDW,
                "vpmovuswb" => &VPMOVUSWB,
                _ => return None,
            };
            // The source lane is the first letter of the pair: `vpmov{,s,us}<src><dst>`.
            let pair = &base[base.len() - 2..];
            sel(op, elem_bits(&pair[..1])?)
        }
        K::EvexMaskLoad => {
            let lane = elem_bits(base.strip_prefix("maskload_")?)?;
            sel([&VMOVDQU8, &VMOVDQU16, &VMOVDQU32, &VMOVDQU64][lane.trailing_zeros() as usize - 3], lane)
        }
        K::EvexMaskStore if base == "compressstore_epi32" => sel(&VPCOMPRESSD, 32),
        K::EvexMaskStore => {
            let lane = elem_bits(base.strip_prefix("maskstore_")?)?;
            sel([&VMOVDQU8_ST, &VMOVDQU16_ST, &VMOVDQU32_ST, &VMOVDQU64_ST][lane.trailing_zeros() as usize - 3], lane)
        }
        _ => None,
    }
}

/// The lane size in bits of the result of a narrowing pseudo-op.
fn narrow_out_bits(base: &str) -> u32 {
    elem_bits(&base[base.len() - 1..]).expect("vpmov pair")
}

impl<'a> Lower<'a> {
    /// The bitmask of a lane-mask vector built from an integer mask
    /// (`vpblendm*(k, 0, !0)`, what `simd_select_bitmask(k, !0, 0)` is) is
    /// the integer mask itself, cut to the lanes: no blend and no
    /// `vpmov*2m` back. The masked loads and stores of `stdarch` build their
    /// lane masks that way.
    pub(super) fn fuse_blend_bitmask(&mut self, shape: VecShape, arg: Value, user: Inst, rd: Reg) -> bool {
        let v = self.f.resolve(arg);
        let Some(d) = self.f.value_inst(v) else { return false };
        let InstData::Call { callee, .. } = *self.f.inst(d) else { return false };
        let Some(decl) = self.decls.funcs.get(callee.index()) else { return false };
        let Some((spec, _)) = crate::lookup_x86_intrinsic(&decl.name) else { return false };
        if decl.linkage != forge_ir::Linkage::Import || spec.kind != K::EvexBlendMask {
            return false;
        }
        let Some(bits) = spec.evex_bits() else { return false };
        let Some(s) = select(spec.kind, &spec.name[..spec.name.len() - 4]) else { return false };
        if bits != shape.bits() || s.lane != shape.lane_bits() {
            return false;
        }
        let args = self.f.inst_args(d);
        let [k, a, b] = args[..] else { return false };
        let zero = self.const_words(a).is_some_and(|w| w.iter().all(|&w| w == 0));
        let ones = self.const_words(b).is_some_and(|w| w.iter().all(|&w| w == u64::MAX));
        let lanes = shape.lanes();
        if !zero || !ones || !self.ty(k).is_int() || self.ty(k).bits() < lanes {
            return false;
        }
        if self.fusable(v, user).is_some() {
            self.fuse(d);
            self.consume(a);
            self.consume(b);
        }
        // The result is zero-extended to 64 bits, as every `VBitmask` is.
        let kr = self.reg(k);
        match lanes {
            64 => self.emit(MInst::Mov { rd, rm: kr }),
            32 => self.emit(MInst::Ext { signed: false, from: Sz::L, to: Sz::Q, rd, rn: kr }),
            16 => self.emit(MInst::Ext { signed: false, from: Sz::W, to: Sz::Q, rd, rn: kr }),
            8 => self.emit(MInst::Ext { signed: false, from: Sz::B, to: Sz::Q, rd, rn: kr }),
            _ => {
                let t = self.new_int();
                self.emit(MInst::Ext { signed: false, from: Sz::B, to: Sz::Q, rd: t, rn: kr });
                self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd, rn: t, imm: (1 << lanes) - 1 });
            }
        }
        true
    }

    /// Whether the function enables every feature of `req`.
    fn has_req(&self, req: X86Req) -> bool {
        let f = &self.c.features;
        (!req.avx512f() || f.avx512f)
            && (!req.avx512bw() || f.avx512bw)
            && (!req.avx512dq() || f.avx512dq)
            && (!req.avx512vl() || f.avx512vl)
            && (!req.avx512ifma() || f.avx512ifma)
            && (!req.vpclmulqdq() || f.vpclmulqdq)
            && (!req.avx512vbmi() || f.avx512vbmi)
            && (!req.avx512vnni() || f.avx512vnni)
            && (!req.gfni() || f.gfni)
            && (!req.avxvnni() || f.avxvnni)
            && (!req.avx512vpopcntdq() || f.avx512vpopcntdq)
            && (!req.avx512bf16() || f.avx512bf16)
            && (!req.avx512cd() || f.avx512cd)
    }

    /// `a ^ b ^ c`: an `xor` of `bits`-bit vectors one of whose operands is
    /// a single-use `xor` of the same width, as one `vpternlogq $0x96`
    /// (three-input parity), the form LLVM gives the fold loops of CRC
    /// kernels. 512 bits need AVX512F. Narrow values need VL unless the
    /// function already uses ZMM registers and all inputs are in registers.
    /// Disabled under `FORGE_NO_V512=1`. Returns false, emitting nothing,
    /// otherwise.
    pub(super) fn fuse_xor3(&mut self, inst: Inst, bits: u32, args: [Value; 2], rd: Reg) -> bool {
        let f = &self.c.features;
        let widen = bits != 512 && !f.avx512vl;
        if !f.avx512f || (widen && !self.c.zmm) || crate::no_v512() {
            return false;
        }
        for (k, other) in [(0, 1), (1, 0)] {
            let Some(d) = self.fusable(args[k], inst) else { continue };
            let InstData::VBinary { op: BinaryOp::Bxor, shape, args: [x, y] } = *self.f.inst(d) else { continue };
            if shape.bits() != bits {
                continue;
            }
            // Parity takes its inputs in any order. The result may take the
            // register of either of the first two (`MInst::reuse_commutes`):
            // put there the values computed here, and a value loaded from
            // memory last, where the instruction reads it from memory (or,
            // not fusable, from a register of its own). In a fold loop
            // (`v = b ^ clmul(v, k, 0) ^ clmul(v, k, 0x11)`) the result then
            // takes the register of a product, and the loop moves nothing.
            let ty = vec_type(bits);
            let mut ins = [x, y, args[other]];
            let loaded = |v: Value| matches!(self.f.value_inst_data(self.f.resolve(v)), Some(InstData::Load { ty: t, .. }) if *t == ty);
            if let Some(p) = ins.iter().position(|&v| loaded(v)) {
                if widen {
                    continue;
                }
                ins[p..].rotate_left(1);
            }
            self.fuse(d);
            // Parity is bitwise. If the function uses ZMM without VL, a
            // full-register operation gives the same low bits. The upper
            // bits are unused. Never widen a memory operand.
            let ll = if widen { VecLen::L512 } else { vec_len(bits) };
            let (ra, rb) = (self.reg(ins[0]), self.reg(ins[1]));
            let (r0, r2) = (self.f.resolve(ins[0]), self.f.resolve(ins[2]));
            if !widen && r2 != r0
                && r2 != self.f.resolve(ins[1])
                && let Some(mem) = self.mem_operand(ins[2], inst, ty)
            {
                self.emit(MInst::EvexTernMem { op: &evex::VPTERNLOGQ, ll, rd, ra, rb, mem, bcst: false, imm: 0x96 });
                return true;
            }
            let rc = self.reg(ins[2]);
            self.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll, rd, ra, rb, rc, imm: 0x96 });
            return true;
        }
        false
    }

    /// Tries to fold a single-use `Splat(Load(scalar32/64))` operand of a
    /// vector binary op into a single EVEX `{1toN}` embedded-broadcast
    /// instruction (`MInst::EvexMem { bcst: true, .. }`).
    pub(super) fn try_fuse_evex_bcst_binary(
        &mut self,
        inst: Inst,
        op: BinaryOp,
        shape: VecShape,
        args: [Value; 2],
        rd: Reg,
    ) -> bool {
        let bits = shape.bits();
        let lane_bits = shape.lane_bits();
        if !matches!(lane_bits, 32 | 64) || crate::no_v512() {
            return false;
        }
        let ll = vec_len(bits);
        let is32 = lane_bits == 32;
        let is_float = shape.is_float();
        let (ev_op, commutes): (&'static EvexOp, bool) = match (op, is_float, is32) {
            (BinaryOp::Iadd, false, true) => (&evex::VPADDD, true),
            (BinaryOp::Iadd, false, false) => (&evex::VPADDQ, true),
            (BinaryOp::Isub, false, true) => (&evex::VPSUBD, false),
            (BinaryOp::Isub, false, false) => (&evex::VPSUBQ, false),
            (BinaryOp::Imul, false, true) => (&evex::VPMULLD, true),
            (BinaryOp::Imul, false, false) => (&evex::VPMULLQ, true),
            (BinaryOp::Band, _, true) => (&evex::VPANDD, true),
            (BinaryOp::Band, _, false) => (&evex::VPANDQ, true),
            (BinaryOp::Bor, _, true) => (&evex::VPORD, true),
            (BinaryOp::Bor, _, false) => (&evex::VPORQ, true),
            (BinaryOp::Bxor, _, true) => (&evex::VPXORD, true),
            (BinaryOp::Bxor, _, false) => (&evex::VPXORQ, true),
            (BinaryOp::Smin, false, true) => (&evex::VPMINSD, true),
            (BinaryOp::Smin, false, false) => (&evex::VPMINSQ, true),
            (BinaryOp::Smax, false, true) => (&evex::VPMAXSD, true),
            (BinaryOp::Smax, false, false) => (&evex::VPMAXSQ, true),
            (BinaryOp::Umin, false, true) => (&evex::VPMINUD, true),
            (BinaryOp::Umin, false, false) => (&evex::VPMINUQ, true),
            (BinaryOp::Umax, false, true) => (&evex::VPMAXUD, true),
            (BinaryOp::Umax, false, false) => (&evex::VPMAXUQ, true),
            (BinaryOp::Fadd, true, true) => (&evex::VADDPS, self.decls.commute_float_nans),
            (BinaryOp::Fadd, true, false) => (&evex::VADDPD, self.decls.commute_float_nans),
            (BinaryOp::Fsub, true, true) => (&evex::VSUBPS, false),
            (BinaryOp::Fsub, true, false) => (&evex::VSUBPD, false),
            (BinaryOp::Fmul, true, true) => (&evex::VMULPS, self.decls.commute_float_nans),
            (BinaryOp::Fmul, true, false) => (&evex::VMULPD, self.decls.commute_float_nans),
            (BinaryOp::Fdiv, true, true) => (&evex::VDIVPS, false),
            (BinaryOp::Fdiv, true, false) => (&evex::VDIVPD, false),
            _ => return false,
        };
        if !ev_op.enabled(ll, &self.c.features) || !ev_op.bcst {
            return false;
        }
        // Try `args[1]` first (works for both commutative and non-commutative ops),
        // then `args[0]` only when commutative and distinct.
        let order: &[(usize, usize)] = if commutes { &[(0, 1), (1, 0)] } else { &[(0, 1)] };
        for &(reg_i, mem_i) in order {
            if self.f.resolve(args[reg_i]) == self.f.resolve(args[mem_i]) {
                continue;
            }
            if let Some(mem) = self.fuse_evex_bcst_mem(args[mem_i], inst, lane_bits) {
                let rn = self.reg(args[reg_i]);
                self.emit(MInst::EvexMem { op: ev_op, ll, rd, rn, mem, bcst: true, imm: 0 });
                return true;
            }
        }
        false
    }

    /// Bitwise vector select under AVX-512F (+ AVX-512VL for 128/256-bit):
    /// * `a ^ ((a ^ b) & m)` -> `vpternlogq $0xb8` (or `$0xd8` if `m` folds from memory)
    /// * `(b & m) | (a & ~m)` -> `vpternlogq $0xb8` (or `$0xd8` if `m` folds from memory)
    ///
    /// With `(A, B, C) = (a, m, b)`: `(~B & A) | (B & C)` has truth table `0xB8`.
    /// With `(A, B, C) = (a, b, m)`: `(~C & A) | (C & B)` has truth table `0xD8`.
    pub(super) fn fuse_bitselect(&mut self, inst: Inst, op: BinaryOp, bits: u32, args: [Value; 2], rd: Reg) -> bool {
        let f = &self.c.features;
        if !f.avx512f || (bits != 512 && !f.avx512vl) || crate::no_v512() {
            return false;
        }
        let ty = match bits {
            128 => Type::V128,
            256 => Type::V256,
            _ => Type::V512,
        };
        let ll = vec_len(bits);
        let emit_select = |me: &mut Self, a_val: Value, m_val: Value, b_val: Value| {
            let (ra_v, rm_v, rb_v) = (me.f.resolve(a_val), me.f.resolve(m_val), me.f.resolve(b_val));
            let is_load = |v: Value| matches!(me.f.value_inst_data(v), Some(InstData::Load { ty: t, .. }) if *t == ty);
            // Prefer folding `b` as the memory operand (`imm = 0xb8`: A=a, B=m, C=b).
            if rb_v != ra_v
                && rb_v != rm_v
                && is_load(rb_v)
                && let Some(mem) = me.mem_operand(b_val, inst, ty)
            {
                let ra = me.reg(a_val);
                let rb = me.reg(m_val);
                me.emit(MInst::EvexTernMem { op: &evex::VPTERNLOGQ, ll, rd, ra, rb, mem, bcst: false, imm: 0xb8 });
                return;
            }
            // Otherwise try folding `m` as the memory operand (`imm = 0xd8`: A=a, B=b, C=m).
            if rm_v != ra_v
                && rm_v != rb_v
                && is_load(rm_v)
                && let Some(mem) = me.mem_operand(m_val, inst, ty)
            {
                let ra = me.reg(a_val);
                let rb = me.reg(b_val);
                me.emit(MInst::EvexTernMem { op: &evex::VPTERNLOGQ, ll, rd, ra, rb, mem, bcst: false, imm: 0xd8 });
                return;
            }
            let ra = me.reg(a_val);
            let rb = me.reg(m_val);
            let rc = me.reg(b_val);
            me.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll, rd, ra, rb, rc, imm: 0xb8 });
        };

        if op == BinaryOp::Bxor {
            // a ^ ((a ^ b) & m)
            for (k, other) in [(0, 1), (1, 0)] {
                let a_val = args[other];
                let a_res = self.f.resolve(a_val);
                let Some(d_and) = self.fusable(args[k], inst) else { continue };
                let InstData::VBinary { op: BinaryOp::Band, shape: s_and, args: and_args } = *self.f.inst(d_and) else { continue };
                if s_and.bits() != bits {
                    continue;
                }
                for (j, m_idx) in [(0, 1), (1, 0)] {
                    let Some(d_xor) = self.fusable(and_args[j], d_and) else { continue };
                    let InstData::VBinary { op: BinaryOp::Bxor, shape: s_xor, args: [x0, x1] } = *self.f.inst(d_xor) else { continue };
                    if s_xor.bits() != bits {
                        continue;
                    }
                    let (a_inner, b_val) = if self.f.resolve(x0) == a_res {
                        (x0, x1)
                    } else if self.f.resolve(x1) == a_res {
                        (x1, x0)
                    } else {
                        continue;
                    };
                    let m_val = and_args[m_idx];
                    self.fuse(d_and);
                    self.fuse(d_xor);
                    self.consume(a_inner);
                    emit_select(self, a_val, m_val, b_val);
                    return true;
                }
            }
        } else if op == BinaryOp::Bor {
            // (b & m) | (a & ~m)
            fn is_all_ones(me: &Lower<'_>, v: Value, depth: u8) -> bool {
                if depth == 0 {
                    return false;
                }
                match me.f.value_inst_data(me.f.resolve(v)) {
                    Some(&InstData::Splat { shape: s, arg }) => me.iconst(arg) == Some(s.lane_ty().mask()),
                    Some(&InstData::Vconst { bits }) => bits == [!0u64, !0u64],
                    Some(&InstData::VConcat { args: [lo, hi], .. }) => {
                        is_all_ones(me, lo, depth - 1) && is_all_ones(me, hi, depth - 1)
                    }
                    _ => false,
                }
            }
            let is_vnot = |me: &Self, v: Value, user: Inst| -> Option<(Inst, Value)> {
                let d = me.fusable(v, user)?;
                match *me.f.inst(d) {
                    InstData::VUnary { op: UnaryOp::Bnot, shape, arg } if shape.bits() == bits => Some((d, arg)),
                    InstData::VBinary { op: BinaryOp::Bxor, shape, args: [u0, u1] } if shape.bits() == bits => {
                        if is_all_ones(me, u1, 4) {
                            Some((d, u0))
                        } else if is_all_ones(me, u0, 4) {
                            Some((d, u1))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            };
            for (k_not, k_pos) in [(0, 1), (1, 0)] {
                let (Some(d_not_and), Some(d_pos_and)) = (self.fusable(args[k_not], inst), self.fusable(args[k_pos], inst)) else {
                    continue;
                };
                if d_not_and == d_pos_and {
                    continue;
                }
                let (
                    InstData::VBinary { op: BinaryOp::Band, shape: s1, args: na },
                    InstData::VBinary { op: BinaryOp::Band, shape: s2, args: pa },
                ) = (*self.f.inst(d_not_and), *self.f.inst(d_pos_and)) else {
                    continue;
                };
                if s1.bits() != bits || s2.bits() != bits {
                    continue;
                }
                for (ni, ai) in [(0, 1), (1, 0)] {
                    let Some((d_not, m_not)) = is_vnot(self, na[ni], d_not_and) else { continue };
                    let m_res = self.f.resolve(m_not);
                    let (m_pos, b_val) = if self.f.resolve(pa[0]) == m_res {
                        (pa[0], pa[1])
                    } else if self.f.resolve(pa[1]) == m_res {
                        (pa[1], pa[0])
                    } else {
                        continue;
                    };
                    let a_val = na[ai];
                    let extra_const = match *self.f.inst(d_not) {
                        InstData::VBinary { args: [u0, u1], .. } => Some(if u0 == m_not { u1 } else { u0 }),
                        _ => None,
                    };
                    self.fuse(d_not_and);
                    self.fuse(d_pos_and);
                    self.fuse(d_not);
                    if let Some(ec) = extra_const {
                        self.consume(ec);
                    }
                    self.consume(m_not);
                    emit_select(self, a_val, m_pos, b_val);
                    return true;
                }
            }
        }
        false
    }

    /// If `v` is a single-use `Splat` of a fusable non-volatile scalar load of
    /// `lane_bits` (32 or 64), fuses both the `Splat` and the `Load` and returns
    /// the memory operand for an EVEX `{1toN}` embedded broadcast.
    pub(super) fn fuse_evex_bcst_mem(&mut self, v: Value, user: Inst, lane_bits: u32) -> Option<AMode> {
        debug_assert!(matches!(lane_bits, 32 | 64));
        let d_splat = self.fusable(v, user)?;
        let InstData::Splat { shape, arg } = *self.f.inst(d_splat) else { return None };
        if shape.lane_bits() != lane_bits {
            return None;
        }
        // Check load fusability against `user` (not `d_splat`) so any store
        // between `d_splat` and `user` prevents unsafe hoisting/sinking.
        let mem = self.mem_operand(arg, user, shape.lane_ty())?;
        self.fuse(d_splat);
        Some(mem)
    }

    /// Generalized `vpternlog` 3-input bitwise DAG fusion (AVX-512F for 512-bit,
    /// AVX-512VL for 128/256-bit).
    ///
    /// By the `vpternlog` homomorphism theorem (`agent_05_x86_simd.lean` §2A),
    /// any bitwise DAG over `{Band, Bor, Bxor, Bnot, VSelect}` with `<= 3`
    /// distinct leaf values compiles to a single `vpternlog` whose immediate is
    /// computed inductively from leaf tables `0xF0`, `0xCC`, `0xAA` (and
    /// `0x00`/`0xFF` for all-zero/all-ones constant vectors).
    pub(super) fn fuse_ternlog_dag(&mut self, inst: Inst, bits: u32, rd: Reg) -> bool {
        let f = &self.c.features;
        if !f.avx512f || (bits != 512 && !f.avx512vl) || crate::no_v512() {
            return false;
        }
        let ty = vec_type(bits);
        let ll = vec_len(bits);

        fn const_tt(me: &Lower<'_>, v: Value, depth: u8) -> Option<u8> {
            if depth == 0 {
                return None;
            }
            match me.f.value_inst_data(me.f.resolve(v)) {
                Some(&InstData::Splat { shape: s, arg }) => {
                    let c = me.iconst(arg)?;
                    if c == 0 {
                        Some(0x00)
                    } else if (c & s.lane_ty().mask()) == s.lane_ty().mask() {
                        Some(0xFF)
                    } else {
                        None
                    }
                }
                Some(&InstData::Vconst { bits }) => {
                    if bits == [0, 0] {
                        Some(0x00)
                    } else if bits == [!0u64, !0u64] {
                        Some(0xFF)
                    } else {
                        None
                    }
                }
                Some(&InstData::VConcat { args: [lo, hi], .. }) => {
                    let a = const_tt(me, lo, depth - 1)?;
                    let b = const_tt(me, hi, depth - 1)?;
                    (a == b).then_some(a)
                }
                _ => None,
            }
        }

        const LEAF_TT: [u8; 3] = [0xF0, 0xCC, 0xAA];

        struct Dag {
            leaves: smallvec::SmallVec<[Value; 3]>,
            leaf_refs: smallvec::SmallVec<[(usize, Value); 12]>,
            const_refs: smallvec::SmallVec<[Value; 4]>,
            internal: smallvec::SmallVec<[Inst; 8]>,
        }

        fn add_leaf(me: &Lower<'_>, dag: &mut Dag, v: Value) -> Option<u8> {
            let rv = me.f.resolve(v);
            if let Some(idx) = dag.leaves.iter().position(|&l| l == rv) {
                dag.leaf_refs.push((idx, v));
                return Some(LEAF_TT[idx]);
            }
            if dag.leaves.len() >= 3 {
                return None;
            }
            let idx = dag.leaves.len();
            dag.leaves.push(rv);
            dag.leaf_refs.push((idx, v));
            Some(LEAF_TT[idx])
        }

        fn eval_inst(me: &Lower<'_>, dag: &mut Dag, inst: Inst, bits: u32, depth: u8) -> Option<u8> {
            match *me.f.inst(inst) {
                InstData::VBinary { op: op @ (BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor), shape, args: [a, b] }
                    if shape.bits() == bits =>
                {
                    let ta = eval_val(me, dag, a, inst, bits, depth)?;
                    let tb = eval_val(me, dag, b, inst, bits, depth)?;
                    Some(match op {
                        BinaryOp::Band => ta & tb,
                        BinaryOp::Bor => ta | tb,
                        BinaryOp::Bxor => ta ^ tb,
                        _ => unreachable!(),
                    })
                }
                InstData::VUnary { op: UnaryOp::Bnot, shape, arg } if shape.bits() == bits => {
                    let t = eval_val(me, dag, arg, inst, bits, depth)?;
                    Some(!t)
                }
                InstData::VSelect { args: [m, a, b] } if me.ty(m).bits() == bits => {
                    let tm = eval_val(me, dag, m, inst, bits, depth)?;
                    let ta = eval_val(me, dag, a, inst, bits, depth)?;
                    let tb = eval_val(me, dag, b, inst, bits, depth)?;
                    Some((tm & ta) | (!tm & tb))
                }
                _ => None,
            }
        }

        fn eval_val(me: &Lower<'_>, dag: &mut Dag, v: Value, user: Inst, bits: u32, depth: u8) -> Option<u8> {
            if let Some(ctt) = const_tt(me, v, 4) {
                dag.const_refs.push(v);
                return Some(ctt);
            }
            if depth > 0
                && dag.internal.len() < 8
                && let Some(d) = me.fusable(v, user)
                && matches!(
                    *me.f.inst(d),
                    InstData::VBinary { op: BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor, shape, .. } if shape.bits() == bits
                ) | matches!(
                    *me.f.inst(d),
                    InstData::VUnary { op: UnaryOp::Bnot, shape, .. } if shape.bits() == bits
                ) | matches!(
                    *me.f.inst(d),
                    InstData::VSelect { args } if me.ty(args[0]).bits() == bits
                )
            {
                let snap = (dag.leaves.len(), dag.leaf_refs.len(), dag.const_refs.len(), dag.internal.len());
                dag.internal.push(d);
                if let Some(tt) = eval_inst(me, dag, d, bits, depth - 1) {
                    return Some(tt);
                }
                // Expanding `d` exceeded 3 leaves: roll back and treat `v` as a leaf.
                dag.leaves.truncate(snap.0);
                dag.leaf_refs.truncate(snap.1);
                dag.const_refs.truncate(snap.2);
                dag.internal.truncate(snap.3);
            }
            add_leaf(me, dag, v)
        }

        let mut dag = Dag {
            leaves: smallvec::SmallVec::new(),
            leaf_refs: smallvec::SmallVec::new(),
            const_refs: smallvec::SmallVec::new(),
            internal: smallvec::SmallVec::new(),
        };
        let Some(imm) = eval_inst(self, &mut dag, inst, bits, 5) else {
            return false;
        };
        // Only commit when we actually fused >= 1 internal instruction (2+ ops -> 1).
        if dag.internal.is_empty() {
            return false;
        }
        // Keep 2-input `~a & b` (`0x0C`) and `a & ~b` (`0x30`) on non-destructive `vpandn`/`vpandnq`.
        if dag.leaves.len() == 2 && dag.internal.len() == 1 && matches!(imm, 0x0C | 0x30) {
            return false;
        }

        // Commit: fuse all internal instructions and consume absorbed constants.
        for d in dag.internal {
            self.fuse(d);
        }
        for c in dag.const_refs {
            self.consume(c);
        }

        // Count references per leaf and pick one representative raw Value per leaf.
        let mut counts = [0u32; 3];
        let mut first_val = [Value(0); 3];
        for &(idx, v) in &dag.leaf_refs {
            if counts[idx] == 0 {
                first_val[idx] = v;
            }
            counts[idx] += 1;
        }
        let consume_extra = |me: &mut Self, leaf_idx: usize| {
            let mut skipped_first = false;
            for &(idx, v) in &dag.leaf_refs {
                if idx == leaf_idx {
                    if !skipped_first {
                        skipped_first = true;
                    } else {
                        me.consume(v);
                    }
                }
            }
        };

        // Constant truth tables (`0x00` or `0xFF`).
        if imm == 0x00 || imm == 0xFF {
            for &(_, v) in &dag.leaf_refs {
                self.consume(v);
            }
            let word = if imm == 0x00 { 0u64 } else { u64::MAX };
            match bits {
                128 => self.emit(MInst::VConst { rd, bits: [word; 2] }),
                256 => self.emit(MInst::VConst256 { rd, bits: [word; 4] }),
                _ => {
                    let idx = self.const512_idx([word; 8]);
                    self.emit(MInst::VConst512 { rd, idx });
                }
            }
            return true;
        }

        match dag.leaves.len() {
            1 => {
                let ra = self.reg(first_val[0]);
                consume_extra(self, 0);
                if imm == 0xF0 {
                    self.emit(MInst::VMov { rd, rn: ra });
                } else {
                    // `0x0F` = `~A`: non-destructive `vpternlogq rd, ra, ra, $0x33` (`~B`).
                    debug_assert_eq!(imm, 0x0F);
                    self.emit(MInst::Evex { op: &evex::VPTERNLOGQ, ll, rd, rn: ra, rm: ra, imm: 0x33 });
                }
            }
            2 => {
                // Try folding a single-use load or broadcast load into C (`[0, 2, 1]` puts leaf 1 in C).
                let mut folded = false;
                for (mem_idx, reg_idx, order) in [(1usize, 0usize, [0, 2, 1]), (0usize, 1usize, [1, 2, 0])] {
                    if counts[mem_idx] == 1 {
                        let mv = first_val[mem_idx];
                        if let Some(mem) = self.mem_operand(mv, inst, ty) {
                            let ra = self.reg(first_val[reg_idx]);
                            consume_extra(self, reg_idx);
                            let pimm = crate::inst::tern_permute(imm, order);
                            self.emit(MInst::EvexTernMem { op: &evex::VPTERNLOGQ, ll, rd, ra, rb: ra, mem, bcst: false, imm: pimm });
                            folded = true;
                            break;
                        }
                        if let Some((op, mem)) = self
                            .fuse_evex_bcst_mem(mv, inst, 64)
                            .map(|m| (&evex::VPTERNLOGQ, m))
                            .or_else(|| self.fuse_evex_bcst_mem(mv, inst, 32).map(|m| (&evex::VPTERNLOGD, m)))
                        {
                            let ra = self.reg(first_val[reg_idx]);
                            consume_extra(self, reg_idx);
                            let pimm = crate::inst::tern_permute(imm, order);
                            self.emit(MInst::EvexTernMem { op, ll, rd, ra, rb: ra, mem, bcst: true, imm: pimm });
                            folded = true;
                            break;
                        }
                    }
                }
                if !folded {
                    let ra = self.reg(first_val[0]);
                    let rb = self.reg(first_val[1]);
                    consume_extra(self, 0);
                    consume_extra(self, 1);
                    self.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll, rd, ra, rb, rc: rb, imm });
                }
            }
            3 => {
                // Try folding any single-use load or scalar broadcast load into slot C.
                let orders = [(2usize, 0usize, 1usize, [0, 1, 2]), (1, 0, 2, [0, 2, 1]), (0, 1, 2, [1, 2, 0])];
                let mut folded = false;
                for (c_idx, a_idx, b_idx, order) in orders {
                    if counts[c_idx] == 1 {
                        let cv = first_val[c_idx];
                        if let Some(mem) = self.mem_operand(cv, inst, ty) {
                            let ra = self.reg(first_val[a_idx]);
                            let rb = self.reg(first_val[b_idx]);
                            consume_extra(self, a_idx);
                            consume_extra(self, b_idx);
                            let pimm = crate::inst::tern_permute(imm, order);
                            self.emit(MInst::EvexTernMem { op: &evex::VPTERNLOGQ, ll, rd, ra, rb, mem, bcst: false, imm: pimm });
                            folded = true;
                            break;
                        }
                        if let Some((op, mem)) = self
                            .fuse_evex_bcst_mem(cv, inst, 64)
                            .map(|m| (&evex::VPTERNLOGQ, m))
                            .or_else(|| self.fuse_evex_bcst_mem(cv, inst, 32).map(|m| (&evex::VPTERNLOGD, m)))
                        {
                            let ra = self.reg(first_val[a_idx]);
                            let rb = self.reg(first_val[b_idx]);
                            consume_extra(self, a_idx);
                            consume_extra(self, b_idx);
                            let pimm = crate::inst::tern_permute(imm, order);
                            self.emit(MInst::EvexTernMem { op, ll, rd, ra, rb, mem, bcst: true, imm: pimm });
                            folded = true;
                            break;
                        }
                    }
                }
                if !folded {
                    let ra = self.reg(first_val[0]);
                    let rb = self.reg(first_val[1]);
                    let rc = self.reg(first_val[2]);
                    consume_extra(self, 0);
                    consume_extra(self, 1);
                    consume_extra(self, 2);
                    self.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll, rd, ra, rb, rc, imm });
                }
            }
            _ => unreachable!(),
        }
        true
    }

    /// Lowers an `Evex*` pseudo-op.
    pub(super) fn lower_evex_intrinsic(
        &mut self,
        inst: Inst,
        sig: &Signature,
        spec: &X86IntrinsicSpec,
        imm: Option<u8>,
        args: &[Value],
    ) -> R<()> {
        let bits = spec.evex_bits().expect("AVX-512 pseudo-op without a width");
        let base = &spec.name[..spec.name.len() - 4];
        let ll = vec_len(bits);
        let Some(s) = select(spec.kind, base) else {
            return unsupported(format!("AVX-512 intrinsic `{}`", spec.name));
        };
        if !self.has_req(spec.req) || !s.op.enabled(ll, &self.c.features) {
            return unsupported(format!(
                "AVX-512 intrinsic `{}` requires target features the function does not enable",
                spec.name
            ));
        }
        let vty = vec_type(bits);
        let lanes = bits / s.lane;
        let kw = mask_width(lanes);
        let imm = imm.unwrap_or(0);
        let params: SmallVec<[Type; 4]> = sig.params.iter().map(|p| p.ty).collect();
        let rets: SmallVec<[Type; 1]> = sig.returns.iter().map(|p| p.ty).collect();
        let is_mask = |t: Type| t.is_int() && t.bits() <= 64;
        let shape_ok = args.len() == params.len()
            && match spec.kind {
                K::EvexBinary | K::EvexBinaryImm => params[..] == [vty, vty] && rets[..] == [vty],
                K::EvexUnary | K::EvexUnaryImm => params[..] == [vty] && rets[..] == [vty],
                K::EvexInsert => params[..] == [vty, Type::V128] && rets[..] == [vty],
                K::EvexTernary | K::EvexTernaryImm | K::EvexMadd52 | K::EvexDot | K::EvexFma => {
                    params[..] == [vty, vty, vty] && rets[..] == [vty]
                }
                K::EvexShiftCount => params[..] == [vty, Type::V128] && rets[..] == [vty],
                K::EvexCmpMask => params[..] == [vty, vty] && rets.len() == 1 && is_mask(rets[0]),
                K::EvexBlendMask => params.len() == 3 && is_mask(params[0]) && params[1..] == [vty, vty] && rets[..] == [vty],
                K::EvexCompress | K::EvexExpand | K::EvexUnaryMask | K::EvexPermuteZero => {
                    params.len() == 3 && params[..2] == [vty, vty] && is_mask(params[2]) && rets[..] == [vty]
                }
                K::EvexNarrow => {
                    let out = vec_type((lanes * narrow_out_bits(base)).max(128));
                    params.len() == 3 && params[..2] == [vty, out] && is_mask(params[2]) && rets[..] == [out]
                }
                K::EvexMaskLoad => {
                    params.len() == 3 && params[0] == Type::PTR && is_mask(params[1]) && params[2] == vty && rets[..] == [vty]
                }
                K::EvexMaskStore => {
                    params.len() == 3 && params[0] == Type::PTR && is_mask(params[1]) && params[2] == vty && rets.is_empty()
                }
                _ => false,
            };
        if !shape_ok {
            return unsupported(format!("AVX-512 intrinsic `{}` signature", spec.name));
        }
        match spec.kind {
            K::EvexBinary | K::EvexBinaryImm => {
                let rd = self.vreg(self.f.first_result(inst));
                let (a, b) = (self.reg(args[0]), self.reg(args[1]));
                let (rn, rm) = if s.swap { (b, a) } else { (a, b) };
                self.emit(MInst::Evex { op: s.op, ll, rd, rn, rm, imm });
            }
            K::EvexUnary => {
                let rd = self.vreg(self.f.first_result(inst));
                if let Some(mem) = self.mem_operand(args[0], inst, vty) {
                    self.emit(MInst::EvexUnMem { op: s.op, ll, rd, mem });
                } else {
                    let a = self.reg(args[0]);
                    self.emit(MInst::Evex { op: s.op, ll, rd, rn: a, rm: a, imm: 0 });
                }
            }
            K::EvexUnaryImm | K::EvexShiftCount | K::EvexInsert => {
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                // A one-source form reads ModRM.rm only (`rn` is ignored).
                let rm = if args.len() == 2 { self.reg(args[1]) } else { rn };
                self.emit(MInst::Evex { op: s.op, ll, rd, rn, rm, imm });
            }
            K::EvexTernary => {
                // `vpermi2*` overwrites the index operand: `rd` starts as `idx`,
                // `a` is the first table (`vvvv`), `b` the second (ModRM.rm).
                let rd = self.vreg(self.f.first_result(inst));
                let (a, idx, b) = (self.reg(args[0]), self.reg(args[1]), self.reg(args[2]));
                self.emit(MInst::EvexTern { op: s.op, ll, rd, ra: idx, rb: a, rc: b, imm: 0 });
            }
            K::EvexFma => {
                // `a * b + c` as `vfmadd231 rd, a, b` with `rd` starting as
                // the addend `c`: an accumulator keeps its register. The
                // emitter turns to `vfmadd213` when `rd` holds `a` or `b`.
                // A single-use `fneg` of an input is folded into the sign
                // of the product or the addend (`vfmsub`, `vfnmadd`,
                // `vfnmsub`), as `_mm512_fmsub_ps` and friends are written.
                let shape = if s.op.name.ends_with("ps") { VecShape::F32x16 } else { VecShape::F64x8 };
                let mut neg = [false; 3];
                let mut vals = [args[0], args[1], args[2]];
                if ll == VecLen::L512 {
                    for (v, n) in vals.iter_mut().zip(&mut neg) {
                        if let Some(d) = self.fusable(*v, inst)
                            && let InstData::VUnary { op: UnaryOp::Fneg, shape: sh, arg } = *self.f.inst(d)
                            && sh == shape
                        {
                            self.fuse(d);
                            *v = arg;
                            *n = true;
                        }
                    }
                }
                let ps = shape == VecShape::F32x16;
                let op = match (neg[0] != neg[1], neg[2]) {
                    (false, false) => s.op,
                    (false, true) => if ps { &evex::VFMSUB231PS } else { &evex::VFMSUB231PD },
                    (true, false) => if ps { &evex::VFNMADD231PS } else { &evex::VFNMADD231PD },
                    (true, true) => if ps { &evex::VFNMSUB231PS } else { &evex::VFNMSUB231PD },
                };
                let rd = self.vreg(self.f.first_result(inst));
                let (a, b, c) = (self.reg(vals[0]), self.reg(vals[1]), self.reg(vals[2]));
                self.emit(MInst::EvexTern { op, ll, rd, ra: c, rb: a, rc: b, imm: 0 });
            }
            K::EvexDot => {
                let rd = self.vreg(self.f.first_result(inst));
                let (ra, rb) = (self.overwritten_reg(args[0]), self.reg(args[1]));
                // Only the last operand can be read from memory. Do not
                // swap factors: their order selects the propagated NaN.
                let src = args[2];
                if let Some(splat) = self.fusable(src, inst)
                    && let InstData::Splat { shape: VecShape::I32x16, arg } = *self.f.inst(splat)
                    && let Some(mem) = self.mem_operand(arg, inst, Type::I32)
                {
                    // A dword is exactly one packed BF16 pair. The memory
                    // broadcast has the same four-byte footprint as the load.
                    self.fuse(splat);
                    self.emit(MInst::EvexTernMem { op: s.op, ll, rd, ra, rb, mem, bcst: true, imm });
                } else if let Some(mem) = self.mem_operand(src, inst, vty) {
                    self.emit(MInst::EvexTernMem { op: s.op, ll, rd, ra, rb, mem, bcst: false, imm });
                } else {
                    let rc = self.reg(src);
                    self.emit(MInst::EvexTern { op: s.op, ll, rd, ra, rb, rc, imm });
                }
            }
            K::EvexTernaryImm | K::EvexMadd52 => {
                // `vpternlog`, `vpmadd52*` and `vpdp*` read their destination:
                // the first operand (the accumulator of `vpmadd52*`/`vpdp*`).
                let rd = self.vreg(self.f.first_result(inst));
                let (a, b, c) = (self.overwritten_reg(args[0]), self.reg(args[1]), self.reg(args[2]));
                self.emit(MInst::EvexTern { op: s.op, ll, rd, ra: a, rb: b, rc: c, imm });
            }
            K::EvexCmpMask => {
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                // Up to 8 lanes the compare zeroes the rest of `k1`: `kmovb`
                // with AVX512DQ, `kmovw` (just as exact) without.
                let kw = if lanes <= 8 && self.c.features.avx512dq { KWidth::B } else { kw };
                self.emit(MInst::EvexToGpr { op: s.op, ll, kw, rd, rn, rm, imm });
            }
            K::EvexBlendMask => {
                let rd = self.vreg(self.f.first_result(inst));
                let k = self.reg(args[0]);
                let (a, b) = (self.reg(args[1]), self.reg(args[2]));
                self.emit(MInst::EvexK { op: s.op, ll, kw, mode: KMode::Blend, k, rd, src: a, rn: a, rm: b, imm: 0 });
            }
            K::EvexPermuteZero => {
                let rd = self.vreg(self.f.first_result(inst));
                if let Some(mask) = self.iconst(args[2]) {
                    // VPERMB follows the E4NF.nb exception class: masked-off
                    // results do not suppress a fault in the full vector load.
                    let source = if self.f.resolve(args[0]) != self.f.resolve(args[1])
                        && let Some(mem) = self.mem_operand(args[0], inst, vty)
                    {
                        PermuteSrc::Mem(mem)
                    } else {
                        PermuteSrc::Reg(self.reg(args[0]))
                    };
                    self.consume(args[2]);
                    let index = self.reg(args[1]);
                    self.emit(MInst::VpermbZeroConst { rd, index, source, mask });
                } else {
                    let (rm, rn, k) = (self.reg(args[0]), self.reg(args[1]), self.reg(args[2]));
                    self.emit(MInst::EvexK { op: s.op, ll, kw, mode: KMode::Zero, k, rd, src: rd, rn, rm, imm: 0 });
                }
            }
            K::EvexCompress | K::EvexExpand | K::EvexNarrow | K::EvexUnaryMask => {
                let rd = self.vreg(self.f.first_result(inst));
                let a = self.reg(args[0]);
                let all = if lanes >= 64 { u64::MAX } else { (1u64 << lanes) - 1 };
                let lane_wise = matches!(spec.kind, K::EvexNarrow | K::EvexUnaryMask);
                if lane_wise && self.iconst(args[2]).is_some_and(|m| m & all == all) {
                    // Every lane: the plain instruction.
                    self.consume(args[1]);
                    self.consume(args[2]);
                    self.emit(MInst::Evex { op: s.op, ll, rd, rn: a, rm: a, imm });
                    return Ok(());
                }
                let zero_src = self.const_words(args[1]).is_some_and(|w| w.iter().all(|&w| w == 0));
                let (mode, src) = if zero_src {
                    self.consume(args[1]);
                    (KMode::Zero, a)
                } else {
                    (KMode::Merge, self.reg(args[1]))
                };
                let k = self.reg(args[2]);
                // `vrndscale*` takes its immediate; the others have none.
                self.emit(MInst::EvexK { op: s.op, ll, kw, mode, k, rd, src, rn: a, rm: a, imm });
            }
            K::EvexMaskLoad => {
                let rd = self.vreg(self.f.first_result(inst));
                let zero_src = self.const_words(args[2]).is_some_and(|w| w.iter().all(|&w| w == 0));
                let src = if zero_src {
                    self.consume(args[2]);
                    rd
                } else {
                    self.reg(args[2])
                };
                let k = self.reg(args[1]);
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::EvexMaskLoad { op: s.op, ll, kw, merge: !zero_src, k, rd, src, mem });
            }
            K::EvexMaskStore => {
                let rs = self.reg(args[2]);
                let k = self.reg(args[1]);
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::EvexMaskStore { op: s.op, ll, kw, k, rs, mem });
            }
            _ => return unsupported(format!("AVX-512 intrinsic `{}`", spec.name)),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{X86ImmKind, X86_INTRINSIC_PREFIX, X86_INTRINSICS};

    /// Parameter and result types of an `Evex*` pseudo-op.
    pub(crate) fn evex_sig(spec: &X86IntrinsicSpec) -> (Vec<Type>, Vec<Type>) {
        let bits = spec.evex_bits().unwrap();
        let v = vec_type(bits);
        let base = &spec.name[..spec.name.len() - 4];
        let s = select(spec.kind, base).unwrap_or_else(|| panic!("no instruction for `{}`", spec.name));
        let lanes = bits / s.lane;
        let m = match lanes {
            0..=8 => Type::I8,
            9..=16 => Type::I16,
            17..=32 => Type::I32,
            _ => Type::I64,
        };
        match spec.kind {
            K::EvexBinary | K::EvexBinaryImm => (vec![v, v], vec![v]),
            K::EvexUnary | K::EvexUnaryImm => (vec![v], vec![v]),
            K::EvexInsert | K::EvexShiftCount => (vec![v, Type::V128], vec![v]),
            K::EvexTernary | K::EvexTernaryImm | K::EvexMadd52 | K::EvexDot | K::EvexFma => (vec![v, v, v], vec![v]),
            K::EvexCmpMask => (vec![v, v], vec![m]),
            K::EvexBlendMask => (vec![m, v, v], vec![v]),
            K::EvexCompress | K::EvexExpand | K::EvexUnaryMask | K::EvexPermuteZero => (vec![v, v, m], vec![v]),
            K::EvexNarrow => {
                let out = vec_type((lanes * narrow_out_bits(base)).max(128));
                (vec![v, out, m], vec![out])
            }
            K::EvexMaskLoad => (vec![Type::PTR, m, v], vec![v]),
            K::EvexMaskStore => (vec![Type::PTR, m, v], vec![]),
            _ => unreachable!(),
        }
    }

    fn features(req: X86Req) -> crate::X86Features {
        crate::X86Features {
            avx: true,
            avx2: true,
            fma: true,
            f16c: true,
            avx512f: req.avx512f(),
            avx512bw: req.avx512bw(),
            avx512dq: req.avx512dq(),
            avx512vl: req.avx512vl(),
            avx512ifma: req.avx512ifma(),
            vpclmulqdq: req.vpclmulqdq(),
            avx512vbmi: req.avx512vbmi(),
            avx512vnni: req.avx512vnni(),
            gfni: req.gfni(),
            avxvnni: req.avxvnni(),
            avx512vpopcntdq: req.avx512vpopcntdq(),
            avx512bf16: req.avx512bf16(),
            avx512cd: req.avx512cd(),
            ..Default::default()
        }
    }

    fn lower_with(f: &Function, decls: &ModuleDecls, feat: crate::X86Features) -> R<super::super::LowerCtx> {
        let mut c = super::super::LowerCtx {
            avx: feat.avx,
            avx2: feat.avx2,
            fma: feat.fma,
            ymm: feat.avx && f.uses_v256(),
            zmm: feat.avx512f && f.uses_v512(),
            features: feat,
            ..Default::default()
        };
        Lower { f, decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run()?;
        Ok(c)
    }

    fn one_call(sym: &str, params: &[Type], returns: &[Type]) -> (Function, ModuleDecls) {
        let sig = Signature::new(params, returns);
        let mut decls = ModuleDecls::default();
        let callee = decls.declare_func(sym, sig.clone(), forge_ir::Linkage::Import);
        let mut f = Function::new("test", sig);
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let ps: Vec<Value> = params.iter().map(|&ty| b.append_block_param(entry, ty)).collect();
        b.switch_to_block(entry);
        let call = b.call(callee, &ps, returns);
        let rets: Vec<Value> = (0..returns.len()).map(|i| b.func.result(call, i)).collect();
        b.ret(&rets);
        b.seal_all_blocks();
        (f, decls)
    }

    /// Every AVX-512 pseudo-op lowers to one EVEX machine instruction with
    /// exactly the features of its entry, and is `Unsupported` when any one
    /// of them is missing.
    #[test]
    fn every_evex_pseudo_op_lowers_only_with_its_features() {
        let mut n = 0;
        for spec in X86_INTRINSICS.iter().filter(|s| s.req.avx512f()) {
            n += 1;
            let sym = match spec.imm {
                X86ImmKind::None => format!("{X86_INTRINSIC_PREFIX}{}", spec.name),
                _ => format!("{X86_INTRINSIC_PREFIX}{}_1", spec.name),
            };
            let (params, returns) = evex_sig(spec);
            let (f, decls) = one_call(&sym, &params, &returns);
            let c = lower_with(&f, &decls, features(spec.req)).unwrap_or_else(|e| panic!("`{sym}`: {e}"));
            assert!(!c.has_calls, "`{sym}` must not call");
            let evex: Vec<&MInst> = c
                .insts
                .iter()
                .filter(|i| {
                    matches!(
                        i,
                        MInst::Evex { .. }
                            | MInst::EvexTern { .. }
                            | MInst::EvexToGpr { .. }
                            | MInst::EvexK { .. }
                            | MInst::EvexMaskLoad { .. }
                            | MInst::EvexMaskStore { .. }
                    )
                })
                .collect();
            assert_eq!(evex.len(), 1, "`{sym}`: {:?}", c.insts);
            let memory = matches!(evex[0], MInst::EvexMaskLoad { .. } | MInst::EvexMaskStore { .. });
            assert_eq!(memory, !spec.pure, "`{sym}`");

            // Without any one of the features: a clean error.
            let all = features(spec.req);
            let mut missing = Vec::new();
            if spec.req.avx512f() {
                missing.push(crate::X86Features { avx512f: false, ..all });
            }
            if spec.req.avx512bw() {
                missing.push(crate::X86Features { avx512bw: false, ..all });
            }
            if spec.req.avx512vl() {
                missing.push(crate::X86Features { avx512vl: false, ..all });
            }
            if spec.req.avx512ifma() {
                missing.push(crate::X86Features { avx512ifma: false, ..all });
            }
            if spec.req.vpclmulqdq() {
                missing.push(crate::X86Features { vpclmulqdq: false, ..all });
            }
            if spec.req.avx512vbmi() {
                missing.push(crate::X86Features { avx512vbmi: false, ..all });
            }
            if spec.req.avx512vnni() {
                missing.push(crate::X86Features { avx512vnni: false, ..all });
            }
            if spec.req.gfni() {
                missing.push(crate::X86Features { gfni: false, ..all });
            }
            if spec.req.avx512vpopcntdq() {
                missing.push(crate::X86Features { avx512vpopcntdq: false, ..all });
            }
            if spec.req.avx512bf16() {
                missing.push(crate::X86Features { avx512bf16: false, ..all });
            }
            if spec.req.avx512cd() {
                missing.push(crate::X86Features { avx512cd: false, ..all });
            }
            for feat in missing {
                let err = lower_with(&f, &decls, feat).map(|_| ()).expect_err(&sym);
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}` without {feat:?}: {err:?}");
            }
        }
        assert!(n > 200);
    }

    #[test]
    fn zero_padded_vpermb_folds_only_safe_full_vector_loads() {
        for (flags, effect, fold) in [("", "", true), ("volatile ", "", false), ("", "  store x, p\n", false)] {
            let ir = format!(
                "decl @__forge_x86_vpermb_zero_512(v512, v512, i64) -> v512 import\n\
                 func @test(i64, v512, v512) -> v512 export {{\n\
                 block0(p: i64, x: v512, idx: v512):\n  v = load.v512 {flags}p\n\
                 {effect}  k = iconst.i64 0x7777777777777777\n\
                   r = call @__forge_x86_vpermb_zero_512(v, idx, k)\n  return r\n}}"
            );
            let m = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}: {ir}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            let c = lower_with(f, &m.decls, features(X86Req::VBMI.with(X86Req::BW))).unwrap();
            let operands: Vec<_> = c.insts.iter().filter_map(|i| match i {
                MInst::VpermbZeroConst { source, mask, .. } => Some((source, mask)),
                _ => None,
            }).collect();
            assert_eq!(operands.len(), 1, "{:?}", c.insts);
            assert_eq!(*operands[0].1, 0x7777777777777777);
            assert_eq!(matches!(operands[0].0, PermuteSrc::Mem(_)), fold);
        }
    }

    #[test]
    fn packed_lzcnt_load_folding_preserves_memory_order() {
        for (flags, store, fold) in [("", "", true), ("volatile ", "", false), ("", "  store x, p\n", false)] {
            let ir = format!(
                "decl @__forge_x86_vplzcntq_256(v256) -> v256 import\n\
                 func @test(i64, v256) -> v256 export {{\n\
                 block0(p: i64, x: v256):\n  v = load.v256 {flags}p\n\
                 {store}  r = call @__forge_x86_vplzcntq_256(v)\n  return r\n}}"
            );
            let m = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}: {ir}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            let c = lower_with(f, &m.decls, features(X86Req::CD.with(X86Req::VL))).unwrap();
            assert_eq!(c.insts.iter().any(|i| matches!(i, MInst::EvexUnMem { op, .. } if op.name == "vplzcntq")), fold, "{:?}", c.insts);
            assert_eq!(c.insts.iter().any(|i| matches!(i, MInst::Evex { op, .. } if op.name == "vplzcntq")), !fold, "{:?}", c.insts);
        }
    }

    #[test]
    fn masks_and_merges_pick_their_forms() {
        // A blend reads its mask through k1 and does not tie its result.
        let (f, decls) = one_call("__forge_x86_vpblendmd_512", &[Type::I16, Type::V512, Type::V512], &[Type::V512]);
        let c = lower_with(&f, &decls, features(X86Req::F)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexK { mode: KMode::Blend, kw: KWidth::W, .. })));

        // 64 byte lanes travel in a 64-bit mask.
        let (f, decls) = one_call("__forge_x86_vpblendmb_512", &[Type::I64, Type::V512, Type::V512], &[Type::V512]);
        let c = lower_with(&f, &decls, features(X86Req::BW)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexK { kw: KWidth::Q, .. })));

        // A compress into a register source merges; into zero, it zeroes.
        let sig = [Type::V512, Type::V512, Type::I16];
        let (f, decls) = one_call("__forge_x86_vpcompressd_512", &sig, &[Type::V512]);
        let c = lower_with(&f, &decls, features(X86Req::F)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexK { mode: KMode::Merge, .. })));
        assert!(MInst::EvexK {
            op: &evex::VPCOMPRESSD,
            ll: VecLen::L512,
            kw: KWidth::W,
            mode: KMode::Merge,
            k: Reg::vreg(VReg(0)),
            rd: Reg::vreg(VReg(1)),
            src: Reg::vreg(VReg(2)),
            rn: Reg::vreg(VReg(3)),
            rm: Reg::vreg(VReg(3)),
            imm: 0
        }
        .wants_reuse());

        let mut decls = ModuleDecls::default();
        let callee = decls.declare_func("__forge_x86_vpcompressd_512", Signature::new(&sig, &[Type::V512]), forge_ir::Linkage::Import);
        let mut f = Function::new("test", Signature::new(&[Type::V512, Type::I16], &[Type::V512]));
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let a = b.append_block_param(entry, Type::V512);
        let k = b.append_block_param(entry, Type::I16);
        b.switch_to_block(entry);
        let z = b.vconst(0);
        let z = b.vconcat(z, z);
        let z = b.vconcat(z, z);
        let call = b.call(callee, &[a, z, k], &[Type::V512]);
        let r = b.func.first_result(call);
        b.ret(&[r]);
        b.seal_all_blocks();
        let c = lower_with(&f, &decls, features(X86Req::F)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexK { mode: KMode::Zero, .. })), "{:?}", c.insts);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::VConst512 { .. })), "the zero source is folded: {:?}", c.insts);
    }

    /// Up to eight lanes a compare reads `k1` back with `kmovb` only with
    /// AVX512DQ, `kmovw` without it (the compare clears the bits above its
    /// lanes, so both are exact).
    #[test]
    fn compare_masks_of_eight_lanes_use_kmovb_only_with_dq() {
        let (f, decls) = one_call("__forge_x86_vpcmpq_mask_256_4", &[Type::V256, Type::V256], &[Type::I8]);
        let vl = X86Req::F.with(X86Req::VL);
        let c = lower_with(&f, &decls, features(vl)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexToGpr { kw: KWidth::W, ll: VecLen::L256, .. })), "{:?}", c.insts);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::EvexToGpr { kw: KWidth::B, .. })), "{:?}", c.insts);
        let c = lower_with(&f, &decls, features(vl.with(X86Req::DQ))).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexToGpr { kw: KWidth::B, ll: VecLen::L256, .. })), "{:?}", c.insts);
    }

    /// `vpmadd52{l,h}uq` accumulates into its first operand: one
    /// `EvexTern` with the instruction of the name and no immediate.
    #[test]
    fn madd52_accumulates_into_its_first_operand() {
        for (sym, ty, op, req) in [
            ("__forge_x86_vpmadd52luq_512", Type::V512, &evex::VPMADD52LUQ, X86Req::IFMA),
            ("__forge_x86_vpmadd52huq_256", Type::V256, &evex::VPMADD52HUQ, X86Req::IFMA.with(X86Req::VL)),
            ("__forge_x86_vpmadd52luq_128", Type::V128, &evex::VPMADD52LUQ, X86Req::IFMA.with(X86Req::VL)),
        ] {
            let (f, decls) = one_call(sym, &[ty, ty, ty], &[ty]);
            let c = lower_with(&f, &decls, features(req)).unwrap();
            let tern: Vec<_> = c.insts.iter().filter_map(|i| match i {
                MInst::EvexTern { op: o, imm, ra, rb, rc, .. } => Some((*o, *imm, *ra, *rb, *rc)),
                _ => None,
            }).collect();
            assert_eq!(tern.len(), 1, "`{sym}`: {:?}", c.insts);
            let (o, imm, ra, rb, rc) = tern[0];
            assert!(o.name == op.name && imm == 0, "`{sym}`: {} {imm}", o.name);
            assert!(ra != rb && rb != rc && ra != rc, "`{sym}`: three distinct operands");
        }
    }

    /// `vrndscale*` keeps its immediate (rounding and fraction bits) in its
    /// merge-masked form and in the plain form a constant all-ones mask
    /// gives.
    #[test]
    fn rndscale_keeps_its_immediate() {
        let sig = [Type::V512, Type::V512, Type::I16];
        let (f, decls) = one_call("__forge_x86_vrndscaleps_512_33", &sig, &[Type::V512]);
        let c = lower_with(&f, &decls, features(X86Req::F)).unwrap();
        let masked = |i: &MInst| matches!(i, MInst::EvexK { op, mode: KMode::Merge, imm: 33, .. } if op.name == "vrndscaleps");
        assert!(c.insts.iter().any(masked), "{:?}", c.insts);

        let mut decls = ModuleDecls::default();
        let sig = Signature::new(&[Type::V256, Type::V256, Type::I8], &[Type::V256]);
        let callee = decls.declare_func("__forge_x86_vrndscalepd_256_9", sig, forge_ir::Linkage::Import);
        let mut f = Function::new("test", Signature::new(&[Type::V256, Type::V256], &[Type::V256]));
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let a = b.append_block_param(entry, Type::V256);
        let src = b.append_block_param(entry, Type::V256);
        b.switch_to_block(entry);
        let k = b.iconst(Type::I8, 0x0f);
        let call = b.call(callee, &[a, src, k], &[Type::V256]);
        let r = b.func.first_result(call);
        b.ret(&[r]);
        b.seal_all_blocks();
        let c = lower_with(&f, &decls, features(X86Req::F.with(X86Req::VL))).unwrap();
        let plain = |i: &MInst| matches!(i, MInst::Evex { op, ll: VecLen::L256, imm: 9, .. } if op.name == "vrndscalepd");
        assert!(c.insts.iter().any(plain), "{:?}", c.insts);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::EvexK { .. })), "{:?}", c.insts);
    }

    /// The AVX512-VBMI forms put their operands where their word or
    /// unswapped siblings do: `vpermb` the index (the pseudo-op's second
    /// operand) in `vvvv` like `vpermw`, `vpermi2b` the index in the
    /// destination like `vpermi2w`, and `vpmultishiftqb` the control (its
    /// first operand) in `vvvv` like `vpshufb` its table (`vpsllvw` its
    /// data at 256 bits).
    #[test]
    fn vbmi_forms_take_their_operands_like_their_siblings() {
        let vbmi = X86Req::VBMI.with(X86Req::BW);
        let lower = |sym: &str, ty: Type, n: usize, req: X86Req| {
            let (f, decls) = one_call(sym, &vec![ty; n], &[ty]);
            let c = lower_with(&f, &decls, features(req)).unwrap_or_else(|e| panic!("`{sym}`: {e:?}"));
            let ops: Vec<_> = c
                .insts
                .iter()
                .filter_map(|i| match i {
                    MInst::Evex { op, ll, rd, rn, rm, .. } => Some((op.name, *ll, vec![*rd, *rn, *rm])),
                    MInst::EvexTern { op, ll, rd, ra, rb, rc, .. } => Some((op.name, *ll, vec![*rd, *ra, *rb, *rc])),
                    _ => None,
                })
                .collect();
            assert_eq!(ops.len(), 1, "`{sym}`: {:?}", c.insts);
            ops.into_iter().next().unwrap()
        };
        for (byte, sibling, ty, n, op, req) in [
            ("vpermvarb_512", "vpermvarw_512", Type::V512, 2, "vpermb", vbmi),
            ("vpermvarb_128", "vpermvarw_128", Type::V128, 2, "vpermb", vbmi.with(X86Req::VL)),
            ("vpermi2b_256", "vpermi2w_256", Type::V256, 3, "vpermi2b", vbmi.with(X86Req::VL)),
            ("vpmultishiftqb_512", "vpshufb_512", Type::V512, 2, "vpmultishiftqb", vbmi),
            ("vpmultishiftqb_256", "vpsllvw_256", Type::V256, 2, "vpmultishiftqb", vbmi.with(X86Req::VL)),
        ] {
            let (name, ll, regs) = lower(&format!("__forge_x86_{byte}"), ty, n, req);
            let (_, sibling_ll, sibling_regs) = lower(&format!("__forge_x86_{sibling}"), ty, n, req);
            assert_eq!(name, op, "`{byte}`");
            assert_eq!((ll, regs), (sibling_ll, sibling_regs), "`{byte}` and `{sibling}`");
        }
    }

    #[test]
    fn masked_loads_and_stores_are_memory_operations() {
        let (f, decls) = one_call("__forge_x86_maskload_epi32_512", &[Type::PTR, Type::I16, Type::V512], &[Type::V512]);
        let c = lower_with(&f, &decls, features(X86Req::F)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexMaskLoad { merge: true, .. })));
        let (f, decls) = one_call("__forge_x86_maskstore_epi8_256", &[Type::PTR, Type::I32, Type::V256], &[]);
        let c = lower_with(&f, &decls, features(X86Req::BW.with(X86Req::VL))).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexMaskStore { kw: KWidth::D, ll: VecLen::L256, .. })));
    }

    fn lower_foundation(ir: &str) -> Vec<MInst> {
        let m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        lower_with(f, &m.decls, features(X86Req::F)).unwrap().insts
    }

    #[test]
    fn shared_low_quarters_use_the_original_vector_register() {
        let insts = lower_foundation(r#"
func @parts(i64, i64) export target_features "avx512f" {
block0(p: i64, q: i64):
  x = load.v512 p
  l = vhalf.lo x
  a = vhalf.lo l
  b = vhalf.hi l
  store a, q
  store b, q+16
  store x, q+32
  return
}
"#);
        let src = insts.iter().find_map(|i| match *i {
            MInst::Load { op: LoadOp::V512, rd, .. } => Some(rd),
            _ => None,
        }).unwrap();
        assert!(insts.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::V128, rs, .. } if *rs == src)), "{insts:#?}");
        assert!(!insts.iter().any(|i| matches!(i, MInst::VMov { .. })), "{insts:#?}");
    }

    #[test]
    fn narrow_parity_in_wide_functions_never_widens_a_load() {
        let ir = r#"
func @parity(i64, v128, v128) -> v128 export target_features "avx512f" {
block0(p: i64, a: v128, b: v128):
  z = load.v512 p
  store z, p+64
  c = vhalf.lo z
  d = vhalf.lo c
  x = vbxor.i32x4 a, d
  y = vbxor.i32x4 x, b
  return y
}
"#;
        let insts = lower_foundation(ir);
        assert!(insts.iter().any(|i| matches!(i, MInst::EvexTern { ll: VecLen::L512, imm: 0x96, .. })), "{insts:#?}");
        let insts = lower_foundation(&ir.replace("d = vhalf.lo c", "d = load.v128 p+128"));
        assert!(!insts.iter().any(|i| matches!(i, MInst::EvexTernMem { .. } | MInst::EvexTern { .. })), "{insts:#?}");
    }

    #[test]
    fn scalar_in_a_zero_padded_vector_uses_one_vex_move() {
        let ir = r#"
func @pad(i32) -> v512 export target_features "avx512f" {
block0(a: i32):
  z = vconst 0, 0
  x = uext.i64 a
  zero = iconst.i64 0
  l = insertlane.i64x2 z, x, 0
  h = insertlane.i64x2 l, zero, 1
  lo = vconcat h, z
  hi = vconcat z, z
  result = vconcat lo, hi
  return result
}
"#;
        let insts = lower_foundation(ir);
        assert!(insts.iter().any(|i| matches!(i, MInst::GprToXmm { sz: Sz::L, .. })), "{insts:#?}");
        assert!(!insts.iter().any(|i| matches!(i, MInst::VInsr { .. } | MInst::VConcat { .. } | MInst::Evex { .. })), "{insts:#?}");
        let nonzero = lower_foundation(&ir.replace("zero = iconst.i64 0", "zero = iconst.i64 1"));
        assert!(nonzero.iter().any(|i| matches!(i, MInst::VInsr { lane: 1, .. })), "{nonzero:#?}");
    }

    #[test]
    fn bitwise_select_fuses_to_vpternlogq_on_avx512() {
        let src_xor = r#"
func @sel_xor(v512, v512, v512) -> v512 export {
block0(a: v512, b: v512, m: v512):
  d = vbxor.i64x8 a, b
  masked = vband.i64x8 d, m
  r = vbxor.i64x8 a, masked
  return r
}
"#;
        let m = forge_ir::parse::parse_module(src_xor).unwrap();
        let f = m.bodies.iter().flatten().next().unwrap();
        let mut feat = features(X86Req::F);
        feat.avx = true;
        feat.avx2 = true;
        let c = lower_with(f, &m.decls, feat).unwrap();
        assert!(
            c.insts.iter().any(|i| matches!(i, MInst::EvexTern { op, ll: VecLen::L512, imm: 0xb8 | 0xd8, .. } if op.name == "vpternlogq")),
            "expected vpternlogq 0xb8/0xd8 for a ^ ((a ^ b) & m): {:?}",
            c.insts
        );

        let src_andnot = r#"
func @sel_or(v256, v256, v256) -> v256 export {
block0(a: v256, b: v256, m: v256):
  bm = vband.i64x4 b, m
  k = iconst.i64 -1
  ones = splat.i64x4 k
  nm = vbxor.i64x4 m, ones
  anm = vband.i64x4 a, nm
  r = vbor.i64x4 bm, anm
  return r
}
"#;
        let m2 = forge_ir::parse::parse_module(src_andnot).unwrap();
        let f2 = m2.bodies.iter().flatten().next().unwrap();
        let mut feat2 = features(X86Req::F.with(X86Req::VL));
        feat2.avx = true;
        feat2.avx2 = true;
        let c2 = lower_with(f2, &m2.decls, feat2).unwrap();
        assert!(
            c2.insts.iter().any(|i| matches!(i, MInst::EvexTern { op, ll: VecLen::L256, imm: 0xb8 | 0xd8, .. } if op.name == "vpternlogq")),
            "expected vpternlogq 0xb8/0xd8 for (b & m) | (a & ~m): {:?}",
            c2.insts
        );
    }
}
