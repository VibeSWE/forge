//! Trial conversion of a conditional update that closes a reduction loop.

use super::*;

impl Emitter<'_> {
    /// For AVX2 reductions use the compare mask directly, including before
    /// a zero extension. Avoid widening a second, signed vector of masks
    /// just to select zero (Wave29Sort.masked_lane, masked_widen).
    pub(super) fn masked_integer(&mut self, f: &mut Function, cond: Value, a: Value, b: Value, u: u32) -> Option<Value> {
        let ty = f.value_type(a);
        if self.plan.vec_bits != 256 || !matches!(ty, Type::I32 | Type::I64) || iconst_of(f, b)?.1 != 0 {
            return None;
        }
        let cond = f.resolve(cond);
        let src = match f.value_inst_data(f.resolve(a)) {
            Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. })
                if ty == Type::I64 && f.value_type(arg) == Type::I32 && self.plan.kinds.get(&f.resolve(arg)) == Some(&Kind::Vec) => arg,
            _ => a,
        };
        let narrow = f.value_type(src);
        let shape = self.plan.shape_for(narrow);
        let m = match self.plan.kinds.get(&cond)? {
            Kind::Mask(w) if *w == narrow.bits() => {
                let mask = self.vecs[&cond][u as usize];
                // Keep the complement explicit for vpandn. A standalone
                // not-equal compare would materialize and XOR all ones.
                if let Some(&InstData::VIcmp { cc: IntCC::Ne, args, .. }) = f.value_inst_data(mask) {
                    let cmp = InstData::VIcmp { cc: IntCC::Eq, shape, args };
                    let eq = push(f, &mut self.vb_insts, cmp, shape.vec_type());
                    push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: eq }, shape.vec_type())
                } else {
                    mask
                }
            }
            Kind::Vec if f.value_type(cond) == narrow => {
                let x = self.vec(f, cond, u);
                let zero = self.vsplat_const(f, shape, 0);
                // A mask clearing the sign bit makes != 0 equivalent to
                // signed > 0, even for a subvector before widening.
                // Wave29Sort.positive_test and nonzero_mask.
                let nonnegative = matches!(f.value_inst_data(cond), Some(InstData::Binary { op: BinaryOp::Band, args })
                    if args.iter().any(|&k| iconst_of(f, k).is_some_and(|(_, v)| v < 1u128 << (narrow.bits() - 1))));
                if nonnegative {
                    let cmp = InstData::VIcmp { cc: IntCC::Sgt, shape, args: [x, zero] };
                    push(f, &mut self.vb_insts, cmp, shape.vec_type())
                } else {
                    let cmp = InstData::VIcmp { cc: IntCC::Eq, shape, args: [x, zero] };
                    let eq = push(f, &mut self.vb_insts, cmp, shape.vec_type());
                    push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: eq }, shape.vec_type())
                }
            }
            _ => return None,
        };
        let x = self.vec(f, src, u);
        let masked = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape, args: [m, x] }, shape.vec_type());
        Some(self.emit_resize_int(f, masked, narrow, ty, false))
    }
}

/// A private, parameterless arm containing only total integer operations.
/// No reads (even notrap), assertions, divisions or other effects may be
/// speculated. See Wave29Sort.trial_loop.
fn candidate(f: &Function, head: Block) -> Option<Block> {
    use BinaryOp::*;
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(f.terminator(head)?) else { return None };
    for (arm, h) in [(then_dest.block, else_dest.block), (else_dest.block, then_dest.block)] {
        if arm == head || h == head || h == arm || !f.block_params(arm).is_empty() || f.block_params(h).len() != 2 {
            continue;
        }
        let (&last, body) = f.block_insts(arm).split_last()?;
        if !matches!(*f.inst(last), InstData::Jump { dest } if dest.block == h)
            || !matches!(*f.inst(f.terminator(h)?), InstData::Brif { .. })
            || edges_to(f, f.terminator(h)?, head) != 1
            || !body.iter().any(|&i| matches!(f.inst(i), InstData::Select { .. }))
        {
            continue;
        }
        if body.iter().all(|&i| {
            matches!(*f.inst(i),
                InstData::Iconst { .. } | InstData::Icmp { .. } | InstData::Select { .. }
                | InstData::Binary { op: Iadd | Isub | Imul | Ushr | Ishl | Band | Bxor | Bor, .. }
            ) && f.value_type(f.first_result(i)).is_int()
        }) {
            return Some(h);
        }
    }
    None
}

/// AVX2 has no full-width i64 multiply. Expose x*(1+2^k) as two
/// vectorizable operations (Wave29Sort.shift_add).
fn expand_mul(f: &mut Function, b: Block) {
    let mut insts = Vec::new();
    for i in std::mem::take(&mut f.blocks[b.index()].insts) {
        if let InstData::Binary { op: BinaryOp::Imul, args: [a, b] } = *f.inst(i)
            && let Some((x, k)) = [(a, b), (b, a)].into_iter().find_map(|(x, c)| {
                let (Type::I64, c) = iconst_of(f, c)? else { return None };
                let d = c.checked_sub(1)?;
                d.is_power_of_two().then_some((x, d.trailing_zeros()))
            })
        {
            let shift = konst(f, &mut insts, Type::I64, u128::from(k));
            let y = push(f, &mut insts, InstData::Binary { op: BinaryOp::Ishl, args: [x, shift] }, Type::I64);
            f.insts[i.index()] = InstData::Binary { op: BinaryOp::Iadd, args: [x, y] };
        }
        insts.push(i);
    }
    f.blocks[b.index()].insts = insts;
}

pub(super) fn try_vectorize(f: &mut Function, cx: &PassCtx, target: Target) -> bool {
    if f.layout.len() > 64 || crate::options().disabled.iter().any(|p| p == "ifconv") {
        return false;
    }
    let Some((b, h)) = f.layout.iter().find_map(|&b| candidate(f, b).map(|h| (b, h))) else { return false };
    if f.blocks[b.index()].cold || f.blocks[h.index()].cold {
        return false;
    }
    let cfg = Cfg::compute(f);
    if cfg.succs(b).iter().any(|&s| s != h && cfg.preds(s) != [b]) {
        return false;
    }
    let mut trial = f.clone();
    if !crate::ifconv::trial_reduction(&mut trial, b) {
        return false;
    }
    crate::run_pass("instcombine", &mut trial, cx);
    crate::run_pass("dce", &mut trial, cx);
    expand_mul(&mut trial, b);
    let cfg = Cfg::compute(&trial);
    let Some(mut plan) = analyze(&trial, &cfg, &[h, b], target) else { return false };
    if !plan.params.iter().any(|p| matches!(p, ParamKind::Red { op: BinaryOp::Iadd, .. })) {
        return false;
    }
    transform(&mut trial, &mut plan, false, false);
    *f = trial;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const FILTER: &str = r#"
func @kernel(i64, i64, i64) -> i64 export target_features "avx2" {
block0(p: i64, n: i64, seed: i64):
  z = iconst.i64 0
  empty = icmp eq n, z
  brif empty, block2(seed), block1(z, seed)
block1(i: i64, acc: i64):
  s = iconst.i64 3
  off = ishl i, s
  ptr = iadd p, off
  x = load.i64 ptr
  mask = iconst.i64 3
  take = band x, mask
  sum = iadd acc, x
  next = select take, sum, acc
  one = iconst.i64 1
  j = iadd i, one
  again = icmp ne j, n
  brif again, block1(j, next), block2(next)
block2(result: i64):
  return result
}
"#;

    const CHAIN: &str = r#"
func @kernel(i64, i64, i64) -> i64 export target_features "avx2" {
block0(p: i64, n: i64, seed: i64):
  z = iconst.i64 0
  jump block1(z, seed)
block1(i: i64, acc: i64):
  more = icmp ult i, n
  brif more, block2, block4
block2:
  one = iconst.i64 1
  j = iadd i, one
  s = iconst.i64 3
  off = ishl i, s
  ptr = iadd p, off
  x = load.i64 ptr
  mask = iconst.i64 63
  key = band x, mask
  take = icmp ne key, mask
  brif take, block3, block1(j, acc)
block3:
  t = imul x, s
  a = iadd t, one
  k = iconst.i64 31
  b = band a, k
  reject = iconst.i64 30
  keep = icmp ne b, reject
  five = iconst.i64 5
  high = ushr a, five
  c = bxor a, high
  d = iadd c, mask
  y = bxor d, k
  sum = iadd acc, y
  valid = select c, sum, acc
  next = select keep, valid, acc
  jump block1(j, next)
block4:
  return acc
}
"#;

    fn check(kernel: &str) {
        let bytes: String = [0u64, 1, 63, 31, 3, u64::MAX, 1 << 63, 0x5555_5555_5555_5555]
            .into_iter().chain((0..65u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            .flat_map(u64::to_le_bytes).map(|x| format!("\\{x:02x}")).collect();
        let src = format!(r#"
data @buf local rodata align 32 = "{bytes}"
{kernel}
func @drive(i64, i64) -> i64 export {{
block0(n: i64, seed: i64):
  p = symbol_addr @buf
  r = call @kernel(p, n, seed)
  return r
}}
"#);
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("kernel").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
        let f = opt.bodies[id.index()].as_mut().unwrap();
        crate::run_pass("loop_vectorize", f, &cx);
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i),
            InstData::VBinary { op: BinaryOp::Iadd, shape: VecShape::I64x4, .. })), "{f}");
        verify_module(&opt).unwrap();
        let drive = opt.decls.func_by_name("drive").unwrap();
        for n in 0..=73 {
            for seed in [0, -1, i64::MAX, i64::MIN] {
                let args = [Val::i64(n), Val::i64(seed)];
                let before = run_outcome(&orig, drive, &args, 10_000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&opt, drive, &args, 10_000)).unwrap();
            }
        }
    }

    #[test]
    fn predicated_reductions_match_every_scalar_tail() {
        check(FILTER);
        // A sign-bit test must remain != 0. A positive test would drop
        // all negative inputs. Also check the zero arm on the other edge.
        check(&FILTER.replace("mask = iconst.i64 3", "mask = iconst.i64 -9223372036854775808"));
        check(&FILTER.replace("select take, sum, acc", "select take, acc, sum"));
        check(&FILTER.replace("s = iconst.i64 3", "s = iconst.i64 2")
            .replace("load.i64", "load.i32").replace("mask = iconst.i64", "mask = iconst.i32")
            .replace("sum = iadd acc, x", "wide = uext.i64 x\n  sum = iadd acc, wide"));
        check(CHAIN);
        check(&CHAIN.replace("imul x, s", "imul nine, x")
            .replace("t = imul", "nine = iconst.i64 9\n  t = imul"));
        check(&CHAIN.replace("block3, block1(j, acc)", "block1(j, acc), block3"));
        // x*63 is no 1+2^k for expand_mul: the lanes multiply (Wave29Mul64.lower_correct).
        check(&CHAIN.replace("imul x, s", "imul x, mask"));
    }

    #[test]
    fn failed_trial_leaves_the_scalar_branch_intact() {
        // This three-instruction arm fits ifconv's budget and the entry
        // reference covers the load. Only the trial's integer whitelist
        // excludes the arm before vector analysis.
        const LOAD_ARM: &str = r#"
func @kernel(i64, i64, i64) -> i64 export target_features "avx2" {
  deref_args 0 8
block0(p: i64, n: i64, seed: i64):
  z = iconst.i64 0
  jump block1(z, seed)
block1(i: i64, acc: i64):
  more = icmp ult i, n
  brif more, block2, block4
block2:
  one = iconst.i64 1
  j = iadd i, one
  s = iconst.i64 3
  off = ishl i, s
  ptr = iadd p, off
  x = load.i64 ptr
  brif x, block3, block1(j, acc)
block3:
  flag = load.i64 notrap p
  sum = iadd acc, x
  next = select flag, sum, acc
  jump block1(j, next)
block4:
  return acc
}
"#;
        for src in [
            LOAD_ARM.to_owned(),
            CHAIN.replace("imul x, s", "udiv s, x"),
            CHAIN.replace("imul x, s", "load.i64 x"),
            CHAIN.replace("load.i64 ptr", "load.i64 volatile ptr"),
            CHAIN.replace("avx2", "sse2"),
        ] {
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[0].as_mut().unwrap();
            let before = f.to_string();
            if src == LOAD_ARM {
                let head = f.layout[2];
                assert!(crate::ifconv::trial_reduction(&mut f.clone(), head));
                assert!(candidate(f, head).is_none());
            }
            assert!(!crate::run_pass("loop_vectorize", f, &cx));
            assert_eq!(before, f.to_string());
        }
    }
}
