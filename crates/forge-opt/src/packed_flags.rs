//! Test packed flag fields in their original word rather than extracting a
//! shared byte into a separate live register. Restrict the rewrite to fields
//! used exclusively in zero/nonzero tests and masks fitting an x86 immediate.

use forge_ir::*;
use crate::{OptLevel, PassCtx};
use crate::util::*;

#[derive(Clone, Copy)]
struct Site {
    block: Block,
    user: Inst,
    masked: Value,
    shift: Value,
    raw: Value,
    bits: u128,
    field: Value,
}

pub(crate) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != OptLevel::O3 || !cx.decls.x86_64 || f.opt_size.level() != 0
        || f.layout.len() < 2
    {
        return false;
    }
    let mut sites = Vec::new();
    for &block in &f.layout {
        for &user in f.block_insts(block) {
            let masked = match *f.inst(user) {
                InstData::Brif { cond, .. } => f.resolve(cond),
                InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [a, b] } => {
                    if iconst_of(f, a).is_some_and(|(_, k)| k == 0) { f.resolve(b) }
                    else if iconst_of(f, b).is_some_and(|(_, k)| k == 0) { f.resolve(a) }
                    else { continue }
                }
                _ => continue,
            };
            let Some(&InstData::Binary { op: BinaryOp::Band, args: [a, b] }) = f.value_inst_data(masked) else { continue };
            let (field, bits) = if let Some((_, k)) = iconst_of(f, b) { (f.resolve(a), k) }
                else if let Some((_, k)) = iconst_of(f, a) { (f.resolve(b), k) }
                else { continue };
            if f.value_type(field) != Type::I8 || bits == 0 { continue; }
            let Some(&InstData::Unary { op: UnaryOp::Trunc, arg: shift, .. }) = f.value_inst_data(field) else { continue };
            let shift = f.resolve(shift);
            let Some(&InstData::Binary { op: BinaryOp::Ushr, args: [raw, count] }) = f.value_inst_data(shift) else { continue };
            let raw = f.resolve(raw);
            if !matches!(f.value_type(raw), Type::I32 | Type::I64) { continue; }
            let Some((_, count)) = iconst_of(f, count) else { continue };
            // Only low word/dword immediates; the source byte must be fully
            // present and no shift-count normalization is needed.
            if !matches!(count, 8 | 16 | 24) { continue; }
            let bits = bits << count;
            sites.push(Site { block, user, masked, shift, raw, bits, field });
        }
    }
    // A field needs two tests: without them, spare the use counts.
    if sites.len() < 2 { return false; }
    let uses = use_counts(f);
    sites.retain(|s| uses[s.masked.index()] == 1 && uses[s.shift.index()] == 1);
    let mut groups = vec![0u32; f.values.len()];
    for s in &sites {
        groups[s.field.index()] += 1;
    }
    sites.retain(|s| groups[s.field.index()] >= 2 && groups[s.field.index()] == uses[s.field.index()]);
    if sites.is_empty() { return false; }
    // A field with many cold users can increase text size due to wider
    // immediates. Require an actual hot profile for larger groups.
    sites.retain(|s| groups[s.field.index()] <= 4 || crate::pgo::has_hot_pgo(f));
    if sites.is_empty() { return false; }
    for Site { block, user, masked, raw, bits, .. } in sites {
        let ty = f.value_type(raw);
        let (ki, kv) = make_const(f, ty, bits).unwrap();
        let (mi, mv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [raw, kv] }, ty);
        let pos = f.block_insts(block).iter().position(|&i| i == user).unwrap();
        let mut inserted = vec![ki, mi];
        let data = match *f.inst(user) {
            InstData::Brif { then_dest, else_dest, .. } => InstData::Brif { cond: mv, then_dest, else_dest },
            InstData::Icmp { cc, .. } => {
                let (zi, zv) = make_const(f, ty, 0).unwrap();
                inserted.push(zi);
                InstData::Icmp { cc, args: [mv, zv] }
            }
            _ => unreachable!(),
        };
        debug_assert_eq!(uses[masked.index()], 1);
        f.blocks[block.index()].insts.splice(pos..pos, inserted);
        f.insts[user.index()] = data;
    }
    crate::dce::dce(f);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{parse::parse_module, verify::verify_module};
    use forge_interp::{Val, check_refines, run_outcome};

    /// Every use of the field has to be a test, and every test the only use
    /// of its masked value.
    #[test]
    fn a_field_needs_two_tests_and_no_other_use() {
        for (tests, extra, folds) in [
            (&[3][..], "", false),
            (&[3, 64], "", true),
            (&[3, 64, 128], "", true),
            (&[3, 64], "  other = bxor field, field\n", false),
            (&[3, 64], "  other = bxor t0, t1\n", false),
            (&[3, 64], "  other = trunc.i8 flags\n", false),
        ] {
            let mut body = String::new();
            for (n, mask) in tests.iter().enumerate() {
                body += &format!("  k{n} = iconst.i8 {mask}\n  t{n} = band field, k{n}\n  brif t{n}, block{0}, block9\nblock{0}:\n", n + 1);
            }
            let result = if extra.is_empty() { "one" } else { "other" };
            let src = format!(
                "func @f(i64) -> i8 export {{
block0(raw: i64):
  amount = iconst.i64 16
  flags = ushr raw, amount
  field = trunc.i8 flags
{body}  one = iconst.i8 1
{extra}  return {result}
block9:
  zero = iconst.i8 0
  return zero
}}
"
            );
            let before = parse_module(&src).unwrap();
            verify_module(&before).unwrap();
            let mut m = before.clone();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(run(f, &cx), folds, "{src}\n{f}");
            verify_module(&m).unwrap();
            for byte in 0..256i64 {
                let args = [Val::i64(!(255 << 16) | (byte << 16))];
                check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn shared_flag_field_keeps_zero_tests_only() {
        for shift in [8, 16, 24, 32] {
            for escape in [false, true] {
                let tail = if escape { "return field" } else { "return result" };
                let src = format!(r#"
func @f(i64) -> i8 export {{
block0(raw: i64):
  amount = iconst.i64 {shift}
  flags = ushr raw, amount
  field = trunc.i8 flags
  k0 = iconst.i8 3
  first = band field, k0
  brif first, block1, block2
block1:
  k1 = iconst.i8 64
  second = band field, k1
  z = iconst.i8 0
  result = icmp eq second, z
  {tail}
block2:
  k2 = iconst.i8 255
  return k2
}}
"#);
                let before = parse_module(&src).unwrap();
                let mut m = before.clone();
                m.decls.x86_64 = true;
                let id = m.decls.func_by_name("f").unwrap();
                let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
                let f = m.bodies[id.index()].as_mut().unwrap();
                // In the escape case, second is dead but field escapes as a value.
                assert_eq!(run(f, &cx), !escape && shift != 32, "{f}");
                verify_module(&m).unwrap();
                for byte in 0..256u64 {
                    for other in [0, u64::MAX] {
                        let arg = (other & !(255 << shift)) | (byte << shift);
                        let vals = [Val::i64(arg as i64)];
                        check_refines(&run_outcome(&before, id, &vals, 100), &run_outcome(&m, id, &vals, 100)).unwrap();
                    }
                }
            }
        }
    }
}
