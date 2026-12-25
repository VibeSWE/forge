use forge_aarch64::abi::Platform;
use forge_aarch64::inst::{MInst, VecOp3};
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;
use forge_opt::{InlinePolicy, OptLevel, optimize_module_hooked_for_target};

const SPLIT_SRC: &str = r#"
func @kernel(i64, i64, i64, i64, i64) export {
  noalias_args 0 1 2 3
block0(src: i64, r: i64, g: i64, b: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  sn = nonnull.i64 src
  rn = nonnull.i64 r
  gn = nonnull.i64 g
  bn = nonnull.i64 b
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  next = iadd i, one
  i3 = imul i, three
  sp = iadd sn, i3
  rp = iadd rn, i
  gp = iadd gn, i
  bp = iadd bn, i
  v0 = load.i8 notrap aligned sp
  v1 = load.i8 notrap aligned sp+1
  v2 = load.i8 notrap aligned sp+2
  store notrap aligned v0, rp
  store notrap aligned v1, gp
  store notrap aligned v2, bp
  jump block1(next)
block3:
  return
}
"#;

const MERGE_SRC: &str = r#"
func @kernel(i64, i64, i64, i64, i64) export {
  noalias_args 0 1 2 3
block0(r: i64, g: i64, b: i64, dst: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  rn = nonnull.i64 r
  gn = nonnull.i64 g
  bn = nonnull.i64 b
  dn = nonnull.i64 dst
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  next = iadd i, one
  i3 = imul i, three
  dp = iadd dn, i3
  rp = iadd rn, i
  gp = iadd gn, i
  bp = iadd bn, i
  v0 = load.i8 notrap aligned rp
  v1 = load.i8 notrap aligned gp
  v2 = load.i8 notrap aligned bp
  store notrap aligned v0, dp
  store notrap aligned v1, dp+1
  store notrap aligned v2, dp+2
  jump block1(next)
block3:
  return
}
"#;

#[test]
fn triple_split_and_merge_lower_to_ld3_st3_after_full_pipeline() {
    for (label, src, expected_word) in [
        ("split", SPLIT_SRC, 0x4c40_4000u32),
        ("merge", MERGE_SRC, 0x4c00_4000u32),
    ] {
        for (target, platform) in [
            ("aarch64-unknown-linux-gnu", Platform::Linux),
            ("aarch64-apple-darwin", Platform::Darwin),
        ] {
            for level in [OptLevel::O2, OptLevel::O3] {
                let mut m = parse_module(src).unwrap();
                optimize_module_hooked_for_target(&mut m, level, None, target, InlinePolicy::Default);
                verify_module(&m).unwrap();
                let id = m.decls.func_by_name("kernel").unwrap();
                let f = m.body(id).unwrap();
                let mut c = LowerCtx::default();
                Lower {
                    f,
                    decls: &m.decls,
                    c: &mut c,
                    platform,
                    lse: true,
                    crc: true,
                    dotprod: false,
                    fp16: true,
                    x18: false,
                    cur_block: 0,
                }
                .run()
                .unwrap();
                let structured: Vec<u32> = c
                    .insts
                    .iter()
                    .filter_map(|i| match *i {
                        MInst::VecLdSt { word, first: 28, .. } => Some(word),
                        _ => None,
                    })
                    .collect();
                let tbls = c
                    .insts
                    .iter()
                    .filter(|i| {
                        matches!(
                            i,
                            MInst::VecTbl2 { .. }
                                | MInst::VecExt { .. }
                                | MInst::VecRRR {
                                    op: VecOp3::Tbl
                                        | VecOp3::Zip1
                                        | VecOp3::Zip2
                                        | VecOp3::Uzp1
                                        | VecOp3::Uzp2
                                        | VecOp3::Trn1
                                        | VecOp3::Trn2,
                                    ..
                                }
                        )
                    })
                    .count();
                assert_eq!(
                    structured,
                    vec![expected_word],
                    "{label} {target} {level:?} failed to lower to ld3/st3 (tbls={tbls}):\n{f}"
                );
                assert_eq!(tbls, 0, "{label} {target} {level:?} fell back to tbl:\n{f}");
            }
        }
    }
}
