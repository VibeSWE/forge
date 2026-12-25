use forge_aarch64::abi::Platform;
use forge_aarch64::inst::MInst;
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_ir::{parse::parse_module, verify::verify_module};

fn structured_ops(src: &str) -> Vec<u32> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    Lower {
        f, decls: &m.decls, c: &mut c, platform: Platform::Darwin,
        lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0,
    }.run().unwrap();
    c.insts.iter().filter_map(|i| match *i {
        MInst::VecLdSt { word, first: 28, .. } => Some(word),
        _ => None,
    }).collect()
}

#[test]
fn complete_three_stream_permutations_only() {
    for split in [true, false] {
        let mut src = String::from("func @f(i64, i64, i64, i64) export {\nblock0(p: i64, a: i64, b: i64, c: i64):\n");
        let packed = ["p+4", "p+20", "p+36"];
        let planar = ["a", "b", "c"];
        let (from, to) = if split { (packed, planar) } else { (planar, packed) };
        for (k, addr) in from.iter().enumerate() {
            src.push_str(&format!("  l{k} = load.v128 notrap {addr}\n"));
        }
        for (k, addr) in to.iter().enumerate() {
            let mut ab = [0; 16];
            let mut out = [0; 16];
            for j in 0..16 {
                let g = 16 * k + j;
                let i = if split { 3 * j + k } else { (g % 3) * 16 + g / 3 };
                if i < 32 {
                    ab[j] = i;
                    out[j] = j;
                } else {
                    out[j] = i - 16;
                }
            }
            src.push_str(&format!("  ab{k} = shuffle l0, l1, {ab:?}\n  v{k} = shuffle ab{k}, l2, {out:?}\n  store notrap v{k}, {addr}\n"));
        }
        src.push_str("  return\n}\n");
        assert_eq!(structured_ops(&src), [if split { 0x4c40_4000 } else { 0x4c00_4000 }]);
        for bad in [
            src.replacen("[0,", "[1,", 1),
            src.replace("p+36", "p+37"),
            src.replace("  l2 =", "  store notrap l0, a\n  l2 ="),
            src.replace("  return", "  store notrap ab0, b\n  return"),
            src.replacen("notrap", "volatile", 1),
            src.replace("  store notrap v1,", "  fence seqcst\n  store notrap v1,"),
            src.replace("  return", "  return l0").replace(") export", ") -> v128 export"),
        ] {
            assert!(structured_ops(&bad).is_empty(), "{bad}");
        }
    }
}
