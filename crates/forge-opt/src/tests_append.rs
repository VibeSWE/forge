//! `append_copy` on buffers that exist already. One loop, in the forms
//! `for &b in src { out.push(b) }` takes after loop rotation, runs before
//! and after the pass over every position of the growth, every overlap
//! and, through `@grow`, an unwind. `@mem` holds the header of the buffer
//! and all its bytes, and is compared whole.

use forge_interp::{Val, check_refines, run_outcome};
use forge_ir::PgoTrust;
use forge_ir::parse::parse_module;
use forge_ir::print::function_to_string;
use forge_ir::verify::{verify_function, verify_module};

use crate::*;

/// `@grow` logs the length, then unwinds if it has no growth left, or
/// moves the bytes to another place with room for three more. `@run` fills
/// `@mem` with a pattern, then the header (capacity, data, length, growths
/// left) and calls `@extend`.
const RUNTIME: &str = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @sink(i64) import nounwind
data @mem local bss align 8 zero 640

func @grow(i64) local {
block0(h: i64):
  cap = load.i64 h
  data = load.i64 h+8
  len = load.i64 h+16
  left = load.i64 h+24
  call @sink(len)
  brif left, block1, block2
block1:
  one = iconst.i64 1
  left1 = isub left, one
  store left1, h+24
  three = iconst.i64 3
  cap1 = iadd cap, three
  store cap1, h
  away = iconst.i64 104
  data1 = iadd data, away
  small = iconst.i64 104
  fits = icmp ult len, small
  brif fits, block3, block2
block3:
  memmove data1, data, len
  store data1, h+8
  return
block2:
  call @__forge_test_throw(len)
  trap 1
}

func @run(i64, i64, i64, i64, i64, i64) export {
block0(cap: i64, len: i64, n: i64, dst: i64, src: i64, left: i64):
  mem = symbol_addr @mem
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  at = iadd mem, i
  seven = iconst.i64 37
  x = imul i, seven
  b = trunc.i8 x
  store b, at
  one = iconst.i64 1
  i1 = iadd i, one
  size = iconst.i64 640
  more = icmp ult i1, size
  brif more, block1(i1), block2
block2:
  store cap, mem
  data = iadd mem, dst
  store data, mem+8
  store len, mem+16
  store left, mem+24
  from = iadd mem, src
  call @extend(mem, from, n)
  return
}
"#;

/// The pointer runs up to the end of the slice, and the byte is read
/// behind the pointer already moved.
const ROTATED: &str = r#"
func @extend(i64, i64, i64) local {
block0(h: i64, src: i64, n: i64):
  first = nonnull.i64 src
  end = iadd n, first
  none = icmp eq end, first
  brif none, block5, block1
block1:
  len0 = load.i64 h+16
  jump block2(first, len0)
block2(cur: i64, len: i64):
  one = iconst.i64 1
  cur1 = iadd one, cur
  b = load.i8 cur1-1
  cap = load.i64 h
  full = icmp eq cap, len
  brif full, block3, block4
block3:
  call @grow(h)
  jump block4
block4:
  data0 = load.i64 h+8
  data = nonnull.i64 data0
  dst = iadd data, len
  store b, dst
  len1 = iadd one, len
  store len1, h+16
  done = icmp eq end, cur1
  brif done, block5, block2(cur1, len1)
block5:
  return
}
"#;

/// An index below a bound, and values of the loop read after it.
const INDEXED: &str = r#"
func @extend(i64, i64, i64) local {
block0(h: i64, src: i64, n: i64):
  zero = iconst.i64 0
  some = icmp ugt n, zero
  brif some, block1, block5
block1:
  len0 = load.i64 h+16
  jump block2(zero, len0, n)
block2(i: i64, len: i64, left: i64):
  at = iadd src, i
  b = load.i8 at
  cap = load.i64 h
  room = icmp ne cap, len
  brif room, block4, block3
block3:
  call @grow(h)
  jump block4
block4:
  data = load.i64 h+8
  dst = iadd data, len
  store b, dst
  one = iconst.i64 1
  len1 = iadd one, len
  store len1, h+16
  i1 = iadd one, i
  down = iconst.i64 -1
  left1 = iadd left, down
  more = icmp ugt n, i1
  brif more, block2(i1, len1, left1), block6
block6:
  call @sink(left1)
  call @sink(i1)
  x = uext.i64 b
  call @sink(x)
  call @sink(dst)
  return
block5:
  return
}
"#;

/// Tested at the top, for a count and for the end of the input, which is
/// 24 bytes: `src.iter().take(n)`.
const TWO_EXITS: &str = r#"
func @extend(i64, i64, i64) local {
block0(h: i64, src: i64, n: i64):
  size = iconst.i64 24
  end = iadd src, size
  len0 = load.i64 h+16
  jump block1(src, n, len0)
block1(cur: i64, left: i64, len: i64):
  brif left, block2, block6
block2:
  done = icmp eq end, cur
  brif done, block7, block3
block3:
  one = iconst.i64 1
  down = iconst.i64 -1
  left1 = iadd left, down
  cur1 = iadd cur, one
  b = load.i8 cur
  cap = load.i64 h
  full = icmp eq len, cap
  brif full, block4, block5
block4:
  call @grow(h)
  jump block5
block5:
  data = load.i64 h+8
  dst = iadd len, data
  store b, dst
  len1 = iadd len, one
  store len1, h+16
  jump block1(cur1, left1, len1)
block6:
  call @sink(cur)
  return
block7:
  call @sink(left)
  call @sink(len)
  return
}
"#;

/// With the turns that are left to the loop after a batch: the last one, if
/// the exit is tested behind it.
const LOOPS: [(&str, i64); 3] = [(ROTATED, 1), (INDEXED, 1), (TWO_EXITS, 0)];

/// The fewest turns that are batched.
const LEAST: i64 = 8;

fn parse(src: &str) -> Module {
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
    verify_module(&m).unwrap_or_else(|e| panic!("input does not verify: {e}"));
    m
}

/// `append_copy` alone, on every function.
fn batch(m: &Module) -> Module {
    let mut m = m.clone();
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    for f in m.bodies.iter_mut().flatten() {
        run_pass("append_copy", f, &cx);
        verify_function(f, Some(&decls)).unwrap_or_else(|e| panic!("{e}\n{f}"));
        assert!(crate::util::find_aliased_operand(f).is_none(), "{f}");
    }
    m
}

fn extend_text(m: &Module) -> String {
    let id = m.decls.func_by_name("extend").unwrap();
    function_to_string(m.body(id).unwrap(), Some(&m.decls))
}

#[derive(Clone, Copy, Debug)]
struct Run {
    cap: i64,
    len: i64,
    n: i64,
    /// Offsets in `@mem` of the data and of the input.
    dst: i64,
    src: i64,
    growths: i64,
}

const START: Run = Run { cap: 40, len: 0, n: 0, dst: 32, src: 520, growths: 3 };

/// Runs the loop before and after the pass. Returns whether bytes were
/// batched, by the instructions executed, and whether the run was valid
/// (the interpreter found nothing undefined in it).
fn same(orig: &Module, new: &Module, r: Run) -> (bool, bool) {
    let id = orig.decls.func_by_name("run").unwrap();
    let word = if orig.decls.ptr_32 { |x| Val::i32(x as i32) } else { Val::i64 };
    let args = [r.cap, r.len, r.n, r.dst, r.src, r.growths].map(word);
    let (a, b) = (run_outcome(orig, id, &args, 100_000), run_outcome(new, id, &args, 100_000));
    check_refines(&a, &b).unwrap_or_else(|e| panic!("{r:?}: {e}\n{new}"));
    let steps = |m: &Module| {
        let mut it = forge_interp::Interpreter::new(m);
        let _ = it.call(id, &args);
        it.steps as i64
    };
    // A turn is 14 instructions or more, and the checks are up to 40.
    (steps(orig) - steps(new) > 14 * LEAST - 60, !matches!(a.result, Err(t) if t.is_ub()))
}

#[test]
fn an_append_with_room_is_one_copy() {
    for (src, own) in LOOPS {
        let orig = parse(&format!("{RUNTIME}{src}"));
        let new = batch(&orig);
        let t = extend_text(&new);
        assert_eq!(t.matches("memcpy").count(), 1, "{t}");
        for len in [0, 1, 5, 16] {
            for n in 0..=24 {
                // Exactly full, with one byte to spare, and with room.
                for cap in [len + n, len + n + 1, 60] {
                    for odd in [0, 1, 3] {
                        let r = Run { cap, len, n, dst: 32 + odd, src: 520 + 2 * odd, ..START };
                        assert_eq!(same(&orig, &new, r), (n - own >= LEAST, true), "{r:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn growth_happens_at_the_same_byte() {
    for (src, _) in LOOPS {
        let orig = parse(&format!("{RUNTIME}{src}"));
        let new = batch(&orig);
        for len in [0, 1, 7] {
            for n in [1, 8, 9, 10, 17, 24] {
                for cap in len..=len + n {
                    // Up to the unwind of the growth that fails, from the
                    // first one on.
                    for growths in 0..=3 {
                        assert!(same(&orig, &new, Run { cap, len, n, growths, ..START }).1);
                    }
                }
            }
        }
        // A length past the capacity is never equal to it: the loop writes
        // on, and it is the loop that does.
        assert_eq!(same(&orig, &new, Run { cap: 3, len: 8, n: 20, ..START }), (false, true));
    }
}

#[test]
fn a_full_buffer_is_left_before_its_data_pointer_is_read() {
    // `Vec::new()`: the data is a dangling pointer until the first growth.
    for (src, _) in LOOPS {
        let orig = parse(&format!("{RUNTIME}{src}"));
        let new = batch(&orig);
        let t = extend_text(&new);
        let copy = t.find("memcpy").unwrap();
        let data = t[..copy].rfind("+8\n").unwrap();
        // The load is in the block that the room check enters.
        assert!(t[..data].rfind("icmp ule").unwrap() < t[..data].rfind("\nblock").unwrap(), "{t}");
        for n in [0, 1, 20] {
            assert!(!same(&orig, &new, Run { cap: 0, len: 0, n, dst: 1, ..START }).0);
        }
    }
}

#[test]
fn overlapping_bytes_are_copied_in_order() {
    // Through raw pointers, an input that the loop itself writes repeats:
    // each byte read is the one stored `distance` turns before.
    for (src, own) in LOOPS {
        let orig = parse(&format!("{RUNTIME}{src}"));
        let new = batch(&orig);
        for n in [9, 16, 24] {
            for distance in -26..=26 {
                let r = Run { len: 4, n, dst: 100, src: 104 - distance, ..START };
                assert_eq!(same(&orig, &new, r), (distance.abs() >= n - own, true), "{r:?}");
            }
        }
    }
}

#[test]
fn bytes_in_the_header_are_copied_one_at_a_time() {
    for (src, _) in LOOPS {
        let orig = parse(&format!("{RUNTIME}{src}"));
        let new = batch(&orig);
        let mut valid_runs = 0;
        for n in [9, 12, 20, 24] {
            for at in 0..32 {
                // The input is the header: the loop reads the length that
                // it has just written.
                let r = Run { n, dst: 200, src: at, ..START };
                assert_eq!(same(&orig, &new, r), (at >= 24, true), "{r:?}");
                // The data is the header: the loop replaces its own
                // capacity, pointer and length.
                let r = Run { n, dst: at, ..START };
                let (batched, valid) = same(&orig, &new, r);
                assert_eq!(batched, at >= 24, "{r:?}");
                valid_runs += i32::from(valid);
            }
        }
        assert!(valid_runs > 8, "{valid_runs}");
    }
}

#[test]
fn an_index_past_its_bound_is_left_to_the_loop() {
    // `for i in 30..n` after rotation, entered whatever `n` is: the bound
    // can be behind, and is then not 2^64 - k turns away. The arguments are
    // known not to overlap and no check of the ranges is left to say so.
    let src = INDEXED
        .replace("  zero = iconst.i64 0\n  some = icmp ugt n, zero\n  brif some, block1, block5", "  zero = iconst.i64 30\n  jump block1")
        .replace("block5:\n  return\n", "")
        .replace("call @grow(h)", "call @sink(len)")
        .replace("block0(h", "  noalias_args 0 1\nblock0(h");
    let orig = parse(&format!("{RUNTIME}{src}"));
    let new = batch(&orig);
    let t = extend_text(&new);
    assert_eq!((t.matches("memcpy").count(), t.matches("brif").count()), (1, 4), "{t}");
    for n in [0, 1, 29, 30, 31, 32, 38, 39, 45] {
        let r = Run { cap: -1, n, src: 480, ..START };
        assert_eq!(same(&orig, &new, r), (n > 30 + LEAST, true), "{n}");
    }
}

#[test]
fn other_loops_are_not_appends() {
    let edits: [(&str, &str, &str); 14] = [
        ("a volatile input", "b = load.i8 cur1-1", "b = load.i8 volatile cur1-1"),
        ("a volatile capacity", "cap = load.i64 h\n", "cap = load.i64 volatile h\n"),
        ("another word read", "  dst = iadd data, len\n", "  x = load.i64 h+24\n  dst = iadd data, len\n"),
        ("another byte written", "  store b, dst\n", "  store b, dst\n  store b, dst+1\n"),
        ("a call in every turn", "  store b, dst\n", "  store b, dst\n  call @sink(len)\n"),
        ("another byte stored", "  store b, dst\n", "  c = iadd b, b\n  store c, dst\n"),
        ("a gap after the bytes", "  store b, dst\n", "  store b, dst+1\n"),
        ("fields that overlap", "data0 = load.i64 h+8", "data0 = load.i64 h+4"),
        ("a header that moves", "cap = load.i64 h\n", "cap = load.i64 cur\n"),
        ("a length not stored", "store len1, h+16", "store len, h+16"),
        ("every other byte", "cur1 = iadd one, cur", "two = iconst.i64 2\n  cur1 = iadd two, cur"),
        ("no capacity test", "full = icmp eq cap, len", "full = icmp eq cap, cur"),
        ("a signed bound", "done = icmp eq end, cur1", "done = icmp sle end, cur1"),
        ("a bound that moves", "done = icmp eq end, cur1", "done = icmp eq len1, cur1"),
    ];
    for (what, from, to) in edits {
        assert!(ROTATED.contains(from), "{what}");
        let t = extend_text(&batch(&parse(&format!("{RUNTIME}{}", ROTATED.replace(from, to)))));
        assert!(!t.contains("memcpy"), "{what}: {t}");
    }
    // One more value that changes by something else than a step.
    let sum = ROTATED
        .replace("jump block2(first, len0)", "jump block2(first, len0, n)")
        .replace("block2(cur: i64, len: i64):", "block2(cur: i64, len: i64, sum: i64):")
        .replace("  done = icmp", "  sum1 = imul sum, cur1\n  done = icmp")
        .replace("block2(cur1, len1)", "block2(cur1, len1, sum1)");
    assert!(!extend_text(&batch(&parse(&format!("{RUNTIME}{sum}")))).contains("memcpy"));
    // Code size comes first.
    let mut small = parse(&format!("{RUNTIME}{ROTATED}"));
    for f in small.bodies.iter_mut().flatten() {
        f.opt_size = forge_ir::OptSize::Size;
    }
    assert!(!extend_text(&batch(&small)).contains("memcpy"));
}

#[test]
fn the_batch_runs_as_often_as_the_loop_is_entered() {
    let mut m = parse(&format!("{RUNTIME}{ROTATED}"));
    let id = m.decls.func_by_name("extend").unwrap();
    let f = m.bodies[id.index()].as_mut().unwrap();
    // `block1` enters the loop.
    let entered = f.layout[1].index();
    let counts: Vec<u64> = (0..f.blocks.len() as u64).map(|k| 10 + k).collect();
    f.pgo_entry_count = Some(20);
    f.pgo_block_counts = counts.clone();
    f.blocks[entered].pgo_trust = PgoTrust::Guess;
    let new = batch(&m);
    let f = new.body(id).unwrap();
    let (old, batched) = f.pgo_block_counts.split_at(counts.len());
    assert_eq!(old, counts);
    assert_eq!(batched, [counts[entered]; 4]);
    assert!(f.blocks[counts.len()..].iter().all(|b| b.pgo_trust == PgoTrust::Guess));
}

#[test]
fn blocks_without_a_count_stay_unknown() {
    use crate::pgo::{PGO_COUNT_UNKNOWN, repair_block_counts};
    let orig = parse(&format!("{RUNTIME}{ROTATED}"));
    let id = orig.decls.func_by_name("extend").unwrap();
    let f = orig.body(id).unwrap();
    let blocks = f.blocks.len();
    // `block1` enters the loop, `block4` stores the byte.
    let (entered, stores) = (f.layout[1].index(), f.layout[4].index());
    assert!(entered < stores);
    // The blocks from `known` on are those of earlier passes.
    for known in 1..blocks {
        let mut m = orig.clone();
        let f = m.bodies[id.index()].as_mut().unwrap();
        f.pgo_entry_count = Some(20);
        f.pgo_block_counts = (0..known as u64).map(|k| 10 + k).collect();
        let mut expected = f.pgo_block_counts.clone();
        expected.resize(blocks, PGO_COUNT_UNKNOWN);
        expected.resize(blocks + 4, expected[entered]);
        let mut new = batch(&m);
        let f = new.bodies[id.index()].as_mut().unwrap();
        assert_eq!(f.pgo_block_counts, expected, "{known}");
        repair_block_counts(f);
        assert!(!f.pgo_block_counts.contains(&PGO_COUNT_UNKNOWN), "{known}");
        assert_ne!(f.pgo_block_counts[stores], 0, "{known}");
    }
}

#[test]
fn the_whole_pipeline_keeps_the_append() {
    for (src, _) in LOOPS {
        let orig = parse(&format!("{RUNTIME}{src}"));
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut new = orig.clone();
            optimize_module(&mut new, level);
            verify_module(&new).unwrap();
            for n in [0, 1, 8, 9, 24] {
                for (cap, len) in [(0, 0), (5, 2), (10, 1), (26, 2), (50, 3)] {
                    for growths in [0, 3] {
                        same(&orig, &new, Run { cap, len, n, growths, ..START });
                    }
                }
                for src in [30, 99, 100, 101, 110] {
                    same(&orig, &new, Run { n, dst: 100, src, ..START });
                }
            }
        }
    }
}

/// `src` with 32-bit addresses and words.
fn narrow(src: &str) -> String {
    src.replace("i64", "i32")
        .replace("h+8", "h+4")
        .replace("h+16", "h+8")
        .replace("h+24", "h+12")
        .replace("mem+8", "mem+4")
        .replace("mem+16", "mem+8")
        .replace("mem+24", "mem+12")
}

#[test]
fn addresses_of_32_bits() {
    for (src, _) in LOOPS {
        let orig = parse(&format!("ptr32\n{}", narrow(&format!("{RUNTIME}{src}"))));
        let new = batch(&orig);
        assert!(extend_text(&new).contains("memcpy"));
        for n in [0, 1, 8, 9, 24] {
            for cap in [0, 4, 4 + n, 60] {
                assert!(same(&orig, &new, Run { cap, len: 4, n, ..START }).1);
            }
            for src in 70..130 {
                assert!(same(&orig, &new, Run { len: 4, n, dst: 100, src, ..START }).1);
            }
        }
    }
}

#[test]
fn fields_on_both_sides_of_the_largest_32_bit_offset() {
    // `@extend` gets an address `below` bytes under the header. The offset
    // of the length is the largest one that fits, or wraps to the smallest:
    // from there to the end of the data field are 2^32 bytes, a size of 0.
    for (below, batches) in [(i32::MAX - 11, true), (i32::MAX - 7, false)] {
        let runtime = narrow(RUNTIME).replace(
            "  call @extend(mem, from, n)\n",
            &format!("  below = iconst.i32 {below}\n  h = isub mem, below\n  call @extend(h, from, n)\n"),
        );
        let at = |field: i32| format!("h{:+}", below.wrapping_add(field));
        for (src, _) in LOOPS {
            let src = narrow(src)
                .replace("h+4", &at(4))
                .replace("h+8", &at(8))
                .replace("load.i32 h\n", &format!("load.i32 {}\n", at(0)))
                .replace("  call @grow(h)\n", &format!("  below = iconst.i32 {below}\n  header = iadd h, below\n  call @grow(header)\n"));
            let orig = parse(&format!("ptr32\n{runtime}{src}"));
            let new = batch(&orig);
            for n in [9, 12, 20, 24] {
                assert!(same(&orig, &new, Run { n, ..START }).1);
                for at in 0..32 {
                    // The input, then the data, in the header.
                    assert!(same(&orig, &new, Run { n, dst: 200, src: at, ..START }).1);
                    same(&orig, &new, Run { n, dst: at, ..START });
                }
            }
            let t = extend_text(&new);
            assert_eq!(t.contains("memcpy"), batches, "{t}");
        }
    }
}
