//! Broadcast a lane straight from memory when the original vector load may
//! narrow and the lane sits at the address itself: `ld1r` then replaces the
//! `ldr q` and the `dup`.
use forge_aarch64::encode::{enc_dup_elem, enc_ld1r};
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

/// Where the loaded vector's address comes from.
#[derive(Clone, Copy, Debug)]
enum Base {
    /// The argument `p` itself (`x0`).
    Arg,
    /// A stack slot.
    Slot,
    /// A data symbol.
    Symbol,
    /// `p + 16`.
    Sum,
}

/// `r = shuffle` splatting lane `lane` (of `1 << size` bytes) of
/// `v = load.v128 {flags} {base}{offset}`.
#[derive(Clone, Copy, Debug)]
struct Case {
    size: u8,
    lane: usize,
    flags: &'static str,
    base: Base,
    offset: &'static str,
    /// `shuffle v, v`, or else `shuffle zero, v`.
    same: bool,
    /// A store between the load and the shuffle.
    effect: bool,
    /// A second use of the load.
    escape: bool,
}

impl Case {
    fn new(size: u8, lane: usize) -> Self {
        Case { size, lane, flags: "notrap", base: Base::Arg, offset: "", same: true, effect: false, escape: false }
    }

    fn ir(self) -> String {
        let es = 1 << self.size;
        let other = if self.same { "" } else { " zero = vconst 0, 0\n" };
        let places = (0..16)
            .map(|i| (self.lane * es + i % es + if self.same { 0 } else { 16 }).to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let args = if self.same { "v, v" } else { "zero, v" };
        let (data, slot, def, addr) = match self.base {
            Base::Arg => ("", "", "", "p"),
            Base::Slot => ("", " ss0 = slot 16 align 16\n", " a = stack_addr ss0\n", "a"),
            Base::Symbol => ("data @tbl local rodata align 16 zero 16\n", "", " a = symbol_addr @tbl\n", "a"),
            Base::Sum => ("", "", " k = iconst.i64 16\n a = iadd p, k\n", "a"),
        };
        let pre = if self.effect { " q = iconst.i64 3\n store q, p\n" } else { "" };
        let post = if self.escape { " store v, p\n" } else { "" };
        let (flags, offset) = (self.flags, self.offset);
        format!(
            "{data}func @splat(i64) -> v128 export {{\n{slot}block0(p: i64):\n{def} v = load.v128 {flags} {addr}{offset}\n{other}{pre} r = shuffle {args}, [{places}]\n{post} return r\n}}"
        )
    }
}

/// Compiles `c` for each AArch64 target. With `fold`, expects `ld1r` from
/// `[x0]` and no `dup`; otherwise expects no `ld1r` and a `dup` of the lane.
fn check(c: Case, fold: bool) {
    let ir = c.ir();
    let m = parse_module(&ir).unwrap_or_else(|e| panic!("{e}: {ir}"));
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
        let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
        let words: Vec<u32> = cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let ld1r = words.iter().any(|w| w & !0x3ff == enc_ld1r(c.size, 0, 0));
        let ld1r_x0 = words.iter().any(|w| w & !0x1f == enc_ld1r(c.size, 0, 0));
        let dup = words.iter().any(|w| w & !0x3ff == enc_dup_elem(c.size, 0, 0, c.lane as u8, false));
        if fold {
            assert!(ld1r_x0 && !dup, "{triple}: want ld1r from [x0], no dup: {words:08x?}\n{ir}");
        } else {
            assert!(!ld1r && dup, "{triple}: want ldr q + dup, no ld1r: {words:08x?}\n{ir}");
        }
    }
}

#[test]
fn lane_at_the_address_splats_from_memory() {
    for size in 0..4 {
        for same in [false, true] {
            check(Case { same, ..Case::new(size, 0) }, true);
        }
    }
    // A negative load offset that puts the lane back at the address.
    check(Case { offset: "-4", ..Case::new(2, 1) }, true);
}

#[test]
fn lane_away_from_the_address_keeps_ldr_and_dup() {
    for size in 0..4 {
        let last = 16 / (1 << size) - 1;
        for same in [false, true] {
            check(Case { same, ..Case::new(size, last) }, false);
            check(Case { same, offset: "+16", ..Case::new(size, 0) }, false);
        }
    }
}

#[test]
fn slot_symbol_and_sum_addresses_keep_ldr_and_dup() {
    for base in [Base::Slot, Base::Symbol, Base::Sum] {
        for size in 0..4 {
            check(Case { base, ..Case::new(size, 0) }, false);
        }
    }
}

#[test]
fn trapping_volatile_shared_and_effect_separated_loads_keep_their_form() {
    let c = Case::new(1, 0);
    check(Case { flags: "", ..c }, false);
    check(Case { flags: "notrap volatile", ..c }, false);
    check(Case { escape: true, ..c }, false);
    check(Case { effect: true, ..c }, false);
}
