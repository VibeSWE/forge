# forge-aarch64

AArch64 backend of Forge (Apple arm64 / DarwinPCS; AAPCS64 differences are
isolated in `abi.rs`). Input: one Forge IR function; output: machine code +
symbolic relocations + compact-unwind encoding (`forge_codegen::CompiledFunction`).

## Pipeline (per function, one thread, all buffers reused)

```
IR Function
  │  forge_codegen::legalize::legalize_i128   (only if the function uses i128)
  ▼
lower.rs + lower/ops.rs    instruction selection → MInst with virtual registers
  │  machine DCE (emit.rs)
  ▼
forge_codegen::regalloc     linear scan with splitting (Wimmer-style)
  ▼
emit.rs                     frame layout, prologue/epilogue, edits (moves),
                            encoding (encode.rs), branch fixups, jump tables
```

### Instruction selection (`lower.rs`, `lower/ops.rs`)

* Blocks are lowered **backwards** (terminator first). A user can fold the
  definition of an operand into itself if it is in the same block, has a
  single use and is pure (loads: no intervening store/call — "side-effect
  colors"). Each IR instruction's code is produced forward into a chunk; the
  chunks are reversed at the end of the block.
* Use counts are kept exact: every IR operand reference becomes exactly one
  of `reg(v)`, `ext32/ext64(v)` or an absorbed immediate (`consume(v)`).
  Definitions whose results end up unused are skipped.
* Fusions: `icmp`/`fcmp` + `brif` → `cmp` + `b.cond`; compares with 0 →
  `cbz/cbnz`; single-bit tests and sign tests → `tbz/tbnz`; overflow flag +
  `brif` → `adds/subs` + `b.vs/b.hs/b.lo`; compare + `select` → `csel/fcsel`,
  `cset`, `csetm`; add/sub/cmp 12-bit (shifted) immediates (negated when
  needed); logical immediates; shifted-register and extended-register
  operands; `madd/msub`; `bic/orn/eon`; addressing modes `[x, #imm]`
  (scaled/unscaled/large), `[x, x, lsl #n]` (also when the shift is shared),
  `[x, w, sxtw|uxtw]`, stack slots `[sp, #off]`; extending loads
  (`ldrsb`, `ldrh`, ...); `mul` by power of two → `lsl`. A `uext`/`sext` of
  a constant is a constant for all of these (unoptimized code widens every
  constant shift and rotate amount: `rotl x, uext(13)` is `ror x, x, #51`).
* Constants: `movz/movn/movk` minimal sequences or `orr #bitmask`; floats via
  `movi d, #0`, `fmov #imm8`, one `mov` + `fmov`, else an `ldr s|d` from the
  function's literal pool (also when rematerialized under pressure). Single-instruction constants are
  rematerialized at each use **in their defining block**; uses in other blocks
  share the definition (so constants hoisted out of loops stay hoisted).
* Switch: dense (≥4 merged ranges, key span < 3·retained cases and < 65,536)
  → bounds check + inline relative jump table (`adr/ldrsw/add/br`); otherwise a
  binary/linear compare tree.
* Critical edges and edges with block arguments out of multi-successor
  blocks get **edge blocks**; empty ones are threaded away at emission.
* Loop rotation by placement: a small loop-header test block is placed after
  its last latch, so loops run one taken branch per iteration.
* Constants inside loops are hoisted to the outermost loop's preheader
  (immediate dominator of the header); forge-opt's LICM deliberately leaves
  constants in place for the backend.
* Single-use pure computations feeding only a `jump`'s block arguments are
  sunk to the jump (so `i + 1` and `i` can share a register).
* Machine DCE removes constant materializations whose uses all folded into
  immediates in later blocks.
* Load/store pairing (`pair_accesses`, after lowering): 4-byte (w, s),
  8-byte (x, d) and 16-byte (q) loads/stores off one base at adjacent offsets
  become `ldp`/`stp` (a load moves up past instructions that write no memory, a
  store down past instructions that touch none, within 12 instructions);
  offsets outside the scaled 7-bit range fall back to two accesses. Loads
  that would read a store in flight stay single (`Forwarding`): Apple cores
  forward a store to a load of the same address and size, but an `ldp` that
  reads part of its bytes from one store waits for it (an M4 Pro runs
  `str x, [p, #8]; ldp x, x, [p]` about 1.5 times slower than the same
  with two `ldr`). A load pair is not made when a store of the 16 live
  instructions before it writes part of its bytes (an `stp` of exactly
  them is fine); the scan stops at calls and other barriers and follows
  unconditional jumps back (unoptimized code reloads what it has just
  stored, across blocks). `FORGE_NO_FORWARD_AWARE_PAIRING=1` pairs them
  all.
* MemOp: inline `ldp/stp` + overlapping tail for constant lengths up to 384
  bytes (`memcpy`), 192 bytes (`memset`), or 16 bytes (`memmove`); otherwise
  calls `memcpy/memmove/memset`.
* Atomics (LSE): `ldadd/ldclr/ldeor/ldset/ldsmax/ldsmin/ldumax/ldumin/swp`
  with `a/l/al` suffixes, `cas` via x16, `nand` via a CAS loop, `ldar/stlr`,
  `dmb ish` / `dmb ishld`.
* Vector instructions (`lower/vec.rs`, NEON on q registers):
  * lane-wise ops map 1:1 (`add/sub/mul/and/orr/eor/smin/.../fadd/.../
    fminnm/fmaxnm/frint*/scvtf/fcvtzs/...`); `bic/orn` folds, `mla/mls`
    for `acc ± x*y` (8-32-bit lanes); i64x2 `imul` is scalarized (2 `mul`),
    i64x2 min/max are `cmgt/cmhi` + `bsl`; `select(x cc y, x, y)` becomes
    `smin/smax/umin/umax`.
  * long ops: a multiply whose operands are lanes half as wide, both zero-
    or both sign-extended (a shuffle with zero, a shift pair, a constant
    that fits; what `vmull`/`vmlal` become), is `umull/smull` (`2` for the
    high halves), `umlal/smlal` under an add; `band(t, low) + ushr(t, w)`
    and `sshr(ishl(t, w), w) + sshr(t, w)`, the widening add of the lanes
    of `t` in pairs, are `uaddlp/saddlp`, `uadalp/sadalp` onto an
    accumulator, and `udot/sdot` by ones for bytes summed into 32-bit lanes
    where the target has DotProd (Apple Silicon; `FORGE_AARCH64_DOTPROD=0/1`).
    `vselect(a < b, b - a, a - b)` is `uabd/sabd` (lanes of 8 to 32 bits).
  * shifts: constant splat amounts → `shl/ushr/sshr #imm` (modulo the lane
    width, 0 = move); other constants → `ushl/sshl` by a (negated) constant;
    variable → `and` with lanes-1, `neg` for right shifts, `ushl/sshl`.
  * compares: `cmeq/cmgt/cmge/cmhi/cmhs` (operands swapped for lt/le,
    `ne` = `mvn(cmeq)`), `#0` forms and `cmtst` against zero vectors,
    `fcmeq/fcmgt/fcmge` (+ `#0`), ord/uno = `fcmeq x, x` (and'ed).
  * `vselect`: one `MInst::VecBsl`, emitted as `bsl`, `bit` or `bif`
    depending on which operand the allocator put in rd (a reuse hint asks
    for that, `INST_REUSE_HINT`); `mov` + `bsl` otherwise. Inverted masks
    (`vbnot`, `ne`/`uno` compares) swap the arms; constant zero/ones arms
    give `and/bic/orr/orn`.
  * splat: `dup` from a GPR or lane 0, `ld1r` for a single-use load,
    constants via the constant path. extractlane: `umov` / `fmov w|x`
    (lane 0), float lane 0 is a register alias (`VecLane0`, free when
    coalesced), other float lanes `mov s|d, v.T[i]`; a single-use vector
    load becomes a scalar load. insertlane: `ins` from a GPR or straight
    from another vector's lane (`mov v.T[i], v.T[j]`).
  * shuffles: identity (move), dup lane, zip1/2, uzp1/2, trn1/2 (either
    operand order), ext, rev16/32/64, one-lane `ins`, else `tbl` (single
    source, or a zero-vector operand via out-of-range indices) or
    `tbl` + `tbx` (two sources, no consecutive-register constraint).
  * pairwise ops: a lane-wise op of the even and the odd lanes of `x:y`
    (two single-use shuffles, also of one vector with itself in the
    single-source form the shuffle canonicalization leaves; the odd lanes
    first for integers) is `addp`, `umaxp/uminp/smaxp/sminp` (8-32-bit
    lanes) or `faddp` (f32x4/f64x2) of `x, y`: what `vpaddq`/`vpmaxq`
    become (`umaxp v, v, v` reduces a 64-byte block in `memchr`).
  * reductions: `addv` / `addp d`, `s|u min|max v` (i64x2: scalar `cmp` +
    `csel`), f64x2 `faddp/fminnmp/fmaxnmp d`, f32x4 `fadd` strictly ordered
    (`faddp s` + 2 × `mov s, v.s[i]; fadd`), f32x4 min/max `fminnmv/
    fmaxnmv`.
  * `fmin/fmax` (scalar and vector, and min/max reductions) first quiet
    operands that may be signaling NaNs (`fminnm x, x, x`, skipped for
    results of float arithmetic and non-sNaN constants): Rust's min/max
    ignore sNaN like qNaN, `fminnm` does not. Once quieted, the pairwise
    `fminnmv` order gives exactly the IR's sequential fold.
  * 128-bit constants (`VecLoadConst`, rematerializable): `movi/mvni/fmov`
    immediates, `fneg` of one (sign masks), `mov w16 + dup`, else an
    `ldr q` from a literal pool appended (16-byte aligned) after the
    function; beyond ±1 MiB the function is re-emitted building constants
    from x16. Constants created by the lowering (masks, `tbl` indices) are
    hoisted to the loop preheader (`late_consts`), like IR constants.
* `v128` values: `load.v128`/`store` → `ldr/str q` with every address mode (`[x, #imm]`
  scaled by 16, `ldur/stur q` for other offsets in ±256, x17 otherwise;
  `[x, x, lsl #4]`, `[x, w, sxtw]`, stack slots); copies → `mov vd.16b,
  vn.16b`. `bitcast` v128↔i128 arrives from the i128 legalizer as a
  two-result `bitcast.i64` (→ `fmov x_lo, d` + `mov x_hi, v.d[1]`, each only
  if used) and a `bor` with a v128 result (→ `fmov d, x_lo` + `mov v.d[1],
  x_hi`, `xzr` for zero halves); see `forge_codegen::legalize`.

### Narrow-integer invariant

`i8`/`i16`/`i32` values live in 64-bit registers whose bits above the type
width are **undefined**. Operations whose result depends on those bits
extend explicitly: compares (first operand extended, second via the
extended-register `cmp` form), division/remainder, right shifts and rotates,
`clz/ctz/popcnt/bitrev/bswap`, min/max, int→float, `uext/sext`, switch
selectors, narrow overflow ops, call arguments / returns with `ArgExt`
(Darwin: extended to 32 bits by the caller). `trunc` is free (register
alias). Values known to be zero-extended (narrow loads, compare results,
`uext`, masked `and`, constants, atomics, 32-bit shifts and rotates but by
a multiple of 32) skip the extension. 32-bit operations use W registers,
but for an `add`/`sub` of 32 bits of a word, `trunc.i32(ushr.i64 w, k)`
(the high half of a pair of `u32` packed in a `u64`): the `x` form
`add x, x, w, lsr #k`, whose low half is the result, and which is not
known to be zero-extended.

### ABI (`abi.rs`; Apple arm64 below, the other platforms in the table further down)

x0–x7 / v0–v7 for arguments and results, `sret` in x8, stack arguments packed
at natural size/alignment (Darwin), C-variadic arguments in 8-byte stack
slots, i128 in two consecutive GPRs (Darwin does not align to an even
register) or a 16-byte stack slot. v128 (`uint8x16_t`, `Simd<u8, 16>`) takes
the next vector register (one q register; the v0–v7 counter is shared with
f32/f64) or, once v0–v7 are used up, a 16-byte aligned 16-byte stack slot
(both ABIs; matches clang); it is returned in the next vector register.
Variadic v128 arguments are rejected. Multiple return values use x0–x7 /
v0–v7 in order; more is an error.

### Register allocation

`forge_codegen::regalloc` (shared by future ISAs): linear scan over live
ranges with holes, SSA path-exploration liveness, splitting/spilling with
next-use heuristics (spill right after the last use before the conflict),
spill store once at the definition, constants rematerialized instead of
spilled, move hints (also through block parameters and ABI registers),
data-flow resolution of edges with parallel-move sequentialization. Allocatable: x0–x15, x19–x28
(caller-saved first, so leaf functions never touch callee-saved registers),
v0–v31 (v8–v15 callee-saved, low 64 bits). Never allocated: **x16/x17**
(emission scratch: parallel-move cycles, stack-to-stack moves, large offsets,
CAS/memcpy expansions; linker veneers clobber them too), **x18** (Apple
platform register), x29 (fp), x30 (lr), sp.

Register classes: `Int` (x registers), `Float` (f32/f64) and `Vector`
(v128). `Float` and `Vector` form one bank (v0–v31) and are allocated
together; every allocator edit carries the class of the moved value, so
vector moves copy all 128 bits (`mov v.16b`, `ldr/str q`). Calls preserve
only the low 64 bits of v8–v15 (`RegEnv::partially_saved`): for `Vector`
values those registers count as clobbered by every call, so a v128 live
across a call is spilled (or kept in its slot) and reloaded, while f32/f64
values keep using v8–v15 across calls. The prologue/epilogue still save only
d8–d15 (low halves), which is all the ABI requires of the callee. Parallel-move
cycles of 64-bit values go through x16; 128-bit cycles go through a
dedicated 16-byte spill slot (allocated only in functions that need it).

### Frame layout (`emit.rs`)

```
  incoming stack args   fp + 16 + off
  saved lr / fp         fp + 8 / fp          (frame-pointer chain always kept)
  callee-saved pairs    fp-16: x19/x20, then x21/x22, ..., d8/d9, ...
  IR stack slots
  spill slots           8-byte units from a 16-byte aligned base; v128
                        slots are 16 B at 16-byte aligned (even) units,
                        the alignment hole is reused by the next 8 B slot
  outgoing args         sp
```

Prologue `stp ..., [sp, #-N]!; stp ...; stp x29, x30, [sp, #cs]; add x29, sp,
#cs; sub sp, sp, #locals`; frames > 4 KiB are probed page by page; slots with
alignment > 16 realign `sp`. Leaf functions without stack use get no frame.
Compact unwind: `UNWIND_ARM64_MODE_FRAME` with the saved pairs, or
`MODE_FRAMELESS` (stack size 0).

### Emission

Edits from the allocator (moves, spills, reloads, constant
rematerializations) are emitted at their gaps. A per-block copy tracker
drops moves whose destination already holds the source value (e.g.
`mov x19, x0 ... mov x0, x19`);
the zero-move edge blocks are skipped and branches retargeted. Branches are
emitted short; if any is out of range (functions > 1 MiB, or `tbz` > 32 KiB),
the function is re-emitted with long forms (inverted branch over `b`).
Relocations: `BRANCH26` for calls, `PAGE21/PAGEOFF12` (+ addend) for local
symbols, `GOT_LOAD_*` for imported and weak symbols, `TLVP_LOAD_*` + call
through the descriptor for thread-locals.

## Platforms (`abi::Platform`, from the triple)

|                          | Darwin                     | Linux (ELF)                          | Windows (COFF, experimental)        |
|--------------------------|----------------------------|--------------------------------------|-------------------------------------|
| x18                      | reserved                   | allocatable (not on Android)         | reserved (TEB)                      |
| variadic arguments       | all on the stack           | like named ones (AAPCS64)            | floats in x registers, whole call   |
| stack arguments          | natural size and alignment | 8-byte slots                         | 8-byte slots                        |
| i128 in registers        | any two                    | even-numbered first                  | even-numbered first                 |
| address of a symbol      | GOT for imports and weak   | GOT for default visibility too       | always direct (no GOT)              |
| thread-locals            | TLV descriptor call        | TLS descriptor call (`TLSDESC`)      | TEB TLS array + `_tls_index`, secrel |
| atomics                  | LSE                        | `ldxr`/`stxr` loops (ARMv8.0)        | `ldxr`/`stxr` loops                 |
| callee-saved pair order  | compact unwind's           | compact unwind's                     | lower register first (unwind codes) |
| unwind tables            | compact unwind             | `.eh_frame` (from the same encoding) | `.pdata` / `.xdata`                 |
| landing pads (LSDA)      | `__gcc_except_tab`         | `.gcc_except_table`, `zPLR` CIE      | not yet (SEH)                       |

The frame has one shape everywhere, so `UnwindInfo::CompactUnwind` is the
frame description on every platform; the ELF and COFF writers expand it
into DWARF CFI and Windows unwind codes, one row or code per prologue
instruction (epilogues are not described, as with compact unwind).

The ELF TLS sequence is the general-dynamic descriptor form (`adrp x0` /
`ldr x1` / `add x0` / `blr x1`, then `mrs tpidr_el0`): linkers relax it to
initial-exec or local-exec in executables, and it is what a shared library
needs. `FORGE_AARCH64_LSE=1` selects the LSE instructions on a target
whose baseline lacks them (`-Ctarget-feature` is not plumbed through).

## Unsupported / known gaps

* i128: atomics and anonymous variadic i128 arguments are rejected with
  `CodegenError::Unsupported` (a fixed `i128` parameter of a variadic call is
  an ordinary `i128` argument). Checked multiplication and signed/unsigned
  high multiplication (`smulhi`/`umulhi`) are legalized to 64-bit operations
  before instruction selection.
* Atomic operations on floats and v128; scalar `select` on v128 (the IR
  verifier rejects it); variadic v128 arguments on Windows ARM64 (its
  variadic home area saves only x0-x7; Darwin and AAPCS64 pass them like
  named ones).
* No `fmla` (the IR has no fused multiply-add). Scalar and vector `fmul`
  support a `.d[i]` multiplier; other by-element forms, `ld1`/`st1` lane
  loads/stores, and `tbl2` are unsupported.
* A 128-bit parallel-move cycle costs a `str q`/`ldr q` pair through the
  stack (no free-register or `eor`-swap cycle breaking).
* Stack frames above 4 GiB are rejected. Same-width spill slots that do not
  interfere share frame space; coloring is capped at 1,024 in-use cells and
  a bounded liveness matrix, with only unused slots removed on fallback.
* No `ldp/stp` merging of accesses narrower than 4 bytes, no `adrp+ldr`
  folding of global loads.
* Very large functions with huge liveness (hundreds of values live across
  thousands of blocks) compile at ~0.6-1M IR insts/s instead of ~3M.
* Stack probes are emitted inline (not `__chkstk`-style calls).

## Tests

* `tests/encoding.rs`: ~200 instruction forms checked bit-for-bit against the
  system assembler (`cc -c -x assembler`), all logical immediates round-tripped.
* End-to-end tests live in `crates/forge/tests/` (IR → object → linked with a
  C/C++ driver → run); `e2e_v128.rs` covers v128 against clang's
  `uint8x16_t`/`__int128`; `e2e_vec_ops.rs` runs every vector (op, shape)
  on edge inputs (NaN/sNaN, ±0, ±inf, INT_MIN, oversized shift amounts,
  every shuffle class) against the interpreter at O0 and O2; `progen`
  programs (`e2e_progen.rs`) mix random vector code into everything.
* `forge-codegen`'s `regalloc::tests::random_vector_programs` checks the
  allocator on random programs mixing 64-bit floats and 128-bit vectors
  (calls clobber the high halves of partially saved registers).
