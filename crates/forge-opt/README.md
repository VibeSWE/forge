# forge-opt

Target-independent optimizer for Forge IR. Two entry points (the contract
used by `forge` and `rustc_codegen_forge`):

* `optimize_module(&mut Module, OptLevel)`: bottom-up inlining over the call
  graph, the per-function pipeline on every function (in parallel), then
  removal of unreferenced `Local` functions.
* `optimize_function(&mut Function, &ModuleDecls, OptLevel)`: the
  per-function pipeline only (no inlining).

Every pass keeps the IR verifier-clean. Every pass is near-linear in the
function size (no O(n²) on blocks/instructions; dominator-scoped tables,
worklists, bitsets, bounded searches).

## Pipelines

The per-function pipeline is split in two phases. `optimize_module` runs the
early phase on every function bottom-up (callees first) before the function
is inlined anywhere, removes the local functions that became unreferenced,
then runs the late phase in parallel on the survivors only (inlined-away
callees never pay for it). `optimize_function` runs both phases.

| level | inlining | early phase | late phase |
|---|---|---|---|
| O0 | none (identity) | – | – |
| O1 | `alwaysinline`; threshold 16 (28 for leaf callees), 55 (95 for leaf and single-call `#[inline]` helpers), 250 for single-call-site local callees, +25% in loops, +4 per constant argument | `ro_args cfg_simplify sroa muldiv instcombine cse memcpyopt dse dce tre cfg_simplify compact` | `ro_args licm muldiv instcombine loop_loads cse memcpyopt dse ifconv eqprop jump_thread dce cfg_simplify loop_idiom rotate countdown promote dce cfg_simplify slice_cmp small_copy fsched chain_resumes layout compact` (`fsched` only reorders blocks at O1: no sinking) |
| O2 | threshold 45 (×2 `inlinehint`, ≥1000 for single-call-site local, +50% in loops, +4 per constant argument) | `ro_args cfg_simplify loop_fill sroa muldiv instcombine cse memcpyopt dse heap2stack eqprop dce deadloop peel tagphi tagsplit heapfwd jump_thread cfg_simplify rewalk instcombine cse dce tre cfg_simplify compact` | `ro_args licm coiv modiv muldiv instcombine loop_loads cse memcpyopt dse heap2stack heapfwd jump_thread loop_unswitch byte_pred ifconv dce cfg_simplify loop_idiom loop_vectorize slp instcombine carry_store dce carry_lanes jump_thread branch_dup rotate countdown promote hoist bump sink dce chain_resumes cfg_simplify heap2stack slice_cmp small_copy reassoc fsched append_copy field_cursor pgo_switch_peel switch_branches merge_ends merge_tails tail_dup addr_sink layout compact` |
| O2, size (`-Copt-level=s` / `z`) | as O2, threshold 20 / 6 (`InlinePolicy::Size` / `MinSize`), ≥120 for single-call-site local on native targets (≥1000 on wasm32) | as O2 without `peel tagsplit branch_dup slice_cmp small_copy` | as O2 without `peel tagsplit loop_unswitch branch_dup slice_cmp small_copy tail_dup byte_pred loop_vectorize slp carry_lanes` |
| O3 | as O2, threshold 110 | as O2 | `ro_args licm coiv modiv unroll cfg_simplify sroa muldiv instcombine cse memcpyopt dse heap2stack heapfwd jump_thread loop_unswitch byte_pred ifconv dce cfg_simplify loop_idiom loop_vectorize runroll sroa instcombine loop_loads range_version carry_store cse memcpyopt dse heapfwd slp dce carry_lanes slp_pairs jump_thread branch_dup rotate countdown promote hoist bump sink guarded_args merge_steps dce chain_resumes cfg_simplify heap2stack slice_cmp small_copy reassoc fsched append_copy field_cursor pgo_switch_peel switch_branches merge_ends merge_tails tail_dup addr_sink layout compact` |

The vectorizers run after if-conversion (single-block bodies) and full
unrolling (straight-line code for SLP), like LLVM's late placement.
At O3 on x86-64 and SIMD128-enabled wasm32, the loop vectorizer also widens
contiguous unsigned i32 loads for read-only i64 reductions, including products.
On 64-bit targets a sum wider than its elements (`u8` bytes added to a `u32`,
`i16` samples to an `i64`) keeps the element's lanes for the loads and adds
them to the accumulator in pairs, the lane width doubling up to the sum's; at
O3 a loop that only reduces is interleaved by four while its vectors fit the
registers, with a second vector loop of one vector a trip before the scalar one.
`FORGE_VECTORIZE=0` takes them out of the pipelines. Together they cost
about 1% of optimizer time (synbench, regex + serde_json). On wasm32 they
run only in modules marked `wasm_simd` (`-Ctarget-feature=+simd128`, as
`cfg(target_feature = "simd128")` sees it), at speed levels, and emit only
what the SIMD128 lowering has (`vectorize::wasm_simd_ok`).

Before inlining, `call_indirect` of a known function is devirtualized. A pass
that already ran without changing anything is skipped if nothing changed
since (passes are deterministic, so this is exact).

## Module driver and inliner (`inline.rs`)

* Call graph from direct `call`s, SCCs with Tarjan. Calls inside an SCC
  (recursion) are never inlined.
* Scheduling: a function is processed once all its callees in other SCCs
  are final. Worker threads pull ready functions from a queue
  (dependency counting), so independent functions (and whole independent
  sub-graphs) run in parallel; only call chains serialize. Small modules
  (< 20k instructions) run on the calling thread.
* Per function: devirtualize, inline, early phase. The callee cost is
  measured on its early-phase body (constants, jumps, returns are free;
  calls cost 2 + args/2).
* Constant arguments: a call that passes constants is charged what they
  leave of the body (`pruned_cost`), as the caller's pipeline will leave
  the copy. The integers they decide are computed (`i & 1`, `i + 1 < 10`),
  a `brif` or `switch` on one is a jump to its one successor and only the
  blocks reached that way count, and a stack slot that only loads and
  stores see is free when only constants are stored to it and each of its
  loads reads bytes that its own block filled before (the `[u32; 8]` behind
  a `_mm256_set_epi32`). A fill in another block does not count: after a
  join it is on some of the paths to the load, and in a loop header the
  body may have stored something else since. The copies of one callee in one
  caller are limited only above a cost of 24 (45 in loops), so this decides
  whether a helper specialized by an index or a mode goes in at every site
  or at two of them: curve25519-dalek's AVX2 field arithmetic calls
  `carry(&mut z, i)` eleven times per reduction (64, and 12 with `i`
  known; 39 when only `brif`s on a parameter were followed) and
  `shuffle`/`blend` with a constant lane pattern (355 and 95; 15 and 20,
  from 80 and 50).
* The limit of two copies does not refuse, in a loop or in a function
  called from one, a site that runs with a copy already taken: the calls of
  one block, of blocks that jumps alone join, and of what follows an inlined
  call all run when the first does, and a copy for two of them leaves every
  iteration with a call (the 32 `sha256_digest_round_x2` and 12 schedule
  steps of a SHA-256 block, which pass `[u32; 4]` through memory as calls:
  2.4x LLVM's time with two of each inlined, 1.1x with all). Outside loops
  the limit holds. A large caller (`BIG_CALLER`) judges a call with constant
  arguments on what the constants leave of the callee, as the threshold
  does (`sha1_digest_round_x4` with its round index: one arm of four).
* Never inlined: `noinline`, variadic, signature mismatch, recursion.
  Skipped unless `alwaysinline`: `cold` or `noreturn` callees, call sites in
  cold blocks (flagged cold, ending in `trap`, or calling cold/noreturn).
  Cleanup code (the blocks only reached through an unwind edge) takes
  callees of cost at most 45: out-of-line drop glue takes the address of the
  local it drops, which keeps the local in memory and lets what it owns
  escape, so `heap2stack`/`heapfwd` would keep an allocation that the
  `panic=abort` build removes.
* Rare call sites, at O3: a static estimate gives every block the share
  of its function's calls that reach it. A `switch` (a `match` on an enum,
  a `?`, an `if let`) divides evenly among its targets that are not cold,
  a merge takes its most frequent side, a `brif` does not divide, back
  edges are ignored. A call outside loops at 1/8 or less (behind three
  enum tests, or in an arm of a wide `match`) takes callees up to the O2
  threshold only (45, ×2 `inlinehint`, +4 per constant argument);
  `alwaysinline`, single-call-site and dropped-result callees are
  exempt. In an arm of a wide `match` (1/16 or less) of a caller past 150,
  a single-call-site callee is held to 90 (45 with a loop or a large
  frame) when it is heavy; when a loop or a recursion runs the caller,
  only a callee with a loop of its own above 90 is (a protobuf
  `merge_field` keeps its nested decoders out of line, an interpreter
  keeps its straight-line opcodes). synbench `__text` −1.5%, realworld −0.9%; cycles −0.16% /
  +0.23% (median of paired runs), instructions −0.17% / +0.14%; 3.7%
  less optimizer time on syn. (Dividing at `brif` as well, cutoff 1/4:
  −3.7% `__text` and +0.65% instructions; a 1/16 cutoff: −1.0%.)
* Growth cap per caller: max(4 × original, original + 3000), at most 60k
  (`alwaysinline` up to 200k).
* Cloning remaps values, blocks, stack slots, signatures and switch tables;
  `return` becomes a jump to a continuation block whose params are the call
  results; inlined blocks are laid out right after the call site.
* Recursive cycles are cut at their members larger than 40 instructions
  (calls of them from inside the cycle are never inlined), except at a
  local function of at most 250 instructions with one call site and no
  other reference: every cycle through it goes through its caller, so it
  is inlined there like any single-call-site function and disappears
  (syn's `pat_struct`, `stmt_local`, the `surround` closures of
  `to_tokens`). The bodies go through the early phase again in their
  caller: 1.3% more optimizer time on syn.
* Tiny callees, at O2 and O3, in the late phase's workers: a body that
  costs at most its call + 2 (a constant, a field, a forwarded call) is
  inlined at every call left of it, whatever kept the first round away (a
  cold block, a recursive family, a callee that only became known when a
  function pointer argument was inlined: `Token::peek` and `Token::display`
  in syn's `Lookahead1::peek`). A body of cost up to 24 whose address is not
  taken follows when its call sites together grow by no more than the body
  plus 24, what a function costs besides its body (symbol, unwind entry).
  `cold`, `noreturn` and `noinline` callees stay (a call of the first two
  marks its block as cold). Changed functions rerun `cfg_simplify`; the
  functions left without a reference are removed. synbench: 176 functions
  fewer, file −1.5%, for 0.6% more optimizer time.
* Afterwards `Local` functions with no remaining references (direct calls,
  `symbol_addr`, data relocations) get their body removed (`bodies[id] =
  None`, declaration kept).

## A frame only where it is needed (`fastpath.rs`)

A function that calls something somewhere saves the link register and its
callee-saved registers on every entry, also on the entries that return
before any call: a destructor that tests a tag first, a lookup whose miss
allocates, a `try_take_n` whose error path formats. `fastpath` runs once per
module at O2/O3, after the late pipeline and `cold_outline` (every inlining
decision is made), and splits such a function in two:

* the function keeps the blocks that reach a `return` through blocks that
  need no frame (no call, nothing that lowers to one: memory operations,
  thread-local addresses, 128-bit arithmetic; no use of a stack slot's
  address) and are not cold. A block of the rest that they enter becomes
  `return call @f.slow(..)`, which the code generators emit as a tail
  call: the kept half is a leaf, and its values stay in the registers a
  call would clobber;
* `f.slow` (local, never inlined) is a copy of the function entered at
  those blocks, with a selector when there are several. Its parameters
  are the values live where it is entered: the function's own parameters
  first and in their places (they are already in the registers they travel
  in, a struct-return pointer included), the others in parameters the
  targets share by type. Constants and addresses are computed again in the
  copy. A value the copy defines too (the rest came back to a kept block)
  goes through a stack slot that `sroa` turns into block params.

Nothing comes back from the copy, so what is duplicated is what both
halves reach. A split is made when it costs little code: the shared
instructions plus three per entered block is at most 8
(`FORGE_FASTPATH_COST`), which is one or two ways into the rest and next
to nothing shared. Measured on carnet's scenarios (callgrind on the Linux
build, instructions of the three drivers): every split the plan allows
buys 5.5% for 2.5% of code, nearly all of it one iterator whose refill
comes back to the test of the fast way (all of the loop in both halves);
the splits within the cost limit buy 0.9% for 0.1%. Per function a split
is not always a gain: when the rest is the common way, it pays a jump and
the argument moves more than before.

`FORGE_NO_FASTPATH=1` turns the pass off; `FORGE_FASTPATH_STATS=1` prints
what it did with each function and why. The x86-64 code generator makes
the tail call in a function with a struct-return pointer when the callee
is handed that pointer as its own (it returns it in `rax`, as the caller
must).

## Small `sret` results in registers on wasm32 (`sret_promote.rs`)

rustc returns anything larger than a scalar pair (`Option<(usize, usize)>`,
`Result<(u32, u32), E>`, a `String`) through a hidden `sret` pointer to a
slot of the caller, which on `wasm32` costs every caller a shadow-stack
frame. `sret_promote` runs once per `ptr_32` module at O2/O3, after
`cold_args`, and rewrites a `Local` function whose address is never taken
when:

* its `sret` pointer is only the address of plain loads and stores at
  constant offsets: overlapping accesses (an enum's variants) form one
  field, an integer as wide as the bytes they cover when their types
  differ (at most 8 bytes); at most 4 fields, 16 bytes;
* every call is direct, not an invoking call, and passes a stack slot of
  the caller big enough for the fields, or the caller's own `sret`;
* most calls gain (`FORGE_SRET_RULE=all`: every one): their destination
  slot is otherwise only loaded and stored at constant offsets (or handed
  to other promoted calls), so that SROA removes them.

The callee drops the parameter, works on a private slot and returns the
fields (multi-value: `forge-wasm` keeps several results of a local
function on the operand stack); each call stores the results where the
pointer pointed. `sroa`, `instcombine`, `cse`, `dse`, `dce`,
`cfg_simplify`, `layout` and `compact` then run on the functions changed.
`FORGE_NO_SRET_PROMOTE=1` disables it, `FORGE_PRINT_SRET=1` prints each
decision.

## Call targets known through a join or a call (`devirt.rs`, `ipcp.rs`)

`instcombine` already calls a function directly when the callee of a
`call_indirect` is a literal `symbol_addr`, and reads a word of read-only
data at a literal address. A `dyn Trait` call is a `load` at a constant
offset of the vtable followed by a `call_indirect`; these two passes reach
the ones whose vtable is known only through something else.

* In a function (`devirt::run`, a pre-pass of `instcombine` in functions
  with a `call_indirect` or a symbol address on an edge): the symbols a
  pointer can be are collected through block params (every incoming edge,
  cycles included: a table carried around a loop), `select`, `nonnull`,
  constant `iadd`/`isub` and loads of read-only tables, up to 4 symbols
  and 512 values. A block param with one possible address becomes that
  `symbol_addr`; a load whose tables all hold the same word at its offset
  becomes that word (two vtables of types sharing a method); a
  `call_indirect` with one possible callee of the same signature becomes a
  `call`. The call keeps its arguments, its `invoke` edges and its place.
* Across calls (`ipcp`, at O1, O2 and O3): a pointer parameter of a `local`
  function whose address is not taken, given the same symbol address by
  every caller (directly or through a caller's own such parameter), and a
  pointer result of a `local` or `hidden` function that is the same symbol
  address on every `return`. Their loads and indirect calls are rewritten
  in the body, the bodies that still hold an indirect call get
  `instcombine` again, and the callees that became direct calls are given
  to the inliner's late-call round.
  Integer constants are still propagated in whole-program modules only.
* Pointer facts from the callers (`argfacts`, at O1 and above, after `ipcp`):
  a pointer parameter of a `local` function whose address is not taken
  becomes `noalias` and dereferenceable for the slot's remaining bytes when
  every call passes the address of a stack slot the caller never lets go
  (only loads and stores through it, and this one argument), and the
  callee never lets the pointer go either (only loads, stores and compares
  through values computed from it). A closure's environment handed to a
  helper (`each(n, &mut |i| acc ^= i)`) is the shape: the store to `acc`
  then cannot change the environment, whose load leaves the loop, and
  `promote` keeps `acc` in a register. `FORGE_NO_ARGFACTS=1` turns it off.
* Bool lanes the callers already know (`boolmask`, at O1 and above, before
  `argfacts`): a `bool` received through the ABI is masked with `band x, 1`
  (`abi_bool`), because a foreign caller or callee only promises bit 0. In a
  call between two functions of the module the mask is the identity, and it
  goes when the value is already 0 or 1: the result of a call to an exact,
  non-weak, non-variadic definition whose every `return` gives a 0/1 value
  (least fixpoint over the module), and a parameter of a `local` function
  whose address is not taken (no data relocation, no `symbol_addr`, not the
  personality) that every call gives a 0/1 value (greatest fixpoint, so a
  flag forwarded through recursion counts). A value is 0/1 when it is a
  compare, a constant 0 or 1, `band` with one such operand, `bor`/`bxor`/
  `select` of two, an extension or truncation of one, or anything whose
  known upper bound is 1, through block params when every incoming edge
  agrees (loops included). Imports, weak definitions, indirect calls and
  parameters of `hidden`/`export` functions keep their mask. `instcombine`
  also drops the masks of values known 0/1 inside a function.
  `FORGE_NO_BOOLMASK=1` turns it off.

A table is read only when it is defined in the module, `rodata` and not
`weak`, at an offset inside it; a relocated word only when the load is
exactly that pointer; never by a volatile load. Two different callees at
a join stay one indirect call: a guarded call of each grows the code and
needs a profile to pay. `FORGE_NO_DEVIRT=1` turns both parts off.

`bench/programs/dyn_dispatch.rs` at O3, indirect calls 16 → 5 (LLVM: 5):
the ones left pick among two types at run time or read the vtable from
memory the function was given. A helper's loop over a known `dyn Trait`
runs 30 → 20 ms, a static table of function pointers 50 → 20 ms.
`bench/realworld` and synbench are unchanged (322 and 354 `blr`): their
vtables come out of heap objects. One kernel is slower, 30 → 66 ms: the
closure of `callback`, now inlined into `each`, keeps its accumulator in
memory through the loop (a load, the operation and a store per turn,
where the call hid the store from the next load). Nothing here promotes a
captured variable to a register across a loop yet.

## Passes

| name | what it does | guarantees / limits |
|---|---|---|
| `cfg_simplify` | folds constant `brif`/`switch`; drops impossible or default-equivalent switch cases; 1-case switch → `brif`; removes unreachable blocks; threads edges through empty forwarding blocks; duplicates `return`/`trap`-only blocks into jump predecessors; merges a block into its single jump predecessor; removes trivial block params (all incoming args identical); splits a packed `i64` block param into two `i32` halves when every use reads one half | forwarding blocks whose params are used elsewhere are not threaded; bounded outer loop (6) |
| `sroa` | promotes stack slots to SSA (see below); slot bytes that nothing writes read as zero, and a partial store covering every written bit of a field does not merge with its old contents; a 16-byte `memcpy` to or from a range a slot accesses as one `v128` is one vector load/store (`_mm_loadu_si128`), so the slot is a single vector field | an escaping address keeps memory semantics in the region it reaches; the rest of the slot is still promoted, storing the fields back on the edges entering that region (bounded) |
| `muldiv` | constant-fraction reduction for the wrapping `mul_div64` idiom (`q=num/C; rem=num%C; q*M + (rem*M)/C`) with constant `0<M<C<=2^32`, `C` not a power of two, on 64-bit x86-64/AArch64 at non-size levels: source equals exact `floor(num*M/C)`, so reduce `M/C` by gcd and compute `q'*m + floor(rem'*m/c)` with a low-product reciprocal/shift for the bounded remainder term, removing one full-width magic division. Rewrites only the final `iadd` operands; leaves non-constant rates, size pipelines, other targets and shared intermediates untouched. | all pattern intermediates must be single-use with no external uses; `C<=2^32` and `M<C`; requires a bounded low-product/shift or power-of-two reduced divisor; no calls, traps, CFG or memory effects touched |
| `instcombine` | constant folding of every op (vector ops too, lane by lane per the interpreter's semantics); vector identities: `extractlane` of `splat`/`insertlane`/`shuffle`, `insertlane` of its own `extractlane`, integer ops with splat constants (x+0, x*1, x&-1, ...), `vselect` with constant masks or equal arms, identity shuffles, `vreduce` of a splat, `vbitmask` of a constant and of `x < 0` (the sign bits of `x`);  (exact IR semantics: wrapping, masked shifts, saturating float→int, NaN payloads preserved); identities (x+0, x*1, x*0, x&0, x\|-1, x^x, x-x, double neg/not, ext-of-ext, trunc-of-ext, icmp x,x, select with equal/constant arms, bool ops on 0/1); canonicalization (constants right for integer commutative ops, `isub x,c` → `iadd x,-c`, icmp constants right); reassociation of constant chains (add/mul/and/or/xor/shl/shr); strength reduction (mul by 2^k → shl; udiv/urem by 2^k → shr/and; sdiv/srem by ±2^k → shift sequence; udiv/urem/sdiv/srem by other constants → `umulhi`/`smulhi` magic numbers, i8/i16 widened to i32; udiv by c > 2^(n-1) → compare); range facts (upper bounds through and/urem/ushr/uext/umin/…) fold `icmp`s such as masked-index bounds checks; constant offsets folded into load/store offsets and `stack_addr`/`symbol_addr`; loads from defined read-only data fold to constants (or `symbol_addr` for relocated words); `call_indirect` of a known function → `call`; `switch` on `select c, k1, k2` / 0-1 values → `brif`, on `uext` → narrower switch; `(x+k)*n - x*n` → `k*n` (also for shifts: slice lengths of `&v[i*n..(i+1)*n]`); `bxor (icmp), 1` → inverted compare; bitfield words: `(x >> k & 1) == 1 ? 1 << k : 0` → `x & (1 << k)`, `x & k1 \| (y \| x & k2)` → `y \| x & (k1 \| k2)`; zeros below a constant left shift: `(x << s) & k` → `x << s`, `trunc` of them → 0, `(x << s) >> s` → `x` when nothing is shifted out; `brif` on `icmp ne x,0` / `uext` / select-of-constants simplified; memcpy/memmove/memset of constant length ≤ 64 between non-stack pointers → loads/stores; under a constant mask, `xor`/`or`/`and` constants that cannot change the masked bits dropped anywhere in a single-use tree of bit operations (`!(x ^ k) & m` → `!x & m`), and `(p & n) \| (q & n)` → `(p \| q) & n` (also `^`) | float algebra limited to constant folding (bit-exact); `sdiv MIN,-1` and division by zero never folded; float operands are never swapped |
| `cse` | dominator-tree scoped CSE of pure instructions (commutative/`icmp` normalized); dominating-branch facts: a block entered only through one edge of `brif c` knows `c` and the `icmp` relation behind it, so implied `icmp`s fold (e.g. `i < len` re-checked inside `if i < len`, and the bounds check in `for i in 0..len { a[i] }`), and `brif`/`select` on known conditions fold; a fact on `y` decides a comparison of `y + c` too (the range the fact leaves to `y`, turned by `c`: below `len >= 256`, the check `len - 16 < 16` of a second `&data[16..]` is false); windows of valid indices (at most 6 live): `lo <= hi` with `hi - lo >= w`, or `lo + w <= hi` where the sum provably does not wrap (a `checked_add` that succeeded, `lo <= lo + w`, `lo + w >= w`, or `lo` bounded by `MAX - w`; the wrapping comparison alone is never enough), fold the checks `lo + j < hi` for every `j < w`, so the bytes a guarded reader loads join into one word (`i <= len && len - i >= 4`, `i.checked_add(4) <= len`, `while len - i >= 4 { ..; i += 4 }`); load forwarding from dominating stores/loads (same base, offset, size; int/float punning via `bitcast`; an integer load covered by up to 3 wider or adjacent facts is assembled from them with shifts, e.g. the tag of an enum moved word by word) | memory facts flow from the immediate dominator only if it is the single predecessor or no block on any path between them writes memory (bounded search: 48 levels deep and 256 steps, 24 blocks for a slot region); facts on non-escaping slots also flow when those blocks only call or store elsewhere; `readonly` facts always flow. At any other merge (2 to 6 predecessors) each fact of the dominator is looked at alone: the location's value at the end of every predecessor is the fact's (nothing on the way writes memory, or the predecessor is a block below the dominator that does not write the location) or what the predecessor itself loads or stores last. The same value everywhere keeps the fact; a block param fed exactly those values is the location's value (`len` kept in a variable around a cold `reserve`, or around a loop); otherwise, when the merge starts by loading the location, a new param is made and a predecessor without a value that only jumps to the merge reloads it at its end (load PRE, at most 4 per merge, never around a back edge): `Vec::len` stays in a register from one `push` to the next. Volatile accesses never forwarded; at most 48 live memory facts |
| `dce` | aggressive DCE from side-effect roots; removes dead instructions and dead block params (including dead loop-carried cycles) | loads, divisions and `tls_addr` are removable when unused |
| `tre` | (O1-O3, end of the early pipeline) tail recursion elimination: a direct self-call whose result is returned as it is, or combined with a value computed before it by `iadd`/`imul`/`band`/`bor`/`bxor`, becomes a jump back to the old entry block (a new entry passes the parameters and the operation's identity; the other returns apply the accumulator): `fib(n - 1) + fib(n - 2)` makes half the calls | not the invoking call of an `invoke` (a cleanup per level); no stack slots, variadic or non-plain parameters, weak definitions; only pure instructions that do not use the result may follow the call; scoped `readonly` loads lose the mark, as in inlining |
| `dse` | stores/memops into never-read non-escaping slots; stores overwritten later in the same block with no possible read in between; stores to non-escaping slots not read before a `return`/`trap` | calls, atomics and fences block elimination of non-local stores (they may read memory or not return) |
| `licm` | creates preheaders, hoists (innermost loops first) pure loop-invariant instructions (including `splat` and `vconst`), division by constants other than 0/−1, `readonly`+`notrap` loads, and plain loads the loop cannot write that cannot fault in the preheader (already read before the loop, or within an argument's dereferenceable bytes: `Function::deref_args`, e.g. `self.table`'s pointer under `&mut self`) | constants are copied, not moved; never hoists stores, calls, other plain loads, possibly trapping divisions |
| `countdown` | (O1-O3, after `rotate`) a two-block `0..n` unsigned loop (`H: icmp ugt end, i; brif H->B/E`, `B: ...; i2 = iadd i, 1; jump H(i2)`) becomes a countdown-to-zero loop: the first argument from the single `jump` preheader (`iconst` zero) is replaced by the invariant bound, the header test is lowered to the same zero test (`icmp ne slot, 0`, or `icmp eq` when the body is the false side), the back-edge increment becomes `isub slot, 1`, and the decrement is placed last in the latch. The preheader bound moves into the header slot and the decrement test folds into one branch (`cbnz`/`cbz` on AArch64, `test`/`jcc` on x86-64); unsigned `end` from zero runs exactly `end` trips (0 at 0, `2^n-1` at max), and the zero-start/unit-step/single-use guards make the rewrite identical for every wrapping value. | only innermost two-block loops with one entry edge and one back-edge, a plain `jump` latch, a header of exactly the compare and `brif`, a literal constant-zero start, a unit increment whose result is the sole back-edge argument for that counter, an invariant bound dominating the preheader, and no other use of the counter, increment result or compare result; `I32`/`I64` only (no `I64` on `ptr_32`), signed/ordered-inclusive predicates, non-zero starts, extra header instructions, aliased operands, shared intermediates and multiple entries/latches are left unchanged; no instructions are added; moving the decrement to the latch end is valid because it is pure, its result has no reader in the body, and all operands dominate its new position |
| `promote` | (O2/O3, after `rotate`) loop scalar promotion: a location `(base, offset, type)` with an address made outside the loop, that the loop loads and stores, lives in a block param for the length of the loop: loads become the value, stores update it, and every edge leaving the loop stores it (in a block of its own when the exit has other predecessors). Needs one preheader; every access that may touch the bytes (`AliasInfo`) is a plain load/store of exactly that location and type, no call may read or write it; a store runs on every path from the header to each exit, or the location is in a stack slot that no pointer outside the function's own values can reach before or during the loop and the loop makes no call (an exit no store reached then stores back the value loaded in the preheader, and `ifconv` runs on that loop's blocks so branches that only stored become `select`s); the value from before the loop is loaded in the preheader only if a load may read it, and only where that cannot fault (a slot or a dereferenceable argument in bounds, already read before the loop, or accessed on every turn of an innermost loop before any call or trap) | no unwinding call, `invoke`, atomic, fence or volatile access in the loop; a `while` loop is promoted once `rotate` made it a `do`/`while` behind its test |
| `coiv` | two integer block params that stay a constant apart (on every incoming edge their arguments are the same value plus constants with one difference, or both params advanced by the same constant; looks through `nonnull`) become one: `q = iadd p, c`, so addresses through them are disjoint by offset | blocks with more than 32 params or 16 incoming edges are skipped; the difference must be a compile-time constant |
| `sink` | moves a pure instruction into the successor that dominates all its uses when that successor has no other predecessor (the remainder of a slice computed in a scan loop for its exit only): the other paths out of the block do not compute it or keep it in a register; an `iconst` unused in the defining block can instead be cloned into a strict subset of at most 3 such arms | never into a loop (a single-predecessor block is no loop header); floating/vector constants and addresses are left to `fsched`; only nonvolatile `readonly notrap` loads move, and only when the rest of the source block has no memory or control effects |
| `reassoc` | (O2/O3, last before `fsched`) per block, a tree of one of `iadd`/`band`/`bor`/`bxor`/`umin`/`umax`/`smin`/`smax` on integers whose inner nodes have no other use is rewritten as a chain with its leaves in order of depth (the latency of the longest chain of the block's instructions that leads to a value), when that makes the root less deep: `((e + rol(a, 5)) + f) + w` becomes `((e + f) + w) + rol(a, 5)`, and the sum is ready one addition after the operand that arrives last instead of three (the 80 rounds of a SHA-1 block: 77 ms → 49 ms for 1000 buffers of 64 KiB on an M4). Trees that a chain does not improve keep their shape, and an operation with a constant is never a node: the constant stays outermost, where an address or an immediate form takes it. In a loop, the leaf the previous trip's root comes back through (the header parameter, or the one leaf computed from it) joins last: the Wagner-Fischer step `min(min(up + 1, c + 1), diag + cost)` becomes `min(min(up + 1, diag + cost), c + 1)`, one `min` a trip on the carried path instead of two |
| `carry_store` | (O2/O3, after the loop passes) a loop whose only write is one store, run by every trip that goes on (its block dominates the latch, in no inner loop), and that loads before it, in the same trip, the location the store wrote in the trip before (`out[i + 1] = f(out[i], ..)`: prefix sums, the row of a 2-row DP): addresses compared as `sum(coef * value) + k` over the header's parameters (substituted by the latch's arguments) and values defined before the loop. The value goes round in a new header parameter, its first from the store (or load) of that location before the loop, found in the preheader or a chain of single predecessors above it with nothing that may write it in between; the loads go | one store per loop (no call, atomic or fence); same type for the load, the store and the first value; 64-bit addresses; no load is added before the loop |
| `range_version` | (O3, after `loop_loads`) a loop that checks indexes `x0 + t` (`t` the trip) against lengths fixed in the loop, which its own test (`q != e`, `q == e` or unsigned `q < e`, `q` moving by one) does not bound: in front of it, `x0 <= len && n <= len - x0` for each check (`n` the trips the test allows, and `q0 <= e` for `<`) picks a copy without the checks; otherwise the loop runs as it was, failing the same check at the same trip | one preheader that only jumps to the header, one latch; up to 8 unsigned `<`/`>`/`<=`/`>=` checks whose failing side leaves the loop; the loop's values used after it only past a check's failing side; loops of at most 96 instructions, 4 per function |
| `jump_thread` | threads predecessors whose arguments make the block's branch condition constant (also by their known bits: a `None` tag `bor`ed into a word) straight to the known successor (inlined `Option`-returning `next()` followed by `match`) | only blocks with ≤4 pure instructions, not loop headers; body values used later are recomputed in the (single-predecessor) successor; params used later are re-plumbed through new params of the successor, which may have other predecessors when they sit under a non-threaded single-predecessor successor (they pass the params too: the `None` arm of a peeked `Option` that the tests of the `Some` value also reach); 32 rounds max |
| `ifconv` | small diamonds/triangles (≤3 pure instructions per side, ≤3 differing values) and `brif c, j(a), j(b)` → `select`; also both-sides-return diamonds | side blocks must have a single predecessor and not be cold |
| `byte_pred` | (O2/O3, before `ifconv`) a decision on one byte loaded in an innermost loop (`is_ascii_whitespace`, `c < 32 \|\| c == b'"' \|\| c == b'\\'`, a bit test behind a range check), made of several branches or a `switch`, becomes one straight-line predicate of at most three range or equality compares, so the loop is a single chain for the vectorizer. The decision is evaluated for each of the 256 bytes along the edges that byte takes, and the emitted predicate is evaluated for all of them again before it replaces the branches. Counting ASCII whitespace in 64 KiB: 34.7 µs → 2.5 µs on an M4 Pro | at most 5 tests, 16 operations and two results, in blocks that hold only non-trapping integer operations on the byte and constants; loads, stores, calls, divisions and values of the loop stay behind their branch; no call, atomic or volatile access in the loop, ≤ 96 instructions; tried on a copy of the function, and kept only for loops `loop_vectorize` then takes |
| `loop_unswitch` | unswitches a loop-invariant branch inside a loop (every destination stays in the loop): a `brif`, or a `switch` whose edges reach exactly two destinations. The loop is cloned, each copy keeps one destination (the branch becomes a `jump`), and a new preheader branches on the same value to pick the copy, so each copy is a single chain for the passes after it | one entry edge, no `invoke` or landing pad in the loop, loop ≤ 64 instructions, ≤ 2 invariant conditions per function; every family testing a condition is unswitched, at most once per condition (two selectors make at most four families) |
| `loop_fill` | (O2/O3, before the first `sroa`) a fill in a single-block counted loop that does other work is one `memset` before the loop: `core::array::from_fn`, `GenericArray::default()` and other builders that store element `i` and a count of the elements written so far on every turn (the varying address keeps the array, and the count beside it, in memory). The loop stays without the stores; `sroa` then promotes the count and `deadloop` removes a loop that only counts | one entering block ending in a `jump`; the only exit is the loop's own `brif`, with a constant number of turns (`!=` against a bound a multiple of the step away, constants or addresses off one base; ordered tests between constants, reached without wrapping); the stores write one invariant byte (an `i8` from outside the loop or a constant of equal bytes) and together cover exactly the stride on each turn; no other load, store or memory operation of the loop may alias the filled range; no call (but pure backend instructions), atomic, fence, volatile access or trapping instruction in the loop; with 32-bit pointers every access must be `notrap`; fills of at most 1 GiB |
| `unroll` | (O3) full unrolling of innermost loops with a single exit at the header, an induction param starting at a constant, constant step on every back edge, compared to a constant (itself or plus a constant: `while i + 1 < N`); trip count by simulation | ≤16 trips and ≤400 instructions total (O3) |
| `loop_vectorize` | innermost two-block counted loops (`H: brif (p cc n), B, E`, `B: ...; jump H`): induction `p` (+2^k) against an invariant bound (`ult`/`slt`/`ne`); other header params must be inductions, integer reductions (`iadd isub smin smax umin umax`, accumulator used nowhere else), ordered floating-point reductions (`fadd`/`fsub` of the accumulator and a vectorized value, kept in strict left-to-right IEEE-754 order), accumulator-first floating-point min/max reductions (`fmin`/`fmax` of the accumulator and a vectorized value, packed into lanes under the min/max total order before one horizontal reduction) or unchanged. Vectorizes what the stores and reductions need: unit-stride loads/stores, lane-wise ops, compares feeding selects, inductions used as data; addresses stay scalar (lane 0). `VF = 128/W` for one lane width W per loop (v256 on AVX2 when every op lowers natively), interleaved ×2 for small bodies. A guard block computes the trip count T, `K = T & -(VF*UF)` and checks every stored range against every other accessed range (`[start, start + K*W/8)` disjoint, same-address pairs exempt). A pointer, length or scalar reloaded from an invariant address every iteration (`y: &Vec<f64>` kept behind a reference: `y.ptr`, `y.len`) is read once by the guard, when the load cannot trap, comes before every store of the first iteration and no stored range reaches it; a load that depends on an earlier side exit waits for that test in a guard block of its own. The vector loop runs K iterations, a middle block reduces and re-enters the original loop, which runs the rest. A bottom-tested loop of one block (`B: ...; brif (p' cc n), B, E` with `p'` the induction's next value: `slice::Iter::fold`, so `sum`, `max`, `min` and `for_each` over a slice) is vectorized too: its values leave only as exit edge arguments (loop invariant, or a param's next value), and the middle block makes the last vector iteration's test, leaving by the exit edge when nothing is left | float reductions other than `fadd`/`fsub` and accumulator-first `fmin`/`fmax` stay scalar (no reassociation without exact semantics; RHS-order `fmin(x, acc)` is left scalar because NaN payload selection is operand-order sensitive); i64x2 multiply only for widening products on x86-64 and Wasm SIMD128; one exit; bodies ≤ 96 instructions, ≤ 16 runtime checks |
| `slp` | packs isomorphic scalar code of one block into v128 ops. Seeds: runs of consecutive stores of computed values (2×64 or 4×32 bits; on AArch64 also complete 16-byte runs of 16×i8 or 8×i16 simple add/sub/bitwise computed stores), loop-carried header params of two-block loops (the back-edge values pack; params become v128), and horizontal `op(a, b)` of 64-bit lanes (`vreduce`, lane order: exact for `fadd`). Bundles grow through same-opcode ops (operands never swapped), consecutive loads, splats, constants, gathers; bitcasts are free. Narrow AArch64 bundles do not gather arbitrary scalars. Vector ops are placed late (at the bundle's last scalar), extracts serve surviving scalar uses; the block or loop is packed only if the instruction count drops. Also retypes loop-carried int params that only carry float bits into float params | each scalar in one bundle; loads/stores move only past provably non-aliasing accesses; copy-only store pairs are left to the backend's ldp/stp |
| `slp_pairs` | (O3) packs pairs of independent f64 divisions / square roots of one block, with the isomorphic code feeding them, into `fdiv.2d` / `fsqrt.2d` (a divider serves two lanes in the time of one: an unrolled n-body step is bound by it). The second lane's computation is first moved up to the first's; two `vreduce_fadd.f64x2` pack into one pairwise add (`zip1 + zip2`); operations whose scalars are needed elsewhere stay scalar and are gathered; results are extracted for their scalar users. Same cost model as `slp` | lanes are independent (the second never depends on the first); only pure instructions move, and loads that no effect separates from the first lane |
| `carry_lanes` | (O2/O3, after the `dce` that follows `slp`) splats of lanes a two-block loop carries as scalars: a header parameter that feeds one `splat` and whose back-edge value is `extractlane v, l` of a vector defined in the loop becomes a v128 parameter. The trip's own broadcast of that lane (a `shuffle v, v, [l...]` in the loop) feeds it when there is one, and the splat goes away; otherwise the vector is carried and the splat becomes a broadcast of the parameter. Entry edges pack the start values | at most 8 per loop; any other reader of the parameter (after `dce`) keeps it scalar; lanes of one vector share a parameter only once per lane; the parameter of an existing broadcast carries no other lane; the entry edge ends in a `jump` and makes no call |
| `guarded_args` | At O3, stop carrying stale payloads when a join clears a loop tag. DCE then removes unused parameters. | Every use of the join parameter must feed a guarded header input. Outside the nonzero branch, each input may only be forwarded to itself with the same tag. |
| `merge_steps` | At O3, branch once when a comparison selects the value to store and which input to advance. The next loads can start on the predicted path. | Two loaded inputs with complementary, loop-carried strides. No intervening memory access or trap. Unpredictable merges can lose to selects. |
| `tail_dup` | (O2/O3, after `merge_tails`) a join that only computes a call's target or arguments (≤4 pure instructions or loads) and returns that call's results is copied into every predecessor that jumps to it, so each arm ends in its own tail call (the handlers of a threaded interpreter: `jmp [table + 8*op]` per arm instead of a jump to a shared one) | the join has ≥2 incoming edges and at most 8, is not the entry block; predecessors reaching it by a `brif`/`switch` keep the shared block; no store or other effect before the call |
| `addr_sink` | (O2/O3, x86-64 only, before `layout`) a load or store whose address is `K + (x << 1..=3)` (`K` a 64-bit constant no displacement holds) or `y + c` (32-bit `c`) computed in another block gets its own copy of the add and the shift, which the backend folds into its address mode; the shared add dies when nothing else uses it | a block with a call keeps a shared `K + (x << s)`; `FORGE_NO_ADDR_SINK=1` turns it off |
| `layout` | derives cold blocks (flag, `trap`, cold/noreturn calls, all-successors-cold) and writes the flag back; reverse post-order with the `then` successor placed right after its branch; cold blocks last | entry stays first |
| `late_sink` | (opt-in: `FORGE_LATE_SINK=1` for whole-program bodies, `=all` for every module; O2/O3, after `layout`) a pure instruction moves to the nearest common dominator of its uses when that block is strictly below its own (`sink` only handles a single-predecessor successor) | same innermost loop; no loads, stores, calls or divisions; never into an unwind destination, nor between an invoking call and its `invoke` |
| `compact` | renumbers blocks/values/instructions densely in layout order; drops dead instructions, aliases, unused pool entries, stack slots, signatures and switch tables | run last |

### SROA / mem2reg (`sroa.rs`)

A slot is promoted when every use of its address (through `stack_addr` +
constant `iadd`/`isub` chains) is the address of a non-volatile load or store
(not the stored value), or an operand of a memcpy/memmove/memset with a
constant length ≤ 128 (≤ 256 for a copy between two promotable slots that
their fields cut into at most 32 pieces: a state of words passed by value
from one temporary to the next, or for `v256` slots). If the address does escape (passed to a call, stored,
used as a block argument, ...), the blocks reachable from the escaping uses
keep memory semantics and everything else is still promoted: on every edge
entering that escaped region the promoted fields are stored back to the slot.
This keeps accumulators in registers when their address is only taken after
the loop (`let mut sum = 0; for .. { sum += x } println!("{}", sum)`). Such memory operations are first expanded into
loads/stores chunked along the field boundaries of the slots involved.
Accesses are partitioned into fields: identical `(offset, size)` accesses
form one field (int/float punning via `bitcast`); overlapping accesses of
different sizes form one integer field of ≤ 8 bytes accessed with
shift/trunc/mask (little-endian). Each field becomes an SSA variable: block
params are placed on the iterated dominance frontier of its stores, pruned by
liveness, and loads are renamed in one dominator-tree walk. Reads of
never-written bytes yield zero. Out-of-bounds accesses leave the slot alone.

### Alias rules (`alias.rs`)

Addresses are decomposed into `base + constant offset` (through `iadd`/`isub`
with constants and the offsets of `stack_addr`/`symbol_addr`/`tls_addr`;
chains longer than 64 are "unknown" and alias everything).

* Two distinct stack slots never alias. Two distinct symbols never alias. A
  stack slot never aliases a symbol or TLS object.
* A slot whose address does not escape (only used as a load/store/memop
  address, possibly via constant offsets) aliases nothing but accesses to the
  same slot, and calls/atomics/fences cannot touch it.
* Same base: aliasing iff the constant byte ranges overlap.
* Everything else (different SSA pointer values, symbol vs. pointer value,
  escaped slot vs. pointer value) may alias.
* Memory marked `readonly` is never written while the function runs.

`cse`, `memcpyopt` and `dse` run in a row and need the same facts: as
steps of `run_passes` they share one `AliasInfo` (`AliasInfo::shared`)
while the function is as it was when it was computed. A step that reports
a change, or that made values or instructions, ends the sharing; so does
any other pass; and `cse` says when it reorders the operands of a sum,
which it does not report as a change and which the lower bounds depend
on. A pass that another pass runs on its own (`run_pass`) shares nothing.
A new pass may join (`alias::SHARING`) only if it leaves the function
untouched whenever it reports no change.

With module context (`PassCtx::attrs`, see below):

* A slot whose address only goes to `nocapture` parameters is *not
  captured*: a pointer value that is not derived from it never aliases it,
  and a call can only read or write it if it is given its address (write:
  through a parameter that is not `readonly`).
* The result of an allocation call does not alias another allocation's
  result, a stack slot, a symbol, or a pointer computed before it (in the
  entry block, or earlier in its own block).
* `noalias` entry params (`&mut T`, `&T` of a `Freeze` type, `Box<T>`, a
  value passed by reference, the return slot). Per value, the params it may
  be computed from (every instruction carries its operands' over, except
  loads, calls and compares), and per param whether the function may *keep*
  it: a value computed from it is stored, or passed to a call that is not
  `nocapture` there. A param that is not kept is only named by the values
  that carry it, so:
  * an address derived from it by pointer arithmetic does not alias an
    address that does not carry it (a pointer read from memory, another
    param, an allocation), nor a stack slot or a global;
  * a call given no value that carries it neither reads nor writes the
    memory reached through it.

  This is LLVM's rule for `noalias` arguments that are not captured, and
  what keeps the fields of `self` in registers across stores through
  `self.buf.ptr` and calls that do not get `self`.

### Function attributes (`fnattr.rs`)

`optimize_module` gives every function a summary, computed from its body
once the early pipeline has run on it, bottom-up, then solved again for the
whole module (greatest fixpoint, so recursive families get one too) before
the late pipeline:

* `no_write`: if a call returns, it wrote nothing its caller can name (its
  own stack slots aside), freed nothing, ran no atomic operation or fence.
  The call is not pure: it may read, trap or not return, and is never
  removed or moved.
* `nocapture` per pointer parameter: the pointer is only used during the
  call (not stored, returned, or passed to a parameter that may keep it).
  The ABI's return slot (`sret`) and by-reference values (`byref`) are never
  captured, whoever the callee is.
* `readonly` per parameter: `nocapture`, and nothing is written through it.
* `ret_fresh`: the result is a new allocation (`__rust_alloc` and friends).

Calls to `noreturn` functions that cannot unwind are ignored (nothing runs
after them). A `noreturn` call that may unwind hands control to the cleanup
code of the caller, so its writes and captures count like any other call.
Imports are unknown except `memcmp`/`bcmp`/`strlen` and the
Rust allocation entry points. During the parallel bottom-up phase a pass
only sees summaries that are final whatever the thread timing (not those of
recursion heads and address-taken functions). Users: `cse` (facts survive
`no_write` calls and calls that cannot write the slot), `dse`, `licm`,
`rewalk`, `heapfwd`, `memcpyopt`.

## Analyses

Passes ask `util::analyses(f)` for the `Cfg` of the function, and
`analyses_rpo`, `analyses_dom`, `analyses_loops` for the block order, the
`DomTree` and the `LoopInfo` on top of it, instead of computing their own.
The last result is kept per thread and handed out again while the blocks,
the entry and the edges of the function are the ones it was computed for:
`Cfg::is_current` checks that with one walk over the terminators, so a
pass never has to say what it changed, and a pass that only rewrites
instructions leaves the analyses to the next one. The three analyses are
functions of exactly those inputs, so what a pass gets is always what a
fresh computation returns. Fetch them where they are used: a pass that
changed the CFG and asks again gets new ones.

## Debugging

Environment variables (read once):

* `FORGE_VERIFY_EACH_PASS=1`: verify after every pass, panic naming the pass
  and printing the function.
* `FORGE_NO_FNATTR=1`: no function attributes (every call is opaque);
  `FORGE_PRINT_FNATTR=1` prints the summaries.
* `FORGE_OPT_DISABLE=licm,dse`: skip passes (bisecting miscompiles).
* `FORGE_PRINT_AFTER=pass` (or `all`, or `inline`): print the function after a pass.
* With `FORGE_VERIFY_EACH_PASS=1` the pass manager also checks the invariant
  that no placed instruction keeps an aliased operand, and every analysis
  handed out by the cache is compared with a fresh computation, as are
  the alias facts one pass hands to the next (below).
* `FORGE_OPT_TIME=1`: per-pass timings at the end of `optimize_module`.
* `FORGE_VECTORIZE=0`: no `loop_vectorize`, `slp`, `slp_pairs` or `carry_lanes` in the
  pipelines (they still run when named explicitly, e.g. by tests or `optfile`).
* `FORGE_NO_DEVIRT=1`: vtables and function pointers known through a
  join, a parameter or a result are not followed (see above).

Examples (all `cargo run --release -p forge-opt --example <name> -- ...`):

* `fuzzone <seed> <O1|O2|O3|pass,pass,...> [func]`: generated program
  before/after plus interpreter outcomes.
* `optfile <file.fir> [O1|O2|O3|pass,pass,...]`: optimize an IR text file.
* `realir <dump.log> [O1|O2|O3] [name-filter]`: optimize modules dumped by
  `FORGE_DUMP_MODULE=1 FORGE_OPT=0 rustc -Zcodegen-backend=...` and print
  statistics / chosen functions (`REPS=n` repeats for profiling).
* `runir <file.fir> <func> ty:val...`: run a function in the interpreter.
* `bench [funcs] [stmts]`: throughput on a large generated module.
* `optstats [pass,...]`: instruction mix before/after over 300 programs.
* `profile [iters] [pass,pass,...]`: single-thread loop for sampling profilers.

## Testing

```
CARGO_TARGET_DIR=target-opt cargo test -p forge-interp -p forge-opt
FORGE_FUZZ_SEEDS=20000 CARGO_TARGET_DIR=target-opt cargo test --release -p forge-opt fuzz_long -- --ignored
```

* `tests_ir.rs`: per-pass tests on hand-written IR shaped like rustc's
  lowering (struct memcpy, enum tags, bounds checks, closures, iterators…),
  checked textually and differentially in the interpreter.
* `tests.rs`: differential fuzzing with `forge_interp::progen` programs:
  every pass alone, pass combinations, and the module pipeline at O1/O2/O3,
  comparing results, the log of external calls (including memory passed to
  them) and final global/heap memory. Runs whose original execution hits
  undefined behaviour are skipped.
* `magic.rs`: exhaustive i8 checks, sampled i16/i32/i128 checks and i64 boundary checks of the division magic numbers.
* `tests_vec.rs`: differential fuzzing of the vectorizers with generated
  kernels: loops (element types i8..f64, index or pointer inductions,
  `ult`/`slt`/`ne` exits, selects, reductions, refused ops) and
  straight-line / loop-carried SLP candidates, each run with many trip
  counts and pointer offsets that overlap in both directions.
  `fuzz_vector_long` / `fuzz_slp_long` (ignored) take `FORGE_FUZZ_SEEDS`.
* `tests_vec_inv.rs`: loops that reload a pointer, a length or a scalar every
  iteration, with short slices, unreadable headers and stores that reach the
  header. `fuzz_reloaded_headers_long` (ignored) takes `FORGE_FUZZ_SEEDS`.
