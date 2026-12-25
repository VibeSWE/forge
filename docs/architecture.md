# Architecture

Forge has two halves:

- **The backend.** `rustc_codegen_forge` is a rustc codegen backend (`-Zcodegen-backend`). It lowers MIR to Forge IR, optimizes it, and writes native objects without LLVM. It compiles only Rust, which keeps every layer small.
- **The front-end.** `forge` (crate `forge-tool`) is Cargo's `RUSTC_WRAPPER`. It picks the backend for each unit, looks the unit up in the shared store, and otherwise runs rustc and stores what rustc wrote.

The design rationale is in [ARCHITECTURE.md](../ARCHITECTURE.md).

## Crate map

| Crate | Role |
|---|---|
| [`forge-ir`](../crates/forge-ir) | SSA IR with block parameters: flat `Vec` storage, `u32` handles, 32-byte instructions. Builder with on-the-fly SSA construction, text format and parser, verifier, CFG / dominator / loop analyses |
| [`forge-opt`](../crates/forge-opt) | Target-independent optimizer: inlining, scalar, memory and loop passes, vectorizers. See its [README](../crates/forge-opt/README.md) |
| [`forge-codegen`](../crates/forge-codegen) | Target-independent machine layer: the `TargetIsa` trait, triples, i128 legalization, register allocator, parallel moves, stack protector |
| [`forge-aarch64`](../crates/forge-aarch64) | AArch64: instruction selection, Apple / AAPCS64 / Windows ABIs, frames, encoder. See its [README](../crates/forge-aarch64/README.md) |
| [`forge-x86_64`](../crates/forge-x86_64) | x86-64: instruction selection, System V and Win64 ABIs, frames, encoder |
| [`forge-wasm`](../crates/forge-wasm) | wasm32: Forge IR to relocatable WebAssembly objects (Linking Convention v2) for `wasm-ld` / `rust-lld` |
| [`forge-object`](../crates/forge-object) | Object writers: Mach-O, ELF, COFF, plus DWARF line tables and identical-code folding |
| [`forge-interp`](../crates/forge-interp) | Reference interpreter and random program generator, used for differential testing of passes |
| [`forge`](../crates/forge) | Facade: verify, optimize, parallel code generation, object bytes. `lookup_isa(triple)` picks the backend |
| [`rustc_codegen_forge`](../crates/rustc_codegen_forge) | The rustc plugin: MIR → Forge IR, rustc integration, whole-program LTO |
| [`forge-tool`](../crates/forge-tool) | The `forge` binary: Cargo front-end, rustc wrapper, store, built-in tools, IR tools |

## Compilation pipeline

```text
 rustc        parse, typeck, borrowck, MIR opts, monomorphization, CGU partitioning
   │  MIR per mono item
   ▼
 rustc_codegen_forge    MIR → Forge IR (per CGU, on rustc's thread pool)
   │  forge_ir::Module
   ▼
 forge::compile_module  per CGU, on rustc_codegen_ssa worker threads
   ├─ forge-opt         early pipeline (inlining, SROA, CSE, ...), late pipeline
   ├─ forge-codegen     legalization, register allocation
   ├─ forge-aarch64  ┐
   ├─ forge-x86_64   ├─ instruction selection, ABI, frame layout, direct encoding
   ├─ forge-wasm     ┘
   └─ forge-object      Mach-O / ELF / COFF (wasm objects from forge-wasm)
   ▼
 .o files → rustc's normal linker invocation
```

Choices that keep it fast:

- **Rust-only IR.** No generic metadata or debug intrinsics. Unwinding is one terminator (`invoke`) after an ordinary call. Each instruction is a fixed-size enum, and variable-length operands share one pool.
- **Reuse rustc's MIR optimizer.** rustc already inlines and does GVN and SROA on MIR. Forge's passes handle what MIR cannot: CSE on address arithmetic, inlining after monomorphization, mem2reg after inlining, LICM, bounds-check elimination.
- **Crate-wide optimization.** Optimized builds use rustc's local-ThinLTO hooks: the CGUs come back unoptimized and are linked into one module, so inlining crosses CGU boundaries and duplicated `#[inline]` bodies are optimized once.
- **Parallelism.** Each CGU is lowered on rustc's thread pool and compiled on a worker. Functions inside a module are independent, so the backend also fans out per function. Threads come from a jobserver shared by every `forge` build on the machine.
- **Direct encoding.** Instruction selection emits machine instructions that are encoded straight to bytes, with no assembler and no textual round-trip.

Adding a target means writing a new `forge-<isa>` crate that implements `TargetIsa`, plus an object writer in `forge-object` if the format is new. The IR, optimizer, register allocator and rustc frontend are target-independent.

## The front-end and the store

`forge` sets itself as Cargo's `RUSTC_WRAPPER`, like sccache does. Cargo keeps doing dependency resolution, scheduling, fingerprints and build scripts. `forge` sees every rustc invocation, so it can choose the backend per crate and fall back to LLVM for a crate it cannot compile.

- **The store** (`~/.forge/store`) holds one blob per distinct content and one manifest per unit. Files are cloned in and out with APFS `clonefile` on macOS, `FICLONE` on Linux filesystems with reflinks and block cloning on Windows ReFS (Dev Drive), so a hit costs no disk space. Other filesystems copy.
- **The key** of a unit is a domain-separated BLAKE3 digest over everything that determines rustc's output (see [Security → What the key covers](security.md#what-the-key-covers)).
- **Workspaces across checkouts.** In store keys, the workspace root is normalized to `/forge-workspace`; in compiler outputs and debug info, it is remapped to `.` so debuggers resolve sources directly from any checkout without configuration. A new git worktree therefore takes its unchanged workspace crates from the store. `FORGE_RELOCATE_WORKSPACE=0` turns this off.
- **Native C/C++ cache.** On Unix, the objects that build scripts compile with `cc`, `clang`, `gcc` (and their C++ variants) are cached in `$FORGE_HOME/native-cache`. If `ccache` is on `PATH`, Forge uses it instead.

Full design notes: [Engineering notes → Design](engineering-notes.md#design).

## Whole-program LTO

Forge has its own whole-program mode instead of LLVM's LTO. Each library writes its optimized Forge IR module next to its rlib (`lib<name>.forge-lto`, with large bodies as LZ4 blocks). The executable links every library module into its own, internalizes every function that only Rust code can reach, and optimizes and compiles that one module in parallel.

| Setting | Effect |
|---|---|
| Release profile with no `lto` key | `FORGE_LTO=auto`: whole-program mode for executables on Darwin, Linux (AArch64 and x86-64, glibc and musl) and x64 Windows. Not for test harnesses. No warning when a dependency has no IR |
| `lto = true` / `"fat"` / `"thin"` in the profile | `FORGE_LTO=1` (rustc itself is told nothing) |
| `lto = false` | Off |
| `lto = "off"` | Off, and rustc gets `-C lto=off`, so it skips the per-crate merge of an optimized crate's codegen units too (each is optimized alone): larger binaries. `forge` warns unless `FORGE_LTO` is set |
| `FORGE_LTO=0` / `local` / `1` / `auto` | Overrides the profile. `0` turns whole-program mode off (preserving `lto = "off"` when set in the profile). `local` keeps whole-program mode off while overriding `lto = "off"` to Cargo's `lto = false` so Forge keeps its per-crate CGU merge (sharing store keys with `lto = false`, without affecting plain `cargo` or `--llvm`). `1` and `auto` enable whole-program mode and also override `lto = "off"` so rustc omits `-C lto=off` |
| `FORGE_LTO_RAW=1` | Libraries write unoptimized modules, and the executable optimizes everything from scratch (more cross-crate inlining, about twice the work) |
| `FORGE_DYLIB_LTO=1` | Same step for a Rust `dylib`. It keeps global what rustc exports and makes the rest local |
| `FORGE_DYLIB_EXPORTS=<list>` | With `FORGE_DYLIB_LTO=1`, narrows every Rust `dylib` crate in the build to comma-separated exact canonical symbol names or trailing-`*` prefixes (without Mach-O's leading `_`, e.g. `__rustc_codegen_backend,rust_metadata_*`), restricting both the LTO export contract and linker exports across normal, cached, fallback, and `-Zno-link`/`-Zlink-only` split builds while preserving `#[used]` constructors and unmerged dependencies |
| `FORGE_LAZY_LIBS=0` | Libraries keep their native objects. By default under `forge`, a plain rlib on Darwin and x64 Windows stops after writing its module, and its object becomes a stub. A link that needs its code compiles the module on demand |

A dependency without a module (the prebuilt std) is a boundary. With `FORGE_BUILD_STD=1`, std becomes part of the program as well. Each whole-program object is also stored (`lto/<key>/<key>.o`), so relinking an unchanged program skips the optimizer and code generator. Implementation: `crates/rustc_codegen_forge/src/lto.rs`.

## Environment variables

User-facing variables (`FORGE_HOME`, `FORGE_STORE`, `FORGE_POWER`, `FORGE_THREADS`, ...) are listed in the [CLI reference](cli.md#environment-variables). The variables below tune or debug the backend. They are part of each unit's store key, so changing one recompiles the affected units.

### Debug knobs

| Variable | Effect |
|---|---|
| `FORGE_DUMP_IR=1` | Print the Forge IR of every function to stderr, before optimization |
| `FORGE_DUMP_FILTER=<s>` | Only dump functions whose symbol contains `s` |
| `FORGE_DUMP_MODULE=1` | Print each module to stderr before code generation (input for `crates/forge/examples/compile_ir`) |
| `FORGE_VERIFY=1` | Run the IR verifier (always on in debug builds of the plugin) |
| `FORGE_VERIFY_EACH_PASS=1` | Run the verifier after every pass and panic naming the pass |
| `FORGE_OPT=0..3` | Override the optimization level |
| `FORGE_OPT_DISABLE=pass1,pass2` | Skip passes (bisecting miscompiles) |
| `FORGE_PRINT_AFTER=<pass>\|inline\|all` | Print each function after a pass. `FORGE_PRINT_FUNC=<substr>` limits it |
| `FORGE_TIME=1` | Per-CGU backend timings. Under `forge` they reach its stderr, never rustc's: cargo does not replay them and the store does not keep them, and turning them on recompiles nothing |
| `FORGE_OPT_TIME=1` | Per-pass optimizer timings |
| `FORGE_RA_EDIT_STATS=1` | One `raedits` line per function: the register allocator's copies and moves |
| `FORGE_IR_ROUNDTRIP_MID=1` | Replace every body by its own text, read back, between the two optimizer phases |
| `FORGE_TEST_PANIC=<crate>` | Make the plugin panic in a crate (tests the LLVM fallback) |

### Code generation switches

| Variable | Effect |
|---|---|
| `FORGE_VECTORIZE=0` | No loop or SLP vectorizer |
| `FORGE_WASM_SIMD=1` / `0` | wasm32: `simd128` on / off whatever `-Ctarget-feature` says (`cfg` and vectorizers alike); off also turns `relaxed-simd` off |
| `FORGE_NO_VECTOR_SIMD=1` | Emulate portable SIMD / NEON intrinsics lane by lane |
| `FORGE_NO_WIDE_SIMD=1` | Emulate vectors wider than 128 bits lane by lane |
| `FORGE_X86_EXPOSE=<groups>` | x86-64: expose only these groups of CPU features to run-time detection (`avx`, `avx2`, `fma`, `avx512`, `ext`, or `none`); unset exposes all of them. See [x86-64 CPU features](x86-64-cpu-features.md) |
| `FORGE_NO_V256=1` / `FORGE_NO_V512=1` | x86-64: no `v256` / `v512` instructions inside function bodies (128-bit, resp. 128/256-bit, lowering instead); the `ymm` / `zmm` ABI is kept |
| `FORGE_X86_QRED_ZMM=1` | x86-64 O3: opt into a 512-bit tier for simple contiguous qword min/max scans in AVX512F+VL functions, entered at 128 or more elements. Shorter scans use the YMM/scalar loops, though vector register copies can still use the function's ZMM-sized frame. Off by default; `FORGE_NO_V512` takes priority. |
| `FORGE_NO_CRATE_OPT=1` | Optimize each CGU alone |
| `FORGE_NO_TAIL_CALLS=1` | No tail calls |
| `FORGE_INLINE_THRESHOLD=<n>` | Inliner threshold |
| `FORGE_UNWIND_CALL_COST=<n>` | Extra inlining cost per call that may unwind |
| `FORGE_NO_UNWIND=1` | Compile without unwinding: no cleanup pads or LSDAs |
| `FORGE_NO_DEBUGINFO=1` | No DWARF even with `-Cdebuginfo` |
| `FORGE_NO_ICF=1` | No identical-code folding in the object writer (as `-Z merge-functions=disabled`), and no merging of duplicate function bodies in `forge-opt` (which `-Z merge-functions=disabled` keeps). Without it, functions fold from `opt-level=2` on (and at `s` and `z`), as with LLVM, and constants from `opt-level=1` |
| `FORGE_NO_DEVIRT=1`, `FORGE_NO_ARGFACTS=1`, `FORGE_NO_FASTPATH=1`, `FORGE_NO_PARAM_MERGE=1` | Turn off individual optimizations (see [`forge-opt`](../crates/forge-opt/README.md)) |
| `FORGE_NO_ALLOC_REDIRECT=1`, `FORGE_NO_ALLOC_FAST_PATH=1` | Executables call the `__rust_alloc` shim, and no direct `malloc` / `free` (64-bit Apple and Linux GNU/musl) |
| `FORGE_AARCH64_FP16=0` | Promote `f16` arithmetic to `f32` on AArch64 (see [`f16`](f16.md)) |
| `FORGE_AARCH64_DOTPROD=0` / `1` | AArch64: without / with `udot`/`sdot` whatever the target's baseline (on for Apple Silicon) |
| `FORGE_NO_FAST_O0=1` | Disable the fast `-O0` backend codegen path (keep full regalloc and AArch64/x86-64 machine passes at `-O0`) |
| `FORGE_X86_NO_PEEPHOLE=1`, `FORGE_X86_NO_EDGE_HOIST=1`, `FORGE_X86_NO_TAIL_MERGE=1` | Turn off x86-64 emitter optimizations |
| `FORGE_NO_INT_SCHED=1`, `FORGE_NO_CCMP_GUARD=1`, `FORGE_NO_EDGE_CSEL=1`, `FORGE_NO_EDGE_COPY_HOIST=1`, `FORGE_NO_NARROW_PEEPHOLE=1` | Turn off AArch64 emitter optimizations |

Every optimizer and emitter switch, with its exact effect and source location, is listed in [Engineering notes → Use it](engineering-notes.md#use-it).

## Using the plugin without `forge`

```sh
cargo build --release -p rustc_codegen_forge
RUSTFLAGS="-Zcodegen-backend=$PWD/target/release/librustc_codegen_forge.dylib" \
  cargo +nightly-2026-11-13 build --release --target aarch64-apple-darwin
```

Passing `--target` keeps build scripts and proc-macros on LLVM, because they run inside the compiler. `forge` handles that routing (on macOS and Linux glibc hosts it compiles proc-macros and their libraries with Forge too), the LLVM fallback and the store for you.
