# Engineering notes

This is Forge's detailed design and measurement log. It was the project README before the documentation moved to [`docs/`](../README.md#documentation). It records how each part works, what was measured, and what was tried and not kept, with dates where they matter. For task-oriented guides, start with the [README](../README.md) and the [CLI reference](cli.md).

Forge is a compiler backend for Rust, written in Rust, that replaces LLVM inside `rustc`. It only compiles Rust (through rustc's MIR), which keeps every layer small. See [ARCHITECTURE.md](../ARCHITECTURE.md) and [Architecture](architecture.md). The supported targets are listed in [Cross-compilation](cross-compilation.md).

## Use it

```sh
# 1. build the plugin (rust-toolchain.toml pins the nightly; rustup installs it)
~/.cargo/bin/cargo build --release -p rustc_codegen_forge

# 2. build any crate with it (panic=unwind, cargo's default, works on
#    aarch64-apple-darwin and aarch64-unknown-linux-gnu; -Cpanic=abort gives
#    the fastest code, see "Unwinding")
RUSTFLAGS="-Zcodegen-backend=$PWD/target/release/librustc_codegen_forge.dylib" \
  cargo +nightly-2026-11-13 build --release --target aarch64-apple-darwin
```

Passing `--target` keeps build scripts and proc-macros on LLVM (they run
inside the compiler). Debug knobs: `FORGE_DUMP_IR=1` (+ `FORGE_DUMP_FILTER`),
`FORGE_VERIFY=1`, `FORGE_OPT=0..3`, `FORGE_TIME=1`, `FORGE_PRINT_AFTER=<pass>`,
`FORGE_RA_EDIT_STATS=1` (one `raedits` line per function: the register
allocator's copies and moves by kind and place, with their loop weight),
`FORGE_VECTORIZE=0`, `FORGE_NO_VECTOR_SIMD=1`, `FORGE_PRINT_FUNC=<substr>`
(limits `FORGE_PRINT_AFTER`), `FORGE_NO_CRATE_OPT=1` (optimize each CGU
alone), `FORGE_NO_TAIL_CALLS=1`, `FORGE_INLINE_THRESHOLD=<n>`,
`FORGE_UNWIND_CALL_COST=<n>` (see "Whole program"),
`FORGE_NO_INLINE_FOOTPRINT=1` (at O3, a caller no longer charges the shared
bodies it copies outside loops against a budget of its own size, see
`FOOTPRINT_MIN` in `crates/forge-opt/src/inline.rs`),
`FORGE_NO_INLINE_BENEFIT=1` (at O3, large shared copies on error paths
and of drop glue and recursive types no longer need a specialization
benefit, see `BENEFIT_COST` in `crates/forge-opt/src/inline.rs`),
`FORGE_NO_FEW_SITES_LIMIT=1` (at O3, the wider few-site limits again:
callees of up to 8 call sites instead of 4 get the larger threshold, 250
instead of 165 in loops, and mid-size copies of such callees no longer
need a specialization benefit, see `O3_FEW_SITES` and `FEW_BENEFIT_COST`
in `crates/forge-opt/src/inline.rs`),
`FORGE_ALIAS_LB_EAGER=1` (alias analysis computes the lower bounds of loop
pointers for every pass, as it used to, instead of only for LICM on a
function with a loop pointer; empty or `0` is the default, see
`compute_with_lower_bounds` in `crates/forge-opt/src/alias.rs`),
`FORGE_NO_STORE_SINK=1` (`merge_tails` no longer sinks the stores that
every predecessor of a join makes to the same address right before jumping
to it into that join; empty or `0` keeps it on, see `sink_stores` in
`crates/forge-opt/src/tailmerge.rs`),
`FORGE_NO_THREEWAY_FOLD=1` (instcombine no longer moves the constant
tests of a block param that only receives three-way comparisons, the
`Ordering`s of lexicographic `cmp` chains, to its incoming edges as compares
of their operands; empty or `0` keeps it on, see `fold_ord_params` in
`crates/forge-opt/src/instcombine.rs`),
`FORGE_NO_DEVIRT=1` (a vtable or a function pointer known only through a
join, a helper's parameter or a function's result stays an indirect call,
see `crates/forge-opt/README.md`),
`FORGE_NO_ARGFACTS=1` (a pointer parameter of a local function that every
caller hands a private stack slot is no longer made `noalias` and
dereferenceable, see `crates/forge-opt/src/argfacts.rs`),
`FORGE_NO_ICF=1` (no folding of identical functions and constants in the
object writer, as with `-Z merge-functions=disabled`; unlike that option it
also stops the merging of duplicate function bodies in the IR, see
`crates/forge-opt/src/merge_funcs.rs`), `FORGE_NO_PARAM_MERGE=1` (local functions that differ only
in a few constants, symbol addresses or callees no longer share one body
taking them as arguments, see `merge_parameterized` and
`merge_shared_callees_with_uses` in
`crates/forge-opt/src/merge_funcs.rs`), `FORGE_NO_CONST_KEYS=1` (Mach-O: a crate's anonymous
constants keep local names, so the linker no longer merges them with the
identical ones of other crates), `FORGE_NO_ALLOC_REDIRECT=1` (an executable's allocations go
through the `__rust_alloc` shim again instead of straight to `__rdl_alloc`),
`FORGE_NO_ALLOC_FAST_PATH=1` (no direct `malloc`/`free`/`realloc` calls, in
the executable or in its allocator shim; 64-bit Apple targets),
`FORGE_NO_RELOAD_FORWARD=1` (the register allocator reloads a spilled value
from its slot even where a register still holds it, and stores it right
after its definition whatever reads the slot), `FORGE_NO_FASTPATH=1` (a
function keeps its frame on the way out that calls nothing: no `f.slow`
halves, see `crates/forge-opt/README.md`), `FORGE_NO_FALLTHROUGH_REPAIR=1`
(AArch64: a hot block that a `b` jumps to after branch forwarding stays where
the block order put it instead of moving right after the jump),
`FORGE_NO_LATCH_WEIGHT=1` (the block layout's fallthrough repairs weigh a
loop's conditional back edge that carries values like any other edge,
instead of twice: falling into the header also saves the jump of the edge
block that holds its moves, see `carries` in `crates/forge-opt/src/layout.rs`),
`FORGE_NO_CCMP_GUARD=1` (AArch64:
a loop guard split over two blocks keeps its own compare and branch instead
of becoming a `ccmp` at the latch; the two branches around one compare that
were already fused still are),
`FORGE_NO_EDGE_COPY_HOIST=1` (AArch64: the register moves of an edge
block stay in it, behind a `b` to its target, instead of moving before the
conditional branch to it when what they write is dead on the branch's other
side, see `crates/forge-aarch64/src/emit/edge_hoist.rs`),
`FORGE_NO_EDGE_CSEL=1` (AArch64: an edge block whose registers are live
on the other side of the `b.cond` before it keeps its moves and `b`,
instead of becoming `csel` / `csinc` / `csinv` before the branch, which
then goes straight to the target; empty or `0` leaves it on, see
`crates/forge-aarch64/src/emit/edge_csel.rs`),
`FORGE_NO_FAST_O0=1` (disable the fast `-O0` backend codegen path so `-O0`
runs the full register allocator and AArch64/x86-64 machine optimization
passes; empty or `0` leaves fast `-O0` on for non-proc-macro crates, see
`fast_o0_disabled` in `crates/forge/src/lib.rs`),
`FORGE_X86_NO_PEEPHOLE=1` (x86-64: two adjacent stores of eight zero bytes
stay two `mov qword [..], 0` instead of one `movups` of a zeroed vector
register, and `setcc` keeps its `movzx` instead of an `xor` of its register
before the compare; empty or `0` leaves them on, see `merge_zero_stores` and
`setcc_zero_first` in `crates/forge-x86_64/src/emit.rs`),
`FORGE_X86_NO_EDGE_HOIST=1` (x86-64: the moves of an edge block stay in
that block, after the conditional branch to it and before a `jmp`, instead
of going before the branch when what they write is dead on its other side;
`FORGE_X86_EDGE_HOIST_RELOADS=0` keeps only the reloads of spilled values
there; empty or `0` leaves the first on; see
`crates/forge-x86_64/src/emit/edge_hoist.rs`),
`FORGE_X86_NO_EDGE_DEDUP=1` (x86-64: when edge moves go before a branch,
the branch's other side keeps its own moves that repeat them, instead of
dropping those whose register or slot still holds the value when that side
is entered from the branch only; empty or `0` leaves it on; see
`drop_repeated_moves` in `crates/forge-x86_64/src/emit/edge_hoist.rs`),
`FORGE_X86_NO_TAIL_MERGE=1` (x86-64: blocks that end with the same
instructions and allocator moves before a jump to the same block, a return
or a trap each keep their copy, instead of jumping to one; empty or `0`
leaves it on; see `crates/forge-x86_64/src/emit/tail_merge.rs`),
`FORGE_NO_INT_SCHED=1` (AArch64:
loads and multiplies of hot loop blocks are no longer moved up ahead of
the instructions they do not depend on before register allocation, see
`crates/forge-aarch64/src/emit/sched.rs`),
`FORGE_NO_NARROW_PEEPHOLE=1` (AArch64: bytes and halfwords get their
`uxtb` / `uxth` back where only the new bit-width tracking proved the
register already zero-extended (masks, shifts, sums that cannot wrap,
values after a range check: `known_width` and `find_range_facts` in
`crates/forge-aarch64/src/lower.rs`), adjacent zero stores stay apart
(`merge_zero_stores`), and a branch on a one-bit `and` that has other
uses tests the `and`'s result with `cbz` / `cbnz` again instead of the
bit of its source with `tbz` / `tbnz`).

### Cross-compile for Apple Arm64

On an Apple Silicon Mac, install the target's Xcode SDK and the matching
Rust standard library for the nightly used to build the plugin. For iOS:

```sh
rustup target add --toolchain nightly-2026-11-13 aarch64-apple-ios aarch64-apple-ios-sim
IPHONEOS_DEPLOYMENT_TARGET=17.2 forge build --release --target aarch64-apple-ios
IPHONEOS_DEPLOYMENT_TARGET=17.2 forge build --release --target aarch64-apple-ios-sim
```

| Rust device target | Simulator target | Deployment setting |
|---|---|---|
| `aarch64-apple-ios` | `aarch64-apple-ios-sim` | `IPHONEOS_DEPLOYMENT_TARGET` |
| `aarch64-apple-tvos` | `aarch64-apple-tvos-sim` | `TVOS_DEPLOYMENT_TARGET` |
| `aarch64-apple-visionos` | `aarch64-apple-visionos-sim` | `XROS_DEPLOYMENT_TARGET` |
| `aarch64-apple-watchos` | `aarch64-apple-watchos-sim` | `WATCHOS_DEPLOYMENT_TARGET` |

For Mac Catalyst, install `aarch64-apple-ios-macabi` with rustup and pass
`--target aarch64-apple-ios-macabi` to `forge build`. It links against
the Catalyst libraries in Xcode's macOS SDK. Set `IPHONEOS_DEPLOYMENT_TARGET`
to select the minimum Catalyst version (default 14.0 on Arm64).

Cargo writes binaries to `target/<triple>/release/`. Device and simulator
objects use distinct Mach-O platforms. Both use the Apple Arm64 calling
convention. The watchOS device target uses 64-bit pointers and requires
watchOS 26 or later. Forge does not implement the `arm64_32` or `arm64e` ABI.

`forge` also accepts Cargo's `build.target` configuration and
`CARGO_BUILD_TARGET`. During cross-compilation, the host's build scripts and
their dependencies use LLVM.

With all nine targets installed, `tests/apple-arm64/check.sh` checks the
object headers, atomics and C linkage against each SDK. It takes the release
plugin and CLI from `FORGE_BIN_DIR` (default `target/release`). The check
only compiles and links.

To execute the ABI and generated-program tests, compare threaded Rust and C ABI
output with LLVM, and run the full `forge-opt` unit suite with both backends:

```sh
tests/apple-arm64/run.sh aarch64-apple-ios-sim "$UDID"  # booted simulator
tests/apple-arm64/run.sh aarch64-apple-ios-macabi       # runs directly on the Mac
```

The same runner takes the tvOS, visionOS and watchOS simulator triples and
a matching booted simulator UDID. It reads the plugin from `FORGE_BIN_DIR`
(default `target-plugin/release`).

### Cross-compile for Android Arm64

Install the Android NDK on the build host and set `ANDROID_NDK_BIN` to the
NDK's `toolchains/llvm/prebuilt/<host-tag>/bin` directory.

```sh
rustup target add --toolchain nightly-2026-11-13 aarch64-linux-android
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK_BIN/aarch64-linux-android29-clang"
forge build --release --target aarch64-linux-android
```

Use API level 29 or later for the linker and the app's `minSdkVersion`.
Forge emits native [ELF thread-local storage](https://android.googlesource.com/platform/bionic/+/HEAD/android-changes-for-ndk-developers.md#elf-tls-available-for-api-level-29).
Cargo writes a `cdylib` crate's `.so` to
`target/aarch64-linux-android/release/`. Package it as an `arm64-v8a`
library in the Android app. To verify the backend and native TLS relocations
against the NDK, run `tests/android-arm64/check.sh`. With a connected
ARM64 device or emulator running API 29 or later, run
`tests/android-arm64/run.sh <adb-serial>` to execute the ABI and generated
program suites and compare the individual `forge-opt` test outcomes
with LLVM. It uses the already-connected device you select.

## `forge`: cargo, faster, with a shared build store

`forge` takes cargo's command line and runs the real cargo, so workspaces,
`-p`, features, profiles, build scripts, proc-macros and lockfiles behave
exactly as they do with cargo. What it adds:

* **the Forge backend** for the code that ships;
* **a shared store** (`~/.forge/store`), like pnpm's: a crate compiled once
  is cloned into every project that needs the same build of it, instead of
  being compiled and stored again in each `target/`;
* **rustc's parallel frontend** (`-Zthreads`);
* **a CPU budget** that follows the power source and is shared by every
  `forge` build of the machine (see "Power and CPU use").

```sh
~/.cargo/bin/cargo build --release -p rustc_codegen_forge -p forge-tool
target/release/forge setup        # plugin + forge -> ~/.forge, and what is left to do (PATH)
forge doctor                      # is the installation sound?

forge build --release             # in any Rust project, instead of cargo
forge run / test / check / clippy / doc / install / bench ...
forge store status                # size, units, space saved
forge store gc [--older-than AGE] [--max-size 5G] [--all] [--lock-timeout SECS]
forge store verify [--dry-run]    # rehash every file, quarantine what is damaged or tampered
forge du                          # what ./target really costs on disk
forge worktree seed [FROM]        # start a git worktree with the dependencies built in another
forge dist --targets all-desktop  # release archives + SHA256SUMS, one per target
forge cross linux-x64 test        # a cargo command for another target, by a short name
forge audit [--licenses]          # Cargo.lock against RustSec advisories (exit 1 if vulnerable)
forge audit --sbom cyclonedx|spdx # CycloneDX 1.5 / SPDX 2.3 JSON SBOM of Cargo.lock
forge unused [--workspace]        # dependencies that no source file names
forge outdated [--root-deps-only] # newer releases on crates.io: Compat and Latest
forge size [PATH] [--crates]      # what takes the space in a binary (alias: bloat)
forge timings [--html t.html]     # where a build's time goes: crates, phases, store hits
forge docker init && forge docker build   # cached Docker builds, see "Docker images"
forge watch -x check -x test      # run them again when a source file changes
forge test --fast                 # every test in its own process, in parallel
```

`forge audit`, `forge unused` and `forge outdated` stand in for
`cargo audit` (plus `cargo deny`'s license check and an SBOM generator),
`cargo machete` and `cargo outdated`, with nothing to install and nothing to
compile. `audit` clones the RustSec database into `$FORGE_HOME/advisory-db`
(refreshed hourly; `--no-fetch` stays offline, `--db DIR` reads another
copy, `--ignore ID` or `.cargo/audit.toml` silence an advisory). `unused`
reads the sources, not a build: silence a false positive with
`# forge-unused: ignore` on the dependency's line or
`[package.metadata.forge.unused] ignored = [...]`. `outdated` reads the
crates.io sparse index, cached in `$FORGE_HOME/index-cache` (`--offline`
also reads Cargo's own index cache). Each takes `--json`.

**`forge size`** (alias `forge bloat`) reads ELF (32/64-bit), Mach-O, PE/COFF
and WebAssembly files itself and demangles Rust symbols (legacy and v0):
sections, the largest functions (`-n 20`), or code by crate (`--crates`).
Without a path it builds the project's binary first (`--release`, `--bin`,
`--target`). `--save-baseline base.json` keeps every section, crate and
function; `--diff base.json` (or `--diff other-binary`) shows what grew and
shrank (`+12.4 KiB`, `-48.2 KiB`). `--json` for scripts.

**`forge timings`** runs `forge build` (arguments after `--` go to cargo)
and times every rustc invocation: store hit or compile, the backend's
phases (frontend, backend, opt, codegen, link), C/C++ objects from the
native cache, CPU use and an estimated critical path. `--html PATH` writes
a self-contained timeline; `--json` the data. The events go through
`FORGE_TIMINGS_LOG`, which is not part of any store key: a timed build
shares the store with the others.


`forge watch` (in place of cargo-watch) runs `forge check`, or each `-x CMD`
in order, when a file of the workspace changes: FSEvents on macOS, inotify
on Linux and `ReadDirectoryChangesW` on Windows wake it up, so it uses no CPU
while it waits, and it scans on a timer elsewhere (`--poll` forces that). Target directories, `.git`,
editors' temporary files and what the root `.gitignore` names are ignored,
with `-i GLOB` for more and `-w PATH` to watch something else. An edit
during a run stops it (SIGTERM to the whole process group) and starts over;
a command that ends takes what it left in the background with it.
`--debounce-ms N` (150), `--clear`, `--postpone` and `--once` are there too.

`forge test --fast` (like cargo-nextest) builds the test binaries as
`forge test --no-run` does, lists their tests and runs each one in its own
process, `-j N` at a time: `--retries N` for flaky tests, `--timeout SECS`,
`--no-fail-fast`, `--junit PATH`, `--filter SUBSTR`, `--ignored`,
`--include-ignored`, `--list`, `--no-capture`. It exits with 100 when a
test fails. The binaries run as cargo runs them: through the target's
`runner`, with the library directories of the build scripts. A binary with
its own harness (`harness = false`) that does not list its tests like the
standard one is run as one test. Doctests are not run; plain `forge test`
is cargo's runner.

`forge`'s own flags: `--llvm` (compile with LLVM), `--no-store`,
`--power auto|eco|max` (see "Power and CPU use"),
`--no-host-macros` (proc-macros and host libraries with LLVM; by default
Forge compiles them too on macOS and glibc Linux, see below). Environment: `FORGE_STORE`
(store location), `FORGE_HOME` (default `~/.forge`), `FORGE_BACKEND` (path
of the plugin), `FORGE_POWER`, `FORGE_JOBS`, `FORGE_THREADS` (`1` turns the
parallel frontend off), `FORGE_CODEGEN_THREADS`, `FORGE_NO_JOBSERVER_THREADS`, `FORGE_SCHEDULER=0`,
`FORGE_VERBOSE=1` (one line per rustc invocation: hit or miss, and why a unit
was not stored), `FORGE_KEY_TRACE=<dir>` (what went into each key),
`FORGE_RELOCATE_WORKSPACE=0` (workspace crates stay in their checkout, see
"Workspace crates in several checkouts"),
`FORGE_NO_PROBE_CACHE=1` (cargo's questions to rustc, `-vV` and
`--print=cfg`, go to rustc every time instead of `$FORGE_HOME/cache`),
`FORGE_STORE_VERIFY=1` (a store entry that fails verification during a build
is quarantined and reported, see "Security"),
`FORGE_ALLOW_UNTRUSTED_BACKEND=1` (load a plugin other users could replace).

### Docker images

Two commands give a project a multi-stage Dockerfile whose dependency layer
stays cached until a manifest or `Cargo.lock` changes, and whose code the
Forge backend compiles, not LLVM, in the Linux container:

```sh
forge docker init                 # Dockerfile + .dockerignore (static musl, distroless, non-root)
forge docker build                # docker build with BuildKit (DOCKER_BUILDKIT=1), tagged <package>:latest
forge docker init --llvm          # the same Dockerfile, compiled with LLVM
```

The same Dockerfile builds for `linux/arm64` and `linux/amd64` (`forge
docker build --platform linux/amd64`): the image's host is a native Forge
host, `aarch64-unknown-linux-gnu` or `x86_64-unknown-linux-gnu` (see "Native
Linux hosts").

`forge docker init` options: `--target musl|gnu|TRIPLE` (`musl`, the
default, is a static executable for the image's architecture, linked with
`rust-lld`), `--base scratch|distroless|alpine|debian`, `--bin NAME` (found
when the workspace has one binary, or from `default-run`), `--port PORT`
(`EXPOSE`), `--llvm` (compile with LLVM: the image builds `forge` alone, not
its backend), `--output PATH`, `--force`. `forge docker build [-t TAG] [-f
FILE] [--platform P] [--forge-src DIR] [CONTEXT] [-- <docker build args>]`.

The image builds Forge from `FORGE_SRC` (a build argument, default
`https://github.com/0xtlt/forge.git#main`). From a private repository, pass
a token: `forge docker build -- --secret id=GIT_AUTH_TOKEN,env=GITHUB_TOKEN`.
`--forge-src DIR` builds it from a local checkout instead (a clean one: its
`target/` would be sent to Docker too).

The Dockerfile's stages, as `cargo-chef` splits them:

1. **forge-src**, **forge-toolchain**, **forge-build**, **forge**: install
   `FORGE_TOOLCHAIN` in `RUST_IMAGE` (the nightly the backend links
   against), build `forge` and `librustc_codegen_forge.so` once with it and
   its `rustc-dev` component, then `forge setup --backend` installs both
   under `/root/.forge` and `forge doctor` fails the build if rustc cannot
   load the backend. Forge's checkout and its `target/` (a cache mount) stay
   out of the image. With `--llvm`, `forge` alone is built and copied into
   `RUST_IMAGE`: it drives cargo with LLVM (`--llvm`), the shared store and
   `cook`.
2. **planner**: `forge docker prepare` writes `recipe.json`: the manifests,
   `Cargo.lock`, `.cargo/config.toml`, `rust-toolchain.toml`, and the path of
   every target (libraries, proc-macros, binaries, examples, tests, benches,
   build scripts) of every member and path dependency. Never a source
   file's content: editing `src/main.rs` gives the same bytes, so Docker
   keeps the next layer.
3. **builder**: `rustup target add` gives the toolchain that compiles (the
   backend's nightly, or with `--llvm` the image's own) the standard library
   of the target. `forge docker cook --release` writes the workspace again from
   the recipe with empty sources, builds it, then removes the stubs and what
   was compiled from them. Only the dependencies stay, in `target/` (the
   layer) and in the store, a BuildKit cache mount
   (`--mount=type=cache,id=forge-store,target=/root/.forge/store`, next to
   cargo's registry and git caches) that survives a lockfile change. Then
   `COPY . .` and `forge build --release` compile the workspace's crates, and
   only those, whatever the modification times of the copied files.
4. **runtime**: the stripped executable alone, as a non-root user, on
   `scratch`, `distroless` (`static` for musl, `cc` for glibc), `alpine` or
   `debian:bookworm-slim`.

`forge docker cook` takes `forge build`'s selection flags (`--target`,
`--bin`, `-p`, `--features`, `--all-features`, `--no-default-features`,
`--profile`, `--locked`, `--offline`, `--llvm`, ...) and `--no-build` (write
the skeleton only). It never replaces a file that already exists.

`scripts/linux/docker-native.sh [FORGE]` (`FORGE_LINUX_ARCH=amd64` for
x86-64) checks all of it with a real `docker build` of a small crate, from
this checkout: the image builds and installs the backend, `forge doctor`
passes there, `cook` and `forge build` compile without `--llvm` (and the
executable is not the one of the `--llvm` Dockerfile), an edit of
`src/main.rs` keeps `recipe.json` and the `cook` layer, and the `scratch`
image runs. Its buildx builder, cache mounts and images are removed
afterwards.

### Release archives: `forge dist` and `forge cross`

`forge dist` builds one package for several targets and packs what a release
needs, in one command:

```sh
forge dist                                  # the host, or the manifest's targets -> ./dist
forge dist --targets all-desktop,wasi       # five desktop archives and a .wasm
forge dist --targets linux-x64 --dry-run    # the plan (add --json for scripts); nothing is compiled
forge dist --bin cli --out-dir release --version 1.2.0 --checksums -- --locked --features tls
```

```text
forge dist: demo 1.2.3 (profile release) -> /work/demo/dist
  target                      artifact                                          size  sha256        time  status
  aarch64-apple-darwin        demo-1.2.3-aarch64-apple-darwin.tar.gz        146.7 kB  17c001ef67b3  0.4s  ok
  x86_64-unknown-linux-musl   demo-1.2.3-x86_64-unknown-linux-musl.tar.gz   214.5 kB  8418c8e46794  0.4s  ok
  wasm32-wasip1               demo-1.2.3-wasm32-wasip1.wasm                  52.0 kB  3deba5d65209  0.3s  ok
  checksums: /work/demo/dist/SHA256SUMS
```

* **Targets** are Rust triples or short names: `macos-arm64`, `macos-x64`,
  `linux-x64` and `linux-arm64` (musl; `-gnu` for glibc), `windows-x64`
  (`windows-msvc`), `windows-gnu`, `wasm` (`wasm32-unknown-unknown`), `wasi`
  (`wasm32-wasip1`), `wasip2` (`wasm32-wasip2`), `host`, `macos` / `linux` / `linux-musl` / `linux-gnu`
  (the host's architecture) and `all-desktop` (`macos-arm64`, `macos-x64`,
  `linux-x64`, `linux-arm64`, `windows-x64`). A name rustc does not know is
  refused before anything is built.
* **Each target is a plain `forge build --release --target <TRIPLE>`** of the
  package: the same target directory and store keys as a build by hand, so a
  target that is already built costs a fingerprint check. A target that fails
  does not stop the others; the command then exits with 1.
* **The package** is the current one, `--package`, or the only workspace
  member with a binary. Its name, version, binaries (`--bin` picks some) and
  its `README*` / `LICENSE*` / `COPYING*` files (the workspace's when it has
  none, and the `readme` / `license-file` the manifest names) are found with
  `cargo metadata`.
* **Artifacts**: `<name>-<version>-<triple>.tar.gz`, `.zip` for Windows, and
  the bare `<bin>-<version>-<triple>.wasm` for WebAssembly (`--format
  tar.gz|zip|none` decides otherwise). The binaries are copies stripped with
  the toolchain's `llvm-strip` (`--no-strip` keeps the symbols); the target
  directory keeps the originals. For a target specification
  (`--targets specs/board.json`) the name has the file's stem, `board`. A
  version, a package or a target whose name would lead out of the output
  directory (`/`, `\`, `..`) is refused.
* **Only what was planned is packed**: the package's own binaries by their
  names (or, for WebAssembly without a binary, the `.wasm` of its `cdylib`),
  one build per target. A `--target` after `--` that names another target than
  the plan's is refused.
* **`SHA256SUMS`** (read by `sha256sum -c` and `shasum -a 256 -c`) lists the
  artifacts of the run and keeps the lines of earlier runs whose files are
  still there, so targets built one machine at a time add up. `--checksums`
  also writes `<artifact>.sha256`; one that is already there is rewritten when
  its artifact is replaced. Artifacts are written under a fresh temporary name
  and renamed (a symbolic link in the output directory is replaced, never
  written through), and runs that share an output directory take turns
  (`.SHA256SUMS.lock`, while they write).
* **Archives are reproducible**: written by `forge` itself (no `tar` or `zip`
  needed), entries in a fixed order, no owner, one time stamp
  (`SOURCE_DATE_EPOCH`, else 2006-07-24 like cargo's `.crate` files). The same
  binaries give the same checksums. A name too long for ustar (over 100
  bytes) is in a PAX header; a `.zip` stays under the limits of the format
  without ZIP64 (65,534 files, 4 GiB) or is refused.

Defaults can live in the manifest (`[workspace.metadata.forge.dist]` works
too):

```toml
[package.metadata.forge.dist]
targets = ["all-desktop", "wasi"]
format = "auto"                # auto | tar.gz | zip | none
out-dir = "dist"               # from the package's directory
include = ["CHANGELOG.md"]     # more files for the archives
strip = true
```

`include` takes files inside the package, by a path from its directory: an
absolute path, `..` and a symbolic link that leads out of the package are
refused, and so is a file under the name of a binary or of another document
of the archive.

The toolchain needs the standard library of each target (`rustup target add
<triple>`; the plan says which are missing), and
`x86_64-pc-windows-msvc` from another system also needs the Windows SDK's
import libraries, like any cross-link to MSVC.

`forge cross <TARGET> [build|check|test|run|...]` is that cargo command with
`--target <TRIPLE>`, by the same short names: `forge cross linux-musl`,
`forge cross wasm32 check`, `forge cross --target windows-x64 build
--release`. Without a target, `forge cross` is `forge dist`.

### Power and CPU use

`--power <mode>`, or `FORGE_POWER=<mode>` (the flag wins), says how much of
the machine a build uses:

| mode | cargo's `-j` | `-Zthreads` | macOS quality of service |
|---|---|---|---|
| `auto` (default) on AC power (`build`/`test`, desktop or WSL) | cores − min(4, cores / 4) (all cores if ≤ 4) | 2, 1 for units LLVM generates code for | default |
| `auto` (default) on AC power (`check`/`clippy`/`doc`, desktop or WSL) | every core | min(4, cores), 1 for units LLVM generates code for | default |
| `auto` on battery, `eco` | half the performance cores, at least 1 | 1 | utility |
| `max`, or `auto` in CI / headless Linux (incl. containers) on AC | every core | 4 | default |

The power source is `pmset -g batt`'s on macOS, `/sys/class/power_supply` on
Linux, `GetSystemPowerStatus` on Windows, and AC where that cannot be asked
(other systems, desktops). The performance cores are the first performance
level on macOS, `/sys/devices/cpu_core/cpus` on Linux, and on Windows the
logical processors of the cores in the highest efficiency class
(`GetLogicalProcessorInformationEx`); every core where all are alike. Headless Linux means Linux (including containers) without `DISPLAY` or
`WAYLAND_DISPLAY`, outside WSL (`WSL_DISTRO_NAME` / `WSL_INTEROP`), while on AC
power. Utility quality of service is `/usr/sbin/taskpolicy -c utility`, when it
exists: macOS keeps the compilers away from the performance cores' boost clocks. `forge run`, `test` and `bench`
only run the compilers that way, not your programs.

* `-j` / `--jobs` on the command line, `FORGE_JOBS`, `CARGO_BUILD_JOBS` and
  `build.jobs` in a cargo configuration (`--config`, included files and `-C`
  too) replace the mode's `-j`, in that order; as in cargo, `--config` wins
  over `CARGO_BUILD_JOBS`.
  `forge` adds `-j` to cargo's command line only when it is the mode's or
  `FORGE_JOBS`'s, and not under an inherited jobserver (`make -j`), where
  cargo would ignore it.
* `FORGE_THREADS=<n>` replaces the mode's `-Zthreads` for every unit.
* `FORGE_VERBOSE=1` prints what was chosen.

Build scripts, and crates whose root file's directory holds less than
150 kB of `.rs` files (and on 1-4 core builds with at least 40 packages in
`Cargo.lock`, non-primary transitive dependencies, proc-macros, tests, and
standalone targets, where Cargo already saturates all cores across concurrent
crates), get one thread whatever the mode, unless `FORGE_THREADS` is set.
Standalone files in `examples/`, `tests/`, `benches/`, and `src/bin/` count
only their own file, matching `<stem>/` module directory, and `common` helper
rather than unrelated sibling targets. Optimized non-test, non-standalone
final artifacts (such as a `--release` `src/main.rs` binary or `cdylib`, which
compile alone at the end of a build or during an edit-rebuild loop and often
expand proc-macros into thousands of lines), as well as non-test,
non-standalone primary packages (counting 4 kB per `#[derive(...)]`
attribute toward the 150 kB threshold so derive-heavy workspace crates keep
parallel frontend threads) and final artifacts with at least 150 kB of
source, keep the build's frontend threads. The parallel frontend
costs CPU on every unit it is
on (about 10% with no second thread to run, half as much again with them)
and only pays on a crate large enough to keep its threads busy. On six
projects (cold and incremental dev, O1 and release builds, 4 threads, Ryzen
7 PRO 8700GE) the rule saves up to 9% of the CPU (1-9% wherever a crate is
small enough; `regex`, whose crates are all larger, is unchanged), an
incremental build is up to 4% faster, and no build is slower. 300 kB also takes `proc-macro2`, which `syn`
waits for: builds of `syn` get 3-6% slower. Other rules were slower too: one
thread for the dependencies that depend on nothing makes `regex` 14-25%
slower (`regex-syntax` is what it waits for), and holding the jobserver's
tokens back while more than 4 units run costs 2-8% of wall time. The rule looks at the sources only, so a unit keeps its
key in the store from build to build.

`-Zthreads` is part of a unit's key in the store: rustc's outputs are
equivalent whatever the number of threads, but not identical (64 of the 83
artifacts of a release build of `forge-tool` differ between 1 and 4; none did
between 2 and 4, which nothing guarantees). So the
first build of a crate on battery does not find the units stored on AC. A
project that is already built is not compiled again when the power source
changes; set `FORGE_THREADS` to share the store between modes.

**Stable toolchains.** A stable rustc takes `-Zthreads` only with
`RUSTC_BOOTSTRAP=1`. Forge sets that on the units its backend compiles, for
`-Zcodegen-backend`, and on no other unit. So on stable, those units get the
mode's threads, with the same small-crate rule, and the units LLVM compiles
(`--llvm`, fallbacks, the metadata-only units of `check`) keep one thread:
`RUSTC_BOOTSTRAP=1` is never set for the parallel frontend alone.
`RUSTC_BOOTSTRAP=-1` turns both options off. Before the first build with a
stable `rustc` binary, the front-end compiles an empty library with
`-Zthreads=2` and `RUSTC_BOOTSTRAP=1`, and keeps the answer in
`$FORGE_HOME/cache` (`rustc-threads-*`): a `rustc` that fails or prints
anything, such as one built without the parallel frontend, builds with one
thread. A probe still running after 30 s counts as a no for that build and
is asked again by the next one. Measured on `rustc 1.100.1`, cold builds
with an empty store, with and without it, interleaved: on the Ryzen 7 PRO
8700GE (headless, `max`, 4 threads; median of 5) dev and release builds took
17-35% less wall time (realworld 19% / 17%, synbench 34% / 29%, `clap` 24% /
20%, `tokio` 34% / 35%) for 10-34% more CPU, and the first dev build after an
edit of `clap_builder` or `tokio` 33-40% less; later edits, and edits of
small crates, are unchanged. On an M4 Pro (`auto` on AC, 2 threads; median of
11) cold builds took 3-28% less wall time for 0-14% more CPU. No build failed,
and no build of `serde`, `syn`, `tokio`, `clap`, `regex` or Forge itself with
4 or 8 threads did either.

**One budget for the machine.** Builds in several worktrees at once share
the machine's slots, one per thread of work, instead of using every core
each. Each rustc holds one (a locked file in `$FORGE_HOME/scheduler/slots`)
while it runs, and waits for one if there is none. It gets a jobserver of its
own (a FIFO), in which the wrapper puts a token for each further slot it
could take; rustc's threads and Forge's optimizer and code generator use
those, and give them back when another rustc waits. The slots are as many as
the mode's `-j` (or yours, if it is larger), and one build never holds more
than its own `-j`. The locks are the kernel's, and a rustc shares the
ones of its slots: a build that crashes or is killed releases them when its
last compiler ends, and its directory is removed by the next build after
that. (On Windows, a compiler ends with its wrapper.) A build stopped with `^Z` is not waited for. Only compilers are
scheduled: build scripts, the C code they compile, rustdoc and tests are
bounded by cargo alone. Scheduler-issued FIFO tokens for extra threads need
macOS, Linux or Android; on Windows only the number of rustc processes is
shared by the scheduler, while extra threads inside rustc come from Cargo's or
make's named-semaphore jobserver. Under an inherited jobserver
(`make -j`) that is the case too: rustc's threads are the ones make has tokens
for. `FORGE_SCHEDULER=0` turns all of it off.

**Memory.** A rustc also waits for memory: the estimated peaks of the
running jobs (each crate's last peak RSS) must fit in the RAM less a headroom
of 15%. While less than the headroom is available, a job is admitted while it
and the running ones, at their estimates, fit above a floor of 5%: the number
of rustc falls with the memory left instead of dropping to one, and one runs
below the floor. On macOS, the file cache counts as available, also the part
a build keeps active. A job that memory holds back takes no CPU slot, and one
that waited 3 s goes before the jobs that came after it. `FORGE_MAX_MEMORY`
sets the budget. `FORGE_SCHEDULER_MEM=0` turns memory gating off.

A crate estimated at 2 GiB or more is heavy. A crate estimated at 35% of the
budget or more is also heavy and waits for other heavy crates to finish.
Otherwise, the limit starts at two heavy crates at once. To raise it,
Forge counts how many fit at the larger of 12 GiB and twice the largest
heavy estimate, including the incoming one. For this calculation it caps
the budget at detected RAM less headroom. Without a memory reading the
limit stays at one or two. The first job can always start. Each additional
job must fit the budget alongside all existing reservations.

At the end of a build, Forge reports waits of a second or more. It totals
waits for each heavy-crate limit separately from low memory and a full
budget. `--quiet` and `forge run` suppress these notes.

**Threads inside rustc.** Under a pipe jobserver (the one of plain cargo
with `-Zcodegen-backend`, of `FORGE_SCHEDULER=0`, or of `make -j`) the
optimizer and the code generator take an extra thread per token, like under
a FIFO: a helper thread waits on the pipe (which stays blocking: it is
shared with cargo) while a pool could use more threads and the rustc has room
for one, and every token goes back when its thread ends, also when it panics.
When the last pool that wants threads ends, it does not return before the
helper is out of its read (`SIGUSR1` interrupts it, as in rustc's own
jobserver client) and every token not in use is back, so a rustc whose pools
are done holds none, as long as `SIGUSR1` can still interrupt the read: if
something else changes its handler mid-run, the pool stops signaling and
returns rather than hang, and the helper reads no more after its current
read. On macOS a `SIGUSR1` handler Forge did not install (rustc's is
vouched for by the backend) is not used, so there is then one thread per
rustc. On Windows, under a named-semaphore jobserver (`--jobserver-auth=<name>`
from Cargo or GNU make), each extra thread takes a token with a non-blocking
`WaitForSingleObject` and releases it on drop (also on panic), holding none
between pools; no helper thread or signal is needed.
`FORGE_NO_JOBSERVER_THREADS=1` brings back one thread per rustc under pipe and
Windows semaphore jobservers. Under any other jobserver there is one thread per
rustc. Everywhere
`FORGE_CODEGEN_THREADS=<n>` is the most threads one rustc's pools use. Reading
the dependencies' modules ahead of a link counts as one of them. A rustc
started without any jobserver uses every core.

Three release builds of `forge-tool` at once (M4 Pro, 14 cores, AC, no store):

| | wall | CPU | most rustc threads running at once |
|---|---|---|---|
| before | 12.9 s | 146 s | 42 |
| `auto` | 19.1 s | 119 s | 11 |
| `eco` | 33.7 s | 146 s | 6 |

One build alone takes 8.6 s in `auto` and 6.8 s in `max` (6.7 to 7.3 s before).
Counts are samples of running threads every 0.1 s; the budgets are 10 and 5.

On Unix, Forge caches the C, C++ and assembly objects that Cargo build
scripts compile. Nothing needs to be installed: without `ccache` on `PATH`,
the objects are kept in `$FORGE_HOME/native-cache`. A second worktree that
builds bundled SQLite, `ring` or `aws-lc` runs the build scripts and compiles
no C file. This covers compiler calls that resolve `cc`, `c++`, `clang`,
`clang++`, `gcc` or `g++` through `PATH`.

* Each source is preprocessed before its object is reused, so a changed
  header, or one that appears, is a miss. The key also covers the compiler
  (and the SDK), the options and, with debug information, the working
  directory and the contents of every file read.
* For cached `-c` compilations, when the compiler supports `-ffile-prefix-map`
  and the caller did not pass a prefix-map or coverage/profile flag, Forge
  adds `-ffile-prefix-map=<target_dir>/=/forge-target/` so generated headers
  and sources under `target/` (such as `OUT_DIR`) produce worktree-independent
  debug information and `__FILE__` expansions and are shared across worktrees.
  Workspace C/C++ files are not remapped and keep their real paths; to step
  into generated files under `target/` in a debugger, map `/forge-target` back
  to `<target_dir>` (for example `settings set target.source-map /forge-target
  <target_dir>` in `lldb` or `set substitute-path /forge-target <target_dir>`
  in `gdb`).
* An object that still contains a local worktree path (for example, a workspace
  file with debug info, an explicit path macro, or a compiler without
  `-ffile-prefix-map`) stays keyed to its own worktree.
* Only `-c` of one source with `-o` is cached. Links, several sources,
  sanitizers, coverage/profile flags, options that read or write other files,
  dependency files without `-MF` and `-MT`, and compilations that fail go to
  the compiler unchanged (with no `-ffile-prefix-map` added). Failures are
  never stored.
* The build's last line counts the objects (`C/C++: 312 objects reused, 0
  compiled`); `forge store status` shows the cache and `forge store gc` prunes
  it with the same limits as the store (`--max-size` applies to each).

With `ccache` on `PATH`, Forge uses it instead, and `ccache --show-stats`
reports its hits. `FORGE_NATIVE_CACHE=1` takes the built-in cache even then,
and `FORGE_NATIVE_CACHE=0` or `--no-store` turns both off. Cargo still runs
build scripts in a fresh target directory.

Projects that call a compiler by absolute path can configure `ccache`
explicitly. This example selects Xcode's Clang for Apple silicon builds.

```sh
CC_aarch64_apple_darwin="ccache $(xcrun --find clang)" \
CXX_aarch64_apple_darwin="ccache $(xcrun --find clang++)" \
CCACHE_COMPILERCHECK=content CCACHE_NODIRECT=1 FORGE_NATIVE_CACHE=0 \
forge build --release
```

On Windows, a project using cc-rs with MinGW `gcc` and `g++` can opt in
for that target from PowerShell. This configuration preprocesses headers on
each build and includes the compiler driver, C and C++ frontends, and
assembler contents in the native cache check.

```powershell
$env:CC_x86_64_pc_windows_gnu = 'ccache gcc'
$env:CXX_x86_64_pc_windows_gnu = 'ccache g++'
$env:CCACHE_COMPILERCHECK = 'content'
$env:CCACHE_NODIRECT = '1'
$helpers = @(
    gcc -print-prog-name=cc1
    g++ -print-prog-name=cc1plus
    gcc -print-prog-name=as
)
$env:CCACHE_EXTRAFILES = ($helpers | ForEach-Object {
    (Resolve-Path -LiteralPath $_ -ErrorAction Stop).Path
}) -join ';'
forge build --release --target x86_64-pc-windows-gnu
```

`forge worktree seed [FROM]`, run in a git worktree without a target
directory, clones the dependencies that another checkout of the repository
has built (default: the main worktree). The files are copy-on-write clones on
APFS, and on Linux filesystems with reflinks; elsewhere they are copies. The
first build in the worktree then runs no build script of those dependencies.

```sh
git worktree add ../feature && cd ../feature
forge worktree seed               # or: forge worktree seed ../other-checkout
forge build
```

Only what Cargo can judge from another directory is taken:

* Units of registry and git dependencies, with their fingerprints: Cargo
  identifies them by version. Cargo compares the workspace's own crates and
  path dependencies with the last build by modification time, so seeding them
  could hide an edit. They are left out, and Cargo always builds them here.
* Units that do not contain the other checkout's path (`env!("OUT_DIR")` in
  a library, a CMake build directory). The others come from the store or are
  built again. Cargo's record of a build script's `OUT_DIR` is updated.
* Live `incremental` directories, final binaries and documentation stay in
  the source checkout. Portable session references can seed a profile even
  when it has no registry or git dependencies.

A target directory that is not empty is left alone without `--force`, and a
`target` that is a symbolic link always is. The command refuses to run while
either directory is being built, or when `CARGO_TARGET_DIR` or a Cargo config
puts the target directory elsewhere.

`FORGE_BUILD_STD=1 forge build` (or `run`) also compiles the standard library
with Forge (`cargo -Zbuild-std`; needs the `rust-src` component), with the
profile of the build. The store keeps it like any dependency: it is built
once per toolchain, target and set of flags (about 8 s), and the binary goes
to `target/<triple>/<profile>`. It is opt-in because it does not pay yet:
measured on synbench and realworld, the binaries are 2.3% larger (Forge's
code for std's cold paths, the backtrace symbolizer above all, is 1.4x
LLVM's, more than the unwind tables a `panic = "abort"` std saves) and take
about 3% more cycles (`__rdl_alloc` gets a frame, `memchr`, `fmt::write`).
The sysroot crates are compiled at -O2: Forge's -O3 made them larger still
(binaries +5-6%) and no faster.
On `wasm32-*` the crates are `std,panic_abort` (WebAssembly only aborts).
The target's `proc_macro`, which cargo builds with std, stays on LLVM there
(its `Literal::f16_suffixed` takes an `f16`, which the Wasm backend
does not support). The sources are remapped to
`/rustc/<commit>`, as in the prebuilt std: no home directory in panic
locations, and the store shares the crates between users. On the Shopify
Function benchmark (`benchmarks/shopify-function`), `Oz` with the
whole-program step goes from 131.0 KB to 127.4 KB with std in the program
(LLVM's fat LTO: 119.0 KB), 3.75M instructions on the 200-line cart (LLVM
4.19M); at `O3` it is 4 KB larger than without (std at -O2 inlined into the
program). What is left is the size of Forge's code, not dead std code: the
two binaries hold the same std functions (the default panic hook included).
**Whole-program mode** (Forge's fat LTO) is what `forge` does for the
executables of a release profile (`release`, `bench`, and the profiles that
inherit from them) on Darwin and on Linux (aarch64 and x86_64, glibc);
`FORGE_LTO=0`, or `lto = false` in the profile, turns it off, and
`FORGE_LTO=1` turns it on anywhere (plain `cargo` with the plugin, a
profile with `lto` set, other targets). Each library (also one whose
`crate-type` asks for a `staticlib` or a `cdylib` next to the rlib) writes
its crate module next to its rlib (`lib<name>.forge-lto`) between
the optimizer's two phases. Forge stores large IR bodies as lossless LZ4 blocks
and reads both compressed and plain-text modules. The early pipeline has
already inlined calls and removed unreferenced local functions. The executable
links all of the library modules into its own
module, makes local every function only Rust code can reach, and
optimizes and compiles that one module in parallel. The libraries' work is
not redone: such a body goes straight to the late pipeline, unless a
callee that became local with one call site moves into it (the functions
one other crate calls once, which then disappear). The executable's own
code inlines the libraries' functions as it would its own; constant
propagation of arguments (`ipcp`), dead-function removal and
identical-code folding cross crates. A static only Rust code names and
that nothing the program can run writes (its address is only ever loaded
from, or copied from) becomes read-only data before optimizing, as LLVM's
`globalopt` does: its loads fold to its contents, and the paths they
guarded go (std's alloc-error hook, `Backtrace`'s cache, `std_detect`'s;
6 statics in the Shopify Function with std built by Forge for
wasm32-wasip1, 16 for wasm32-unknown-unknown).
`FORGE_NO_FREEZE_STATICS=1` turns that off. `FORGE_LTO_RAW=1` makes the
libraries write their unoptimized modules instead, and the executable
optimizes everything from scratch (more cross-crate inlining, larger
code, nearly twice the work). A crate without the file (the
prebuilt std) is a boundary; an executable with any other such dependency
is built without the mode (with a warning when it was asked for by name),
and so are test harnesses unless it was. With `FORGE_BUILD_STD=1`, std is
part of the program too, each crate keeping its own optimization level
(std at -O2). Numbers in "Whole program" below. See
`crates/rustc_codegen_forge/src/lto.rs`.
A Rust `dylib` (`crate-type = ["dylib"]`, like `librustc_driver`) gets the
same step with `FORGE_DYLIB_LTO=1` next to `FORGE_LTO`: it links the
modules of the crates it links statically (the dylibs it links dynamically,
std under `-C prefer-dynamic` among them, stay boundaries) and keeps
global what rustc exports from it, the Rust ABI of every crate it carries,
`#[no_mangle]` symbols and its metadata symbol. Everything else only Rust
code references becomes local. A dylib re-exporting `forge-opt` and
`forge-ir` (15 crates, 1,056 exported symbols): `__text` 3,457,060 →
3,351,860 bytes (−3.0%), the same exported symbols, the same behavior
(`tests/run_forge_dylib_lto.sh` checks a small one end to end).
`scripts/forge-sysroot.sh` builds the same std as a sysroot for
`rustc --sysroot` (`SYSROOT=dir tests/run_unwind.sh`,
`bench/run.py --sysroot dir`).

| cargo command | what `forge` does |
|---|---|
| `build`, `run`, `rustc`, `install` | Forge backend + store + parallel frontend |
| `test`, `bench` | Forge backend (test harnesses catch panics: `panic=unwind`) + store + parallel frontend |
| `check`, `clippy` | store + parallel frontend (no target code is generated; see "`check` and `clippy`" below) |
| `doc`, `rustdoc`, `fix`, `package`, `publish` | store + parallel frontend (what rustdoc does itself is not cached) |
| third-party `cargo-*` subcommands | launched directly with `CARGO=<forge>` (after Cargo built-ins and `[alias]` precedence; plugins that install their own `RUSTC`/`RUSTC_WRAPPER`/`RUSTDOC` pass through to plain `cargo`) |
| everything else: `clean`, `fmt`, `metadata`, `tree`, `add`, `update`, `new`, `vendor`, plain aliases ... | `cargo <args>`, unchanged |

Every flag goes to cargo as given; `forge +toolchain ...` works like cargo's.
The commands that compile use the toolchain the plugin was built for unless
`+toolchain` says otherwise (see "The toolchain" below).

**The toolchain.** The plugin only loads into the rustc it was built for.
`forge setup` finds that rustc among the installed toolchains (by the
`rustc_driver` library the plugin links against) and records it next to the
plugin, in `~/.forge/backend/librustc_codegen_forge.rustc-version`: the
output of `rustc -vV`, commit included, and a last line with rustup's name
for the toolchain, `toolchain: nightly-2026-11-13`. A floating `nightly` is
recorded under the date of its channel. A build then uses the first of:

1. `FORGE_CARGO` / `FORGE_RUSTC`;
2. `forge +toolchain ...`;
3. `RUSTUP_TOOLCHAIN`, when it names a nightly;
4. the toolchain of the marker, if it is installed (with a `rustc` and a
   `cargo` that work), so that a `rustup update` does not disable the plugin;
5. `nightly`, or the installed toolchain the plugin links against when
   `nightly` is another rustc;
6. what rustup picks in this directory.

Cross-compilation targets go to that toolchain: `rustup target add
--toolchain nightly-2026-11-13 ...`.

**`forge doctor`** checks the installation and says how to fix it, one
`pass`, `warn` or `FAIL` line per check: `forge` on `PATH`, the toolchain a
build here gets (and the project's `rust-toolchain.toml`, when it has one),
the plugin and whether it is that rustc's, the cache of C and C++ objects
(`ccache` or the built-in one), and the store (on Windows, also `FORGE_EXPERIMENTAL_WINDOWS=1`). It exits with 1 when something
failed (no plugin, one built for another rustc, no usable toolchain, a store
that cannot be written); warnings do not count.

**`forge install --path DIR`** is `forge build --release` of that package
and a copy of its binaries into `<root>/bin`: the project's `Cargo.lock`,
target directory and store entries are the build's, so installing a project
that is already built compiles nothing (20 ms). Cargo's install can query
the registry index again even when the lockfile pins the installed versions.
`.crates.toml` and `.crates2.json` in the install root are written
as cargo writes them (same bytes), under cargo's lock: `cargo install
--list`, `cargo uninstall` and upgrades by either tool keep working, and a
binary owned by another package is not overwritten without `--force`.
Anything else is cargo's own `install` run with the Forge backend and the
store: `forge install <crate>`, `--git`, `--locked`, `--example`, a root
set by `install.root` in a cargo configuration file, or
`FORGE_CARGO_INSTALL=1`. Such installs are built in a target directory
`forge` creates and removes, so that they use the store (cargo's temporary
one is not marked as a target directory): `forge install cargo-bloat` takes
1.5 s instead of cargo's 3.7 s, and 0.3 s the next time.

**LTO.** rustc is always given `lto = false`: a profile's `lto` setting
(`true`, `"fat"`, `"thin"`) becomes Forge's own whole-program mode
(`FORGE_LTO=1`) instead, and `lto = false` or `"off"` turns it off (see
"Whole-program mode" below). `--llvm` builds with LLVM and LTO.

**Panics.** The panic strategy is what cargo makes it: `panic = "unwind"`
unless the profile says `"abort"`, and always unwinding for `test` and
`bench`. The Forge backend compiles both (see "Unwinding" below). In a
`panic = "abort"` build, the units cargo still compiles without
`-C panic=abort` are host code (build scripts, proc-macro dependencies):
build scripts stay on LLVM, proc-macros and their dependencies are Forge's
on macOS and glibc Linux hosts unless `--no-host-macros` (see "Proc-macros
and host libraries with Forge" below).

**When LLVM is used instead**, with a one-line reason: `--llvm`,
an unsupported target, or a missing plugin
(or one built for another rustc). When that is the installation's fault
(the plugin is missing or another rustc's, or no compatible toolchain was found), the
line is a `forge: warning:` that points to `forge doctor`, printed even with
`--quiet`, and the frontend gets one thread (`-Zthreads=1`) unless
`FORGE_THREADS` is set: a build nobody meant for LLVM does not burn the CPU
time of the parallel frontend too. The wrapper accepts the targets listed in
[Cross-compilation](cross-compilation.md) (the x64 Windows ones with
`FORGE_EXPERIMENTAL_WINDOWS=1`). Per
crate: build scripts (they run inside the compiler and unwind), proc-macros
and their dependencies with `--no-host-macros` or on other hosts than macOS
and glibc Linux, and any crate the backend cannot compile yet
(today: e.g. `portable-atomic`, whose 128-bit atomics are inline assembly
with loops). In that case
the first attempt fails, `forge` records it in the store and runs cargo
again with LLVM for that crate; later builds go straight to LLVM.
Either way the build says it, one `forge: warning:` line per such crate
in every build that has it, with the reason. A panic of the plugin (a
bug of the backend) is named as such, with the panic's place and message:
``forge: warning: the Forge backend panicked on `dep` (crates/..:390:13:
forge-opt: pass `jump_thread` produced invalid IR: ..): using LLVM for
that crate and continuing the build``. (`FORGE_TEST_PANIC=<crate>` makes
the plugin panic in a crate, for the test of this in
`tests/run_forge_cargo.sh`.)

**Proc-macros and host libraries with Forge (on by default, `--no-host-macros`).**
`forge build` also gives the Forge backend the proc-macros and the
libraries of the host side: what a proc-macro or a build script links
(`proc-macro2`, `quote`, `syn`, ...). Build scripts themselves stay on
LLVM. Only on a macOS or a glibc Linux (Arm64, x86-64) host with the plugin
in use (`build`, `run`, `test`...; not `--llvm`); elsewhere nothing changes
and nothing is said. `--no-host-macros` (or `FORGE_HOST_MACROS=0`, `false`,
`no`, `off`) turns it off, `--host-macros` (or any other non-empty value of
the variable) on: the last flag wins, and a flag wins over the variable.
Host code has no `--target`: it is code for the machine that builds
whatever the build's target, and a cross build compiles the very units of a
native one. With the option off, the command lines, store keys and cargo
fingerprints are those of LLVM-compiled host code, and no extra file is
read or written.

The option is in cargo's fingerprints and in the keys of the units it
routes, and nowhere else: turning it on or off compiles again the host code
a Forge build compiled (or takes it from the store, which keeps both) with
what depends on it, and the target code that uses no proc-macro is the same
unit either way. The program is the same file with and without it (checked
on the two below). Host code plain cargo compiled (rust-analyzer's `cargo
check`, a `cargo build`) is LLVM's, and a Forge build keeps it as long as
it is up to date, with the option on or off: compiling it again with Forge
would only have the next `cargo check` compile it again with LLVM, and so
on (see "Plain cargo in the same target directory" below).

Cold `forge build --release -j4` on an M4 Pro, minimum of 6 interleaved
runs, wall / CPU: realworld (serde's derive) 2.41 s / 10.30 s without,
2.31 s / 9.90 s with; a program with nine proc-macros (clap, serde,
thiserror, strum, tokio, async-trait, derive_more, tracing, paste) 4.14 s /
17.4 s without, 3.77 s / 15.8 s with. Builds from the store and no-op
builds are the same either way.

A proc-macro does not fail where it is compiled: rustc loads it and runs it
while compiling another crate. What `forge` does then:

| what happens | what `forge` does |
|---|---|
| the plugin cannot compile the proc-macro or a host library | as for any crate: LLVM for that crate, one warning line |
| rustc cannot load the proc-macro (`can't find crate`, `invalid metadata files` for a file that is there), or the proc-macro does not link | LLVM for that proc-macro and for the host libraries Forge compiled for it; cargo runs again |
| rustc crashes (a crash signal of this host, an ICE) before macro expansion is over, with such proc-macros to load | rustc runs once more; if it compiles, a note and nothing else; if it crashes again, LLVM for the proc-macros its backtrace names, or for all it could load, and cargo runs again |
| the backend fails on target code (it panics, or does not support something yet), and none of the above | as without the option: LLVM compiles that crate within the same cargo run |
| the proc-macro panics, or expands to code that does not compile | nothing: rustc's diagnostics as they are (an LLVM-compiled macro says the same of the same input); when the build fails on a macro's panic, one `forge: note:` names the option |

A fallback is a suspicion until the next attempt on the crate that failed.
If that crate then gets further with LLVM's proc-macros, the fallback is
remembered (in the store, per compiler, plugin and command line; a new
plugin gets another try), and every later build says so: ``forge: warning:
the proc-macro `mac`, compiled by the Forge backend, could not be loaded by
rustc (..) in an earlier build: `mac` and the host libraries it links are
compiled with LLVM``. If it fails the same way, Forge was not to blame: the
markers are removed, a note says so, and rustc's failure is the build's.
What nothing detects is a proc-macro that quietly expands to other tokens.
Doc tests are compiled by rustdoc, outside all of this: a proc-macro that
fails there fails the doc test. `tests/run_forge_host_macros.sh` (macOS and
glibc Linux) covers the routing, the opt-out flags, the caches, a macro's
own panic, each of the fallbacks and both ways out of one, and a cross
build.

### Design

`forge` is cargo's `RUSTC_WRAPPER` (like sccache): cargo keeps doing
dependency resolution, scheduling, fingerprints and build scripts, and each
rustc invocation goes through `forge`, which chooses the backend, looks the
unit up in the store, and otherwise runs rustc and stores what it wrote.
The alternatives were a `CARGO_TARGET_DIR` shared by all projects (cargo
locks it, so two projects cannot build at once, and binaries of the same
name overwrite each other) and a scheduler of our own on cargo's unit graph
(most control, but it would have to reimplement cargo to stay compatible).
The wrapper is the only one that keeps every cargo feature working by
construction, and it sees each unit, which is what allows choosing the
backend per crate.

The wrapper also records its compiler configuration in Cargo's dep-info.
Changing the backend binary, switching `--llvm`, or changing a `FORGE_*`
code-generation option rebuilds affected artifacts in an existing target
directory. An unchanged configuration still gives a no-op build; store
hits and `--no-store` builds record the same dependency.

Each unit depends on the settings that change what it is, and on no other,
so that the commands of an edit loop (`forge check`, `forge build`,
`forge test --no-run`) keep the units cargo shares between them:

* target code depends on all of them;
* the host code LLVM compiles in a Forge build (build scripts; with
  `--no-host-macros`, proc-macros and the host libraries of a cross or
  `panic = "abort"` build) depends
  on what makes it host code and on what LLVM is told, not on the plugin or
  on its options: a new plugin leaves it alone;
* a unit that only writes metadata (`check`, `clippy`) depends on what
  changes the paths in it, whichever backend the build uses.

`check`, `clippy`, `doc` and `fix` generate no target code, but they compile
host code: build scripts, proc-macros and their libraries, the same units
`build` and `test` compile. They are given the configuration of `build`,
with the Forge backend where `build` uses it. A check that gave that code
to LLVM would have cargo compile it again, and every crate that depends on
it, each time the user goes from one command to the other.

After upgrading from a version without this dependency, run `forge clean`
once in an existing target directory to enable configuration tracking.

**Plain cargo in the same target directory.** rust-analyzer runs `cargo
check` in the project's `target/`, and a `cargo build` by hand lands there
too. Cargo does not see the wrapper, so a unit cargo compiled and the same
unit `forge` compiled are one unit to it, with one fingerprint, and the two
share what they can:

* target code plain cargo compiled is LLVM's: a Forge build compiles it
  again (the front-end removes the fingerprints of such units, which it
  finds by the configuration id they lack), and the next `cargo build`
  compiles it again with LLVM;
* metadata (`check`), build scripts, and proc-macros with the libraries
  only host code links are as good whoever compiled them: a `forge` command
  keeps those cargo compiled as long as they are up to date, whether or not
  it compiles host code with Forge itself (`--host-macros`, the default
  where it can). rustc loads an LLVM proc-macro as well as Forge's, and the
  program is the same;
* the other way, the units a `forge` command compiled depend on its
  configuration id, which plain cargo does not have: the first `cargo
  check` after a `forge build` compiles that host code again, once, and
  from there both keep cargo's.

So `cargo check` and `forge build` (or `forge check`) take turns without
compiling anything after the first round, in either order and with
`--host-macros` on or off (`tests/shared_target_fingerprint.rs`,
`tests/run_forge_host_macros.sh`). Before `forge` kept cargo's host code
with the option on, each turn compiled every proc-macro, its libraries and
the crates that use them again (34 units, 4 to 5 s for `cargo check` and as
much for `forge build` on a program with nine proc-macros). With
rust-analyzer at work, the proc-macros of a dev build are therefore mostly
cargo's: the option pays in the builds rust-analyzer does not share, such
as cold and release builds, and for a proc-macro just edited, until the
next `cargo check`.

A library that both a proc-macro and the target code use is a case of its
own, with plain cargo alone too: a build compiles it with the target's
debuginfo, for both, and a check without, so `cargo check` and `cargo
build` each have their copy of it and of the proc-macro. Each command
keeps its own, and switching compiles nothing either.

**The key** of a unit is a domain-separated BLAKE3 digest over everything that determines rustc's
output:

* rustc (the contents of its installation, or `rustc -vV` and its path: see
  below), the plugin's content hash, and whether this unit uses it;
* every argument: crate name, source path (registry crates: name and
  version), edition, crate type, `--cfg` (features), opt level, debug info,
  panic strategy, target, cargo's `-C metadata`, RUSTFLAGS;
* the environment cargo sets for the crate (`CARGO_PKG_*`,
  `CARGO_MANIFEST_DIR`, ...), the SDK variables the linker reads, and the
  plugin's `FORGE_*` knobs;
* the working directory. A crate of the workspace is at the same place in
  every checkout of it (next section); a path crate outside the workspace is
  tied to where it lives;
* the build script's `OUT_DIR` by content, and what the script printed. A
  file there that spells the directory's own path (the dep-info of a compiler
  probe, as `anyhow`'s build script leaves one) is hashed around the path,
  and the wrapper's own records of a probe's artifacts are left out: the same
  files generated in another checkout give the same key. A source that spells
  the path is still hashed as it is with the other sources, and an output
  that holds it is not stored;
* directories named by `cargo:rerun-if-changed` or `cargo::rerun-if-changed`,
  resolved from the package directory. A proc-macro can read a directory
  listing without leaving it in dep-info. The key includes names, file
  contents and empty subdirectories. The wrapper checks the snapshot again
  before storing a compilation or publishing restored outputs. Missing or
  unreadable inputs, symlinks in the tree and directories overlapping build
  outputs prevent reuse rather than silently omitting entries;
* files named by codegen flags (linker scripts, PGO profiles);
* the identity of each `--extern`;
* the hash of every source file rustc read and every `env!` variable it
  looked up. These are only known after a compilation (from its dep-info),
  so each stored unit keeps the list, and a lookup re-hashes those files.

**One release installed twice** (`stable` and `1.100.1`, or two machines that
name it differently) shares units when the files are the same. What `rustc
-vV` prints, the name and rustup's manifests do not prove it, so the
front-end hashes the installation: `bin/rustc`, the libraries in `lib`, and
all of `lib/rustlib/<host>` and `lib/rustlib/etc`. It does so once: a record
in `$FORGE_HOME/cache` keeps each digest with the file's inode, size and
times, and later builds only look at those. They are looked at again before a
unit is stored, so an installation updated during a build stores nothing.
The path stays in the key, and nothing is shared, when:

* the installation is not a directory of rustup's `toolchains`, has a symbolic
  link in it, or its `rustc` is a script, a proxy or a program that runs the
  compiler of another installation;
* its name is not spelled as on disk (`+STABLE` on macOS): rustc writes the
  name on disk in what it links, and a search for the other would miss it;
* the source of the standard library (`rust-src`) or of the compiler
  (`rustc-src`, which the `rustc-dev` component installs) is there, even in
  both: rustc writes its path in outputs;
* one has a file for the host that the other does not, since rustc could load
  it. `llvm-tools`, which `forge setup` installs, only counts for links: rustc
  puts its directory first in the linker's `PATH`, and the `rust-objcopy` that
  strips on macOS does not start without its libLLVM in Rust 1.99.1 and
  1.100.1, so the same program is stripped with it and not without. For a
  library, rustc runs nothing from that directory. A proc-macro is a link:
  with `llvm-tools` on one side its key differs, and so do those of the crates
  that use it, even if its bytes are the same;
* the unit is for another target, clippy's, or of `-Zbuild-std`, or it is
  compiled with `--sysroot`, a wrapper, or a loader variable that brings other
  libraries into rustc (`LD_PRELOAD`, `DYLD_INSERT_LIBRARIES`, ...).

An output or a message that names the installation's directory keeps its unit
there: the manifest then holds the path, which no other installation matches.
So do links where a search would not find it (PDBs, and debug sections
outside macOS). On macOS that is every program, build script and proc-macro
linked with a debug map. On Linux, links given the bundled linker have its path
in their key.

The key of a crate that uses a proc-macro holds the key and the digest of the
proc-macro's file. In one local store, an identical installation takes the
proc-macro itself, so what uses it follows. The remote cache has no linked
files: each machine links the proc-macro, and what uses it is shared if the
key and the bytes are the same. Without debug information (release builds by
default) the bytes were, on macOS, in the tests with Rust 1.99.1, 1.100.1 and
a nightly: Forge links such a proc-macro without debug notes. With it, they
name the installation and never are. The first machine with a given name then
compiles those crates again, and uploads them for the next one with that name.

After a miss, a unit is also looked up under the key with the path, where
earlier versions stored it. It keeps that key, and so do the units compiled
against it: they are not shared with an installation of another name until they
are compiled without it. With a remote cache that is two more requests per
unit, until eight units in a row are not there. The count is for the whole
build, so eight new or edited crates at its start leave the older units
unused, in every build where that happens. The remote cache also has one
manifest per key: two installations that share a key, but whose library names
its installation, replace each other's (a miss, never a wrong unit).

Next to each output file, the wrapper leaves an id: the hash of the unit's
key and of the file's content. Dependents hash that id, so a key covers
the whole dependency graph below it, object code included; that is what
makes it sound to store linked artifacts (binaries, proc-macro dylibs). A
dependency that was not built through `forge`, or was modified since, has
no valid id: it is hashed by content, and nothing linking against it is
stored.

Not stored at all: incremental compilations that generate code (dev builds
of workspace crates), and any output that embeds the project's target directory (a
binary with debug info, a workspace crate including generated code). They
are simply compiled, as with cargo. The directory is looked for as it is
spelled and as it resolves: on macOS, a program with debug info built through
a linked `CARGO_TARGET_DIR` (or a linked `debug` in it) names the real one. If
that is in the workspace, ld makes the name relative (`out-one/...`, with
`target/debug` a link to `out-one`), and the program is stored. The key of a
program with debug info therefore has the links its debug map goes through:
another destination compiles it again, and the libraries are shared all the
same. Paths inside the target directory are
replaced by placeholders in keys, dep-info and diagnostics, and the
`OUT_DIR` of dependencies is remapped (`--remap-path-prefix`), which is what
lets a registry crate with a build script be shared between projects.

On MSVC, two more things would hold the target directory. The CodeView debug
info LLVM writes names the object file by its full path (`S_OBJNAME`), in
the unit's output directory: for a unit with debug info, that directory is
remapped too, to `/forge-objects`. Forge leaves the name empty. And the linker always writes a PDB, which names every
object and archive it read; the DLL or executable carries the PDB's
signature and the time of the link, so it also changes from one link to the
next, and with it the key of every crate built against a proc-macro. A build
script or a proc-macro that cargo builds without debug info
(`-C strip=debuginfo`, the default) is linked with `/DEBUG:NONE /Brepro`: no
PDB, and a timestamp derived from the content, so it links to the same bytes
in every target directory. (A proc-macro whose dependencies are built with
debug info is not stripped by cargo, keeps its PDB and is not stored.)

**`check` and `clippy`.** A unit that only writes metadata is stored even
when cargo asks for incremental compilation: with an empty `target/`, a
second `forge check` or `forge clippy` takes the workspace crates from the
store too. A hit restores the `.rmeta` and the dep-info, and prints the
compiler's messages again: the same warnings, in the human and the JSON
formats (a unit with diagnostics is stored per `--color` and
`--diagnostic-width`). Only a run that succeeds is stored, so a denied lint or a type
error is always reported by the compiler.

For the workspace's crates, cargo runs `forge clippy-driver rustc <args>`,
and `clippy-driver` without the parallel frontend. The key of such a unit
also holds:

* `clippy-driver`: its canonical path and its contents;
* `CLIPPY_ARGS` (what follows `--` in `forge clippy -- -D warnings`),
  `CLIPPY_CONF_DIR`, `CLIPPY_DISABLE_DOCS_LINKS` and `SYSROOT`;
* the `clippy.toml` or `.clippy.toml` clippy reads, searched from
  `CLIPPY_CONF_DIR`, or else the package's directory, up to the root;
* the package's `Cargo.toml`.

Not stored: a unit whose flags or sources name the `clippy::cargo` group or
one of its lints, which read the whole workspace; one whose `CLIPPY_ARGS`
names a response file (`@file`); one whose `clippy-driver` cannot be
identified (not in `PATH`, or a rustup proxy).

#### Workspace crates in several checkouts

The first build in a new git worktree takes the workspace crates that did
not change from the store. In their keys, the workspace root is
`/forge-workspace`: in the working directory, `CARGO_MANIFEST_DIR`,
`CARGO_MANIFEST_PATH` and the source path. In debug info and `file!()`, rustc
remaps the workspace root to `.` when invoked from the workspace root
(`--remap-path-prefix`, for both spellings when the root is reached through a
symbolic link, falling back to `/forge-workspace` only when invoked directly
from a subdirectory); a build script's `OUT_DIR` is `/forge-out-dir/<crate>`,
wherever the target directory is. A hit gets dep-info and diagnostics with
the paths of its own checkout, so cargo notices the next edit there.

A unit that knows where it was compiled is never given to another checkout:

* an output that still holds the root's path is not stored (`FORGE_VERBOSE=1`
  says `output embeds the workspace path`);
* a crate that reads `env!("CARGO_MANIFEST_DIR")` is stored for its checkout
  only, and so is one that can load a proc-macro which looks that variable
  up when it runs (it may read files of the package that rustc knows nothing
  about);
* a unit clippy compiles has the checkout in its key, and is not remapped;
* a unit built with the user's own `--remap-path-prefix`, or with coverage
  instrumentation, has the checkout in its key, as before.

Cargo compiles workspace crates of dev builds incrementally. For store
lookup on the first `build`, `run` or `test` of a
profile in a target directory that does not have it yet (or one freshly seeded
by `forge worktree seed`, marked with `.forge-seeded` until the first build
succeeds), the wrapper drops Cargo's `-C incremental` flag;
cargo is not told (`CARGO_INCREMENTAL=0` is in its fingerprints: the second
build would compile everything again). Outside CI (when no standard CI
environment variable is set and `incr_max_size > 0`), portable zstd
incremental session caching is ON by default for eligible workspace crates on
nightly toolchains or when Forge's plugin already sets `RUSTC_BOOTSTRAP=1`
(respecting `RUSTC_BOOTSTRAP=-1`; ordinary stable `--llvm` builds never enable
`RUSTC_BOOTSTRAP=1`). In CI, both warming and pack caching stay OFF by default
so CI pays zero extra compression or storage overhead. Setting
`FORGE_STORE_INCREMENTAL=0` (or `false`, `no`, `off`) disables warming and pack
caching everywhere; setting `FORGE_STORE_INCREMENTAL=1` (or `true`, `yes`,
`on`) enables it even in CI (unless `incr_max_size == 0`). Setting
`store.incr_max_size = "0"` or `FORGE_STORE_INCR_MAX_SIZE=0` disables pack
caching in `v2/incr-packs/` while allowing Forge local warming outside CI. The
wrapper leaves Cargo's incremental flag alone when `CARGO_INCREMENTAL` is set,
when the rustflags name an incremental directory, or when a custom build or
target directory layout cannot be resolved.

Eligible workspace crates are compiled with `-Zremap-cwd-prefix=.`, and on Unix
with a relative `--out-dir` when it is in the workspace. Registry dependencies
never pass `-C incremental` and never enter `v2/incr/` or `v2/incr-packs/`. On
a cold miss, `rustc` runs in an isolated temporary incremental directory. After
leak scanning (any file naming the workspace, the target directory, the unit's
output directory or the session's own, as spelled or canonical, keeps the
session local, as does a directory that cannot be resolved; on Windows in any case, with either slash, with escaped
backslashes and in UTF-16), the finalized session is streamed outside all locks through
BLAKE3 and zstd level 1 into a deterministic `FINCR002` pack in `v2/tmp/`, then
published under a non-blocking shared `v2/incr.lock`. The record lives under
`v2/incr/<ab>/<k1>/<k2>`. The unit keys, manifests and blobs are unchanged.
Readers accept legacy V1 records as well as solid V2 and block-based V3.
Both writers enforce the same 4096-file limit and compressed budget of
`(incr_max_size / 4).clamp(16 MiB, 128 MiB)`.

Rust sessions compress about 3:1, so a session above 256 MiB often cannot fit
the default 96 MiB. When the raw size exceeds twice the compressed limit (and
32 MiB), Forge first compresses 128 probes of 64 KiB spread over the input and
projects the total. It refuses the session before encoding if the projection
exceeds the limit by more than 1/8. On real sessions the projection ran from
4% below to 15% above the final size, mostly above, because a probe compresses
a little worse than a full block. If two probes hold the same data, or a file
cannot be read, the encoder decides instead. So a session up to about 15% over
the limit can still cost a full encoding, a few in a thousand of those that
barely fit are refused, and highly compressible or repetitive sessions up to
1 GiB can still be stored. The projection never admits anything. The exact
limit applies during encoding as before.

Forge then chooses one encoder before streaming the session.

- Below 4 MiB raw, or with no full 1 MiB file block to sample, use a solid
  V2 pack at `v2/incr-packs/<ab>/<pack_blake3>.zst`.
- From 4 through 256 MiB, inspect at most eight record headers under the
  same K1. If none is V3, seed shared blocks with this session. This can
  cost a little extra on the first write and can repeat after eviction.
- When a seed exists, sample up to four evenly spaced full blocks from
  large files, reading at most a quarter of the input. Choose V3 if a
  sampled block already exists or repeats in the sample. Otherwise use V2.
  A readable regular file counts whatever its length or content, so an empty
  or truncated block still leads to V3 and gets repaired. Sampling can miss
  reuse. It never replaces leak scanning or verification.
- Above 256 MiB and through 1 GiB only V3 is eligible, even if all files
  are small. Skip larger sessions without affecting compiled unit storage.

Before choosing V3, try a private hard link in the store. If links are
unavailable, use V2 within its raw limit. If a link fails during publication,
or an existing block can neither be used nor repaired (permission denied,
device error, not a regular file), rebuild V2 from the verified staged frames
outside the incremental lock and recheck the compressed limit. Each session
that shares such a block pays for this second encoding until the entry is
fixed or removed. Skip sessions too large for this fallback. Failures that
say nothing about the entry, such as lock contention, a full disk or too many
open files, skip the session and a later build tries again.

If V3 exceeds the compressed limit during encoding or publication, Forge
skips the session even when V2 would fit. This can happen when an existing
block takes more space than its staged replacement. The next build may
start cold, and the same inputs can lead to the same decision again.

A writer that finds a damaged regular block verifies its own staged frame
against the block ID. Under shared `incr.lock` it takes `incr-repair.lock`
for a second check and atomically replaces the block if still damaged.
Existing readers can finish on the old file or start cold. The writer
leaves links and unreadable entries alone. A mutating `store verify` holds
exclusive `incr.lock` during its incremental audit so it cannot quarantine
a concurrent repair. Builds do not wait for that audit. One that finishes
meanwhile skips storing its session, and one that needs a session starts cold
after two seconds. The audit lists the units before it takes the lock, so it
can still quarantine the record of a session published in between.

V3 splits the canonical uncompressed `FINCR002` stream into blocks of at
most 1 MiB. A file of 1 MiB or more starts on a fresh block so a size change
in a preceding file cannot shift its boundaries. A byte insertion within a
large file can still change all subsequent blocks in that file. Each distinct
block is compressed at zstd level 1 in a private temporary file and linked
without replacement to `v2/incr-packs/<ab>/<blake3>.chunk`. After leak
scanning, the writer publishes the blocks under shared `v2/incr.lock`,
verifies any existing blocks and atomically replaces the record last.
Interrupted publication can leave unreferenced blocks for the next sweep.

The V3 record holds the stream digest, distinct compressed bytes at
publication, raw bytes, file count and ordered block IDs. Its limit is 256
KiB. Admission allows up to 1 GiB raw and 4096 files, with the same
per-pack compressed budget as V2 applied to distinct blocks in the session,
including previously stored ones. A large incompressible file can still
exceed that budget. Restore accepts one zstd frame per block (at most 2 MiB
encoded and 1 MiB decoded), checks each block digest and the full stream,
and installs the staged directory only after successful verification. Any
failure leaves the next build free to start cold.

A repair by a Forge with another zstd version or level can change the
length of a frame, so restore does not compare the total in the record. It
stops after 128 MiB of distinct compressed bytes instead. Older sessions
stay restorable unless longer frames push them over that limit.

The incremental sweep and full collection both charge each shared object
once and release it after its final reference disappears.

To compare storage and restore time on synthetic data, run

```sh
cargo test --locked -p forge-tool --bin forge store::chunks::tests:: -- --include-ignored --nocapture --test-threads=1
```

The comparison makes eight versions of one deterministic 8 MiB file,
flipping a byte in a different block for each version. It reports compressed
file lengths plus record lengths and the median of 24 verified restores into
fresh directories with a warm filesystem cache. Output comparison and
cleanup are outside the timer. A separate case restores a 257 MiB zero-filled
file and compares digests. These cases measure reuse and restore overhead
under controlled conditions. They do not predict savings on a given crate.

On Unix a portable store put or hit records a small reference under
`<profile>/.forge-snapshots/<key>`. It binds the lookup key and source
revision (K2) to a digest of the session record, including the pack digest.
Seeding checks these references against the destination store and stages
them with the profile. It never reads a live rustc session. Warm edits stay
local, so the snapshot may precede the source checkout's latest edits.

A seeded first build tries the normal output lookup first. On a miss it
can use a snapshot under the same complete unit key (compiler, backend,
target, profile settings, features, flags, paths and dependencies). Forge
checks the recorded manifest against K2, requires matching environment
inputs and existing source files inside the workspace outside the target,
and rechecks build script watches. Only then does it verify and extract the
pack into this invocation's fresh private directory. Each writer runs
rustc on its own sources and publishes its own results in the usual way.
Eviction, corruption, an incompatible key or disabled pack caching leaves
the compile cold. References do not pin store entries.

rustc 1.99 links the restored session's files into the new one and leaves both
in that directory; since 1.100 it removes the restored one. When rustc
succeeds, Forge removes exactly the directory it restored before it looks for
the new session, to store and to install. With any other number of sessions
than one left, it takes none.

Dependencies are in that key by content. An edit in the first crate of a
chain restores that crate, and its dependents compile cold once its new
artifact differs from the one they were stored with.

`.forge-seeded` stays until a build succeeds, so a build that stops on an
error in a crate restores the snapshot again once it is fixed. The checks
above do not prove that rustc can use a session that was bad when it was
stored. If rustc fails after a restore with a crash (exit code 101, the signal
of a crash, or an internal compiler error), Forge drops what it restored for this
checkout: the reference, or the crate's directory in `incremental` when the
session came lazily after a hit (below). The next compile of the crate starts
without it. A hit in between brings it back: when the sources are again what
the store has, the hit records the reference and stages the session as any
hit does, and the edit after it can crash once more.

What it restored may resist removal (a read-only `.forge-snapshots`). A
snapshot was extracted to a directory of that call, which is emptied, so a
build that can go on does, and its success removes `.forge-seeded`: nothing is
restored from the reference after that. A build that fails says that the next
one can crash again.

Such a crash is not evidence against the backend or a proc-macro, so it
writes no LLVM-only marker. With LLVM fallback allowed, LLVM compiles the
crate in that build, and the warning says so. The crate's next compile uses
Forge again. If the backend was at fault it fails then, with no session to
suspect, and the marker is written.

LLVM cannot always take over within the wrapper's call. In a release build,
Forge leaves the native code of the libraries to the link of the executable
or `cdylib`, and LLVM cannot link those. A proc-macro or host library that
Forge compiles has no inline fallback either. And LLVM may be the one that
crashed: on a proc-macro with `--no-host-macros`, or on a crate with an LLVM-only
marker. There, the wrapper runs the same rustc command once more, with the
same backend and an empty incremental directory, and a note says so. That
second run counts like any compile that restored nothing: its outputs and
session are kept as usual, an error of the crate is shown, and a backend
failure writes the marker and has the front-end run cargo again with LLVM.

Both happen within one cargo run, wherever rustc crashed. Cargo starts the
dependents of a crate on the metadata that rustc announces before it
generates code, and a session that crashes rustc later may have given it
other metadata than the compile that replaces it. So for the one compile
that restored a session, the wrapper passes the announcement on when rustc has
succeeded. A crash leaves nothing that cargo or a dependent has seen, except
warnings, which are not repeated. The price is that the dependents of a
restored crate wait for its code generation, in that build only.

With `--llvm`, the crash fails the build. With `--no-llvm-fallback`, a
confirmation run is still possible when the crate loads a Forge-built proc
macro and rustc crashes before macro expansion finishes. The wrapper retries
once with Forge and no restored session. If that succeeds, the build
continues without marking the crate as LLVM-only. Otherwise the build fails.

An unsupported construct is not a crash: it is remembered at once. Only the
compile that restored the session is judged this way. A crash in a later one,
on a session rustc wrote itself from the restored one, counts as the
backend's.

The store keeps the pack, and the source checkout its reference. Each new
worktree seeded from there can meet the same bad session once. A note in the
store would stop that, but the crash alone does not say whether the session,
the edited source or the backend caused it, and a wrong note would take a
good snapshot from every worktree. Only a later compile without the session
could tell, and after a fallback that compile is a warm edit, which computes
no store key to match the session with.

On a store hit in another worktree, restore is lazy: Forge peeks `crate-dir`
from `v2/incr/<ab>/<k1>/<k2>` (zero pack I/O), refreshes its LRU mtime, writes
only a small pointer under `<incremental>/.forge-pending/<crate>-<extra>.ptr`,
and materializes the cached session via streaming zstd + BLAKE3 verification
under shared `v2/incr.lock` right before `rustc` runs on the first warm edit of
that crate (never clobbering an existing local finalized session, refreshing
LRU mtime again, and degrading gracefully if a pack is missing or damaged). A
dedicated incremental-only LRU sweep (`v2/incr.lock`, throttled by `v2/incr.gc`
to 30 s inline and also run after builds) evicts oldest `v2/incr/` records down
to 85% of `store.incr_max_size` (default 384 MiB) and unlinks unreferenced
`.zst` packs and `.chunk` blocks without touching `v2/units/` or `v2/blobs/`. `forge store
verify` audits `v2/incr-packs/` and `v2/incr/` independently via streaming zstd
+ BLAKE3 decode and quarantines only damaged incremental packs/records while
leaving compiled units intact; `forge store gc` acquires `v2/gc.lock` then
`v2/incr.lock`, enforces `incr_max_size`, sheds optional incremental packs
before evicting compiled units when `store.max_size` is tight, and sweeps
orphan records and packs.
When `CARGO_TARGET_DIR` lies outside the workspace, and always on Windows,
`--out-dir` stays absolute. The session does not name it: `rustc` only hashes
it, as an input of the queries that use it. A session restored for another
output directory is therefore sound. Forge compiles only the edited codegen
units from it. LLVM's units read the output directory, so LLVM compiles them
again the first time, and reuses them when the directory is the same.

A session stays local when a path mapping names the target directory, since
`rustc` discards a session whose mappings changed: the `OUT_DIR` of a crate
with a build script, and the objects of a crate LLVM compiles for MSVC with
debug info. A cold miss still installs such a session in the checkout's own
`<incremental>/`, so the first edit there is incremental, but nothing goes to
`v2/incr/` or `v2/incr-packs/`. `FORGE_VERBOSE=1` prints an `incr-pack` line for
each pack stored, restored or skipped, with the reason, and a build with it or
under `forge timings` ends with the count for each reason.

`FORGE_RELOCATE_WORKSPACE=0` turns all of this off (the next build compiles
the workspace's crates again). Because `DW_AT_comp_dir` is `.` and cacheable
macOS in-workspace links strip the workspace root with `-Wl,-oso_prefix,.`
(leaving `target/debug/deps/...` in `N_OSO` stabs, while warm incremental
links omit `-oso_prefix` to retain absolute `N_OSO` paths), LLDB, GDB,
CodeLLDB and `dsymutil` resolve workspace sources and debug maps from the
workspace root with zero configuration (no `.lldbinit` or `source-map`
needed). Launching a debugger from outside the workspace root can point at
the checkout with `settings set target.source-map . <ws>` in LLDB or
`dir <ws>` in GDB, and `dsymutil --oso-prepend-path=<CARGO_TARGET_DIR>`
when `CARGO_TARGET_DIR` lies outside the workspace. Proc-macros get the same
prefix: the absolute paths in the debug map of one built with debug info (a
workspace member in a dev build) would keep it out of the store. While
incremental warming is active (default for local Forge dev builds outside CI,
or with `FORGE_STORE_INCREMENTAL=1`), warm edits retain the cold session's `.`
path mapping across warm edits (set `FORGE_STORE_INCREMENTAL=0` to revert warm
edits to unmapped local paths). On Windows, portable `v2/incr-packs/` cover the
MSVC targets only.

For a local release library, rustc regenerates checkout-specific metadata.
If its lowered IR, target, compiler and code-generation options match, the
backend reuses its optimized IR and native object. The record refers to the
verified IR blob already in the build store. A missing blob triggers a
normal compile. These partial hits appear with `FORGE_TIME=1`. The store
summary counts complete rustc units. This is what is left to a library that
does not hit as a unit, for example one that depends on a changed crate.

**The store** holds one file per distinct content (`v2/blobs/<blake3>`) and
one manifest per unit. Files enter and leave it with APFS `clonefile`:
`target/` and the store share disk blocks, copy-on-write, so neither can
corrupt the other and a hit costs no disk space. Linux reflinks (`FICLONE`)
and Windows ReFS block cloning (`FSCTL_DUPLICATE_EXTENTS_TO_FILE`, on a Dev
Drive) do the same. On other filesystems, or across volumes, it degrades to a
copy. On APFS, a rebuilt output that is
byte-identical to an existing store blob can share its blocks too. Each
worktree keeps its own Cargo fingerprints and incremental state.
`forge store gc` drops units not
used for 30 days (or, above `--max-size`, the least recently used final
links first: binaries, test harnesses, examples, benchmarks, `cdylib`s and
`staticlib`s, which a later build can link again from the libraries still
stored; then the least recently used of the other units, whole-program
objects and quarantined files) and
then the files no unit refers to, however new. It holds the store's lock
(`v2/gc.lock`) while it does, and a build holds it shared from the first
file of a unit to its manifest, so a file no manifest names is never one a
build is still storing, and `--max-size` bounds the whole store. A build
never waits for that lock: a unit compiled while `gc` runs is not stored.
Manual GC waits indefinitely unless `--lock-timeout SECS` is set. Each
store has its own wait budget, shared by the pre-compression lock probe
and the sweep. Zero means try once at each point and fail if busy.
With `max_size = "8G"` under `[store]` in
`$FORGE_HOME/config.toml` (`forge store config set --max-size 8G`), a build
that compiled anything starts `forge store gc --auto` in the background,
which, when the store is larger, collects it in that same order, final
links first, down to 90% of that size, so the
units of the next builds fit without collecting again; it leaves at once if
a build is storing a unit or another `gc` runs. Whatever the size, it also
reclaims the legacy `v1/` directories as `forge store gc` does (see
Security below). A build starts none within
5 minutes of the last one (by the time of `v2/gc.auto`): back-to-back
`forge build && forge test` neither walks the store again nor takes its lock
from the second command, whose units are stored. A missing
or truncated file is a miss, never an error. A final link's manifest
carries a `final-link` line; a manifest without one, as forge 0.1.10 and
earlier wrote them all, counts as a library. Those versions read a marked
manifest as damaged: a miss, which their `gc` drops and their `store
verify` quarantines.

**Security.** Every blob is named by the BLAKE3 digest of its bytes, and every
manifest records the digest and size of each output, so a hit verifies all
it restores before anything reaches `target/`: a damaged or tampered entry is
a miss, and the unit is compiled again. `forge store verify` rehashes the
whole store (and the C/C++ object cache), checks every manifest against the
files it names, and moves what fails, and anything that does not belong in
the layout (a symbolic link, a stray file), to `<store>/v2/quarantine`; it
exits with 1 when it found something (`--dry-run` only reports).
`FORGE_STORE_VERIFY=1` does the same during builds for an entry that fails
verification. `forge store gc` empties the quarantine by age and, whatever
its options, reclaims the legacy `v1/` directories of the store and the
C/C++ object cache, all but the files changed within the last hour (an
older Forge still running may be writing them), never following a link or
a junction; `forge store status` shows their size. The store
creates its directories private to their owner (`0700`), writes manifests
and logs `0600` through fresh temporary files renamed into place, opens
store files without following symbolic links, and only accepts lowercase
BLAKE3 keys and blob names, so no entry can name a path outside the store.
Forge loads its plugin into rustc only if no other user could have replaced
it: the file and the directories above it must belong to you or root and not
be writable by others (`FORGE_ALLOW_UNTRUSTED_BACKEND=1` overrides with a
warning; otherwise the build falls back to LLVM and `forge doctor` fails).
ELF objects always carry an empty `.note.GNU-stack`, so the stack stays
non-executable; PIE, RELRO and `/NXCOMPAT`-style linker hardening come from
rustc's own link step, as with LLVM. `-Z stack-protector=strong|all` is
implemented (see "Stack protector"). `-C control-flow-guard`, `-Z
cf-protection`, `-Z branch-protection` and `-Z sanitizer` are not
implemented by the Forge backend, which warns for each (use `--llvm` for
such builds).

The whole-program step of a release executable has its own entry there
(`lto/<key of the dependencies' IR>/<key of the rest>.o`): the object of
the whole program, under what the step read: the bytes of every
dependency's IR, the executable's own IR, the options, rustc and the
plugin. An executable the store does not have as a unit (one that knows its
checkout, or with `FORGE_RELOCATE_WORKSPACE=0`) is compiled by rustc, but
the optimizer and the code generator do not run: the copy of
bench/realworld costs 0.61 s of CPU instead of 1.63 s (bench/compile/synbench:
0.41 s instead of 1.28 s; 0.39 s and 0.33 s of wall time). A change in any
dependency is a new key. `forge store gc` drops these objects by age and
includes their bytes in the same `--max-size` budget as compiled units.

### Numbers

`bench/forge_cargo.py`, Apple M4 Pro (14 cores), `/usr/bin/time -p`, minimum
of 5 interleaved runs on a busy machine (load average ~30; expect ±10%).
`cargo` is `cargo +nightly build --release`; CPU is user+sys of cargo and
every rustc.

| `--release` build | cargo: wall / CPU | forge: wall / CPU | forge vs cargo |
|---|---:|---:|---:|
| `syn` (bench/compile/synbench), cold, empty store | 3.94 s / 13.49 s | 1.83 s / 4.59 s | **2.15× / 2.94×** |
| `regex` + `serde_json` (bench/realworld), cold, empty store | 3.03 s / 19.85 s | 1.95 s / 12.46 s | **1.55× / 1.59×** |
| bench/realworld copied to another directory, built after the first | 3.03 s / 20.20 s | 0.39 s / 0.71 s | **7.8× / 28×** |
| no-op rebuild (either project) | 0.03 s / 0.02 s | 0.02 s / 0.02 s | same |

When this was measured, 22 of 23 units of the second project came from the
store and only the project's own crate was compiled (it is in the store now
too, when the sources are the same). Where the cold-build gain comes from:

| cold build, wall / CPU | synbench | realworld |
|---|---:|---:|
| cargo | 3.94 s / 13.49 s | 3.03 s / 19.85 s |
| `forge --llvm` (store + parallel frontend, LLVM backend) | 3.59 s / 13.82 s | 2.91 s / 23.03 s |
| `FORGE_THREADS=1 forge` (store + Forge backend) | 2.48 s / 4.06 s | 2.42 s / 10.01 s |
| `forge --no-store` (Forge backend + parallel frontend) | 1.93 s / 4.70 s | 1.94 s / 12.51 s |
| `forge` | 1.83 s / 4.59 s | 1.95 s / 12.46 s |

The backend is most of it. The parallel frontend trades CPU for wall time
(−19–26% wall, +13–24% CPU on top of the Forge backend). Filling the store
(hashing and cloning every output) is within the noise. Also measured and
not adopted: `lld` instead of Apple's linker (recompiling and relinking
the final crate: 0.23 s with either for realworld, 0.28 s vs 0.27 s for
synbench: no gain). `split-debuginfo=unpacked` is
already cargo's default for dev builds on macOS.

**Comparing frontend costs.** Cargo's timing sections measure elapsed time,
including scheduling waits, rather than CPU consumption. Summing frontend
sections and dividing by the core count does not recover wall time, especially
with `-Zthreads=4`. A faster backend can also start more frontend units within
a fixed time window. Compare the same units (including separate compilations
of the same package), toolchain and frontend thread setting. Use
`forge --llvm` to isolate the backend (with `FORGE_THREADS` set: `auto` gives
LLVM units one frontend thread) and `FORGE_THREADS=1` to isolate the
parallel frontend. On macOS, `/usr/bin/time -l` around Cargo reports cumulative
CPU time, but its hardware counters do not include all descendant processes:
measure each rustc process separately before summing cycles and instructions.
See the [frontend measurement controls](../bench/frontend-overhead.md) for a
repeated comparison with both backends and frontend thread settings.

**The critical path of a cold build** (`forge build --release --timings`,
2026-11-15; times from a loaded machine, so read them as proportions).
For realworld it is the proc-macro chain, host code that LLVM compiles at
-O0: cargo's own start (resolving without a lock file, probing rustc)
0.3 s, proc-macro2's build script (compile and link 0.2 s, run 0.1 s),
proc-macro2 and quote up to their metadata 0.2 s, syn 0.5 s, serde_derive
0.8 s (front-end 0.45 s, LLVM 0.15 s, link 0.2 s), serde 0.2 s, realworld
0.2 s. The regex chain compiled by Forge ends 0.4 s earlier: Forge's code
generation is not on that path, apart from the executable. For synbench
the path is the same build script, then proc-macro2, quote, syn (front-end
1.0 s, lowering and backend 0.3 s) and the executable. What `forge` does
about it:

* In a new target directory cargo first asks rustc four questions, one
  after the other: `-vV` twice, and `--print=cfg`, `file-names`... for the
  host and for the target. Four rustc start-ups, 80–90 ms, before anything
  is compiled. The wrapper keeps the answers in `$FORGE_HOME/cache` (they
  depend on the compiler, the arguments and the files they name, and the
  `RUST*` environment; `FORGE_NO_PROBE_CACHE=1` asks rustc every time).
  A one-file project in a new target directory, with an empty store:
  0.20 → 0.11 s.
* A link step on macOS starts three more processes than the linker: rustc
  asks `xcrun` for the SDK, `/usr/bin/cc` is a shim that asks the same
  machinery for the compiler driver, and a release build runs
  `rust-objcopy --strip-debug` on the result (CPU of each, min of 30 to 50
  runs: 4 ms, 7 ms, and 13 ms to start plus 7 ms for realworld's 1.9 MB,
  more than an empty process). There are 8 link steps in realworld's
  build, 3 on its critical path. `forge` asks `xcrun` both questions once,
  while cargo starts, and the wrapper hands the answers to rustc
  (`-C linker`, `SDKROOT`); build scripts and proc-macros are linked with
  `-S` instead of being stripped.
  The executable is linked and stripped as before, byte for byte (the
  strip step compacts its string table: without it, 7.7 KB more).
* The CGUs of an optimized crate are lowered from MIR all at once on
  rustc's thread pool (`FORGE_NO_LOWER_AHEAD=1`: rustc's scheduler lowers
  4 at once, then the others one by one, which is right for LLVM and
  leaves Forge's threads idle). syn's 16 CGUs: 12 ms for the first four,
  then 67 ms for the others one by one, become 27 ms (min of 5); its rustc
  goes from 0.94 to 0.91 s (min of 11), same instructions, same rlib.
* Whole program: the functions nothing references are not
  optimized before they are removed (the executable's rustc: −5.2%
  instructions on realworld, −3.7% on synbench;
  `FORGE_OPT_DEAD_FUNCTIONS=1` for the old behavior), and a library's
  module is printed on all cores (syn's 13 MB: 26 → 7 ms).

Whole cold builds (new target directory, empty store), before → after,
minimum of 7 interleaved runs with a load average of 10 to 30; the
executables are the same, byte for byte: realworld 2.05 → 1.83 s (CPU
12.2 → 12.0 s), with `FORGE_LTO=1` 3.48 → 2.57 s; synbench 1.83 → 1.68 s
(CPU 4.29 → 4.20 s), with `FORGE_LTO=1` 2.35 → 2.09 s. Without the first
item (minimum of 9, load 30) the rest was within the noise of that
machine: realworld 1.92 → 1.86 s, synbench 1.82 → 1.81 s.

Measured and not adopted: more front-end threads (syn alone on the
machine: 1.04 s with 4 threads, 1.05 s with 8, 1.10 s with 14), and
lowering the CGUs of an unoptimized crate ahead too (syn in a dev build:
0.81 s either way; there each CGU is compiled as soon as it is lowered).
Left as it is: the wrapper, which costs each unit the start of one more
process (3–4 ms) and 3–8 ms after rustc to hash and store 0.4–4.6 MB of
outputs (2 GB/s); and the proc-macro chain itself, which is rustc's
front-end and LLVM at -O0.
`crates/forge/examples/compile_ir` compiles a module dumped by the plugin
outside rustc (`FORGE_TIME=1` prints the phases): realworld's whole
program is 8750 functions, 1.35 s of CPU, 160–175 ms of wall time, of
which the two parallel phases of the optimizer are 80%. Sampled on syn
(4833 functions, 1.25 s of CPU on 14 threads for 185 ms), the backend's
CPU goes first to the allocator (about 14% in `malloc`/`free`, most of
it vectors growing in cse, compact, the inliner and sroa: no single
site) and to `AliasInfo::compute` (about 11%: cse, dse, memcpyopt,
heapfwd and licm each compute it again for the same function).

Both were then cut, with the same objects, byte for byte (syn,
realworld's 11 crates, and the two executables). Instructions retired by
`compile_ir` for three compilations, before → after: syn 34.61 → 31.31 G
(−9.6%), regex_automata 20.73 → 18.87 G (−9.0%), regex_syntax 13.30 →
12.13 G (−8.8%); the backend's CPU for one compilation (minimum of 6
interleaved runs): syn 1119 → 1041 ms, regex_automata 688 → 635 ms. The
whole rustc of syn retires 27.75 → 26.56 G instructions (−4.3%),
regex_automata's 16.55 → 15.88 G (−4.0%), regex_syntax's 13.33 → 12.90 G
(−3.2%). The CPU time of a whole cold `forge build --release` could not
be resolved on a machine under a load of 60 to 270: two series of
interleaved runs gave realworld 12.80 → 12.30 s and 13.99 → 14.12 s,
synbench 5.44 → 5.26 s and 5.22 → 5.37 s. What changed:

* alias analysis (−4.2%): cse, memcpyopt and dse hand one `AliasInfo` on
  while the function is as it was (see `crates/forge-opt/README.md`);
  memcpyopt's build-in-place step only computes which slots escape; no
  root table without `noalias` params, a root fixpoint that stops after
  a round that changed no block param, and no recheck of the edges when
  no param has a root; the small-integer fixpoint of the lower bounds
  runs only for a sum of two non-constants, and after its first walk
  only over the additions;
* allocations (−3.3%): slot accesses, def/use block lists and fact lists
  inline or reused (slotfwd, sroa, cse), compact reuses each block's
  instruction list, the inliner reserves the callee's size at once, and
  the analysis cache recomputes the CFG and dominator tree in the vectors
  of the ones it drops;
* unroll looks for a loop's values in the rest of the function only once
  the loop passed every other test (−1.3% on syn: 2358 of its 2362 runs
  change nothing); heapfwd indexes the uses only if some `memcpy` has an
  allocation's size; sroa walks the cached CFG for a slot's escaped
  region and lists the function's edges once for all of them (−0.3 to
  −0.9%).

Measured and not kept (no fewer instructions): one output buffer per
pass in cse and sroa instead of swapping block lists, the reachability
walk of `cfg_simplify` skipped after a round without change, or run on
the cached successor lists, one map lookup instead of two per pure
instruction in cse (−0.1%), and later rounds of the `noalias` root
fixpoint restricted to the instructions that carry a root (+0.4%). The
register allocator has no hot spot (its samples spread over 50 lines);
what is left is the passes re-deriving the CFG from the terminators
(`remove_unreachable_blocks`, `Cfg::is_current`, `incoming_edges`: about
8% together) and `malloc`/`free` (about 13%).

The programs print the same output as cargo's builds. Their run time
(cycles, minimum of 7): `syn` parsing and printing this repository's
sources 601 M vs 753 M for LLVM (**1.25× faster**); the `regex` +
`serde_json` program 46 M vs 37 M (0.82×: a 10 ms run).

Disk, for bench/realworld built in 6 directories:

| | cargo | forge |
|---|---:|---:|
| 6 `target/` directories | 226.8 MB | 5.6 MB of their own (0.93 MB each) |
| store | – | 39.9 MB |
| **total** | **226.8 MB** | **45.5 MB (5.0× less)** |

Each further project costs 37.8 MB with cargo and 0.93 MB with forge. `du`
cannot see this (it reports 42 MB per `target/`: clones look like copies).
`forge du` asks APFS how many bytes each file owns exclusively. Shared
blocks can also come from clones within a single `target/` directory.

`tests/run_forge_cargo.sh` checks, end to end (68 checks): same program
output as cargo's build; no stale hit after changing a source file, an
`include_str!` file, an `env!` variable, a build script's output, a
feature or a proc-macro, and a store hit after changing each back;
hits across projects for registry crates, and for the unchanged crates of a
copied workspace;
`test`, `bench`, `--example`, custom profiles, `install` (no compilation
after a build, cargo's tracking files, `cargo uninstall`, `--force`), `doc`, `clippy`,
`fmt`, `metadata`; `catch_unwind` in a dev build, tests compiled by Forge,
`--llvm`; the LLVM
fallback for a crate the backend cannot compile; a store with files
missing; `gc`.

### Limits

* Like cargo's own fingerprints, the key cannot see what a proc-macro or a
  build script reads without declaring it (files, the network, the clock).
  Unlike cargo, the store outlives `cargo clean`. To avoid serving stale cached
  results or skipping side effects for impure proc-macros, Forge dynamically
  inspects compiled proc-macro dylibs (Mach-O, ELF, and PE) for external
  network/socket imports, OS filesystem-mutation imports, and defined Rust
  `std::fs` write/create/rename/remove symbols, and watches non-Cargo `target/`
  subdirectories during compilation misses for units that directly load a
  proc-macro, skipping storing that single unit when untracked writes occur
  (without persisting blame onto any proc-macro dylib so parallel builds can
  never poison pure proc-macros). Verified `.impure-macro` sidecars propagate
  transitively through re-exporting libraries so units that load an impure
  proc-macro directly or transitively bypass shared-store reads and writes
  while pure proc-macros (including read-only manifest readers and macros that
  spawn read-only subprocesses, even under forwarded third-party `cargo-*`
  plugins) and unrelated crates continue hitting the store. Note that stripped
  Windows MSVC proc-macros that write files solely outside `target/` via
  `std::fs::write` without network or directory-mutation imports are not
  statically distinguishable from `libstd` imports.
* The system linker, the SDK and system libraries are identified by path
  and by the SDK variables, not by content.
* Build scripts are compiled once and shared, but run again in each
  project (a `-sys` crate still compiles its C code per project).
* Incremental dev builds are not stored (their `check` and `clippy` units
  are), and neither is a macOS executable
  with debug info (it names object files of its target directory): the
  first dev build of a worktree links its executables again.
* A workspace crate is found from another checkout by what rustc read. A
  proc-macro that reads a file without going through `CARGO_MANIFEST_DIR`
  (relative to the working directory, for example) and without telling
  rustc is not noticed. Set `FORGE_RELOCATE_WORKSPACE=0` for a workspace
  that uses such a proc-macro.
* `forge` builds with the plugin's nightly even if the project pins another toolchain
  (`forge +stable build` uses it, with LLVM).
* The parallel frontend is a nightly feature; `FORGE_THREADS=1` turns it
  off.

## Results (Apple M4 Pro, CPU time, vs LLVM from the same nightly)

Measured on a busy machine (load average 40–70), so numbers are CPU time
(user+sys), best of 3–5 runs. Expect ±10% noise.

### Compile time

| what | LLVM | Forge | speedup |
|---|---:|---:|---:|
| `regex-automata` crate, -O0 (rustc CPU) | 1.99 s | 1.16 s | **1.7×** |
| `regex-automata` crate, -O3 (rustc CPU) | 8.63 s | 1.93 s | **4.5×** |
| `syn` + deps, `cargo build --release` (CPU / wall) | 15.3 s / 12.3–13.0 s | 4.0 s / 5.7–5.9 s | **3.8× / 2.1–2.3×** |
| `syn` + deps, `cargo build` (dev) (CPU / wall) | 4.2 s / 6.6 s | 2.9 s / 5.5 s | 1.4× / 1.2× |
| `regex`+`serde_json`, `cargo build --release` (CPU / wall) | 23.2 s / 8.7 s | 11.8 s / 6.4 s | 2.0× / 1.3× |

All numbers include rustc's own frontend (parsing, type checking, borrow
checking, MIR), which is identical for both backends. Forge's code
generation is roughly 5× faster than LLVM's, so Forge's release builds
cost about the same as LLVM's debug builds. Wall-clock gains on whole
projects are smaller: proc-macros are still built by LLVM, and Apple's
linker is the largest remaining fixed cost.

### Runtime (-O3, single-file benchmarks in `bench/programs`)

| program | Forge / LLVM runtime |
|---|---:|
| binary_trees | 0.83–0.99× |
| hashmap | 0.90–0.97× |
| matmul | 0.99–1.06× |
| spectral_norm | 1.03–1.05× |
| mandelbrot | 1.04–1.06× |
| nbody | 1.09–1.21× |
| fannkuch | 1.09–1.13× |
| sieve | 1.10–1.16× |
| strings | 1.19–1.20× |
| sort | 1.19–1.26× (pivot hoisted via readonly `&T` args) |
| **geometric mean** | **≈1.07×** |

Ranges are two runs, each best of 3–5.

Every program prints byte-identical output to the LLVM build, and the ABI
interop test (Forge code ↔ LLVM-compiled library) passes at -O0 and -O3.

**Vectorization.** The optimizer has a loop vectorizer (`loop_vectorize`:
innermost counted loops, unit-stride accesses, runtime overlap checks,
integer reductions) and an SLP vectorizer (`slp`: consecutive stores,
loop-carried value pairs, pairwise sums). Both are on at O2/O3 and cost
<1% of optimizer time (`FORGE_VECTORIZE=0` disables them). Portable SIMD
and `core::arch` NEON intrinsics lower to NEON instructions instead of
lane-by-lane emulation (`FORGE_NO_VECTOR_SIMD=1` restores the emulation);
that is what makes `hashmap` (hashbrown's NEON groups) faster than LLVM.
Vectors of several 16-byte chunks (AVX2 code, wide portable SIMD) run
compares, bitmasks, bitwise operations, add/sub, shifts and splats as one
128-bit operation per chunk (`FORGE_NO_WIDE_SIMD=1` emulates them).

### Runtime on real crates (-O3)

| workload | LLVM | Forge | Forge / LLVM |
|---|---:|---:|---:|
| `syn`: parse + print 11 MB of Rust (CPU cycles, min of 7) | 3.85–3.98 G | 3.53 G | **0.89–0.92×: Forge is faster** (instructions 18.2 G / 15.5 G: 0.85×) |
| `syn` (CPU time, min of 7, machine loaded) | 1.23 s | 1.12 s | ~0.91× |
| `regex` + `serde_json` (bench/realworld) | 0.011 s | 0.014 s | ~1.3× (too short to be precise) |

Outputs are identical. Cycles and instructions come from `/usr/bin/time -l`;
they move far less than CPU time on the loaded machine. `syn` went from
1.63× LLVM's cycles to ~0.92× with these changes, measured one by one:

| change | syn cycles vs LLVM |
|---|---:|
| before | 1.63× |
| crate-wide optimization (CGUs linked into one module, so inlining crosses them like LLVM's local ThinLTO) | 1.42× |
| `memcmp` of a constant length → loads; equality propagation (`len == 8` makes `memcmp(.., len)` constant) | 1.29× |
| tail calls (`b` instead of `bl` + `ret`: 236 → 1242 in syn) | 1.24× |
| niche-discriminant compare folds, `branch_dup`, if-conversion of covered loads, readonly `&T` arguments | ~1.22× (−2% instructions) |
| SROA no longer stores never-written fields back when a slot escapes (zero stores to the stack: 13 187 → 908) | −1.4% cycles |
| full unrolling of pointer loops over constant tables with early exits (proc-macro2's `["r\"", "r#\"", ..].iter().any(starts_with)`, run per identifier; that pattern alone: 11× faster) | −2.9% cycles |
| `assume(ub_checks)` blocks become unreachable when checks are off (release kept 145 precondition panics) | −1.5% instructions, cycles flat |
| `memcpyopt`: values moved through temporaries are copied once, results are built in place in the return slot (memcpy calls 1314 → 732) | −1.7% instructions, ~−2% cycles |
| constant `memcpy`/`memset` inlined up to 256 bytes (was 128) | −1.2% instructions |
| `bool` loads carry their 0/1 range; `deadloop` deletes side-effect-free strided walks whose result is unused (LLVM cannot: no forward-progress guarantee in Rust) | −0.35% instructions |
| `tagsplit` (clone the region below a merge per constant enum tag) + `heapfwd` (a heap copy that is only read, null-tested and freed reads its source instead: no `__rust_alloc`/`memcpy`/`__rust_dealloc`). syn's `peek_keyword` cloned the `Ident` under the cursor for every keyword peek; LLVM keeps that clone | **−19% cycles, −21% instructions: 0.98× LLVM** |
| jump threading on equalities known from dominating tests (`match s.as_str()` re-tested the length before each of ~50 keywords) | −1.4% instructions, ~−3% cycles |
| loop constants hoisted only above call-free loops | −1.5% instructions |
| two-sided range checks merged into one `(x - lo) ule (hi - lo)` | neutral |
| loops walking constant data (`"&&".chars()` in `peek_punct`, inlined ~270×) peeled with constant folding until they disappear | −2.6% instructions, ~−3% cycles, −4% code |
| the threading above also runs late (after unrolling) | −0.5% instructions, ~−1% cycles |

Forge now executes 15% fewer instructions than LLVM on `syn`, mostly
because it does not make the clones LLVM makes (time spent in `malloc` and
`free`: 303 → 161 profile samples). What LLVM still does better is spread
out, e.g. the lexer's `token_stream` (37 vs 28 samples).
Register allocation is not the bottleneck it looked like: most of the
"8× more stack stores" were the SROA zero stores above, and moving spill
stores from definitions to the (less frequent) places where a value
leaves its register, by a loop-depth frequency estimate, removed stores
from hot loops without a measurable gain (Apple cores absorb them). More
inlining does not help (thresholds 200 and 400 are slower), and neither
does less: halving the threshold for callees with loops shrinks syn's
code 16% but costs 4% more instructions. The sort benchmarks would also
benefit from `noalias` on `&mut` arguments (stores into a scratch buffer
currently block hoisting loads from the slice).

### A real application: carnet's design engine

carnet (a Notion-like app: loro CRDT, tokio, sqlite, a design engine) has
a perf bench of seven scenarios. Its worst one against cargo's best build
(fat LTO, one codegen unit, `-Ctarget-cpu=native`) was "import 1,000 remote
updates into a 10,000-node design", 45% slower. Each update rebuilds a
`HashMap<Option<NodeId>, Vec<&Node>>` of the children (SipHash of an enum
and a UUID) and sorts every list with
`sort_by(|a, b| a.z.total_cmp(&b.z).then(a.id.cmp(&b.id)))`. Six things
were wrong, none of them specific to carnet; instructions retired by a
driver that builds the design and imports the updates twice:

| change | instructions |
|---|---:|
| before | 58.9 G |
| `memcmp` of up to 16 constant bytes whose sign is used (`[u8; 16]: Ord`) is loads, byte swaps and a three-way compare, not a call per comparison | 49.7 G |
| unrolling sees a loop bound that is arithmetic on constants not folded yet: the inlined `Hasher::write` of 8 or 16 bytes loses its loop and the stack slot the key went through | 48.1 G |
| the direct calls the early pipeline makes out of indirect ones are inlined once every body is final: hashbrown's `find_inner(.., eq: &mut dyn FnMut(usize) -> bool)` called the key comparison out of line for every candidate bucket (54 such closures left in the driver, 3 with LLVM; its `__text` −0.65%) | 46.5 G |
| `f64::to_bits` of a loaded field (both sides of `total_cmp`) is one load into a general register, not a load and an `fmov` | 45.6 G |
| `[MaybeUninit::uninit(); N]` writes nothing (every stable sort of more than 20 elements began with a 4 KB `memset` of its stack scratch) | 45.3 G |
| the copy of a stack slot nothing writes is removed (the same scratch, moved into the struct that holds it: a 4 KB `memcpy` per sort) | 44.5 G |
| cargo's best build | 42.3 G |

The map and the sorts alone, as a 30-line program (10,000 nodes, 300
times, minimum of 9 interleaved runs): 1 137 M → 921 M instructions and
203 M → 166 M cycles, against 923 M and 188 M for
`rustc -Copt-level=3 -Ctarget-cpu=native -Ccodegen-units=1`.

The bench itself, minimum of 7 interleaved rounds (2026-11-16, load
falling from 90 to 10; cargo's best, Forge before, Forge after):

| scenario | cargo best | before | after | after / best |
|---|---:|---:|---:|---:|
| open a 5,000-block page | 23.38 ms | 25.27 | 23.91 | 1.02× |
| typing in a 10,000-char block (per key) | 3.42 µs | 3.58 | 3.54 | 1.04× |
| sync 1,000 updates between two devices | 6 569 ms | 7 756 | 7 679 | 1.17× |
| compaction of 1,000 updates | 25.87 ms | 28.21 | 27.49 | 1.06× |
| open a 10,000-node design | 57.94 ms | 60.81 | 60.93 | 1.05× |
| import 1,000 remote updates into a design | 320.2 ms | 465.4 | **333.1** | **1.04×** (was 1.45×) |
| local edit of one design node (per op) | 14.12 µs | 15.33 | 15.42 | 1.09× |

The bench executable's `__text`: 13 309 232 → 13 250 096 bytes (cargo's
best: 8 525 632). It does not get the whole-program step: `FORGE_LTO=1`
says ``crate `rav1d` has no Forge IR``. synbench and realworld: same
instructions and cycles within noise (the same synbench binary measured
twice in one interleaved run: 2 920.8 M and 2 930.1 M cycles; after:
2 916.5 M), `__text` 820 272 → 820 208 and 974 448 → 973 936, same compile
time (instructions retired by every rustc of the build: 37.3–37.5 G and
91.1–91.6 G before and after).

What is left of the local edit (a loro commit and the export of its
update) is spread over serde_columnar, postcard and loro's block encoder
with no function standing out; the design's opening is at parity in the
profile (the same samples under `materialize_with_index`). Tried and
dropped: an `instcombine` in front of `licm` instead of the unroll change
(synbench +1.1% instructions); inlining those late calls up to the O2
threshold of 45 instead of 30 (syn's `__text` +0.6%, compile time +0.9%,
no cycle); the whole early pipeline after them instead of
`cfg_simplify sroa instcombine cse dce` (0.5% fewer instructions on the
driver; on one thread, its cold build took a fifth more wall time).

### carnet: instructions against cargo's best build

On the whole perf bench Forge executed 8 to 11% more instructions than
cargo's best build (2026-11-17: 454-457 G against 420-421 G, three
interleaved runs on a quiet machine; 491-500 G against 441-445 G
earlier the same day). Nine tenths
of them are the sync scenario, whose work depends on timing (each
replica exports a snapshot per batch of updates it receives). A driver
with the bench's scenarios one by one, and the sync path without threads
(`syncx`: a second document imports each update, exports its snapshot
and lists its blocks; the author exports a snapshot at an earlier
version every other update), gives counts that repeat to 0.1% (0.3% for
`syncx`). Instructions retired, cargo's best, Forge before, Forge now:

| driver scenario | best | before | now | now / best |
|---|---:|---:|---:|---:|
| sync path (`syncx`) | 79.71 G | 88.56 G | 85.45 G | 1.072× (was 1.110×) |
| open a 5,000-block page (its setup included) | 4.56 G | 5.11 G | 4.81 G | 1.056× (was 1.12×) |
| designs (open, 1,000 remote updates, local edits) | 54.98 G | 58.04 G | 55.42 G | 1.008× (was 1.055×) |

Without the snapshot at an earlier version the sync path was at 1.037×;
that export alone (a checkout of loro's state: 35 G with cargo's best)
ran 20% more instructions. What was found there, none of it specific to
loro:

| change | sync path | page | designs |
|---|---:|---:|---:|
| a call resolved late (the key comparison behind hashbrown's `&mut dyn FnMut(usize) -> bool`) takes a callee up to 60 instead of 30 when it is in a loop of the caller: the comparison of an enum of two indices costs 36, of loro's `ContainerID` 54, and 103 probe loops called it once per candidate bucket (cargo's best: none; 12 are left). `__text` +0.01% | −0.2% | | |
| in a whole program, a library's body takes the small callees of other crates: a plain function of another crate (not generic, not `#[inline]`) was a declaration when its caller's crate was compiled, so nobody had judged the call. Up to a cost of 8, or the fast side of a larger one: its partial plan, or the check in front of a panic, whose cold side calls the function itself and does not come back. generic_btree's `ArenaIndex::unwrap_leaf` and `unwrap_internal` (a tag test and a panic: 14) were called from 1,100 places of loro's B-trees, 4% of the page scenario's time. `__text` +0.69% on the bench (the code after the check is specialized for the tag), +64 bytes on synbench, none on realworld; at a cost of 20 synbench grows by 4% | −0.7% | −4.0% | |
| `bump`: what follows a pointer's increment in a loop reads through the new pointer (`load p+60` after `n = p + 64` is `load n-4`; a use of the address itself is `n - 64`, sunk to where it is needed; a counter the loop leaves with is recomputed on that exit edge). `slice::Iter::next` advances first and hands out the old element: both pointers were live, in two registers, with a `mov` on every back edge. The loop of `replay_container_ops_from_empty` that skips the operations of other containers (15% of the sync path's time) goes from 12 to 10 instructions per operation (cargo's best: 11), a B-tree's search of a node from 16 to 14 per key. `__text` −0.04% | −1.6% | −1.0% | −0.1% |
| aarch64: the increment and the first access after it, when that one is at minus the step, are one post-index access (`add x1, x1, #16; ldur x9, [x1, #-16]` is `ldr x9, [x1], #16`, or `ldp` for two 64-bit fields), as the other order already was. 895 more of them in the bench, a B-tree's search at 13 per key. `__text` −0.03% | −0.5% | −0.8% | |
| aarch64: the negation of one bit is a sign extract (`and w13, w11, #1; neg w13, w13` is `sbfx w13, w11, #0, #1`), also for the low bit of a value shifted right, taken from the shift's operand: the shift is then the shifted operand of the `eor` that uses it. `(crc & 1).wrapping_neg()` is the mask of a bit-at-a-time CRC: loro's `mergeable_marker_crc24` (a CRC-32 per container id, 3.7% of the sync path's time) goes from 44 to 28 instructions per byte (cargo's best: 27) | −0.1 to −0.9% | −0.5% | |
| aarch64: a rotation by a constant is the second operand of the `and`, `orr` or `eor` that takes it (`ror x12, x12, #51; eor x12, x10, x12` is `eor x12, x10, x12, ror #51`), as a shift was: `v1 = v1.rotate_left(13) ^ v0`, four times per SipHash round. The design scenarios hash every node of the document with std's `RandomState` on each remote update. 1,212 fewer `ror` in the bench, `__text` −0.04% | −0.1% | −0.1% | −4.4% |
| aarch64: a negated factor turns a multiply-add into a multiply-subtract (`neg x9, x9; madd x9, x9, x5, x3` is `msub x9, x9, x5, x3`): `ptr.sub(i)` on elements whose size is not a power of two is `base + (-i) * size`, and hashbrown addresses its buckets that way. 822 fewer `neg` in the bench, `__text` −0.03% | −0.1% | −0.2% | −0.3% |

The bench itself: 445 G instructions (the median of three interleaved
runs on a quiet machine, before the last change: 443-446 G; 454 G
before, 421 G for cargo's best: 1.058× where it was 1.080×; under a
load of 50 the same runs give 446-462 G and 457-461 G), `__text`
11,622,768 → 11,686,768 (+0.55%). Its times do not resolve differences
of this size on a loaded machine (three earlier runs of 7 rounds, under
a load of 5 to 55, ranked the page and the sync scenarios either way,
by 3 to 10%). Minimum of 7 interleaved rounds at a load of 7 to 16:

| scenario | cargo best | before | now |
|---|---:|---:|---:|
| open a 5,000-block page | 22.33 ms | 22.04 | 21.59 |
| typing in a 10,000-char block (per key) | 3.33 µs | 3.38 | 3.25 |
| sync 1,000 updates between two devices | 5 983 ms | 6 508 | 6 245 |
| compaction of 1,000 updates | 24.92 ms | 26.07 | 26.33 |
| open a 10,000-node design | 54.87 ms | 57.26 | 56.41 |
| import 1,000 remote updates into a design | 307.2 ms | 319.3 | 302.4 |
| local edit of one design node (per op) | 13.17 µs | 14.12 | 14.29 |

synbench and realworld (`forge build --release`): `__text` 786,864 →
786,800 and 923,568 → 921,200; instructions −0.2% and −0.2%, cycles
within the noise of an interleaved run (2.80-2.82 G and 31.2-31.4 M
either way); compile time (instructions retired by every rustc of the
build, twice each, before the four aarch64 changes): 37.20-37.26 G →
37.31-37.34 G and 91.11-91.22 G → 91.23-91.31 G.

What is left is spread out. A dynamic mix estimated from the profiles
(samples per basic block, before these changes) had Forge execute half
again as many returns as cargo's best and 40% more stores to the frame:
calls that stay calls (at an inline threshold of 200 instead of 110 the
sync path loses 2.7% more instructions, hash functions of map keys
mostly, for 16% of code), and in the loop above a store of the pointer
after its increment and a reload of the container index at the header,
on every turn (the spill store goes after the definition; a value sent
back to its slot after its last use is reloaded where the loop begins).
The B-tree searches and that loop are otherwise at par with cargo's
best, instruction for instruction. (Since then the allocator's pass over
its own moves is a data flow over the whole function: a reload that only
some predecessors of its block need moves to those, a spill store that
only some ways out of its block read moves there, one that nothing reads
is dropped. That loop went from 11 to 9 instructions per turn, none of
them on the stack, where cargo's best has 11 with two reloads; the bench
executable has 4,200 loads and 1,300 stores fewer, 2,100 of them now
register moves, `__text` 10,269,232 → 10,256,624; whole-bench
instructions 444-450 G → 439 G in two interleaved runs of three, inside
the 2% that the sync scenario's timing moves them by; synbench and
realworld: same instructions within 0.005%, `__text` −192 and −704
bytes; compile time +0.1 to +0.2% instructions.)

Two more from the same reading, in the search of a B-tree node (std's
`BTreeMap` and loro's own trees, keys of two or three fields). The
counter of the keys walked was kept twice, old and new, with a `mov` on
the back edge, because the index is what the search leaves with in two
places (found, passed): `bump` now recomputes the old value in each of
those blocks when they are all out of the loop. And the `Ordering` of
`(a, b).cmp(&(c, d))` was made from the flags on each way in (`cset`,
`csinv`), then extended and tested twice by the `match`: a block that
only switches on such a param is taken apart for its predecessors
(`ord_switch_dup` in `jump_thread`), which compare and branch, and the
one that already knows the first fields differ does not ask whether
they are equal. One key costs 7 or 8 instructions instead of 14. A
program that only searches (a slice of `(u64, u32)` keys, a
`BTreeMap<(u64, i32), u64>`): 1,324 M instructions → 736 M, 417 M
cycles → 260 M (LLVM with `target-cpu=native`: 1,265 M and 366 M);
`BTreeMap::range` over three-field keys: 58.7 M → 48.1 M (LLVM 56.1 M).
A hand-written `Ord` in the `a.cmp(b).then_with(|| c.cmp(d))` style
(loro's history cache key, four fields) leaves a block that first asks
whether the ordering is Equal and only then switches on it: the two
count as one switch, and a search over such keys goes from 2,377 M
instructions to 1,452 M (LLVM 2,388 M), the key loop of that cache's
`range` from 16 instructions to 9.

Overflow-checked arithmetic with a constant, found by counting what
reads the constants each build keeps in registers (`umulh`: 4,425 in
Forge's bench executable, 2,090 in cargo's best): `len.checked_mul(16)`,
`Layout::array::<T>(len)` and `Vec::with_capacity` were a `umulh`, a
`mul`, a compare of the high half and a branch. An unsigned
multiplication by a power of two that reports overflow is now a shift
and a test of the bits that leave at the top (`instcombine`); where the
factor is not a power of two the branch tests the high half directly
(`cbnz`), and `len + 1` or `n - 1` with an overflow check takes its
constant as an immediate (`adds x0, x0, #7`). The bench executable:
1,240 `umulh`, 1,212 `mul`, 2,400 `mov` and 2,000 `cmp` fewer, `__text`
10,253,808 → 10,230,704; synbench 801,456 → 801,264, realworld 955,056
→ 953,264.
The bench executable: 290 `cset`/`csinv` pairs, 200 back-edge moves and
150 branches fewer, `__text` 10,256,624 → 10,254,512. synbench: the same
code; realworld: 10 moves and 14 branches fewer. Tried and not kept: frequency
instead of depth for the allocator's block weights (same loop, same
counts, +0.1% code); the spill store at the one place where a value
leaves its register instead of after its definition, when there is
exactly one (not that loop's pointer; same counts, −1.6 KB); copying a loop's top test at the latches that jump
back to it (−0.4% instructions for +0.3% code, and with the emitter's
block order the copy branched the wrong way in a nested loop); chaining
the side of an `if` that the layout already puts before the join (no
change); a callee with one call site taken beyond 1,000 instructions
(2,000, 4,000: same counts, +0.75% and +1.2% code); the caller-size and
rare-block inlining limits lifted (same counts, +1.9% and +1.7% code).
`FORGE_VERIFY_EACH_PASS=1` failed on carnet since before this (main
3e60689): `jump_thread` left a use its definition does not dominate in
rustls' `ServerNamePayload::read`, and that crate fell back to LLVM
(fixed since: a constant lifted to an entry block that ends in an
invoking call goes before that call).

### carnet: where the instructions go (2026-11-19)

Run under callgrind (an aarch64 Linux build of the three drivers: exact
counts per instruction, joined with the disassembly), Forge's own code
executed 9 to 12% more instructions than that of cargo's best build on
the page, compaction and sync scenarios (less in libc: small copies are
inline). Not in a few functions: by class, as a share of Forge's own
instructions, compares and tests +3 to 5%, loads and stores of the frame
+3 to 6%, unconditional branches +1.3%, constants moved into registers
+0.6 to 3%. And one thing no class shows: a function that calls
something on a rare path sets its frame up on every entry. The
invocations that call nothing, times the instructions of the prologue and
epilogue they ran anyway, were 6.3% of all the instructions of opening a
page (its setup included), 2.4% of compaction and 2.3% of the sync path.

| change | page | compaction | typing | sync path |
|---|---:|---:|---:|---:|
| `fastpath`: a function keeps the blocks that reach a `return` without a frame and ends in a tail call of `f.slow`, a copy of the rest (`crates/forge-opt/README.md`). A split is made when it costs next to no code; every split the plan allows gives 5.5% for 2.5% of code, nearly all of it in one iterator of the page's setup | −1.4% | −0.9% | −1.0% | −0.7% |
| `cse`: `checked_add` is `add_with_overflow` for the flag and an unchecked add below the branch: that sum is the check's value (`adds; b.hs`, not `cmn; b.hs; add`); 2,676 `adds` in the driver where there were 445 | −0.4% | −0.1% | −0.2% | −0.1% |

(Instructions per iteration, callgrind; these totals repeat to ±0.2% for
one binary, the hash seeds differ per run.) Five more are too small to
resolve there and never execute more than before: a select of two
constants one apart, or of a constant and its complement or negation, is
one constant and `csinc`, `csinv` or `csneg` (746 `csel` fewer in the
driver); `len - k > len`, the test of a slice's start `&s[len - k..]`,
is `len < k`, which the tests above it decide (23 slice-index panics
fewer); the constant of an overflow-checked sum is an immediate
whichever operand it is; `cse` folds what its own facts made constant;
a test of the bit a variable picks, `x & (1 << n)`, shifts the value and
tests bit 0 (`lsr; tbz`, the mask is not built).

Against cargo's best build, instructions per iteration (macOS drivers,
before → after, minimum of 5): a page 1.026 → 1.016, compaction 1.043 →
1.031, typing 1.041 → 1.028, the sync path 1.013 → 1.002. `__text` of
the driver 4,818,160 → 4,809,584, of the bench executable 10,151,728 →
10,139,184. In cycles (whole runs, setup included, 15 to 25 interleaved
rounds on a loaded machine, ±0.5%) the three are where they were: a page
1.013 of cargo's best, compaction 0.995, the sync path 0.955.
synbench: instructions −0.3%, cycles within noise, `__text` 800,112 →
799,856; realworld: same instructions (±0.1% between two interleaved
runs of 100), `__text` 951,536 → 951,472. Compile time: instructions of
every rustc of a cold synbench build +0.2%, of the whole-program step of
the carnet driver +0.6% (`fastpath` is one sequential pass over the
module).

Measured and not kept: the moves of a loop's back edge made before the
latch's branch when the way out does not read what they write (the edge
block of moves and a jump goes; page +0.2 to +0.6%, the others ±0.3%:
these loops turn about once per entry, and the moves then run on the way
out); threading an edge on the range of its argument (the ASCII side of
a UTF-8 decoder into `len_utf8`; compaction −0.2%, typing +0.1 to +0.4%:
the selects behind the threaded test stay); a copy of a small loop-header
test in every latch at emission (one branch less per turn by
construction, 0.4 to 0.6% of the own instructions, for 0.9% of code);
an ordered compare of a zero-extended value made in the type of the
value (`__text` of the driver −4,160 bytes, of the bench executable
+2,624, instructions the same to 0.1%: the second `b < 0x80` of the
decoder is not that compare, it is a copy the emitter makes of the block
that tests the merged character).
What is left is the same list, smaller: the stores of values a loop
defines on every turn for a call on a rare path, constants as the first
values of loop-carried state, and compares LLVM's range analysis removes.

### Whole program (the default of `forge build --release`)

Cold `forge build --release` with an empty store, 2026-11-15, minimum of 9
interleaved runs on a loaded machine (load 18 to 30, so wall times are
rough); cycles and instructions are the minimum of 11-15 interleaved runs:

| | synbench | realworld |
|---|---:|---:|
| file, `FORGE_LTO=0` → default | 1 162 592 → **1 127 184 (−3.0%)** | 1 802 432 → **1 741 488 (−3.4%)** |
| `__text` | 830 064 → 812 656 (−2.1%) | 984 304 → 948 016 (−3.7%) |
| `__LINKEDIT` | 196 608 → 180 224 | 278 528 → 245 760 |
| cycles | 2.923 G → 2.893 G (−1.0%) | 33.18 M → 33.13 M |
| instructions retired | 12.18 G → 12.07 G (−0.9%) | 180.86 M → 180.78 M |
| functions in the binary (cargo best: 1 264 and 1 587) | 1 481 → 1 318 | 1 867 → 1 585 |
| cold build, wall (CPU) | 1.64 → 1.82 s (4.3 → 5.3 s) | 2.27 → 2.40 s (11.9 → 12.7 s) |
| the executable's rustc and link alone (min of 9, load 12-15) | 0.269 → 0.338 s | 0.224 → 0.321 s |
| `FORGE_LTO_RAW=1`: file, `__text` | 1 146 416, 829 744 | 1 744 112, 961 648 |
| `FORGE_LTO_RAW=1`: the executable's rustc and link | 0.375 s | 0.405 s |

Three programs of the corpus, the same way (plain cargo with the plugin,
`FORGE_LTO=0` → `auto`; same output): `cli_errors` (clap, anyhow,
thiserror...) 1 369 584 → 1 335 680 bytes (−2.5%), its executable's rustc
and link 0.36 → 0.45 s; `async_rt` (tokio, futures) 618 352 → 606 736
(−1.9%), 0.30 → 0.29 s; `hashes` (17 crates) 564 352 → 561 184 (−0.6%),
0.22 → 0.25 s. The step grows with the program, not with what changed:
a large binary that is relinked often may prefer `FORGE_LTO=0`.

#### Libraries without native code

The executable compiles its dependencies' bodies from their modules, and
the objects in the rlibs are then never loaded: making them (the
optimizer's second phase, code generation, the object) was close to half
of a library's backend time. Under `forge` (`FORGE_LTO=auto`) a plain
rlib of the target side stops once its module is written; its object is
a stub that defines one marker symbol. The executable is the same file,
byte for byte.

Whatever links such an rlib without the whole-program step gets the code
from the module: a test harness, a doc test, a `cdylib`, a `staticlib`,
a `dylib`, an executable that could not link the modules. The plugin
compiles the module into the object the library would have made, keeps
it next to the module (`lib<name>.forge-native-*.o`) for the next link,
and links it as one of the crate's own objects. The cache key includes
the module contents and compiler configuration. The archive symbol and the
module header share a content identifier. An interrupted build that leaves
a missing or mismatched module triggers a retry with native libraries.

A library keeps its native code in the following cases.

* Cargo selects an rlib as a build product, or the command is `forge rustc`.
  These builds keep native code throughout the dependency graph so plain
  rustc can consume the rlib.

* the same compilation makes another form of it (`["cdylib", "rlib"]`,
  `["staticlib", "rlib"]`), it is a proc-macro, a test, part of the
  standard library (`-Zbuild-std`), or its object is asked for
  (`--emit=obj` or `-Csave-temps`);
* the build is not `forge`'s automatic mode: plain `cargo` with the
  plugin, `FORGE_LTO=1`, `FORGE_LTO=0`, debug and incremental builds
  (the wrapper grants the mode per unit, the plugin never takes it by
  itself);
* the target is not Darwin (not measured elsewhere yet);
* `FORGE_LAZY_LIBS=0` is set.

A unit LLVM links cannot make that code: proc-macros and build scripts
(they link the libraries cargo shares between the host and the target
sides), a crate the plugin gave up on, doc tests when `rustdocflags` come
from a cargo config. Cargo gives each unit its own output directory, so
the wrapper reads from the command line of such a unit which libraries it
can reach; if one of them has no native code (a host side that is
optimized: `build-override`, a package's own `opt-level`), `forge` says
so, builds again with whole libraries, and the next builds of that
directory start that way. Host libraries are not optimized by default and
always have their code. With cargo's older layout (one `deps` directory
per side) only the units no host code can link qualify: the ones compiled
with `--target` or `-C panic=abort`.

`tests/run_forge_lazy_libs.sh` checks each of these.

A real application, carnet (a Notion-like app on loro, tokio, sqlx and
gpui; its perf bench is one program of 362 crates, 68 738 functions,
5.6 s in the backend), 2026-11-16. Two of its dependencies (`rav1d`,
`avif-parse`) have `crate-type = ["staticlib", "rlib"]`: they wrote no
module, and every executable above them was built per crate, without a
word under `FORGE_LTO=auto`. With their modules, `__text` of the perf
bench goes 13 309 232 → 12 632 304, of the app 66 → 60.2 MB, of the server
36 → 33.1 MB. Without the traps after the calls that only unwind (see
"Unwinding"): 12 431 344. Run time moves little (minimum of 5 interleaved
rounds, machine under a load of 35 to 125, both changes: opening a page
26.4 → 25.3 ms, typing 3.58 → 3.46 µs per key, compaction 30.2 → 29.9 ms,
sync of 1 000 updates 8.10 → 8.08 s, the design scenarios within 2%
either way; a first run of 3 rounds had shown sync 10.7 → 8.4 s, which
this one does not confirm). LLVM's best build (fat
LTO, one codegen unit) has 8 525 632, 1.65 MB of it C. What the rest is
made of:
- not the code of a function: the 985 Rust functions that hold as many
  calls in both binaries are 8.8% larger with Forge (one point of it the
  traps);
- how much is inlined: 191 000 call instructions against 118 000 (+62%,
  like the instructions, 2.74 M against 1.71 M) in as many functions;
- cleanup code: 15% of `__text` (10 734 064 with `FORGE_NO_UNWIND=1`).

Of the cleanup code, the pads that had nothing left to do and the
`_Unwind_Resume` calls that only led to the next pad of the same function
are gone since (see "Unwinding"): 12 338 928 → 12 119 920 bytes for the
perf bench (−1.8%), 58 853 808 → 57 891 184 for the app, 32 448 368 →
31 925 872 for the server, 6 899 calls of `_Unwind_Resume` left of 39 045
in the bench (LLVM's best build: 7 537), as many instructions on the
design scenarios (±0.4%). The second rewrite runs in the late pipeline
only: done before inlining, it makes the bodies that hold inlined
cleanups look smaller, more of them are copied, and the server grows by
3% where the bench loses 0.4%.

Inlining less costs run time. `FORGE_INLINE_THRESHOLD=45` gives 10 920 688
bytes and slower scenarios (compaction 31.6 → 41.3 ms, a design's 1 000
remote updates 543 → 616 ms). `FORGE_UNWIND_CALL_COST=10` makes each call
that may unwind, outside cold blocks, cost 10 more in the body the
inliner judges as a callee: drop glue made of calls stays a call
(`drop_glue::<LoroValue>`, 356 bytes: called at 780 places instead of
210). That gives 11 834 992 bytes (−4.8%) for +0.1 to +0.5% instructions
on the page, typing and design scenarios (the noise is 0.3%), and on syn
with `panic=unwind` 974 064 → 927 344 bytes for +1.6% instructions
(regex+serde_json: 1 077 424 → 1 057 840, as many instructions). Not a
trade that is taken by default: the knob is off. Charging only from the
third call of a body on keeps a fifth of the gain for half the cost;
charging the calls of cold blocks too (11 047 728 bytes) slows carnet's
typing by 6% and its compaction by 12% (4 rounds under load).

What the step costs is what the program reaches, not what its
dependencies define. It used to be the reverse: with carnet's 362 crates
in one module, the perf bench's executable took 9 s and 50 s of CPU to
build (2.5 s without the step), and the application's own build went from
57 to 88 s. Five things, measured on the rustc of that executable alone
(instructions retired; the same command replayed on the same
dependencies):

| change | instructions | |
|---|---:|---|
| before | 582 G | an object of 138 MB, 32.3 MB of it `__text` in 24 681 functions; the linker kept 8 841 of them |
| dead functions are the ones the roots do not reach | 345 G | they were found by counting references: a local vtable only dead code named kept its methods and all they call, a dead recursive family kept itself. Reachability from what another object can name decides, in every module (a library drops the same things, they are few there), and the local data nothing reaches goes with the functions |
| no undefined symbol for a declaration nothing refers to (Mach-O; ELF and COFF did this) | 341 G | the object named every function of every crate: 342 875 undefined symbols, 75 MB of names, all looked up by the linker. The object is 21 MB |
| unreached code is removed before the call graph is built | | what dead code took the address of, or called into a recursive family from outside, is no longer held back by it |
| only the bodies the program reaches are parsed and linked | 207 G | 65 430 functions were read for 20 511 reached. The modules' texts are cut into items while rustc lowers the executable's own code, a walk over the names marks what can be reached (it can only reach more than the optimizer's), and the rest is parsed as declarations. Peak memory 6.7 → 3.2 GB |
| the parser's tokens are slices of the text | 176 G | each name was a string allocated by the lexer and copied again when the parser took the token; the names of a body's values and blocks were allocated a third time. Reading the reached bodies: 456 → 235 ms |

The executable is the same file, byte for byte, with and without the
pruned read (`FORGE_LTO_NO_PRUNE=1`), and its `__text` is within 0.1% of what
it was (12 348 016 → 12 338 928): the linker already removed what the
module no longer compiles. On a quiet machine that rustc takes 2.7 s
against 2.45 s without the whole-program step. Up to 64 MB of modules
(synbench and realworld have 13) they are parsed whole as before, while
rustc works on the executable's own code: parsing only what is reached
has to wait for that code, and cost synbench's build 40 ms of its 1.6 s.

carnet's cold builds, 2026-11-16: the perf bench 53.7 → 46.3 s (405 →
354 s of CPU); the application and its server (`forge build --release
--workspace`, the better of two interleaved runs, load 4 to 28) 75.1 s
and 673 s of CPU → 70.2 s and 636 s (under a load of 20 to 55: 86.0 →
78.4 s), with the same `__text` (58.9 and 32.5 MB). The application
reaches 57% of the functions of its 560 crates (68 661 of 119 796; the
bench 31%): its executable optimizes and compiles them a second time,
after each crate did so for an object that no link uses. That is most of
what is left of the step: 6.6 s in the backend, of the 10.5 s it adds to
the application's executable (12 s before), and 2.9 s to parse what is
reached (the old read parsed everything while rustc worked on the
executable's own code, and was waited for 2.3 s). Those builds were
timed before the parser's change: with it that read takes 1.6 to 1.8 s
(two builds under a load of 30 to 50, where the wall times of whole
builds no longer compare: 85.5 and 102 s for main, 84.3 and 99.6 s).

Run time is what it was (minimum of 7 interleaved rounds, cargo's best,
main, now): a page 21.82, 22.02, 22.16 ms; typing 3.33, 3.25, 3.38 µs;
sync 5 816, 6 242, 6 162 ms; compaction 24.44, 25.39, 26.06 ms; a design's
opening 54.83, 56.67, 56.63 ms, its 1 000 remote updates 305.6, 317.2,
322.2 ms, a local edit 13.04, 14.21, 14.33 µs. The code differs a little:
a function that only unreached code called a second time now has one
call site and moves into its caller (850 functions of the bench changed
size). Giving such a callee less room in a whole program
(300 instructions instead of 1 000: `__text` −0.5%), or none at a call
site that rarely runs, measured the same within the noise of two runs
(±2%), and neither is in.

Size, 2026-11-17: the perf bench's `__text` goes 11 622 768 → 10 281 840
(−11.5%; LLVM's best: 8 525 632) and the application's 53 799 344 →
48 114 352 (−10.6%), for as many instructions retired (the page, typing,
sync and design scenarios on one thread: 101.23 G → 101.25 G) and the
same times within 1% (minimum of 7 interleaved rounds, cargo's best,
before, now: a page 22.44, 22.69, 22.88 ms; typing 3.38, 3.42, 3.33 µs;
sync 6 372, 6 673, 6 234 ms; compaction 25.00, 25.59, 25.43 ms; a
design's opening 57.36, 58.89, 57.66 ms, its 1 000 remote updates 309.6,
323.1, 326.5 ms, a local edit 13.12, 14.50, 14.54 µs). synbench and
realworld built as whole programs: 786 864 → 783 216 and 923 568 →
919 664 bytes of `__text`, as many cycles (2.928 → 2.934 G, 32.25 →
32.21 M) and the same build times. What it was made of, in the order of
what it gave:
- stores in cleanup code (−5.2%): a local that a call in a landing pad
  drops was promoted outside the pad, with a store of every field on
  each unwind edge that can reach it: 111 203 stores, a fifth of the
  cleanup code. Past 32 such stores the slot stays in memory. A limit
  of 24 loses half of the gain (the `String`s and `Vec`s that nine or
  ten calls may unwind past: promoted, their drop on the normal path
  folds); counting the edges into every cold block as well costs
  realworld 0.5% instructions without `panic=unwind`, where nothing
  changes now. synbench with `panic=unwind`: −5.7% for +0.6%
  instructions;
- drop glue copied wherever a value dies (−4.1%): larger than 45 it
  stays a call outside loops (35 costs realworld 0.7% instructions, 25
  costs synbench 3.5%);
- copies of a recursive function that did not fold (−1.2%): the drop
  glue or the deserializer of a recursive type, instantiated by several
  crates, calls itself, so no two copies named the same target. The
  object writer folds by partition refinement;
- recursive drop glue taken to unwind (−1.0%): the pad of its call to
  itself resumes. 82 728 → 75 666 invoking calls;
- callees of 111 to 220 that large callers took because they allocate
  (−0.5%);
- every conditional branch of a function over 32 KB hopping over a `b`,
  because its bit tests are out of reach (−0.1%).

What did not pay: the inline copies of short `memcpy`s only in loops,
or capped per function (realworld +1.5 to +2.3% instructions); less room
for `#[inline]` callees, for the second copy of a callee, in rare blocks
or for a dropped result (synbench or realworld +0.5 to +3.5%); a lower
limit for drop glue in cleanup code (20: `__text` +4%, the local then
escapes); leaving the copies of a slot that stays in memory whole (+3%);
a caller that is large from 100 or 120 instructions on instead of 150
(carnet −0.5%, synbench as a whole program +0.2 to +0.9% instructions).
What is left is not cleanup code (LLVM's best build has 0.91 MB of it:
7 615 820 with `panic=abort`; Forge about 0.45 MB) but the copies made
outside it, spread over 25 000 callees of which the largest is 0.75% of
the volume: per instruction, the mix is LLVM's.

The libraries used to write their unoptimized modules (`FORGE_LTO_RAW=1`
still does), and the executable optimized the whole program from scratch:
1.25 s of CPU in the backend for synbench's merged module, 1.40 s for
realworld's, and a `__text` 0.8% larger than without the mode on synbench
(proc_macro2's functions inlined into syn). With the libraries' optimized
bodies the same step takes 0.78 and 0.89 s (what is left is the late
pipeline and code generation of every function that survives, which the
libraries also did for their own objects, 0.2 s to parse 13 MB of IR, and
the callers that took a single-use callee), and the code is smaller than
both. Judging the calls of such a body again in the executable does not
work: every copy of a call the library's inliner made takes the callee, and
syn's code grew by a quarter (`__text` 931 KB against 745 KB for the merged
module) before the rule became "only the callee that is now local with one
call site". Allowing the other crates' callees up to a cost of 20 or 45
instructions still gave +4.5% and +11.5% on synbench's module. The calls
made by functions the program does not reach are not counted (they were,
so that removing those functions changed nothing else): a function whose
other callers are all unreachable also moves into its caller (`__text`
−0.3% on synbench, −0.1% on realworld; a higher or lower limit than 1000
instructions for such a callee gains nothing).

What a library writes must be all the optimizer knows of a body at that
point. `FORGE_IR_ROUNDTRIP_MID=1` checks it: between the two phases every
body is replaced by its own text read back, in any build. synbench and
realworld built that way without the whole-program mode (every body of
every crate) are the same binaries, byte for byte, and so are the objects
of their whole programs (from optimized and from unoptimized modules).

With std in the program (`FORGE_BUILD_STD=1`), the binaries are smaller
still, but std's own code compiled by Forge costs cycles (synbench
+1.5–2% instructions, realworld +3%, measured with the unoptimized
modules). Other things that did not pay, with the unoptimized modules:
removing unreachable functions before optimizing (40% of synbench's merged
functions; the inliner, seeing fewer callers, inlined more: `__text`
+2.6%), and a lower inline threshold (95: −9% `__text` but +6% cycles).
The remaining gap to cargo's best (fat LTO, one codegen unit): synbench
1 127 184 vs 1 079 120 bytes (+4.5%), realworld 1 741 488 vs 1 564 816
(+11.3%). The binaries now hold about as many functions; what is left is
the size of the code itself (realworld's `__text`: 948 016 vs 780 528),
Forge inlining more than LLVM (syn's own functions were 554 KB vs 408 KB),
not what the whole-program step can see.

## Reproduce

```sh
bench/run.py --opt 3              # runtime + compile time, 10 programs
bench/run.py --dir tests/rust     # correctness programs
tests/run_torture.sh              # tests/rust_torture vs LLVM -O2, Forge -O0..-O3 (TARGET=x86_64-apple-darwin: Rosetta 2)
tests/torture_gen.py --seeds 0:200 # random UB-free Rust programs, LLVM vs Forge -O0..-O3
tests/run_interop.sh              # Forge <-> LLVM ABI interop
tests/run_wasm.sh                 # wasm32-wasip1 programs and wasm32-unknown-unknown exports in Node, LLVM vs Forge -O0 and -O3
tests/run_wasip2.sh               # the same programs as wasm32-wasip2 components in wasmtime, LLVM vs Forge -O0 and -O3 (skips without wasmtime or the std)
tests/run_wasm_relaxed_simd.sh    # the 20 relaxed SIMD instructions on wasm32-wasip1 in Node, LLVM vs Forge -O0 and -O3
tests/run_wasm_torture.sh         # tests/rust_torture on wasm32-wasip1 in Node vs LLVM -O2, Forge O0 O2 O3 Os Oz, +lto, +simd128
tests/run_wasm_threads.sh         # wasm32-wasip1-threads and +atomics on a shared memory in Node Workers, LLVM vs Forge -O0 and -O3
tests/torture_gen.py --seeds 0:250 --target wasm32-wasip1 --opts "0 2 3 s z 3+simd128"  # random programs on wasm32
tests/run_unwind.sh               # panic=unwind programs + libtest, -Copt-level 0..3
tests/run_no_builtins.sh          # a memcpy or memset made of a no_builtins crate's generics does not call itself (units, one unit, -Cincremental, -Clto=fat)
tests/run_stack_protector.sh      # -Zstack-protector=none/strong/all: canary aborts an overflow (+ x86-64 under Rosetta 2)
TARGET=x86_64-apple-darwin tests/run_unwind.sh   # the same for x86-64 (runs under Rosetta 2)
tests/bootstrap.sh                # Forge builds Forge: test suite, same objects, stage 2 = stage 3
tests/corpus/run.py               # 185 registry crates + 13 programs, LLVM vs Forge (offline)
bench/compile.py                  # syn, dev + release, both backends
bench/compile.py --crate bench/realworld --run-args
tests/run_forge_cargo.sh target/release/forge target/release/librustc_codegen_forge.dylib   # forge as cargo, end to end
tests/run_forge_lazy_libs.sh target/release/forge target/release/librustc_codegen_forge.dylib   # libraries without native code
FORGE_BACKEND=$PWD/target/release/librustc_codegen_forge.dylib cargo +nightly test -p forge-tool --test relocatable_workspace   # workspace crates in several checkouts, and Forge's DWARF for them
bench/forge_cargo.py --forge target/release/forge --plugin target/release/librustc_codegen_forge.dylib
CARGO_TARGET_DIR=target-backend-nightly ~/.cargo/bin/cargo test --release \
  -p forge-ir -p forge-opt -p forge-interp -p forge-codegen -p forge-aarch64 -p forge-object -p forge
```

## Linux and experimental Windows targets

### Native Linux hosts

`forge` and the plugin also run on Linux itself, `aarch64-unknown-linux-gnu`
and `x86_64-unknown-linux-gnu` (a Linux machine, CI, or a Docker container):
rustc for that host loads `librustc_codegen_forge.so`, so builds there use
Forge, not LLVM. The commands are the same as on a Mac:

```sh
~/.cargo/bin/cargo build --release -p rustc_codegen_forge -p forge-tool
target/release/forge setup        # librustc_codegen_forge.so + forge -> ~/.forge
forge doctor                      # host, toolchain, plugin, linker (`cc`), store
forge build --release             # or run / test / --host-macros
```

`forge setup` and `forge doctor` read the rustc the plugin links against from
its ELF dynamic section (`DT_NEEDED librustc_driver-<hash>.so`), and pick the
installed toolchain that ships that library. rustc links with the system's
`cc`: `forge doctor` fails with the package to install when a slim image has
none. On battery (`/sys/class/power_supply`) `--power auto` is `eco`, as on a
Mac; hybrid Intel CPUs count their P-cores from `/sys/devices/cpu_core/cpus`.
`scripts/linux/native-host.sh` (`FORGE_LINUX_ARCH=amd64` for x86-64) checks
all of it in a throwaway container: builds the plugin there, runs `forge
setup` and `forge doctor`, then builds, runs and tests a crate with Forge and
checks the binary differs from LLVM's; the container and its volumes are
removed afterwards.

### Cross-compiling for Linux from a Mac

`aarch64-unknown-linux-gnu` is a second target: ELF objects with
`.eh_frame` and `.gcc_except_table`, AAPCS64 variadic calls, TLS descriptors, GOT access for
preemptible symbols, ARMv8.0 atomics, x18 as a normal register (table in
`crates/forge-aarch64/README.md`). From a Mac, rustc cross-compiles on the
host and an arm64 Linux container links and runs (Docker's VM is
linux/arm64 on Apple silicon, so timings are native):

```sh
rustup target add aarch64-unknown-linux-gnu --toolchain nightly-2026-11-13
scripts/linux/test-e2e.sh                       # IR end-to-end tests, linked and run in the container
scripts/linux/compare.py --dir tests/rust       # same output as LLVM
scripts/linux/compare.py                        # the 10 benchmarks: output, runtime, compile time
scripts/linux/compare.py --crate bench/compile/synbench --run-args big.rs
TARGET=aarch64-unknown-linux-gnu tests/run_unwind.sh   # panic=unwind programs + libtest, same output as LLVM
. scripts/linux/env.sh                          # then: cargo build/run --target aarch64-unknown-linux-gnu
scripts/linux/test-lto.sh                       # `forge build --release --target ...`: whole program, panics across crates
```

`forge` uses the backend for `--target aarch64-unknown-linux-gnu` and
`--target x86_64-unknown-linux-gnu` too (after `. scripts/linux/env.sh`,
which names the container's linker), and whole-program mode is the default
of its release executables there as on Darwin. ELF needs nothing of its
own: a function made internal is a local symbol, the dependencies'
objects stay unloaded in their rlibs, and the module's object carries the
`.eh_frame` and per-function `.gcc_except_table` sections of the whole
program. Measured in the containers, `FORGE_LTO=0` → default, same output
(file size; `.text`+read-only data per `size`):

| | aarch64 Linux | x86_64 Linux |
|---|---|---|
| realworld | 2 154 360 → **2 053 872 (−4.7%)**; 1 614 286 → 1 562 930 | 2 431 440 → **2 342 984 (−3.6%)**; 1 977 083 → 1 926 891 |
| synbench | 1 304 344 → **1 215 256 (−6.8%)**; 981 527 → 961 819 | 1 351 720 → **1 315 872 (−2.7%)**; 1 120 764 → 1 110 084 |

On aarch64 Linux synbench also runs faster (min of 9 interleaved runs:
902 → 874 ms; LLVM's build 1150 ms, 1 540 608 bytes) and realworld takes
11.8 → 11.3 ms (LLVM's build 11.8 ms, 2 673 888 bytes).

Measured in the container (Apple M4 Pro, min of 7 interleaved runs, user+sys
CPU time): the 10 benchmarks run at 0.97x of LLVM's time (geomean, outputs
identical); `syn` runs 1.14x faster than LLVM's build and compiles with
3.5x less CPU (1.9x wall); `regex` + `serde_json` has the same ~1.2x gap as
on macOS. Shared libraries (`cdylib` loaded by a C program, thread-locals
from several threads), panic backtraces through Forge frames, C++
exceptions unwinding through them, and a run on an emulated ARMv8.0 CPU
(`qemu-aarch64 -cpu cortex-a53`) were checked by hand.
`aarch64-unknown-linux-musl` needs no container to link: `-Clinker=rust-lld
-Clink-self-contained=yes` produces a static executable on the host (same
output as LLVM for the programs tried).

`x86_64-unknown-linux-gnu` uses the x86-64 backend with the same ELF
writer: `R_X86_64_PLT32` calls, `REX_GOTPCRELX` GOT loads for imported, weak
and exported symbols (relaxed by the linker when they bind locally),
thread-locals in the model LLVM's `getTLSModel` picks for rustc
(`forge_codegen::TlsOptions`, from the crate types, the relocation model and
`-Z tls-model`): local exec (`mov r, fs:[0]` / `lea r, [r + sym@TPOFF]`) for
an executable's own variables, initial exec (`add r, [rip + sym@GOTTPOFF]`)
for the others, both plain instructions without call clobbers; and
general dynamic (`lea rdi, sym@TLSGD` / `call __tls_get_addr` in the 16-byte
form linkers relax) for code that may go into a shared object (`cdylib`,
`dylib`, `proc-macro`, PIC `rlib`; local dynamic is lowered the same way),
`.eh_frame` built from the frame description, `panic=unwind`
(see Unwinding). The code needs an x86-64-v2 CPU (SSE4.2, POPCNT). The same scripts drive it with
`FORGE_LINUX_ARCH=amd64`, in a `linux/amd64` container (emulated on Apple
silicon, so timings are indicative only):

```sh
rustup target add x86_64-unknown-linux-gnu --toolchain nightly-2026-11-13
export FORGE_LINUX_ARCH=amd64
scripts/linux/test-e2e.sh                       # IR end-to-end tests
scripts/linux/compare.py --dir tests/rust       # same output as LLVM (-Copt-level 0, 1, 3)
scripts/linux/compare.py                        # the 10 benchmarks
scripts/linux/compare.py --crate bench/compile/synbench --run-args big.rs
```

Checked this way: the IR end-to-end tests, `tests/rust` (13 programs; the
NEON one does not build for x86-64) and the 10 benchmarks give LLVM's
output; `syn` too, compiling with 3.3x less CPU and running 1.10x faster
than LLVM's build under emulation. The benchmarks take 1.10x LLVM's time
(geomean, min of 5): `matmul` (1.96x) and `sort` (1.39x) are the slow ones.
`matmul`'s gap is an artifact of the emulator: its inner loop happens to
straddle a 4 KiB page boundary in the linked binary, which Rosetta's
translator handles badly. Linked 100 bytes further (an extra object in
front), the same code runs at LLVM's speed (0.09 s), which puts the geomean
at about 1.02x. `sort` and `spectral_norm` (1.22x) do not move with that
shift; Forge's code for them is instruction for instruction what it emits
for x86_64-apple-darwin, where under Rosetta on macOS `spectral_norm` runs
at LLVM's speed and `sort` at 1.16x, so these numbers need x86-64 hardware
to be trusted. `regex` + `serde_json` (bench/realworld): same output, 2.0x
less compile CPU, 1.18x LLVM's run time. By hand: thread-locals from
several threads, a `cdylib` with thread-locals loaded by a C program, a
static executable (`-Ctarget-feature=+crt-static`), a panic backtrace
through Forge frames, and a panic unwinding out of them to `main` (exit
status 101) in a build without `-Cpanic=abort`.

### Windows ARM64 MSVC

`aarch64-pc-windows-msvc` writes COFF objects (COMDAT sections, `.pdata` /
`.xdata`, TEB thread-locals, Windows variadic calls). Eight standard-library programs, including mixed C variadic
calls, collections and multithreaded 128-bit atomics, run with identical
output to LLVM under ARM64 Wine 10 on ARM64 Linux. The same runner passed
all 249 enabled `forge-opt` unit tests with both backends. The target remains
opt-in with `FORGE_EXPERIMENTAL_WINDOWS=1`.

Run `scripts/windows/run.sh` with the nightly target std installed and
the target CRT and SDK libraries available to the linker. On Windows ARM64
the script executes each PE directly. When cross-compiling, set
`WINDOWS_LINKER` to the target linker or a wrapper that supplies its
library paths, and `WINDOWS_RUNNER` to an ARM64 Wine executable or
wrapper (defaults to `wine`). The script uses the release backend from
`target-plugin`; override its path with `FORGE_BACKEND`.
`scripts/windows/link-check.sh` separately checks the PE and unwind
records using stub system libraries and needs no runtime.

Forge follows the Microsoft ARM64 layout for homogeneous float structs in
variadic calls. On the tested Rust nightly, LLVM uses a different layout
for **named** float-struct parameters of a variadic callee. A Forge caller
can pass incorrect values to such an LLVM-built Rust function. Expose a
fixed-signature wrapper compiled with the callee's backend, taking scalars
or a pointer. The runtime suite exercises both wrapper forms. Unnamed float
structs passed by Forge through `...` can be read by MSVC's `va_arg` from
a `va_list` forwarded by an LLVM-built Rust callee.

To execute the IR ABI and generated-program suites, set
`FORGE_EXPERIMENTAL_WINDOWS=1`, `FORGE_TEST_TRIPLE=aarch64-pc-windows-msvc`, `FORGE_TEST_CC` to a Clang
command that links Windows ARM64 C programs, and `FORGE_TEST_RUNNER` to
the PE runner when cross-compiling. Run
`cargo test --release -p forge --test e2e_abi --test e2e_progen`.
Each generated case starts in a fresh process. The Windows driver records
breakpoint and illegal-instruction exceptions as traps for comparison
with Forge’s interpreter.

The run check also reads and updates exported native DLL data through a Rust
foreign static. Known gaps include Rust-to-Rust dynamic data linkage
and reduced function-level garbage
collection in objects needing more than 2^16 sections. Generated framed
functions describe returns and tail-call epilogues in `.xdata`. The runtime
check uses `RtlVirtualUnwind` at a return to verify the caller’s registers.
Out-of-line AArch64 assembly uses COFF sections with SEH annotations for
the wrapper’s frame and saved registers. The execution test looks up an
instruction inside the assembly block with `RtlLookupFunctionEntry`.

### Windows x64 GNU

`x86_64-pc-windows-gnu` can host rustc's Forge backend DLL and the `forge.exe`
Cargo frontend. It requires a MinGW-w64 GNU toolchain and an x86-64-v2 CPU.
The port uses positional RCX/RDX/R8/R9 and XMM0–3 arguments, 32 bytes of
caller home space and rustc's aggregate classification. AMD64 COFF files carry
COMDATs, image-relative unwind entries, native PE TLS and DLL data imports.
Large fixed frames call `___chkstk_ms`. Panic cleanups and catches use SEH,
with the MinGW personality's LSDA directly after its RVA in `.xdata`.
On eligible release executables the Cargo frontend enables automatic whole-program
compilation. Target dependencies publish Forge IR and defer native compilation
until a link needs it. The nightly's precompiled standard library still links
as native code.

For optimized Windows GNU executables with debug information stripped, Forge
can link individual functions and data from the installed `std`, `core` and
`alloc` rlibs. When building the backend DLL, the optional nightly
`llvm-tools` component supplies `llc` to emit function and data sections
from each rlib's own optimized bitcode. The build script packages the native
COFF sections as separate archive members, keeping each function with its
unwind and jump tables. The ordinary MinGW linker extracts only the members
it needs. For example, a program that uses neither sockets nor the Windows
profile-directory API can avoid loading WS2_32.dll and USERENV.dll at startup.
The DLL checks the installed archive before using its packaged copy. Missing
tools, unrecognized archive layouts, changed inputs and debug links use the
original rlibs. Application builds use the installed rustc sysroot.

x86-64 functions with AVX, AVX2, or FMA lower 256-bit vectors directly onto
YMM registers (`Type::V256`) with VEX encodings across Linux, macOS, and Win64,
inserting `vzeroupper` at non-AVX call and return boundaries. Win64 functions
save and describe the low 128 bits of any nonvolatile XMM registers they
allocate in the unwind record. Runtime feature detection unmasks AVX, AVX2,
FMA, VPCLMULQDQ, XSAVE/OSXSAVE and the AVX-512 group below in CPUID and
executes native `xgetbv` without masking `XCR0`, while keeping the other
AVX-512 features, VAES, GFNI, SHA-512 and SM3/SM4 masked identically across
Linux, macOS, and Win64 (`FORGE_NO_V256=1` disables `Type::V256` inside
function bodies while preserving ABI boundaries).

The IR also has a 512-bit vector type (`Type::V512`, with the lane shapes
`i8x64`, `i16x32`, `i32x16`, `i64x8`, `f32x16` and `f64x8`). `vconcat` joins
two `v256` into a `v512` and `vhalf` splits one, the way they do between
`v128` and `v256`, and `vbitmask.i8x64` returns an `i64`. The reference
interpreter evaluates all of it. `forge-x86_64` has the `EVEX` encoder
(`src/evex.rs`: one table row per instruction, for `xmm0`-`xmm31`, `ymm`,
`zmm`, write masks, broadcasts and `disp8*N`) and the `VEX` encodings of the
opmask instructions; `tests/evex_encoding.rs` builds its cases from that
table and compares every one with LLVM's assembler and disassembler.

An x86-64 function with AVX512F keeps `v512` values in `zmm0`-`zmm14`
(`zmm15` is the vector scratch; the allocator's vector unit is 64 bytes in
such a function, so spills are 64-byte unaligned `vmovups` on the
16-byte-aligned stack). Moves, loads, stores and constants are one `EVEX.512`
instruction each (zero is `vpxord`, all ones `vpternlogd $0xff`, a repeated
16-byte pattern `vbroadcasti32x4`, anything else a 64-byte literal), and so
is each lane-wise operation whose instruction the function's features
enable (AVX512BW for byte and word lanes, AVX512DQ for `vpmullq`, the
64-bit conversions and the mask moves). The rest runs on the two 256-bit
halves (`vextracti64x4` / `vinserti64x4`) with the AVX2 lowering. Compares
go through `k1`, which never outlives the instruction that writes it. SysV
passes `__m512` in `zmm0`-`zmm7` and 64-byte-aligned stack slots (a variadic
one is an ABI error), Win64 by reference to a 64-byte-aligned copy; both
return it in `zmm0`. `vzeroupper` follows the `ymm` rules. A function
without AVX512F that uses a `v512` is an `Unsupported` error on every
target. `FORGE_NO_V512=1` has the contract of `FORGE_NO_V256=1`: no `v512`
inside function bodies, `zmm` kept at ABI boundaries, the same program
output (`tests/run_x86_avx512_p1.sh` compares LLVM, Forge and Forge with the
switch on a host with AVX-512).

Runtime feature detection exposes AVX512F, AVX512VL, AVX512BW, AVX512DQ and
AVX512IFMA by default, together or not at all, and only where the OS saves
the opmask and `zmm` state: `codegen_cpuid` keeps their CPUID bits when
`cpuid(1).ecx` has OSXSAVE and `xgetbv(0) & 0xE6 == 0xE6` (`xgetbv` runs
only behind the OSXSAVE test). The prebuilt `std_detect` applies the same
`XCR0` test to them. F16C follows AVX instead, with no `XCR0` test, as
`std_detect` reports it from its CPUID bit alone, so that the raw bit and
`is_x86_feature_detected!("f16c")` agree whatever the OS saves; Forge lowers
F16C with `VEX` instructions or in software, never with `EVEX`. The
extensions CMPXCHG16B, MOVBE, RDRAND, RDSEED, ADX, ERMSB, GFNI, VAES and
AVX-VNNI are exposed too (#1158; see
[x86-64 CPU features](x86-64-cpu-features.md)). AVX-512 CD, VBMI, VBMI2,
VNNI, BITALG, VPOPCNTDQ, BF16, FP16 and VP2INTERSECT stay masked; with
AVX512CD masked,
`x86-64-v4` code is not selected at run time for now. Every `llvm.x86.*`
intrinsic of the exposed features is lowered natively, by an exact model,
or rejected at compile time; none falls back to `abort()`. An unhandled
intrinsic that only a still-masked feature uses keeps that fallback, which
run-time detection never reaches, so a crate with such a function still
compiles. Code can still reach a masked feature without detection, such as
`fearless_simd` with its level forced to AVX-512 (#1188), so AVX512-VBMI's
byte permutes and `vpmultishiftqb` are lowered although VBMI stays masked:
one `EVEX` instruction in a function with VBMI (and VL below 512 bits), an
exact model otherwise (`tests/run_x86_avx512_vbmi.sh`). A `vpermi2*` whose
destination holds the first table is encoded as its `vpermt2*` form, saving
the copy of the index. The common AVX512F, VL and DQ intrinsics are lowered:
`_mm512_{max,min}_{ps,pd}` and `_mm512_permutevar_{ps,pd}` natively; the
float/integer and `f32`/`f64` conversions (`_mm512_cvtps_epi32`,
`_mm512_cvttpd_epu32`, `_mm256_cvtpd_epi64`, `_mm512_cvt_roundepi64_ps`,
...) with an exact model, or each 256-bit half with the `VEX` instruction
when it has one; every gather and scatter lane by lane, a lane the mask
clears never touching memory (`tests/run_x86_avx512_common.sh`). The
14-bit estimates `vrcp14p{s,d}` and `vrsqrt14p{s,d}` are always the
instruction, `FORGE_NO_V512=1` included: their results are the CPU's own
(Zen 4's depend on every mantissa bit), so no model could match them.
`_mm{,256,512}_roundscale_{ps,pd}` and their masked forms are one
`vrndscalep{s,d}` (an exact model of it under `FORGE_NO_V512=1`), and the
scalar `_mm_roundscale_{ss,sd}` that model always: `x` rounded to a
multiple of `2^-M`, `M = imm[7:4]`, as `imm[2:0]` says, a NaN quieted with
its payload kept (`tests/run_x86_avx512_rndscale.sh`).
`FORGE_X86_EXPOSE=avx,avx2,fma,ext` masks the AVX-512 group again for one
build (`avx,avx2,fma,avx512` masks the extensions instead).
`FORGE_NO_V512=1` keeps it exposed but removes Forge's own `zmm` and `EVEX`
code with the same program output, which tells a wrong instruction from a
wrong dispatch path when triaging.

From a native Windows GNU PowerShell, select the same nightly for the DLL and
its clients. The November 13 nightly was used for these tests.

```powershell
$tc = 'nightly-2026-11-13-x86_64-pc-windows-gnu'
rustup toolchain install $tc --profile minimal --component rustc-dev,rust-src,llvm-tools
$env:RUSTUP_TOOLCHAIN = $tc
$bin = Split-Path (rustup which --toolchain $tc rustc)
$env:PATH = "$bin;$env:PATH"
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
cargo build -p rustc_codegen_forge -p forge-tool -j 16
$env:FORGE_BACKEND = (Resolve-Path target/debug/rustc_codegen_forge.dll).Path
.\target\debug\forge.exe "+$tc" build --manifest-path bench/realworld/Cargo.toml --release -j 16
```

For release builds, package the GNU driver and backend with detached debug
symbols. Forge hashes the backend DLL on first use and when its file identity
changes, is unavailable, or is not yet settled. Keeping DWARF beside the DLL reduces that read. The package includes both
debug files and their GNU debug links for GDB. Choose a fresh output directory.
Running `forge setup` from the package also installs both debug files.
An MSVC build (`x86_64-pc-windows-msvc` host) needs no `objcopy`: its linker
already keeps the debug information in `forge.pdb` and
`rustc_codegen_forge.pdb`, which the script copies beside the two images.

```powershell
cargo build --release -p rustc_codegen_forge -p forge-tool
.\scripts\windows\package-release.ps1 -Destination .\target\forge-dist
$env:FORGE_BACKEND = (Resolve-Path .\target\forge-dist\rustc_codegen_forge.dll).Path
.\target\forge-dist\forge.exe "+$tc" build --release --manifest-path bench/realworld/Cargo.toml --target x86_64-pc-windows-gnu
```

Use these commands from the checkout for differential testing. The Rust suite
checks stdout, stderr and expected exit codes at O0 and O3. Panic messages
normalize thread IDs and the deliberately failing libtest harness also normalizes
elapsed time. The FFI suites link
LLVM and Forge producers and consumers in both directions.

```powershell
.\scripts\windows\test-x64.ps1 -Suite All
.\scripts\windows\test-x64-ffi.ps1
.\scripts\windows\test-x64-rust-abi.ps1
.\scripts\windows\test-x64-workloads.ps1
```

`test-x64.ps1` and `test-x64-workloads.ps1` target the host of the `rustc` on
`PATH` (`-Target` picks one). With an MSVC toolchain they compare
`x86_64-pc-windows-msvc` code and need no MinGW: `test-x64.ps1` skips the
unwind suite, and the workloads build with `panic=abort` on both sides so
Forge, not the LLVM fallback, compiles them. `test-x64-rust-abi.ps1` runs on
either host; `test-x64-ffi.ps1` still links with GCC.

To compile and test the workspace with Cargo invoking the backend directly,
keep the bootstrap DLL in its original directory and use a separate target
directory. The C/C++ test drivers use GCC and G++.

```powershell
$env:FORGE_TEST_TRIPLE = 'x86_64-pc-windows-gnu'
$env:FORGE_TEST_CC = 'gcc'
$env:FORGE_TEST_CXX = 'g++'
$env:CARGO_ENCODED_RUSTFLAGS = "-Zcodegen-backend=$env:FORGE_BACKEND"
cargo build --workspace --target-dir target/forge-native -j 16
cargo test --workspace --target-dir target/forge-native -j 16
Remove-Item Env:CARGO_ENCODED_RUSTFLAGS
```

These checks use the nightly's precompiled standard library. The optional
`FORGE_BUILD_STD=1` build also ran an arithmetic executable on Windows. The
frontend routes `compiler_builtins` through LLVM, and retries `proc_macro`
with LLVM because Forge lacks scalar f16 support.

### Windows x64 MSVC

`x86_64-pc-windows-msvc` shares the Win64 ABI and AMD64 COFF writer (COMDAT
sections, `.pdata` / `.xdata` unwind records, `.tls$` + `_tls_index` PE TLS,
DLL data imports via `__imp_*`, and Win64 `i128` / `f128` / `cmpxchg16b`
lowering) and remains opt-in with `FORGE_EXPERIMENTAL_WINDOWS=1`.

Differences from `x86_64-pc-windows-gnu`:

* Large fixed stack frames probe with MSVC's `__chkstk` instead of MinGW's
  `___chkstk_ms`.
* Framed functions emit standard `.pdata` / `.xdata` unwind info for stack
  unwinding. `panic=unwind` uses MSVC C++ EH, as rustc+LLVM do:
  `forge_codegen::wineh` outlines the cleanup code and catch handlers of a
  function with unwind edges into funclets that share its frame, and the
  x86-64 backend lays them out with a `.pdata` range each and
  `__CxxFrameHandler3`'s `FuncInfo`. `rustc_codegen_forge` makes terminate
  pads `catch (...)` and gives calls in cleanup code none (an exception
  leaving a cleanup funclet terminates in the CRT), and `catch_unwind`
  catches `rust_panic&` through a copy of std's type descriptor
  (`__forge_eh_catch_typeinfo`).
* When cross-linking `x86_64-pc-windows-msvc` from a non-Windows host without
  an explicit `-Clinker`, `forge` passes `-Clinker=rust-lld` (`lld-link`
  flavor).

## Unwinding

`panic=unwind` works on aarch64-apple-darwin,
aarch64-unknown-linux-gnu, x86_64-apple-darwin, x86_64-unknown-linux-gnu,
x86_64-pc-windows-gnu and x86_64-pc-windows-msvc: `Drop` runs while a panic unwinds, `catch_unwind` / `resume_unwind` work, a panic in a destructor
during unwinding aborts like with LLVM, and libtest harnesses
(`#[should_panic]`, failing tests) behave the same. `tests/run_unwind.sh`
compares six programs with LLVM at `-Copt-level` 0 to 3 (for Linux with
`TARGET=aarch64-unknown-linux-gnu`, linked and run in the container, or
`FORGE_LINUX_ARCH=amd64 TARGET=x86_64-unknown-linux-gnu` in the emulated
one; for x86-64 Darwin with `TARGET=x86_64-apple-darwin`, run under
Rosetta 2); `regex-syntax`'s test suite (147 tests) gives the same output
with both backends on these targets. On MSVC,
`scripts/windows/test-x64.ps1 -Suite Unwind` compares the same programs
with LLVM at O0 and O3. CI runs that suite and
`cargo test --locked -p forge --test e2e_unwind` as separate steps.

How it is built:

* **IR.** A call that may unwind is an ordinary `call` followed by the
  block terminator `invoke normal, unwind pad` (`catch pad` for
  `catch_unwind`); the pad starts with `landingpad`, which yields the
  exception pointer. Everything that looks at calls keeps working; the new
  terminator is a two-way branch whose unwind edge leaves from the call.
  `ModuleDecls::unwind` says whether calls unwind at all, `FuncDecl::nounwind`
  which callees never do. Crates may disagree about a symbol (`extern "C"`
  next to `extern "C-unwind"`): merging modules keeps `nounwind` only when a
  strong definition has it or every declaration does. Before code generation
  (`forge_ir::unwind::split_unwind_edges`, also run by the plugin and after
  inlining) every unwind edge has a pad block of its own and passes no
  block arguments.
* **Optimizer.** Inlining at an invoking call turns the callee's calls that
  may unwind (its `_Unwind_Resume` included) into invokes to the caller's
  pad. `fnattr` infers `nounwind` bottom-up; `cfg_simplify` turns the invoke
  of a call that cannot unwind into a jump, so the pad dies; so does the
  pad that only resumes (its cleanup was optimized away). Once inlining
  is over (`chain_resumes`, late pipeline), a cleanup that ends by
  resuming into a pad of its own function (the inlined callee's
  `_Unwind_Resume`) jumps to what that pad does, with its exception, as
  LLVM's inliner makes it a branch. `dse` keeps
  stores to caller-visible memory before a call that may unwind. Calls in
  cleanup code are inlined when the callee is small (drop glue), so that
  what a local owns does not escape through its destructor. A pass
  that leaves instructions after an invoking call gets them moved to the
  normal edge before the next pass runs.
* **aarch64.** The call ends its machine block (its result moves sit in a
  block on the normal edge), so the allocator resolves the unwind edge with
  the state right after the call: live values are in callee-saved
  registers or spill slots, which is what the unwinder restores. The pad
  reads the exception pointer from `x0`. A function that only panics may
  unwind, so it is not `noreturn`; what says that nothing runs after its
  call is the `trap 1` behind it, which takes no code after a call (nor
  does a jump to it after an invoked one), as without unwinding. Call
  sites go into an LSDA
  (call-site table covering the whole function, one catch-all action
  record for `catch_unwind`) in `__TEXT,__gcc_except_tab`; the compact
  unwind entry names `rust_eh_personality` and the LSDA.
* **ELF.** The same LSDA goes to `.gcc_except_table.<function>` (its own
  section, so the linker can drop it with the function). Functions with
  landing pads have their FDE under a second CIE with the augmentation
  `zPLR`: the personality pointer is indirect and pc-relative
  (`R_AARCH64_PREL32` / `R_X86_64_PC32` to a hidden weak
  `DW.ref.rust_eh_personality` slot in `.data`, which holds the
  `R_AARCH64_ABS64` / `R_X86_64_64` address, as GCC and LLVM
  do: `.eh_frame` stays free of dynamic relocations), and the FDE's
  augmentation data is the pc-relative LSDA pointer. The relocations of
  `.eh_frame` are written in address order: GNU ld reads the section in
  one pass and otherwise gives up on `.eh_frame_hdr`.
* **x86-64.** The same scheme: the call ends its machine block,
  the pad reads the exception pointer from `rax`, and each call site is
  recorded with the length of its `call` instruction (the personality
  looks up the return address minus one). Every function that calls is an
  `rbp` frame whose callee-saved registers (at most five: `rbx`,
  `r12`-`r15`) are pushed right below the saved `rbp`, which is exactly
  what `UNWIND_X86_64_MODE_RBP_FRAME` describes, so no function needs a
  DWARF FDE on Mach-O; on ELF the same description becomes the FDE, and
  the LSDA and personality go the ELF way above.
  `FORGE_TEST_TRIPLE=x86_64-apple-darwin` (or `FORGE_LINUX_ARCH=amd64
  scripts/linux/test-e2e.sh`) runs the IR
  end-to-end test (C++ exceptions through cleanup and catch pads);
  `regex-syntax`'s 147 tests print the same as with LLVM (dev and
  release). syn with `panic=unwind` for x86_64-apple-darwin (parsing
  11 MB under Rosetta 2): compiled with 3.6x less CPU than LLVM (4.3 s
  against 15.6 s; 2.6 s against 4.0 s wall), runs 1.23x faster (8.18G
  against 10.05G cycles). For x86_64-unknown-linux-gnu (emulated
  container, so indicative only): `tests/run_unwind.sh` and
  `regex-syntax`'s 147 tests (dev and release) match LLVM, and syn with
  `panic=unwind` (`CARGO_PROFILE_RELEASE_PANIC=unwind scripts/linux/compare.py
  --crate bench/compile/synbench`) gives the same output, compiled with
  3.7x less CPU (4.1 s against 15.3 s; 3.1 s against 4.7 s wall) and
  running 1.23x faster (1.19 s against 1.46 s of CPU, minimum of 3).

Cost (syn parsing 11 MB): with `panic=abort` nothing changes (the objects
are byte-identical to before). With `panic=unwind` Forge runs 1.29x faster
than LLVM's unwinding build (3.19G against 4.11G cycles; 13.2G against
18.5G instructions) and compiles it with 3.9x less CPU (4.1 s against
15.8 s; 2.7 s against 5.7 s wall). Unwinding costs Forge 2% over its own
`panic=abort` build (3.14G cycles), LLVM 1%. It used to cost 24%: the
cleanup paths kept alive the allocations that the abort build removes
(27.1M `malloc` calls against 15.7M), because a pad dropped its local
through out-of-line drop glue. Now small drop glue is inlined into cleanup
code, `heap2stack`/`heapfwd` follow a pointer through an `invoke`, and
`tagsplit` looks only at the code that runs without a panic; the
allocation count is the abort build's again. What is left: stack slots
that only cleanup code uses still cost the frame setup on the path that
runs, and inlining decisions differ where pads make a callee larger. The
ten microbenchmarks with unwinding run within 2% of their abort builds
(geomean 0.99 of LLVM with unwinding).

## Debug info

With `-Cdebuginfo` (cargo's dev profile, `debug = "line-tables-only"`)
Forge writes DWARF 4 line tables: `.debug_line`, and in `.debug_info` a
compile unit per codegen unit with one subprogram per function (name,
linkage name, address range, declaration line). Mach-O objects carry them
in `__DWARF` (the linker's debug map and `dsymutil` do the rest); ELF
objects in `.debug_*` sections.

* Panic backtraces show file:line:column of Forge-compiled frames, the
  positions rustc gives LLVM, and `b file.rs:N` resolves in lldb.
* A row starts wherever the location changes, on both backends: at each
  machine instruction whose IR instruction has another line or column
  than the one before it, and at the start of each block (blocks are
  laid out after they are lowered). A function's first row is its
  declaration line; the first row of its code ends the prologue
  (`DW_LNS_set_prologue_end`). A statement from a macro expansion has
  the position of the macro's use.
* Locations are per IR instruction (`Function::locs`, a table beside the
  instructions: 28 bits of file, 24 of line, 12 of column; empty without
  debug info) and follow the instructions through the optimizer and the
  machine passes (dead code removal, pairing, scheduling). Inlined code
  keeps the callee's file and line, copies (unrolling, peeling, jump
  threading, tail merging) keep their original's, and an instruction a
  pass creates has the location of the instruction before it in its
  block. The out-of-line half of a split function (`name.slow`) has its
  parent's entry.
* There are no inlined-function records: a frame of inlined code is
  named after the function it was inlined into, with the callee's line.
  Cold code shared between functions (`__forge_cold_N`) has no line.
* The whole-program mode keeps them: a library's module
  (`lib*.forge-lto`) carries its file table, its functions' entries and
  the instructions' locations (`loc` lines), and the executable's one
  object has one compile unit with the files its kept functions name
  (`debug = "line-tables-only"` or `debug = true` in the release profile:
  backtraces, `atos`, `dwarfdump --debug-line`, lldb breakpoints).
* Without `-Cdebuginfo` nothing changes: release binaries are
  byte-identical, and so is the compiler's work (forge-opt built by
  Forge: the same 97.0 billion instructions with and without the
  location tables in the plugin). With `debug = "line-tables-only"` the
  same build takes 1.0% more instructions and its rlib is 45% larger
  (4.1 to 6.0 MB).
* `tests/run_debuginfo.sh` checks `dwarfdump --verify`, the frames'
  file:line:column in the backtrace and an lldb breakpoint, at opt-level
  0 and 2, for DWARF in the objects and in a .dSYM, then the same for a
  two-crate workspace built by `forge build --release` (the whole-program
  step). `crates/forge/tests/debuginfo.rs` decodes the line programs of
  the four targets' objects (aarch64 and x86-64, Mach-O and ELF).

## Stack protector

`-Zstack-protector=strong` and `=all` work like with LLVM. The frontend
gives every function the mode (`stack_protector` in Forge IR text; `basic`
exists in the IR for hand-written modules); after optimization the backend
decides from the final body: `strong` protects functions that keep any
stack slot (arrays, aggregates, address-taken locals; including those
inlined from other functions), `all` every function that returns, `basic`
byte buffers of 8 bytes or more.

* The prologue stores the guard in a canary slot placed above every other
  slot, right below the callee-saved registers and the frame record; each
  `return` first compares it with the guard and branches to a cold call of
  the failure handler. A protected function makes no tail calls.
* Guard: `__stack_chk_guard` through the GOT on Darwin (both
  architectures) and Linux AArch64, `%fs:0x28` on Linux x86-64,
  `__security_cookie` with `__security_check_cookie` on Windows MSVC,
  `__stack_chk_guard` on MinGW. Failure: `__stack_chk_fail`.
* See `crates/forge-codegen/src/stack_protect.rs`. `tests/run_stack_protector.sh`
  builds a program with an unchecked copy into a stack buffer for each mode:
  in bounds it runs, past the buffer it aborts in `__stack_chk_fail`.

## Inline assembly on x86-64

An `asm!` block runs inside its function, as with LLVM: `mov {}, rsp`,
`mov {}, rbp` and `lea {}, [rip]` read the function's own stack pointer,
frame and address. The plugin (`crates/rustc_codegen_forge/src/asm_x86_inline.rs`)
gives each register operand a fixed register, substitutes the template and
assembles it alone with the system assembler (`cc -c`, once per distinct
template and target in a rustc process). The code goes to the backend as a
call to an import whose name carries it, `__forge_x86_asm_<hex>` followed by
`_`-separated tokens:

| Token | Meaning |
|---|---|
| `i<t><n>` | the next call argument goes in register `n` before the code |
| `s` | the next call argument is a `symbol_addr` that relocations refer to; it is never materialized |
| `tls` | the next call argument is a `tls_addr` naming the ELF thread-local symbol for a local-exec relocation |
| `o<t><n>` | the next call result is register `n` after the code |
| `kg<n>` / `kx<n>` | the code overwrites GPR / XMM `n` |
| `r<offset><kind><arg>a<addend>` | 32-bit relocation at `offset` against the symbol of argument `arg`. Kinds are `c` (call), `p` (RIP-relative), `g` (GOT entry) and `t` (TPOFF32 with the original ELF addend). Prefix negative addends with `m` |
| `t` | the code may use the stack (no `nostack`) or reads rbp: the function gets an aligned rbp frame |
| `a<bytes>` | the code starts at a multiple of `bytes` (a power of two, 2 to 64) |

`<t>` is the type: `q` (i64) for GPRs, `s`/`d`/`v` (f32/f64/v128) for XMM.
`forge-x86_64` (`src/asm.rs`, `src/lower/asm.rs`) emits it like a call with
no call: argument moves into the fixed registers, the bytes in place
(`MInst::Asm`), result moves; callee-saved registers the code touches are
saved by the prologue, other values stay out of the clobbered registers.
rsp and rbp never hold operands (the frame's); operands in r11 or xmm15
are staged through per-asm stack slots inside `MInst::Asm` emission so
allocator edits never disturb them. `pause`, `nop` and the x86 fences are
their exact instruction whenever an assembler is present. With AVX enabled,
the backend rewrites legacy SSE `addpd` and `mulpd` bytes to VEX only for a
single register-only instruction whose inputs and output expose just the
low 128 bits. This keeps the operand order and makes upper-lane clearing safe.

Templates with alignment directives (`.p2align`, `.balign`, `.align`, and
their `w`/`l` forms) also go in place. The assembler pads them, fill bytes
and `max_skip` included, as if the code started at a multiple of its text
section's alignment, which covers every directive; the plugin passes that
alignment as `a<bytes>` (more than 64 bytes stays out of line). The backend
reserves `align - 1` NOP bytes before the code at emission, so branch
relaxation, branch folding and loop alignment see a block of fixed size;
once no offset moves any more (`place_aligned_asm`), the NOPs the alignment
needs stay before the code and the rest follow it. Only the block's own
relocations move, and the function is aligned at least as much as its
blocks. Branches inside the code are relative to it and move with it.

The assembled SysV wrapper of before stays the fallback for templates that
cannot go in place: other sections or data (`.pushsection`), `.org`,
alignment beyond 64 bytes, symbol definitions, references to symbols that are not
operands, symbol operands outside ELF and COFF, wide vector operands
(`ymm`/`zmm`/upper AVX-512), and `may_unwind`. A template that would then
read rsp, rbp (any width) or a rip-relative address without a symbol
(`[rip]`, `[rip + 8]`, unlike `[rip + {sym}]`) is a compile error instead:
in the wrapper it would read the wrapper's frame. `tests/run_inline_asm.sh`
and `crates/forge-x86_64/tests/inline_asm.rs` run these cases.

### `label` operands, and operands that name a symbol

A block with `label` operands (asm goto) ends in one of several places,
and the backend has no instruction with more than one way out. The plugin
turns the choice into a value (`exit_stubs` in
`crates/rustc_codegen_forge/src/asm.rs`): after the template come one stub
per `label` operand and one for falling through, each recording its number
(0 for falling through, `k` for the `k`-th `label` operand) before all of
them meet at the end of the code. The template names the stubs
(`.Lforge_asm_exit_<k>`, `Lforge_asm_exit_<k>` on Mach-O: labels the
assembler keeps to itself). The block is then code with one way in and one
way out, as any other, plus one more result; the function `switch`es on it
to the blocks of the labels once the outputs are written, so an output is
set on every way out, as rustc defines it.

| Where the block is | Where the number is recorded |
|---|---|
| x86-64, in place | a general register no operand uses, declared as one more `oq<n>` output |
| x86-64, wrapper | a slot of the wrapper's frame (the code may use every register), returned in rax |
| aarch64, wrapper | x0, saved first, then a slot of the wrapper's frame, returned in x0 |

In place, the block goes out of line when its operands leave no general
register. A wrapper adds the hash of its name to its labels: the wrappers
of a crate are assembled in one file. A template without an instruction
has nothing to jump with, and falls through. `options(noreturn)` leaves
only the labels: falling through is a trap.

`sym` operands name what a pointer to the item would call (the shim of a
`#[track_caller]` function), a thread-local `static` under its own name on
ELF (the template applies the relocations of its thread-local model; on
x86-64 such a block is out of line), and are written quoted, as LLVM
prints them, when the name has characters outside `[0-9A-Za-z_$.]`
(`exit@GLIBC_2.2.5`, any `#[export_name]`). A `const` operand that is an
address (`asm_const_ptr`) is written `symbol+offset` when it points into a
`static` or to a function, and is a compile error when it points into a
constant without a name, whose data each codegen unit names for itself.
`tests/rust/inline_asm_goto.rs` runs all of these against LLVM.

## Not supported yet

* Rust panic unwinding on Windows ARM64 MSVC. Foreign
  exceptions are treated like LLVM does (cleanups run, `catch_unwind`
  aborts on them) but are untested.
* Vectorization of float reductions other than strict left-to-right
  `fadd`/`fsub` and accumulator-first `fmin`/`fmax` (no general
  reassociation: Rust has no fast-math), strided or early-exit loops. Only the common
  `llvm.aarch64.neon.*` intrinsic families are supported; 32-byte and
  larger SIMD types are emulated lane by lane.
* Inline assembly with register classes outside
  aarch64 general/vector registers or x86-64 general/XMM registers.
  x86-64 templates run in place (see "Inline assembly on x86-64"), with an
  assembled SysV wrapper as the fallback. Explicit x86 high-byte register
  operands and wider SIMD classes are not supported. Straight-line aarch64 templates are assembled by the plugin,
  one instruction each; any other template (labels and branches, explicit
  registers, exclusive load/store loops: portable-atomic's 128-bit
  atomics) becomes a wrapper function called with the operands in a
  buffer, assembled by the system assembler (`cc -c`) like `global_asm!`
  and naked functions; see `crates/rustc_codegen_forge/src/asm.rs`.
* Debug info beyond line tables (see "Debug info"): no variables, types
  or inlined-function records.
* Half SIMD arithmetic. Scalar f16 and f128 arithmetic, casts, and ABI are
  supported on AArch64 and x86-64 (direct `q`/`xmm` registers on AAPCS64
  and SysV x86-64, indirect/sret on Win64). On x86-64, half SIMD
  shuffles, half-to-f32 casts, the F16C f32-to-half intrinsics, and f32-to-half casts in functions with F16C are supported.
  Apple and Windows AArch64, Windows x64 GNU and System V x86-64 (Linux, macOS) support C-variadic definitions, including passing and copying a `va_list`; on System V x86-64 the definition spills the free argument registers to a register save area and `va_arg` follows the AMD64 ABI for integers, pointers, `f64`, `i128` and `f128`. Other targets (AArch64 Linux) support calls to variadic functions only. `extern "sysv64"` and `extern "win64"` variadic functions can be called on every x86-64 target. `--emit=llvm-ir` writes the Forge IR of each codegen unit. LTO is Forge's own
  whole-program mode (the default of `forge` for release executables,
  `FORGE_LTO=1` elsewhere).
* Apple device binaries have SDK link coverage. Simulator and Mac Catalyst
  binaries also have execution tests. Windows Arm64 MSVC remains experimental.
