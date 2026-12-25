# CLI reference

`forge` takes Cargo's command line and runs the real Cargo. Workspaces, `-p`, features, profiles, build scripts, proc-macros and lockfiles behave exactly as they do with Cargo. `forge --help` prints the summary below. Most subcommands also accept `--help`.

- [Cargo commands](#cargo-commands) · [Forge flags](#forge-flags) · [Power and CPU use](#power-and-cpu-use) · [Toolchain selection](#toolchain-selection) · [Offline and no-`rustup` environments](#offline-and-no-rustup-environments)
- Built-in tools: [`watch`](#forge-watch) · [`test --fast`](#forge-test---fast) · [`size`](#forge-size--forge-bloat) · [`timings`](#forge-timings) · [`audit`](#forge-audit) · [`unused`](#forge-unused) · [`outdated`](#forge-outdated) · [`dist`](#forge-dist) · [`cross`](#forge-cross) · [`docker`](docker.md)
- Store and setup: [`store`](#forge-store) · [`worktree seed`](#forge-worktree-seed) · [`du`](#forge-du) · [`install`](#forge-install) · [`setup`](#forge-setup) · [`doctor`](#forge-doctor) · [`self-update`](#forge-self-update)
- [IR tools](#ir-tools): `compile`, `disasm`, `opt`, `bench`, `gen`
- [Environment variables](#environment-variables)

## Cargo commands

| Cargo command | What `forge` adds |
|---|---|
| `build`, `run`, `rustc`, `install` | Forge backend, shared store, parallel frontend (`-Zthreads`) |
| `test`, `bench` | Forge backend (`panic=unwind`, so harnesses catch panics), store, parallel frontend |
| `check`, `clippy` | Store and parallel frontend (no machine code is generated) |
| `doc`, `rustdoc`, `fix`, `package`, `publish` | Store and parallel frontend (rustdoc's own work is not cached) |
| third-party `cargo-*` subcommands (e.g. `forge nextest`, `forge expand`, `forge sqlx prepare`) | Launched directly with `CARGO` pointed at `forge` so nested Cargo builds use Forge, also after global Cargo flags (`forge --offline nextest run`), which Cargo checks and does not pass on (Cargo built-ins and `[alias]` entries take precedence, and plugins that override `RUSTC` / `RUSTC_WRAPPER` / `RUSTDOC` pass through to plain `cargo`) |
| everything else: `clean`, `fmt`, `metadata`, `tree`, `add`, `update`, `new`, `vendor`, plain aliases | Passed to `cargo` unchanged |

Every flag goes to Cargo as given. `forge +toolchain build` works the same way as Cargo's `+toolchain`.

The version flags are the exception: `forge --version` (or `-V`) prints Forge's version first, then the version of the cargo it wraps (`forge +nightly --version` asks that toolchain's cargo), and leaves the second line out when that cargo does not run. `forge -vV` (`--version --verbose`) prints both in full. `forge --forge-version` prints Forge's lines alone.

A release profile's executables are built in **whole-program mode** (Forge's own LTO) by default. See [Architecture → Whole-program LTO](architecture.md#whole-program-lto).

## Forge flags

These flags are taken out of the command line before Cargo sees it.

| Flag | Effect |
|---|---|
| `--minimal` | Keep successful checks silent and show [failure diagnostics](#minimal-output) with a private log path |
| `--llvm` | Compile with LLVM instead of the Forge backend (the store and parallel frontend stay on) |
| `--no-store` | Do not read or write the shared store |
| `--explain-misses` | Record what went into the key of every unit the build stores or reuses, and end the build with why units were compiled instead of taken from the store. Off by default: without it, a build hashes no key twice and writes no key record. Same as `FORGE_EXPLAIN_MISSES=1`. See [Why units miss the store](#why-units-miss-the-store) |
| `--unwind` | Compile units without `panic=abort` with Forge as well. This is already the default unless the profile sets `panic = "abort"` (wasm32 units that unwind use LLVM unless [`exception-handling`](cross-compilation.md#unwinding) is on). On `x86_64-pc-windows-msvc`, these units use Forge's `__CxxFrameHandler3` funclets |
| `--no-host-macros` | Compile proc-macros and the host libraries they link with LLVM. By default, on macOS and Linux glibc hosts (Arm64, x64), Forge compiles them too (build scripts stay on LLVM), and a proc-macro compiled by Forge that rustc cannot load, or that crashes rustc, goes back to LLVM by itself (see below). Same as `FORGE_HOST_MACROS=0` |
| `--host-macros` | Compile proc-macros and host libraries with Forge: the default where it is supported, so only needed to override `FORGE_HOST_MACROS=0`. The last of `--host-macros` and `--no-host-macros` wins, and either wins over `FORGE_HOST_MACROS`. Either way, an up-to-date proc-macro that plain `cargo` compiled in the same target directory (rust-analyzer's `cargo check`) is kept as it is, so `cargo check` and `forge build` never compile it again in turn |
| `--no-llvm-fallback` | Fail instead of falling back to LLVM for target code, proc-macros, or host libraries (see below). Same as `FORGE_NO_LLVM_FALLBACK=1`. For CI and release gates |
| `--power auto\|eco\|max` | How much of the machine a build uses. Same as `FORGE_POWER`, and the flag wins |

### Minimal output

Use `forge --minimal check`, `forge clippy --minimal -- -D warnings` or
`forge test --fast --minimal` for repeated checks. The flag works on either side
of the build or test command. Arguments after `--` belong to the program or harness.

On success Forge discards the captured output. On failure it returns the original
exit code and prints a short diagnostic on stderr, including the path to a private
temporary log with the full output. For unfamiliar failures it prints up to three
lines of context. Omit the flag for live progress and warnings.

Help, test listings and explicit JSON output pass through. `forge run --minimal`
keeps application stdout visible and captures stderr. Unknown plugins keep their
own arguments.

### When LLVM is used instead

`forge` prints a one-line reason whenever it uses LLVM. The cases are:

- `--llvm` was passed, the target is not supported, or the plugin is missing or was built for another rustc. An installation problem is reported as `forge: warning:` and points to `forge doctor`.
- Per crate: build scripts (these run inside the compiler), proc-macros and the host libraries they link with `--no-host-macros` or on hosts other than macOS and Linux glibc, and any crate the backend cannot compile yet. The first attempt fails, `forge` records it in the store and retries that crate with LLVM. Later builds go straight to LLVM. Each such crate gets one `forge: warning:` line per build.
- A proc-macro compiled by Forge that rustc cannot load, or that crashes rustc twice before macro expansion is over: it goes back to LLVM with the host libraries Forge compiled for it, cargo runs again, and later builds say so in one `forge: warning:` line. If the crate that loaded it fails the same way with LLVM's proc-macros, Forge was not to blame: nothing is remembered, and rustc's error is the build's. A proc-macro's own panic or error is never a reason to go back.
- `wasm32` units with `-Cpanic=unwind` and without the [`exception-handling`](cross-compilation.md#unwinding) target feature, and doc tests when `rustdocflags` are set in a cargo config.
- `wasm32` units whose flags ask for WebAssembly 1.0 (`-C target-cpu=mvp`, `lime1` or an unknown name, or a [WebAssembly 2.0 feature](cross-compilation.md#webassembly-20-only) turned off). LLVM follows those flags, and this case prints no line.

With `--no-llvm-fallback`, every case above except build scripts and proc-macros is a `forge: error:` instead, and the build fails (exit 101) before cargo runs, or, for a crate, when the backend fails on it. Default `wasm32` builds already use `panic = "abort"` in `rustc` and stay on Forge; a wasm32 crate that unwinds (`-C panic=unwind`) without `exception-handling` fails before cargo runs when detected in rustflags, or when cargo compiles it before rustc runs. So does a wasm32 crate whose flags ask for WebAssembly 1.0 (`-C target-cpu=mvp`, `lime1` or an unknown name, or a [WebAssembly 2.0 feature](cross-compilation.md#webassembly-20-only) turned off), which Forge does not generate. So does target code whose flags (RUSTFLAGS, a profile's `codegen-backend`) select another backend with `-Zcodegen-backend`, and doc tests whose rustdocflags do. Doc tests count only when they run (not for `bench`, `--no-run`, or a selection of targets without `--doc`). Crates an earlier build gave to LLVM (including proc-macros and host libraries) are compiled with Forge again, and a crate the backend cannot compile or a proc-macro that fails to link, load, or expand fails the build without being recorded. Build scripts still use LLVM, and so do proc-macros with `--no-host-macros`: they run inside the compiler, not in the program. Without `--no-llvm-fallback`, a persisted `llvm-only` choice for a proc-macro or host library is reported on every build, including when Cargo considers the artifact up to date. The standard library is not checked: the prebuilt one is LLVM's, and with `FORGE_BUILD_STD=1` (`-Zbuild-std`) `compiler_builtins` on `wasm32` and `proc_macro` on targets other than AArch64 and x86-64 Linux stay on LLVM without an error.

## Power and CPU use

`--power <mode>` or `FORGE_POWER=<mode>`:

| Mode | Cargo `-j` | `-Zthreads` | macOS QoS |
|---|---|---|---|
| `auto` (default), on AC power (`build`/`test`, desktop or WSL) | cores − min(4, cores / 4) (all cores if ≤ 4) | 2 (1 for units LLVM compiles) | default |
| `auto` (default), on AC power (`check`/`clippy`/`doc`, desktop or WSL) | every core | min(4, cores) (1 for units LLVM compiles) | default |
| `auto` on battery, or `eco` | half the performance cores, at least 1 | 1 | utility |
| `max`, or `auto` in CI (`CI=true`, `GITHUB_ACTIONS`, …) / headless Linux (incl. containers) on AC | every core | 4 | default |

Headless Linux means Linux (including containers) without `DISPLAY` or `WAYLAND_DISPLAY`, outside WSL (`WSL_DISTRO_NAME` / `WSL_INTEROP`), while on AC power. In laptop-hosted containers (such as Docker Desktop or headless devcontainers) where the host desktop and battery are hidden from the VM, pass `FORGE_POWER=eco` (or `--power eco`) to stay quiet.

Forge takes the first job limit set by `-j` / `--jobs`, `FORGE_JOBS`, `CARGO_BUILD_JOBS`, or `build.jobs`, in that order. The effective core count is the smaller of this job count and the available cores.

Build scripts and crates with less than 150 kB of Rust source normally get one frontend thread. Standalone targets in `examples/`, `tests/`, `benches/`, and `src/bin/` count only their own sources and shared helpers. Large primary packages and optimized final binaries can use parallel frontend threads.

- With up to four effective cores and at least 40 packages in `Cargo.lock`, Forge uses one frontend thread for transitive dependencies, proc-macros, tests and standalone targets.
- On Apple silicon Macs with two to four effective cores, the release profile also limits frontend work in smaller builds with at least three locked packages per effective core. Non-primary libraries and proc-macros get one frontend thread if they have no external crate dependencies or compile at optimization level 0 or 1. Large optimized libraries with dependencies can still use parallel threads.

`FORGE_THREADS=<n>` sets `-Zthreads` for every unit, small crates included. Use `1` to turn the parallel frontend off. On a stable toolchain, only units compiled by the Forge backend get `-Zthreads`. They already run with `RUSTC_BOOTSTRAP=1` (see [Toolchain selection](#toolchain-selection)). Units LLVM compiles and the metadata-only units of `check` keep one thread. Before the first build with a stable `rustc`, Forge checks whether it compiles an empty library with `-Zthreads=2` and no stderr output. Forge caches the result in `$FORGE_HOME/cache` and uses one thread if the probe fails.

All `forge` builds on one machine share a CPU budget. Each rustc holds a slot in `$FORGE_HOME/scheduler/slots`. `FORGE_SCHEDULER=0` turns the shared budget off. `FORGE_VERBOSE=1` prints what was chosen.

## Toolchain selection

Each backend plugin links against a specific `rustc` build. Prebuilt releases ship plugins for **stable `1.101.0`**, **stable `1.100.1`**, **stable `1.99.1`**, and **`nightly-2026-11-13`** under `~/.forge/backend/`. `forge setup` records each plugin's toolchain in a `.rustc-version` marker beside it. Commands that compile use the first of:

1. `FORGE_CARGO` / `FORGE_RUSTC`
2. `forge +toolchain ...`
3. `RUSTUP_TOOLCHAIN`, when it names a nightly or matches an installed plugin
4. The project's `rust-toolchain.toml` / `rust-toolchain`, when an installed plugin matches it
5. `rustup`'s default toolchain, when an installed plugin matches it
6. A plugin's recorded toolchain, if it is installed (so `rustup update` does not break the plugin)
7. `nightly`, or an installed toolchain a plugin links against
8. Whatever rustup picks in the current directory
9. Pre-installed `rustc` and `cargo` from `RUSTC` / `CARGO` / `PATH` (when `rustup` is not installed)

When `rustup`'s default toolchain is `stable` (`1.101.0`) and there is no `rust-toolchain.toml`, `forge` selects `1.101.0` and its stable plugin. Projects pinned to `1.100.1` or `1.99.1` (via `rust-toolchain.toml`, `RUSTUP_TOOLCHAIN=1.99.1`, `forge +1.99.1`, or a pre-installed `rustc 1.99.1` on `PATH`) automatically load the corresponding bundled plugin with no LLVM fallback. Projects that rely on nightly `#![feature(...)]` without a `rust-toolchain.toml` can run `forge +nightly-2026-11-13 ...` or add a `rust-toolchain.toml`.

When the selected toolchain is stable (`1.101.0`, `1.100.1` or `1.99.1`), `forge` sets `RUSTC_BOOTSTRAP=1` only on the wrapped `rustc`/`rustdoc` invocations that pass `-Zcodegen-backend=...` (and, when Cargo must resolve `--config`/includes or a complex unit graph, on Cargo's internal read-only `-Zunstable-options` config/`--unit-graph` queries, and on the one-time `-Zthreads=2` probe of an empty library described in [Power and CPU use](#power-and-cpu-use)), never on the main Cargo build, `build.rs`, user proc-macros, LLVM-fallback crates, or `rustc --print`/`-vV` probes. Stable builds are intended for stable Rust code: because `RUSTC_BOOTSTRAP=1` allows `#![feature(...)]` on Forge-compiled units while build scripts and LLVM-fallback crates still reject `#![feature(...)]` (`E0554`), use `forge +nightly-2026-11-13` (or `rust-toolchain.toml`) for nightly crates. When the selected toolchain is `nightly-2026-11-13`, `forge` selects the nightly plugin without setting `RUSTC_BOOTSTRAP`. If you explicitly set `RUSTC_BOOTSTRAP=-1`, `forge` disables `-Zcodegen-backend` and `-Zthreads` and falls back cleanly to LLVM.

Install cross-compilation targets into the toolchain you build with, e.g. `rustup target add --toolchain 1.101.0 <triple>`, `rustup target add --toolchain 1.99.1 <triple>`, or `rustup target add --toolchain nightly-2026-11-13 <triple>`.

### Pinning the toolchain

A plugin matches an exact `rustc` build, not a version range, so a new Rust release has no Forge plugin until a Forge release ships one: the plugins are the ones listed above, and `forge --version` prints the stable versions a binary was released with. Forge installs plugins from its releases; nothing builds one for a new toolchain by itself.

When the toolchain `rustup` or the project asks for has no matching plugin, Forge does not load it anyway: `RUSTUP_TOOLCHAIN` is ignored unless it names a nightly or a plugin's rustc, and a project or default toolchain is used only when a plugin matches it. Selection then falls through the list above, where a plugin's recorded toolchain (which can be older than `rustup default`) comes before `nightly` or rustup's choice. `forge +toolchain` and `FORGE_CARGO` / `FORGE_RUSTC` are used as given. If no plugin can be loaded, the build is LLVM's and prints the reason. Pass `--no-llvm-fallback` (or set `FORGE_NO_LLVM_FALLBACK=1`) in CI to fail instead of silently falling back to LLVM.

Pin the toolchain when the Rust version matters (CI, release binaries) instead of following a floating `stable`:

- a `rust-toolchain.toml` with `channel = "1.101.0"` (or `1.100.1`, `1.99.1`, or `nightly-2026-11-13`) is read by `rustup` and by Forge; this repository pins the nightly Forge is developed with that way;
- `RUSTUP_TOOLCHAIN=1.101.0` (when a plugin matches it) or `forge +1.101.0 build` selects one for a single command;
- `dtolnay/rust-toolchain@stable` and every other floating `stable` follow rustup's current stable, which can be newer than the installed plugins.

`forge doctor` reports the toolchain a build here would use, whether the plugin matches it, and whether the project's `rust-toolchain.toml` asks for another one.

## Offline and no-`rustup` environments

Forge runs 100% offline on pre-installed `rustc` + `cargo` toolchains without `rustup` (for example, in air-gapped CI or cloud build containers):

- **No `rustup` required:** When `rustup` is absent, `forge build`, `forge test`, `forge setup`, and `forge doctor` resolve `rustc` and `cargo` directly from `FORGE_CARGO` / `FORGE_RUSTC`, `RUSTC` / `CARGO`, or `PATH`, and match the backend plugin against `rustc -vV` and `librustc_driver-<hash>` without invoking `rustup`.
- **Direct plugin selection:** Unpack a verified release archive into a root- or user-owned directory (for example `/opt/forge`), and either set `FORGE_HOME=/opt/forge`, point `FORGE_BACKEND` at `/opt/forge/backend` (or a specific plugin file such as `/opt/forge/backend/librustc_codegen_forge.so` or `/opt/forge/backend/<toolchain>/librustc_codegen_forge.so`), or put `/opt/forge/bin` on `PATH` (Forge discovers the sibling `../backend/` directory automatically when `FORGE_HOME` is unset).
- **Zero network access (`FORGE_OFFLINE=1`):** Setting `FORGE_OFFLINE=1` refuses `forge self-update` before spawning `curl` or `rustup`, disables network fetches in `forge audit` and `forge outdated`, and sets `CARGO_NET_OFFLINE=true` for Cargo invocations unless already set.

```sh
# Example: offline build in a container with pre-installed rustc 1.101.0, 1.100.1 or 1.99.1 (no rustup)
export PATH="/opt/forge/bin:/opt/rust/bin:$PATH"
export FORGE_HOME=/opt/forge
export FORGE_OFFLINE=1

forge build --offline --locked
forge test --offline --locked
```

For release signature and checksum verification before provisioning build images, see [`SECURITY.md`](../SECURITY.md#release-signing-and-verification).

---

## `forge watch`

Re-runs `forge check`, or each `-x` command in order, whenever a file in the workspace changes. On macOS it waits on FSEvents, on Linux on inotify and on Windows on `ReadDirectoryChangesW`, so it uses no CPU while idle. Other systems scan on a timer.

```sh
forge watch                          # forge check on every change
forge watch -x check -x test         # stops at the first command that fails
forge watch -x "run -- --port 1" -c  # clear the screen before each run
forge watch -- test -p app -- --nocapture
```

| Option | Meaning |
|---|---|
| `-x, --exec <CMD>` | Forge command to run (default: `check`). Repeat to chain commands |
| `-s, --shell <CMD>` | Shell command to run, in order with the `-x` ones |
| `-w, --watch <PATH>` | File or directory to watch (default: the workspace) |
| `-i, --ignore <GLOB>` | Ignore paths, using `.gitignore` syntax: `"*.snap"`, `docs`, `gen/**` |
| `--debounce-ms <N>` | Run once nothing has changed for N ms (default `150`) |
| `-c, --clear` | Clear the screen before each run |
| `--postpone` | Wait for the first change before running |
| `--once` | Stop after the first complete run and exit with its code |
| `--poll` | Scan on a timer instead of FSEvents / inotify / `ReadDirectoryChangesW` |
| `--no-vcs-ignores` | Do not read `.gitignore` files |
| `-- <forge args>` | One more command, passed as is |

Always ignored: target directories (anything with a `CACHEDIR.TAG`), `.git`, `.hg`, `.svn`, `.jj`, `.forge`, `node_modules`, and editors' temporary files. An edit during a run stops it (SIGTERM to the process group) and starts again.

## `forge test --fast`

Builds the test binaries as `forge test --no-run` would, lists their tests, and runs each test in its own process, many at a time.

```sh
forge test --fast
forge test --fast -j 8 --retries 2 --timeout 60 --junit report.xml
forge test --fast -p core --filter parser -- --skip slow
```

| Option | Meaning |
|---|---|
| `-j, --test-threads <N>` | Tests running at once (default: number of cores) |
| `--retries <N>` | Run a failing test up to N more times. A test that then passes is reported as `FLAKY` |
| `--timeout <SECS>` | Stop a test that runs longer and count it as failed |
| `--slow <SECS>` | Report a test still running after SECS (default `60`) |
| `--fail-fast` / `--no-fail-fast` | Stop after the first failure (the default), or run every test |
| `--junit <PATH>` | Write a JUnit XML report |
| `--filter <SUBSTR>` | Only tests whose name contains SUBSTR (repeatable) |
| `--ignored` / `--include-ignored` | Only the ignored tests, or the ignored tests as well |
| `--list` | List the tests without running them |
| `--no-capture` | Run tests one at a time and show their output as it comes |
| `--build-jobs <N>` | Cargo's `-j` |

Cargo's selection flags (`-p`, `--workspace`, `--lib`, `--test`, `--release`, `--features`, ...) and Forge's (`--llvm`, `--no-store`, `--power`) choose what is built. Harness flags after `--` (`--skip X`, `--exact`) work as usual. Binaries run the way Cargo runs them: through the target's `runner`, with the build scripts' library directories.

**Exit code:** `0` when every test passed, `100` when one failed, Cargo's code when the build failed. Doctests are not run, so use `forge test --doc` for those.

## `forge size` / `forge bloat`

Reads ELF (32/64-bit), Mach-O (64-bit), PE/COFF and WebAssembly files and demangles Rust symbols (legacy and v0). Without a path, it builds the project's binary with `forge build` first.

```sh
forge size                                   # sections + the 20 largest functions
forge size --release --crates                # code size by crate
forge size target/release/app --save-baseline base.json
forge size --release --diff base.json        # what grew and shrank: +12.4 KiB, -48.2 KiB
```

| Option | Meaning |
|---|---|
| `--release`, `--bin NAME`, `--target T` | What to build when no PATH is given |
| `--crates` | Code size by crate instead of the largest functions |
| `--sections` | Sections only |
| `-n TOP` | Rows in the function and crate tables (default `20`, `0` for all) |
| `--filter SUBSTR` | Functions and crates whose name contains SUBSTR |
| `--diff FILE` | Compare with a baseline (from `--save-baseline` or `--json`) or with another binary |
| `--save-baseline FILE` | Write every section, crate and function to FILE as JSON |
| `--json` | Machine-readable output |

## `forge timings`

Runs `forge build` and times every rustc invocation: store hit or compile, the backend's phases (frontend, backend, opt, codegen, link), C/C++ objects from the native cache, CPU use, and an estimated critical path. A timed build shares the store with ordinary builds.

```sh
forge timings --release
forge timings --html timings.html -- -p app --features tls
```

| Option | Meaning |
|---|---|
| `--release` | Build the release profile |
| `--html PATH` | Also write a self-contained timeline (Gantt) report |
| `--json` | Machine-readable output instead of the summary |
| `--top N` | Rows of the slowest crates (default `15`, `0` for all) |
| `--save-log FILE` | Keep the raw event log |
| `--from-log FILE` | Report on a saved log instead of building |
| `-- <args>` | Passed to `cargo build` |

## `forge audit`

Checks `Cargo.lock` against the [RustSec](https://rustsec.org/) advisory database. The database is cloned into `$FORGE_HOME/advisory-db` and refreshed at most once an hour.

```sh
forge audit                          # exit 1 if a vulnerability is found
forge audit --licenses               # also missing, unknown and copyleft licenses
forge audit --sbom cyclonedx         # print a CycloneDX 1.5 JSON SBOM (no audit)
forge audit --sbom spdx --sbom-out sbom.spdx.json   # write an SPDX 2.3 SBOM and audit
```

| Option | Meaning |
|---|---|
| `-f, --lockfile PATH` | The lockfile to check (default: the project's `Cargo.lock`) |
| `-d, --db PATH` | Read another copy of the advisory database |
| `-n, --no-fetch` | Stay offline and use the local database |
| `--ignore ID` | Silence an advisory (repeatable). `.cargo/audit.toml` `[advisories] ignore = [...]` works too |
| `--deny-warnings` | Exit 1 on warnings as well, such as informational advisories (`unmaintained`, `unsound`) |
| `--licenses` | Report missing, unknown and copyleft licenses |
| `--sbom cyclonedx\|spdx` | Print a CycloneDX 1.5 or SPDX 2.3 JSON SBOM instead of auditing |
| `--sbom-out PATH` | Write the SBOM to PATH and audit as well |
| `--json` | Machine-readable output |

`FORGE_ADVISORY_DB_URL` selects another advisory database repository.

## `forge unused`

Lists dependencies that no Rust source file of the package names. It reads the sources and does not need a build.

```sh
forge unused [--manifest-path PATH] [--workspace] [--json]
```

Silence a false positive with `# forge-unused: ignore` on the dependency's line, or with `[package.metadata.forge.unused] ignored = ["crate"]`. Exits 1 when unused dependencies are found.

## `forge outdated`

For each crates.io dependency, compares the locked version (**Project**; without a `Cargo.lock`, the version Cargo would lock) with the newest release its requirement accepts (**Compat**) and the newest stable release, or the newest pre-release if the crate has no stable release (**Latest**).

```sh
forge outdated [--manifest-path PATH] [--workspace] [--root-deps-only] [--offline] [--json]
```

`--root-deps-only` leaves out transitive dependencies. `--offline` reads only the cached index (`$FORGE_HOME/index-cache` and Cargo's own cache). `FORGE_INDEX_URL` selects another sparse index (an `https`, `http` or `file` URL).

## `forge dist`

Builds one package for several targets and writes release archives plus `SHA256SUMS` in one command. Full target list: [Cross-compilation](cross-compilation.md).

```sh
forge dist                                    # the host, or the manifest's targets, into ./dist
forge dist --targets all-desktop,wasi         # five desktop archives and a .wasm
forge dist --targets linux-x64 --dry-run      # print the plan and compile nothing (--json for scripts)
forge dist --bin cli -o release --version 1.2.0 --checksums -- --locked --features tls
```

| Option | Meaning |
|---|---|
| `--targets <LIST>` | Comma-separated triples or short names (also `--target`). Default: `targets` from the manifest, otherwise the host |
| `--bin <NAME>` | Pack only this binary (repeatable; default: every binary of the package) |
| `-p, --package <PKG>`, `--manifest-path` | The package to pack |
| `-o, --out-dir <DIR>` | Output directory (default `dist`) |
| `--profile <PROF>` | Profile to build (default `release`) |
| `--version <VER>` | Version in the archive names (default: the package's) |
| `--format auto\|tar.gz\|zip\|none` | `auto`: `.zip` for Windows, bare `.wasm` for WebAssembly, `.tar.gz` otherwise |
| `--no-strip` | Keep symbols and debug info (by default binaries are stripped with the toolchain's `llvm-strip`) |
| `--checksums` | Also write `<artifact>.sha256` next to each artifact |
| `-n, --dry-run` | Print the plan only |
| `--json` | Plan or result as JSON on stdout |
| `-- <cargo args>` | Passed to every `forge build` (`--features`, `--locked`, `--llvm`, ...) |

Each target runs a plain `forge build --target <TRIPLE>` with the selected profile (`--release` by default, `--profile <PROF>` otherwise), so a target that is already built costs only a fingerprint check. A failing target does not stop the others, and the command then exits 1. Archives are reproducible: entries in a fixed order, no owner, one timestamp (`SOURCE_DATE_EPOCH`, otherwise 2006-07-24). `SHA256SUMS` works with `sha256sum -c` and `shasum -a 256 -c`, and keeps the lines from earlier runs whose files are still there.

Defaults can live in the manifest:

```toml
[package.metadata.forge.dist]   # or [workspace.metadata.forge.dist]
targets = ["all-desktop", "wasi"]
format  = "auto"                # auto | tar.gz | zip | none
out-dir = "dist"
include = ["CHANGELOG.md"]      # extra files from the package
strip   = true
```

## `forge cross`

```sh
forge cross <TARGET> [build|check|test|run|...] [cargo args]
forge cross linux-musl                 # build
forge cross wasm32 check
forge cross --target windows-x64 build --release
```

Runs that Cargo command with `--target <TRIPLE>`, using the same short names as `forge dist`. Without a target, `forge cross` behaves like `forge dist`.

## `forge store`

The store (`~/.forge/store` by default) holds one file per distinct content (`v2/blobs/<blake3>`) and one manifest per compiled unit. The active store root is resolved in order from:

1. `FORGE_STORE` (when non-empty)
2. Longest directory prefix match in `[store.projects]` in `$FORGE_HOME/config.toml` (keys are matched lexically as written after `~/` expansion; `forge store config set --project` canonicalizes keys when writing them)
3. `[store] path` in `$FORGE_HOME/config.toml`
4. Default `$FORGE_HOME/store`

Leading `~/` expands against the user's home directory, and relative paths in `$FORGE_HOME/config.toml` resolve against `$FORGE_HOME`. Repository-local `.forge/config.toml` files are intentionally ignored (see [Security](security.md#store-configuration)).

| Command | Effect |
|---|---|
| `forge store status` | Size, units, source, cross-filesystem check, space saved, and the size of the legacy `v1/` directories an older Forge left (the default subcommand) |
| `forge store gc [--older-than AGE] [--max-size N[K\|M\|G]] [--all] [--lock-timeout SECS]` | Drop units unused for 30 days (or `AGE`: a number of days, or `12h`, `2w`, `1.5d` for hours, weeks or days), or above `--max-size` (default: `[store] max_size`, if set) the least recently used binaries, test harnesses and other final links first, then the least recently used of the rest, then unreferenced files. Also prunes the C/C++ object cache, empties the quarantine by age (and counts it toward `--max-size`, evicting quarantined files with the other non-final-link entries in least-recently-used order), and reclaims the legacy `v1/` directories of the store and the C/C++ object cache whatever the options, all but the files changed in the last hour, which an older Forge still running may be writing |
| `forge store verify [--dry-run]` | Rehash every file and quarantine what is damaged or tampered with. See [Security](security.md#store-integrity) |
| `forge store explain PACKAGE[@VERSION]` | List the stored variants of a package and how each differs from the newest. See [Why units miss the store](#why-units-miss-the-store) |
| `forge store path` | Print the active store's location |
| `forge store config` | Print the active store root, its source, and `$FORGE_HOME/config.toml` |
| `forge store config set <PATH>` | Set `[store] path` globally in `$FORGE_HOME/config.toml` |
| `forge store config set --project [DIR] <PATH>` | Set a per-project store override in `[store.projects]` (`DIR` defaults to `.`) |
| `forge store config unset [--project [DIR]]` | Remove the global or per-project store override |
| `forge store config set --max-size N[K\|M\|G]` | Set `[store] max_size`: after a build that compiled anything, a store (or C/C++ object cache) above that size is collected in the background down to 90% of it, in `forge store gc --max-size` order (incremental packs first, then final links, then least recently used first), at most once every 5 minutes; the legacy `v1/` directories are reclaimed then too, as by `forge store gc`, whatever the size. The collection never waits for a build, and a build never waits for it: a unit compiled while a collection runs is not stored |
| `forge store config unset --max-size` | Remove `[store] max_size` |
| `forge store config set incr-max-size N[K\|M\|G]` | Set `[store] incr_max_size`: LRU budget for zstd workspace incremental packs in `v2/incr-packs/` (default: 384 MiB; `0` disables incremental pack caching). Packs above the budget are LRU-evicted down to 85% without evicting compiled units in `v2/units/` or `v2/blobs/` |
| `forge store config get incr-max-size` | Print the active incremental session pack LRU budget and its source (`env`, `config`, or `default`) |
| `forge store config unset incr-max-size` | Reset `[store] incr_max_size` to the default (384 MiB) |
| `forge store s3 check` | Verify `[store.s3]` / `FORGE_STORE_S3_*` config, credentials, bucket connectivity, and missing-key `404` behavior (`s3:ListBucket`) |

Manual `forge store gc` waits indefinitely for the store lock by default.
Use `--lock-timeout 0` to fail immediately if busy, or `--lock-timeout=5`
to wait up to five seconds per store (the build store and, on Unix, the
C/C++ cache). A busy lock or timeout exits with status 1. This limits lock
waiting, not collection time, and does not undo work already completed.
Automatic collection still skips a busy store without waiting.

### Remote S3-compatible cache (L2)

Forge can layer an S3-compatible bucket behind the local L1 store (AWS S3, Cloudflare R2, MinIO, Tigris, Garage, Wasabi, Backblaze B2, DigitalOcean Spaces, Ceph RGW, LocalStack) using an embedded `object_store` + `rustls` (backed by `aws-lc-rs`) client and statically linked `zstd` — zero system `curl` or `openssl-sys` runtime dependency (100% self-contained runtime binary), with HTTP/2 keep-alive, automatic retries on `429`/`503`, size-aware operation timeouts, and multipart uploads for large blobs. Local L1 is always checked first with zero network or async runtime overhead; on an L1 miss, Forge queries S3 for the Zstandard-compressed (level 3) unit manifest (`<prefix>/v2/units/<aa>/<unit_key>.json.zst`), streams missing blobs (`<prefix>/v2/blobs/<aa>/<blob_blake3>.zst`) to staged files on disk while verifying every blob's BLAKE3 digest before publishing into local L1, and restores outputs normally. After a local compile, Forge checks each blob with `HEAD` and uploads missing blobs (up to 512 MiB) before the unit manifest so concurrent readers never observe incomplete manifests. Any network, TLS, auth, or remote error fails open to local compilation.

**Scope and semantics:**
- **Non-link units only (`rlib`, `lib`, `rmeta`).** Only library/metadata compilation units are fetched from or uploaded to S3. Host-linked artifacts (executables, test binaries, `dylib`/`cdylib`/`staticlib`, proc-macros, and build scripts) stay in local L1 because system libraries, glibc, and SDKs are keyed by path rather than content. Units built with `-C target-cpu=native` also skip S3 fetch and upload.
- **Manifest keying (`k1`).** Remote unit manifests are keyed by `k1` (`<prefix>/v2/units/<aa>/<k1>.json.zst`), so last writer wins across branches with identical `k1` (same flags and dependencies) and different `k2` (different source files); a mismatched `k2` is rejected on fetch and compiles locally.
- **Compile-time `env!()` / `option_env!()`.** Values read at compile time via `env!()` or `option_env!()` are recorded in unit manifests and embedded in `.rlib` metadata uploaded to the shared bucket.
- **Required IAM permissions.** All principals (both read-only and read-write) require `s3:ListBucket` in addition to `s3:GetObject` (and `s3:PutObject` for writers) so nonexistent keys return HTTP `404` rather than `403`. Run `forge store s3 check` to probe both the bucket and a missing key.
- **Rust installations.** Two machines whose rustup installations have the same files can share libraries, whatever the names of the installations (`stable`, `1.101.0`). Not everything is shared:
  - An installation with `rust-src` or `rustc-dev` (which installs the compiler's sources) shares nothing with one that has another path, even if both have the component. Nor does an installation that is not rustup's.
  - Each machine links its own proc-macros. A crate that uses one, and the crates above it, are shared only if both machines have the same key for the proc-macro and wrote the same bytes. On macOS the bytes differ when the proc-macro has debug information, which names the installation.
  - `llvm-tools` on one side only (`forge setup` installs it) changes the keys of links, not those of libraries. A proc-macro is a link, so the crates that use one, and those above them, can be compiled again, even in release and with the same proc-macro bytes. The other libraries are shared.
  - Units uploaded by earlier versions only serve the same path of rustc, and what is compiled on top of them stays under that path. A build stops looking for them after eight units in a row that S3 does not have under the earlier keys, and then compiles even those it has.

  See the [engineering notes](engineering-notes.md) for what is compared.
- **Offline mode.** `--offline`, `--frozen`, `CARGO_NET_OFFLINE=true`, and `FORGE_OFFLINE=1` disable S3 remote cache access cleanly.

Configure under `[store.s3]` in `$FORGE_HOME/config.toml` (never put credentials in `config.toml`; pass them via environment variables or the standard AWS credential chain):

```toml
[store.s3]
bucket = "my-forge-cache"
region = "auto"                                        # or AWS region (default: AWS_REGION / us-east-1)
endpoint = "https://<account>.r2.cloudflarestorage.com" # optional; defaults to AWS S3
prefix = "ci/forge"                                    # optional key prefix
path_style = true                                      # default: true when endpoint is set or AWS bucket contains `.`, false otherwise
read_only = false                                      # default: false (always read-only without credentials)
allow_http = false                                     # default: false (loopback HTTP allowed for local dev)
timeout_secs = 30                                      # default: 30 (valid range: 1..=600; per-chunk stall timeout + base of size-aware total timeout)
```

Environment variables override `config.toml`: `FORGE_STORE_S3_BUCKET`, `FORGE_STORE_S3_REGION`, `FORGE_STORE_S3_ENDPOINT`, `FORGE_STORE_S3_PREFIX`, `FORGE_STORE_S3_PATH_STYLE`, `FORGE_STORE_S3_READ_ONLY`, `FORGE_STORE_S3_ALLOW_HTTP`, `FORGE_STORE_S3_TIMEOUT_SECS`. Explicit `FORGE_STORE_S3_ACCESS_KEY_ID` / `FORGE_STORE_S3_SECRET_ACCESS_KEY` / `FORGE_STORE_S3_SESSION_TOKEN` credentials take precedence; otherwise Forge falls back to `AWS_*` env vars, WebIdentity OIDC (`AWS_WEB_IDENTITY_TOKEN_FILE` + `AWS_ROLE_ARN`), ECS/EKS container credentials, static key profiles in `~/.aws/credentials` (`AWS_PROFILE`; for SSO, assume-role, or `credential_process`, export credentials via `aws configure export-credentials` or `AWS_*` env vars), opt-in EC2 IMDS (probed only when `AWS_EC2_METADATA_DISABLED=false`, `AWS_METADATA_ENDPOINT`, or `AWS_EXECUTION_ENV` is set so developer laptops are not probed by default), or unsigned public-read (`read_only`) when unauthenticated. Run `forge store s3 check` to verify connectivity and permissions. See [Security](security.md#remote-s3-cache-trust-boundary).

### Why units miss the store

Key records are opt-in. A build with `--explain-misses` (or `FORGE_EXPLAIN_MISSES=1`, for every build of a shell or CI job) keeps, with every unit it stores, what went into the unit's key, input by input, and records the units it takes from the store that have no record yet (also those it takes from the S3 remote cache into the local store; records are never uploaded). Without the option a build hashes no key a second time and writes no record. Records live in `v2/keys/`: `forge store status` counts them with the manifests, and `gc` (including `--max-size`) removes a record with the last unit stored under its key. Only settings show their values (`-C opt-level`, `--target`, features, cfgs); paths, linker arguments and environment variables are recorded as digests. The build also compares every unit it compiles with the closest stored unit of the same package version, crate and root source file, and ends with the dimensions they differ in, most common first:

```text
forge: 0 units from the store, 21 compiled (21 added to the store)
forge: why 21 units were compiled (--explain-misses):
forge:     20  codegen flags: added -C target-cpu=native
forge:      2  build script output: OUT_DIR changed
forge:      2  target cfg: CARGO_CFG_TARGET_FEATURE changed
forge:      1  nothing stored to compare with: app-b 0.1.0
forge: hint: key records are kept only for the units a build with --explain-misses (or FORGE_EXPLAIN_MISSES=1) stores or takes from the store: build once with it where the other units were stored
```

A unit counts under every dimension it differs in, except the ones that follow from other units: `only dependencies differ` means a crate below it was compiled differently, and `metadata` (Cargo's hash, `OUT_DIR`'s path) is never counted on its own. Three explanations of `toolchain` mean that `rustc -vV` prints the same for both builds, which does not prove that the two compilers are the same. `files of rustc's installation changed`: another standard library or component, for example, at the same path or not. `rustc path or launcher changed`: rustc has another path or is started another way (a wrapper script, for example), and both keys hold the path (see "Rust installations" above for when they do). `rustc's installation, path or environment may have changed`: one key holds the path, the other the contents of the installation. `rustc changed` means that the output differs, or that the stored unit was recorded by a Forge version that did not keep it. `nothing stored to compare with` means no unit of that package version and target is stored with a record: the units were stored by builds without `--explain-misses`. Build once with the option in the checkout that stored them (it records the units it reuses), and later misses are explained. `sources or env!() values` means the same key with other sources; `not stored` gives the reason a unit could not be stored. With `FORGE_VERBOSE=1`, each unit's explanation is printed as well. `forge store explain` says the same when a package has no record. A store can be shared with other users, so the explanation and `forge store explain` print control characters, Unicode direction overrides and line separators from records escaped (`\u{1b}`), never as terminal escape sequences or reordered text.

For impure proc-macros (macros that perform network/socket I/O or write untracked side-effect files), Forge detects impure capabilities dynamically without hardcoded crate lists or environment variables: compiled proc-macro dylibs (Mach-O, ELF, and PE) are scanned for external network/socket imports, OS filesystem-mutation imports, and defined Rust `std::fs` write/create/rename/remove symbols, and units that directly load a proc-macro also watch non-Cargo subdirectories of `target/` during compilation misses and skip storing that single unit when untracked writes occur (never poisoning sibling or future pure proc-macros). Impure status propagates transitively through re-exporting library sidecars (`.forge-ids/<artifact>.impure-macro`). Compilation units that load an impure proc-macro directly or transitively bypass both shared-store reads and writes so `rustc` always re-runs cleanly, while pure proc-macros (including read-only manifest readers and macros that spawn read-only subprocesses, even under forwarded third-party `cargo-*` plugins), the impure proc-macro crate itself, and all unrelated dependencies continue hitting the shared store normally.

On Unix, when a reflink clone fails with `EXDEV` because the store and `target/` are on different filesystems, Forge falls back to copying and emits a once-per-build note pointing to `forge store config set --project <path>`. `forge doctor` and `forge store status` also check for a cross-filesystem mismatch.

On Unix without `ccache` on `PATH` (or with `FORGE_NATIVE_CACHE=1`), Forge caches C/C++ and assembly objects from build scripts in `$FORGE_HOME/native-cache`. For cached `-c` compiles (when the compiler supports `-ffile-prefix-map` and no prefix-map or coverage/profile flag is passed), Forge passes `-ffile-prefix-map=<target_dir>/=/forge-target/` so generated files under `target/` are shared across worktrees; workspace C/C++ files keep their real paths, and pass-through compiles (links, sanitizers, coverage/profiling) run unchanged. To debug generated files under `target/`, map `/forge-target` back to `<target_dir>` in your debugger (for example `settings set target.source-map /forge-target <target_dir>` in `lldb` or `set substitute-path /forge-target <target_dir>` in `gdb`).

### Caching the store between CI runs

CI runners start empty, so a cold build gets no store hits. Keeping the store between runs with [`actions/cache`](https://github.com/actions/cache) is what lets CI reuse compiled units. Cache the store root, not `target/`: the store already deduplicates every output, and a restored `target/` would be much larger and staler.

The `[store.s3]` remote cache (see `forge store` above) also shares compiled units between runners, but it uploads only non-link units (`rlib`, `lib`, `rmeta`). `actions/cache` needs no bucket and preserves the whole local store, including final links such as binaries and test harnesses; the two compose.

Cache what `forge store path` prints: `$FORGE_HOME/store` by default (`~/.forge/store`), or the `FORGE_STORE` / `[store] path` override. Do not cache all of `$FORGE_HOME`: the plugins, toolchain markers and `config.toml` beside the store are toolchain-specific and cheap to reinstall.

```yaml
env:
  FORGE_VERSION: v0.2.0 # the release install.sh installs; also part of the cache key

steps:
  # After forge is installed, before the build. Every run restores.
  - name: Restore the Forge store
    id: forge-store
    uses: actions/cache/restore@v4
    with:
      path: ~/.forge/store # the output of `forge store path`; adjust if FORGE_HOME/FORGE_STORE is set
      key: forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('Cargo.lock', 'rust-toolchain.toml') }}-${{ github.run_id }}-${{ github.run_attempt }}
      restore-keys: |
        forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('Cargo.lock', 'rust-toolchain.toml') }}-
        forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-

  # ... build and test ...

  # Only trusted runs save: pushes to the default branch, never pull requests.
  - name: Trim the Forge store
    if: github.ref == 'refs/heads/main'
    run: forge store gc --max-size 2G
  - name: Save the Forge store
    if: github.ref == 'refs/heads/main'
    uses: actions/cache/save@v4
    with:
      path: ~/.forge/store
      key: ${{ steps.forge-store.outputs.cache-primary-key }}
```

Restore and save are separate steps on purpose. A single `actions/cache` step saves from every run that uses it, pull requests included, and a later run would then restore a store that untrusted code wrote. `actions/cache/restore` runs everywhere, and `actions/cache/save` only behind `if: github.ref == 'refs/heads/main'` (use your default branch), as this repository's own CI does. Pull requests still read `main`'s store; they just never write one.

- **`FORGE_VERSION`** starts a new lineage when you upgrade Forge, as the toolchain does: a store written by another release can hold units the new one never reuses, which would only take space. Pin the release in `FORGE_VERSION` (which `install.sh` reads) rather than `latest`, or the key cannot tell releases apart.
- **OS and architecture** are in the key because cache archives are not shared across operating systems by default (`enableCrossOsArchive` is off) and a store's units are for one host and target; restoring another OS's store would only waste space.
- **`hashFiles`** starts a new lineage when `Cargo.lock` or the pinned toolchain changes, instead of evicting the entries the new build needs; the second `restore-key` still falls back to the older cache.
- **`github.run_id` and `github.run_attempt`** because a cache entry is immutable: once a key is saved, later runs can only read it, so without a per-run suffix the store would freeze at its first save. A re-run keeps `run_id` but has a new `run_attempt`. Each saving run stores a new snapshot, and GitHub evicts the least recently used one when the repository limit is reached (10 GB by default).

A restored entry is always consistent: blobs are named by the BLAKE3 digest of their content and manifests record the digest and size of every output, so a stale or partial cache is either reused exactly or ignored (see [Security](security.md#store-integrity)). BLAKE3 detects corruption, not forgery: manifests are unsigned and trust relies on the store being private, so save the store only from trusted runs, as the example does, and never from `pull_request_target` or jobs that run untrusted pull-request code. Consistency is what makes `restore-keys` and an older cache usable. Caches are scoped to a branch, and a run can also restore the default branch's entries, so every pull request starts from `main`'s latest store.

`forge store gc` drops units unused for 30 days (or `--older-than DAYS`), or above `--max-size` the least recently used final links (binaries, test harnesses) first and then the other units in least-recently-used order, then unreferenced files; it also prunes the C/C++ object cache, empties the quarantine by age and reclaims legacy `v1/` entries. Run it right before the save step, which is the state that is uploaded; both steps run only for a successful job, as neither condition uses `always()`. Leave `[store] max_size` unset in these jobs: a build above it starts a background collection that can race with the cache save; the explicit `forge store gc --max-size` is deterministic. Choose `--max-size` below the repository limit divided by the number of saved lineages (or keep the 30-day default), and never use `--all` in CI (it also clears `v2/stats.log`).

Keep the store on the same filesystem as `target/`: across filesystems Forge copies instead of cloning (the `EXDEV` note above). On Linux and macOS hosted runners the default `~/.forge/store` and the workspace share one filesystem; on Windows hosted runners the workspace is on `D:` while the home directory is on `C:`, and NTFS does not support reflinks, so Forge copies there. Windows support is experimental: Windows jobs also need `FORGE_EXPERIMENTAL_WINDOWS=1` (see [Cross-compilation](cross-compilation.md)). The C/C++ object cache (`$FORGE_HOME/native-cache`) is separate from the store; cache it too only if build scripts compile C/C++, and `forge store gc` prunes it as well.

## `forge worktree seed`

```sh
git worktree add ../feature && cd ../feature
forge worktree seed               # or: forge worktree seed ../other-checkout
forge build
```

Run in a git worktree that has no target directory yet. It clones the dependencies that another checkout has already built (default: the main worktree), so the first build in the new worktree skips their build scripts. Files are copy-on-write clones on APFS and on Linux filesystems with reflinks, and copies elsewhere. Only registry and git dependencies bring Cargo fingerprints. Cargo checks workspace crates and path dependencies in the new checkout. `--force` replaces an existing target directory. Unix only.

If the source build stored portable incremental sessions, seeding also works for a workspace with no external dependencies. The seed contains small references to the shared store. An unchanged crate can hit the store and defer loading its session until the first edit. A crate edited before the first build can start from its snapshot, in a private incremental directory. Set `FORGE_VERBOSE=1` on the build to see `incr-pack` restores. Missing or incompatible snapshots leave the build cold.

If rustc crashes on a restored session, Forge removes it from this checkout and says so. By default the build goes on, in the same Cargo run: LLVM compiles that crate in that build only, or rustc runs once more on it without the session. The second is for host code, for crates LLVM compiles anyway, and for executables, `cdylib`s and other linked crates in a release build, where LLVM cannot take over halfway. For the build that restores a session, dependent crates wait until rustc finishes successfully before using its metadata.

With `--llvm`, the crash fails the build. With `--no-llvm-fallback`, the same rule applies with one exception. If the crate loads a proc macro compiled by Forge and rustc crashes before macro expansion finishes, Forge can retry once without the session, using the same backend. The build continues if that succeeds.

After a failed build, the next build compiles the crate without the removed session. If, before that next build, the crate's sources go back to what the store has, the hit brings the session back, and the edit after it can crash once more. If Forge cannot remove the session, for example from a read-only directory, a build that fails says so, and the next one can crash on it again.

A snapshot only serves a crate whose own sources changed. Its key covers everything else, including the contents of the crates it depends on. If `app` uses `mid` and `mid` uses `a`, an edit in `a` before the first build lets `a` start from its snapshot. The rebuilt `a` normally has other contents, even for a change in one function body, so `mid` and `app` compile cold in that build. Later edits in a checkout use that checkout's own sessions. They stay there: another worktree starts from the sessions of the last portable build, not from the latest edits.

## `forge cache doctor`

On Linux and macOS, inspect the current Cargo workspace or pass one or more
workspace roots. Use the same roots for the preview and the cleanup.

```sh
forge cache doctor
forge cache doctor --workspace demo --workspace next --max-size 8G --workspace-max-size 5G
forge cache doctor --workspace demo --workspace next --max-size 8G --workspace-max-size 5G --apply
```

The report separates local `target/[<triple>/]<profile>/incremental` trees
from the shared stores selected by Forge's usual project and environment
settings. It also lists Git worktrees marked prunable. A worktree record
never authorizes scanning or deleting its contents. The doctor asks Cargo
which workspace a directory belongs to, so in an excluded package it inspects
that package and not the workspace around it. When Cargo cannot tell, for
example for a package that its workspace neither lists nor excludes, the
doctor stops. It also stops when it finds no installed toolchain to ask, or
when `FORGE_CARGO` or `FORGE_RUSTC` does not work. It never installs one, nor
missing components or targets, whatever the version of rustup. Use real
workspace roots without symlinks or `..`. A member
crate is rejected as an explicit root. The doctor resolves links to report-only stores, but refuses configured
Cargo target or build directories, linked targets and uncertain configuration.
Other `forge cache` commands still go to Cargo plugins.

**Reading the numbers.** Logical bytes come from file lengths. Hard links
count once across the report, with shared stores counted first. Allocated
bytes estimate physical use from filesystem block counts. Copy-on-write
clones can share blocks and snapshots can retain them. Available space is
the filesystem's current headroom and can repeat across rows on the same
volume. The removal estimate excludes blocks with other hard links. For
example, removing a session's `metadata.rmeta` leaves the linked crate
output intact, and so does removing an object that rustc keeps. If both links
of the metadata appear in the measured trees, the session
stays protected to avoid claiming the same bytes twice. A busy profile
is measured on a best-effort basis. Vanished entries, symbolic links and
special files can be skipped.

**Choosing a budget.** Both limits are off by default and apply only to this
invocation. Sizes use bytes or decimal K, M and G. A zero limit selects all
eligible sessions. The doctor first plans enough removals for each workspace
to meet `--workspace-max-size`, then applies `--max-size` across the selected
workspaces. Each pass takes the least recently used sessions first, using
the latest session modification or file access/modification time. The
doctor ignores access times on `metadata.rmeta` because verification reads
that file. Access times can be approximate or disabled. The
default is a dry run. Every value can follow a space or an equals sign
(`--max-size=8G`, `--workspace=demo`). Only `--apply` with a limit can delete
anything. It exits unsuccessfully when protected data keeps usage above a
limit. Doctors that run at the same time on one workspace take turns. One
that has waited for 30 seconds goes on, and can report the other's locks as
a busy profile. Before `--apply` reports an unmet budget it measures again,
so data that something else removed in the meantime does not count.

**Session ownership.** Forge records an extended attribute when installing
a fresh or restored session. On a warm edit, the matching Forge backend
reports the directory identity while rustc holds its working lock. After
successful compilation the wrapper verifies that identity on the finalized
session. Check-only compilations skip code generation. For those, the wrapper
requires a new session linked to the newly emitted metadata for that unit.

The doctor rechecks the receipt, Cargo profile locks and rustc session lock
before removing individual files. It leaves lock files in place. Only two
kinds of files can have other hard links. `metadata.rmeta` can have one. An
object can have those that rustc keeps next to the crate's outputs, as it does
on macOS for debuggers (`split-debuginfo = "unpacked"`). The doctor must find
every one of them there, and leaves them in place. Sessions without proof stay
protected, and can keep a budget unmet. The report groups them by reason, with
one example each:

- Old unmarked sessions, direct rustc builds, check-only binaries without
  linked metadata, and filesystems without extended attribute support.
- Sessions of an excluded package. The doctor reports them, but builds do not
  mark them yet.
- The unfinished `-working` session that a failed compile leaves behind. rustc
  removes it after a later successful compile of the same crate, once it is
  10 seconds old. Until then it does not protect the crate's other sessions,
  provided its rustc lock is free. A lock that is held or missing protects them
  all.
- Most sessions after warm builds with Rust 1.99. It keeps the previous
  session and links its files into the next one, so neither is the only owner.
  Removing one of them would also invalidate the other's record. Rust 1.100
  and later do not link sessions.

No build automatically enforces these limits. Use
[`forge store gc`](#forge-store) for the separate shared store.

## `forge du`

```sh
forge du [DIR]
```

Shows the real disk use of a target directory. Plain `du` counts every clone as a full copy. On macOS, `forge du` asks APFS how many bytes each file owns exclusively; on Linux, it uses FIEMAP to distinguish shared extents from private ones. On Unix filesystems that cannot report shared blocks, it says so and counts their allocated blocks as exclusive.

## `forge install`

`forge install --path DIR` runs `forge build --release` and copies the binaries into `<root>/bin`. It reuses the project's lockfile, target directory and store, so installing a project that is already built compiles nothing. `.crates.toml` and `.crates2.json` are written exactly as Cargo writes them, so `cargo install --list` and `cargo uninstall` keep working.

When the package and caller discover different Cargo configuration files, or when using `-C DIR`, Forge delegates a plain path install to Cargo to preserve the package's settings and caller-relative paths. If the workspace has a `Cargo.lock`, Forge adds `--locked` to keep the pinned versions.

Any other form (`forge install <crate>`, `--git`, ...) is Cargo's own `install`, run with the Forge backend and the store. `FORGE_CARGO_INSTALL=1` forces that path.

## `forge setup`

```sh
forge setup                    # the plugin it finds, or else this release's backend from GitHub
forge setup --backend PATH...  # these plugins (never downloads)
forge setup --download         # this release's backend from GitHub, even if a plugin is installed
forge setup --version v0.2.0   # that release's backend (`nightly` for the latest nightly)
forge setup --no-download      # never download (also --offline, or FORGE_OFFLINE=1)
```

Installs one or more plugins and the `forge` binary under `~/.forge` (or `FORGE_HOME`) and records the rustc toolchain each plugin was built for. Additional plugins for other toolchains are stored under `~/.forge/backend/<toolchain>/`. It refuses to install a plugin that other users could replace, unless `FORGE_ALLOW_UNTRUSTED_BACKEND=1` is set.

Without `--backend`, it installs the plugin built next to `forge`, the ones in its release's `backend/` directory, or the ones already in `~/.forge`. When there is none, as after a tool manager (`mise`, `ubi`, ...) installed the `forge` binary alone, it downloads the backend of the release `forge` was built from (`forge --forge-version`). That is the archive `install.sh` downloads, `forge-<tag>-<target>.tar.gz`. Before downloading the archive, `forge setup` checks the release's OpenSSH signature of `SHA256SUMS.txt` (`SHA256SUMS.txt.sig`, made with the key in [`keys/allowed_signers`](../keys/allowed_signers), see [SECURITY.md](../SECURITY.md)), then checks the archive against the SHA-256 that file lists. It refuses a release without a good signature. Nightly releases are unsigned, so only their SHA-256 is checked, and a nightly `forge` only takes the backend of the nightly built from its own commit. If the rustc toolchain of the primary plugin is missing, `forge setup` installs it with rustup, as `install.sh` does. The archive is unpacked in a private directory of `FORGE_HOME` that is removed afterwards. Only its plugins and `manifest.json` are installed, never its `forge`. A build from source (the `dev` channel) has no release to match: build the plugin, or name a release with `--version`. `FORGE_REPO` (default `0xtlt/forge`) points at another repository.

## `forge doctor`

Checks the installation and prints one `pass`, `warn` or `FAIL` line per check, with the fix below it. It checks: `forge` on `PATH`, the toolchain a build here would use (and the project's `rust-toolchain.toml`), the plugin and whether it matches that rustc, the C/C++ object cache (`ccache` or the built-in one), the linker on Linux, the store, and on Windows `FORGE_EXPERIMENTAL_WINDOWS=1`. Exits 1 when a check fails. Warnings do not count.

## `forge self-update`

```sh
forge self-update                    # the latest stable release
forge self-update --version v0.1.0   # that release (`0.1.0` works too)
forge self-update --nightly          # latest nightly pre-release from `main`
forge self-update --check            # installed vs available version; changes nothing
forge self-update --force            # reinstall even if that version is installed
forge --version                      # Forge's version, then the version of the cargo it wraps
forge --forge-version                # Forge's version, commit, release channel, pinned toolchain and host
```

Downloads `forge-<tag>-<target>.tar.gz` and `SHA256SUMS.txt` from the GitHub release with `curl`, refuses the archive unless its SHA-256 matches, unpacks it with `tar` inside `FORGE_HOME` (default `~/.forge`), runs the new `forge setup` in the staging directory, then installs the binary, bundled plugins and their generated toolchain markers by atomic renames. A setup failure leaves the installed files in place. If a rename fails, Forge restores the earlier files and reports where any backups that could not be restored were kept. A build running at that moment sees the old file or the new one, never half of one. Upgrading from `v0.1.2` installs the new `forge` binary and the primary `1.101.0` stable plugin in the first pass (`v0.1.2` only installs the top-level plugin before deleting its staging directory); run `forge self-update --force` (or `install.sh`) once afterward if you also want the additional bundled plugins (`1.100.1`, `1.99.1` and `nightly-2026-11-13`). From `v0.1.3` onward, `forge self-update` installs all bundled plugins in a single pass. Prebuilt releases exist for `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu` (glibc) and, experimentally, `x86_64-pc-windows-msvc`. On Windows a running `forge.exe` or loaded backend cannot be overwritten, so the old files are renamed into `forge-update-backup-*` first; a backup directory that is still in use is removed by a later update after a day. `FORGE_REPO` (default `0xtlt/forge`) points at another repository.

`--nightly` selects the newest published `nightly-YYYY-MM-DD` prerelease. Same-day builds can add a suffix such as `-a1b2c3d4`. Publication time breaks ties. If there are no dated nightlies, Forge uses the legacy `nightly` prerelease. Pin a specific build with `--version nightly-YYYY-MM-DD` or its full suffixed tag. The installers follow the same rules. Scheduled builds are paused. Manual runs skip unchanged `main` unless forced.

The stable channel compares release tags, the nightly channel compares the commit in the release's `manifest.json`. A build from source reports the `dev` channel, so `forge self-update` always replaces it. When `FORGE_OFFLINE=1` is set, `forge self-update` exits with an error without making any network requests.

## Profile-guided optimization (PGO)

Forge has its own PGO: it needs neither `cargo-pgo` nor `llvm-profdata`. Build with counters, run the program on typical work, then build again with the profile:

```sh
FORGE_PGO_GEN="$PWD/pgo" forge build --release   # 1. a program with counters
./target/release/app typical-input               # 2. writes pgo/*.fprof when it exits
FORGE_PGO_USE="$PWD/pgo" forge build --release   # 3. the optimized program
```

- **What it optimizes:** the order of functions (hot ones next to each other, those that never ran in a cold section), hot/cold splitting (parts of a hot function that never ran move out of it), and inlining (more at hot calls, less at cold ones).
- **Only the program is instrumented.** Proc-macros, build scripts and the libraries only they use get no counters and no profile: they run on the build machine, during the build. `forge build` writes no `.fprof` file, and a build with PGO takes these crates from the store like any other build. The toolchain's std is not compiled by Forge, so most of it has no counters either (see `FORGE_BUILD_STD`).
- **Use an absolute path for `FORGE_PGO_GEN`.** It is stored in the program, which resolves a relative one from the directory it runs in. To write somewhere else without building again, run the program with `FORGE_PGO_GEN_OUT=<dir>`. The program creates the directory, but not its parents.
- **Profiles add up.** Each run writes new files, and `FORGE_PGO_USE` merges all those of the directory. Delete the old ones before you train again. A program that is killed, aborts or calls `_exit` writes none.
- **Threads:** counters are not atomic by default, so a few counts can be lost when threads run the same code. Set `FORGE_PGO_ATOMIC=1` with `FORGE_PGO_GEN` for exact counts.
- **A new profile rebuilds the program,** even at the same path: its contents are part of the store key. A function that changed since the profile was written is compiled without it.
- **Settings Forge cannot use stop the build:** both variables set, a `FORGE_PGO_GEN` that is a file, or a `FORGE_PGO_USE` that cannot be read.
- **Not for WebAssembly:** a `wasm32-*` program gets no counters.

With `forge run`, `forge test` or `forge bench`, Cargo runs the program or its tests, which write their profile. A build script of the same build can write one too, for a library it shares with the program. Prefer `forge build`, then run the program.

## IR tools

These tools work on Forge IR text files (`.fir`), like LLVM's `llc` and `opt`.

```sh
forge compile in.fir [-o out.o] [-O0..-O3] [--verify] [--target TRIPLE] [-j N]
forge disasm  in.fir [-O..] [--verify] [--target TRIPLE] [-j N]   # compile, then print llvm-objdump output
forge opt     in.fir [-O..]            # print the optimized IR
forge bench   in.fir [-O..] [--target TRIPLE] [-j N] [-n ITERS]   # time the optimizer and code generator
forge gen     out.fir [N] [--big]              # synthetic benchmark module
```

`forge compile` writes `in.o` without `-o`. The output `-` (`-o -`, `forge gen - N`) is stdout; `./-` is a file named `-`.

Each tool takes only the options listed for it. Another option, or one more argument (`forge compile in.fir out.o`), is a usage error (exit 2) that writes nothing.

Without `--big`, `forge gen` writes `N` functions. With `--big`, it instead writes one function containing `N` diamond segments. `N` defaults to `1000` in both modes.

`forge bench x.fir` benchmarks the code generator. `forge bench` without a `.fir` file is `cargo bench`. To dump a crate's IR from rustc, set `FORGE_DUMP_IR=1` (see [Architecture](architecture.md#debug-knobs)).

## Environment variables

### Turbo mode (`FORGE_TURBO=true`)

`FORGE_TURBO=true` (also `1`, `yes`, or `on`, case-insensitive; `0`, `false`, `no`, `off`, or unset disables it) enables these opt-in preview speedups at once (`FORGE_DEV_DYLIB=1` stays a separate, explicit opt-in):

- `FORGE_FAST_NOOP=1`: direct no-op build seal for `forge build` and `forge check`
- `FORGE_CGU_CACHE=1`: per-CGU function opt/codegen cache for `O1+` builds
- `FORGE_LINKER=auto`: fast linker selection with automatic fallback

Individual flags always override `FORGE_TURBO`. For example, `FORGE_TURBO=true FORGE_FAST_NOOP=0` keeps the no-op seal off while keeping `FORGE_CGU_CACHE=1` and `FORGE_LINKER=auto`, and `FORGE_TURBO=true FORGE_CGU_CACHE=verify` runs byte-parity verification on cached CGUs. For linker selection, an explicit `[build] linker` in `$FORGE_HOME/config.toml` also takes precedence over `FORGE_TURBO` (`FORGE_LINKER` > `FORGE_NO_LLD=1` > `[build] linker` > `FORGE_TURBO` (`auto`) > host default).

`FORGE_TURBO` is excluded from store keys and Cargo compilation-config digests (and stripped from child `cargo` / `rustc` environments), so toggling it does not split unrelated store entries. Run `forge doctor` with `FORGE_TURBO=true` to inspect the active flags and overrides. These preview features are being hardened for default-on promotion in a future release.

| Variable | Effect |
|---|---|
| `FORGE_HOME` | Forge's directory (default `~/.forge`) |
| `FORGE_STORE` | Store location (overrides `$FORGE_HOME/config.toml`; default `$FORGE_HOME/store`) |
| `FORGE_BACKEND` | Path to a plugin file (`librustc_codegen_forge.dylib`, `librustc_codegen_forge.so`, `rustc_codegen_forge.dll`) or a backend directory containing it (directly or under `<toolchain>/`) |
| `FORGE_CARGO`, `FORGE_RUSTC` | Use this `cargo` / `rustc` |
| `FORGE_OFFLINE=1` | Disable Forge's own network access (`self-update`, `audit`/`outdated` fetches) and default `CARGO_NET_OFFLINE=true` (does not sandbox build scripts or proc-macros) |
| `FORGE_POWER` | `auto`, `eco` or `max` |
| `FORGE_JOBS` | Cargo's `-j` |
| `FORGE_THREADS` | rustc `-Zthreads` for every unit (on a stable toolchain, every unit the Forge backend compiles; `1` turns the parallel frontend off) |
| `FORGE_CODEGEN_THREADS` | Most threads one rustc's optimizer and code generator use |
| `FORGE_SCHEDULER=0` | Do not share the CPU budget with other builds on the machine |
| `FORGE_SCHEDULER_MEM=0` | Disable memory-aware concurrency gating (fewer rustc at once while memory is low; a build that it held back ends with a note) and per-crate RSS weight tracking |
| `FORGE_MAX_MEMORY` | Override the scheduler's memory budget across concurrent builds (e.g. `8G`, `4096M`, `1.5GiB`) |
| `FORGE_SINGLE_FLIGHT=0` | Disable cross-worktree single-flight deduplication of concurrent identical compiles |
| `FORGE_NO_JOBSERVER_THREADS=1` | One backend thread per rustc under a pipe or Windows named-semaphore jobserver |
| `FORGE_HOST_MACROS=0` | Same as `--no-host-macros` (also `false`, `no`, `off`); any other non-empty value is `--host-macros`. A command-line flag wins |
| `FORGE_NO_LLVM_FALLBACK=1` | Same as `--no-llvm-fallback` |
| `FORGE_BUILD_STD=1` | `build` and `run`: compile std with Forge too (`-Zbuild-std`; `std,panic_abort` on `wasm32-*`), stored once per toolchain and flags. Requires a **nightly** toolchain with the `rust-src` component. On a stable toolchain, or without `rust-src`, it is skipped with a note and the program links the toolchain's std |
| `FORGE_LTO` | `0` off (keeps `lto = "off"`), `local` per-crate CGU merge without whole-program LTO (overrides `lto = "off"` to `false` under Forge while leaving plain `cargo` / `--llvm` on `lto = "off"`), `1` on anywhere, `auto` (default for release executables). `local`, `1`, and `auto` override a profile's `lto = "off"`. See [Architecture](architecture.md#whole-program-lto) |
| `FORGE_PGO_GEN=<dir>` | Build a program that counts what it runs and writes `.fprof` profiles into `<dir>` when it exits. See [Profile-guided optimization](#profile-guided-optimization-pgo) |
| `FORGE_PGO_ATOMIC=1` | With `FORGE_PGO_GEN`: atomic counters, exact for a multi-threaded program, and slower |
| `FORGE_PGO_GEN_OUT=<dir>` | Read by the instrumented program when it runs: write the profiles there instead of in the `FORGE_PGO_GEN` directory. Not part of any key |
| `FORGE_PGO_USE=<file\|dir>` | Optimize the program with a `.fprof` file, or with every `.fprof` file under a directory, merged. Cannot be set together with `FORGE_PGO_GEN` |
| `FORGE_NATIVE_CACHE` | `0`: do not cache C/C++ objects. `1`: use the built-in cache even when `ccache` is installed |
| `FORGE_STORE_VERIFY=1` | Quarantine and report store entries that fail verification during builds |
| `FORGE_STORE_LINK_MODE` | `auto` (default), `hardlink`, or `copy`. On Unix filesystems without reflinks (such as Linux `ext4`), `auto` falls back for non-root users to read-only `0444` hardlinks for `.rlib` archives and `.forge-lto` sidecars (safe with plain `cargo` and `rust-analyzer`, while build scripts, proc-macros, binaries, and `.rmeta` stay writable copies). Explicit `FORGE_STORE_LINK_MODE=hardlink` additionally opts into `0555` hardlinks for build-script executables (`build_script_*`) and proc-macro shared libraries (`.so`/`.dylib`) on initial ingest and fresh-profile restores whose dependencies are no newer than the cached blob (intended for pure-`forge` worktrees/CI; falls back to `0755` copies when a transitive dependency ran a `build.rs` in the current worktree or during incremental/partial rebuilds; final user binaries, test binaries, `cdylib`/`dylib`, and `.rmeta` files are always copied). Switching back from `hardlink` to `auto` leaves existing `0555` links in the worktree, so plain `cargo` may still hit permission errors on them until `forge` recompiles those outputs or `cargo clean` is run |
| `FORGE_STORE_S3_*` | Configure or override the S3-compatible remote L2 build cache (`BUCKET`, `REGION`, `ENDPOINT`, `PREFIX`, `PATH_STYLE`, `READ_ONLY`, `ALLOW_HTTP`, `TIMEOUT_SECS`, `ACCESS_KEY_ID`, `SECRET_ACCESS_KEY`, `SESSION_TOKEN`); excluded from cache keys and stripped from child `rustc` / `rustdoc` environments |
| `FORGE_STORE_INCREMENTAL` | Outside CI, portable zstd incremental session caching (`v2/incr/` and `v2/incr-packs/`, bounded by `store.incr_max_size` = 384 MiB default) is ON by default for eligible workspace crates on nightly or Forge plugin builds, and OFF by default in CI. `0`/`false`/`no`/`off` disables both local warming and session pack caching everywhere; `1`/`true`/`yes`/`on` enables it even in CI (unless `incr_max_size` is `0`). Forge automatically selects a solid pack or shared 1 MiB blocks based on session size, likely reuse and hard-link support. The raw limits are 256 MiB for solid packs and 1 GiB for blocks. Both share the same compressed budget. Registry dependencies never enter `v2/incr/` or `v2/incr-packs/`. A `CARGO_TARGET_DIR` outside the workspace is fine, on Unix and Windows (MSVC targets). Sessions that name the checkout or the target directory stay local, as do those of crates with a build script and, for MSVC with LLVM, of crates with debug info; `FORGE_VERBOSE=1` and `forge timings` say which crates and why. While warming is active, warm edits keep workspace debug paths relative to `.` (resolving zero-config from the workspace root in LLDB, GDB, CodeLLDB, and `dsymutil`; set `FORGE_STORE_INCREMENTAL=0` to revert to unmapped absolute paths). Respects `RUSTC_BOOTSTRAP=-1`; never enables `RUSTC_BOOTSTRAP=1` on stable `--llvm`. |
| `FORGE_STORE_INCR_MAX_SIZE` | Override `[store] incr_max_size` LRU budget for `v2/incr-packs/` (e.g. `512M`, `1G`, or `0` to disable pack caching; default 384 MiB). Excluded from cache keys |
| `FORGE_ALLOW_UNTRUSTED_BACKEND=1` | Load a plugin that other users could have replaced (with a warning) |
| `FORGE_EXPERIMENTAL_WINDOWS=1` | Enable the x64 Windows targets and hosts |
| `FORGE_RELOCATE_WORKSPACE=0` | Keep workspace crates tied to their checkout (no sharing across worktrees) |
| `FORGE_TURBO` | Meta-flag (`1`/`true`/`yes`/`on` to enable; `0`/`false`/`no`/`off` or unset to disable) enabling `FORGE_FAST_NOOP=1`, `FORGE_CGU_CACHE=1`, and `FORGE_LINKER=auto` unless individually overridden. Excluded from store keys and stripped before Cargo/`rustc` |
| `FORGE_FAST_NOOP` | Direct no-op build seal (`1` / `true` / `yes` / `on` / `enforce`, `shadow`, or `0`). When enabled, skips spawning Cargo on provably clean `build`/`check` no-ops after two consecutive settled no-ops verify identical file identities; `shadow` verifies the seal while still running Cargo and logs any disagreement to `$FORGE_HOME/noop-shadow.log` (surfaced by `forge doctor`). Excluded from store keys and stripped before Cargo |
| `FORGE_CGU_CACHE` | Per-CGU function opt/codegen cache for `O1+` builds (`1` / `true` / `yes` / `on`, `verify`, or `0`). Reuses unchanged function bodies across incremental edits within a CGU; `verify` compiles fresh alongside the cache and fails on any byte mismatch, checking only the units this build actually compiles (not store hits or units Cargo considers fresh). Under `verify`, a whole program (`FORGE_LTO`) is compiled again instead of taken from the backend's object cache, and the cached object is replaced only once it matches; a mismatch removes the function snapshots and the cached object. Excluded from store keys |
| `FORGE_LINKER` | Linker mode (`auto`, `wild`, `mold`, `lld`, or `system`; also configurable as `[build] linker = "..."` in `$FORGE_HOME/config.toml`). Precedence: `FORGE_LINKER` > `FORGE_NO_LLD=1` (acts as `system`) > `[build] linker` > `FORGE_TURBO` (`auto`) > host default. On Linux GNU hosts, default is bundled `rust-lld`, `auto` tries `wild` then `mold` then `rust-lld`, explicit `wild`/`mold` warn and fall back to `rust-lld` if missing, and link failures with `wild`/`mold` automatically retry once with `rust-lld` (recording a bounded fallback marker under `$FORGE_HOME/cache/`). On Windows MSVC hosts, default and `auto` stay on `link.exe`, while `FORGE_LINKER=lld` opts into bundled `rust-lld` (`lld-link` flavor) with automatic one-shot fallback to `link.exe` on link failure. `system` disables Forge's linker injection, including `rust-lld` for build scripts and proc-macros on Windows MSVC hosts (see `FORGE_HOST_LINKER`). Except for these build tools, skipped whenever an explicit linker (`-Clinker`, `-Clinker-flavor`, `-fuse-ld=`, `-B`, `--ld-path`, `-Zgcc-ld`, `-Clink-self-contained=-linker`) is configured |
| `FORGE_HOST_LINKER=keep` | Windows MSVC hosts: link build scripts and proc-macros with the configured linker. By default, when that linker is not `link.exe`, `lld-link` or `rust-lld` (e.g. `linker = "radlink.exe"`), Forge links only these build tools with the bundled `rust-lld`, whose output the store can share between target directories. Programs, libraries and tests always keep the configured linker. If `rust-lld` fails, the link is retried once with the configured linker, which later builds then use directly for 7 days. `FORGE_LINKER=system`, `FORGE_NO_LLD=1` and `[build] linker = "system"` also keep the configured linker, as does a build without the store (`--no-store`). Only the store keys of these build tools depend on it |
| `FORGE_DEV_DYLIB=1` | Opt-in automatic dev dylib on native Linux GNU and macOS for dev (`opt-level` 0/1, `panic=unwind`, no LTO/`crt-static`/`-Zbuild-std`) `bin` and `--test` links: bundles transitive third-party registry/git dependencies (excluding workspace crates, `[patch]`/local path dependencies, and link-section registry crates such as `linkme`, `inventory`, `ctor`, `dtor`, `typetag`, and `distributed_slice`) into a cached `libforge_devdeps-<hash>.{so,dylib}` shared across parallel test binaries and worktrees. Automatically falls back to a normal static link on dylib build or link failure with a bounded 7-day negative cache under `$FORGE_HOME/cache/`. Off by default |
| `FORGE_NO_LLD=1` | Backward-compatible alias for `FORGE_LINKER=system` on native Linux GNU hosts (overridden when `FORGE_LINKER` is explicitly set): do not default native Linux GNU links to rustup's bundled `rust-lld` (on `x86_64-unknown-linux-gnu` with Rust 1.90+, also passes `-Clinker-features=-lld` to disable `rustc`'s own default; `-Clinker-features=-lld` is unstable on other Linux GNU targets). GCC <= 8 (e.g. RHEL/Rocky/Alma 8) does not accept `-fuse-ld=lld`, so users there should set `FORGE_NO_LLD=1` or `FORGE_LINKER=system`. On Windows MSVC hosts, it also acts as `FORGE_LINKER=system` (see `FORGE_HOST_LINKER`) |
| `FORGE_NO_PROBE_CACHE=1` | Send Cargo's `rustc -vV` / `--print=cfg` probes to rustc every time instead of `$FORGE_HOME/cache` |
| `FORGE_VERBOSE=1` | One line per rustc invocation: store hit or miss, and why a unit was not stored; one `incr-pack` line per workspace crate whose incremental session was stored, restored or skipped, and why |
| `FORGE_KEY_TRACE=<dir>` | Write what went into each store key |
| `FORGE_EXPLAIN_MISSES=1` | Same as `--explain-misses`: record key inputs and explain misses (off by default; not part of any key) |

Backend tuning and debug knobs are listed in [Architecture → Environment variables](architecture.md#environment-variables).
