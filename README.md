<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/header-dark.png">
    <img alt="Forge" src="assets/brand/header-light.png" width="420" height="120">
  </picture>
</p>

<h3 align="center">Drop-in Rust compiler &amp; build cache. Zero LLVM.</h3>

<p align="center">Type <code>forge</code> wherever you'd type <code>cargo</code>.</p>

<p align="center">
  <a href="https://forge.prismsdk.dev/"><img alt="Website: forge.prismsdk.dev" src="https://img.shields.io/badge/website-forge.prismsdk.dev-c2410c?style=for-the-badge&labelColor=1f2430"></a>
</p>

<p align="center">
  <a href="https://github.com/0xtlt/forge/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/0xtlt/forge?style=flat&label=release&labelColor=0d1117&color=c2410c"></a>&nbsp;
  <a href="#install"><img alt="Platforms: macOS arm64 · Linux x86-64 and arm64" src="https://img.shields.io/badge/macOS%20%C2%B7%20Linux-arm64%20%C2%B7%20x86--64-1f2430?style=flat&labelColor=0d1117"></a>&nbsp;
  <a href="#license"><img alt="License: MIT or Apache-2.0" src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-1f2430?style=flat&labelColor=0d1117"></a>
</p>

<p align="center">
  <a href="#install">Install</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#why-forge">Why Forge?</a> &nbsp;·&nbsp;
  <a href="#documentation">Docs</a>
</p>

Forge is a code generation backend for `rustc`, written in Rust, plus a `forge` CLI that wraps Cargo. Your `Cargo.toml`, `Cargo.lock` and workspaces stay as they are. `forge build --release` runs the real Cargo, compiles your code with Forge instead of LLVM, and shares every compiled crate through a content-addressed store in `~/.forge/store`.

## Install

Prebuilt for macOS on Apple Silicon and Linux (glibc) on x86-64 and arm64:

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
```

The script downloads the release archive and `SHA256SUMS.txt`, checks the archive's SHA-256 (it stops on a mismatch), unpacks `forge` and the prebuilt backends (`1.101.0`, `1.100.1` and `1.99.1` stable, plus `nightly-2026-11-13`) into `~/.forge`, installs Rust `1.101.0` with rustup, runs `forge setup`, and prints the `PATH` line to add.

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh -s -- --version v0.1.0   # a pinned release
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh -s -- --nightly          # latest nightly from main
```

`FORGE_VERSION` (`v0.1.0`, `latest`, `nightly`), `FORGE_HOME` (default `~/.forge`) and `FORGE_REPO` do the same from the environment. Later:

```sh
forge self-update            # the latest stable release
forge self-update --nightly  # or the nightly channel, or --version v0.1.1
forge self-update --check    # what is installed and what is available
forge --version              # Forge's version, then the version of the cargo it wraps
```

**Using Foundry's `forge` too?** `install.sh` (and `install.ps1`) installs an `rforge` alias alongside `forge` in `~/.forge/bin`, so `rforge build`, `rforge doctor`, and `rforge self-update` work out of the box without PATH conflicts. To avoid placing `forge` in `~/.forge/bin` at all, install under a custom name with `--bin-name` (or `FORGE_BIN_NAME`):

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh -s -- --bin-name rforge
```

On Windows PowerShell, pass `-BinName rforge` (or set `$env:FORGE_BIN_NAME = 'rforge'`). Later `rforge self-update` updates the installed binary name in place without creating `forge`.

### Tool managers (mise, ubi, ...)

A tool manager that installs a single binary from the GitHub release (for example `mise use ubi:0xtlt/forge`, or mise's `github:` backend) installs the `forge` CLI alone, without the codegen backend. Run `forge setup` once after installing it:

```sh
forge setup    # downloads this release's backend, checks its signature and SHA-256, installs it in ~/.forge
forge doctor
```

`forge setup` uses a plugin it finds first (next to `forge`, in the release's `backend/` directory, or already in `~/.forge`), and downloads one only when there is none. The download is the release archive `install.sh` uses, for the exact release `forge` was built from. Before installing anything, `forge setup` checks the release's OpenSSH signature of `SHA256SUMS.txt` against [`keys/allowed_signers`](keys/allowed_signers) and the archive's SHA-256, then installs the prebuilt backends into `~/.forge/backend` and Rust `1.101.0` with rustup if it is missing. It leaves the `forge` your tool manager installed in place (`~/.forge/bin` only gets a copy, which need not be on `PATH`). After the tool manager upgrades `forge`, run `forge setup --download` to replace the installed backend with the new release's. `--no-download` (or `FORGE_OFFLINE=1`) turns downloads off, and `--backend PATH` installs a plugin you built. To install `forge` and its backend in one step, use `install.sh` above.

### Windows

**Recommended (WSL2):** install the prebuilt Linux binary inside WSL2 from PowerShell:

```powershell
wsl -e sh -c "curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh"
```

**Native Windows x64 MSVC (experimental, prebuilt):** with rustup's default `x86_64-pc-windows-msvc` toolchain and the Visual Studio C++ build tools. From PowerShell:

```powershell
irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1 | iex
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1))) -Version v0.1.10   # or -Nightly for the latest nightly build
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
```

`install.ps1` does what `install.sh` does, with Windows' own `curl.exe` and `tar.exe`: it checks the archive's SHA-256, unpacks `forge.exe` and the prebuilt backends into `%USERPROFILE%\.forge`, installs Rust `1.101.0` with rustup, runs `forge setup`, and prints the `PATH` command. It replaces a `forge.exe` that is running by renaming it aside first. `forge self-update` on Windows is supported starting with the next release after `v0.1.10` (re-run `install.ps1` to upgrade `v0.1.10`), and `-Nightly` requires a nightly with a Windows archive.

**Native Windows x64 MSVC (experimental, from source):** with rustup's default `x86_64-pc-windows-msvc` toolchain and the Visual Studio C++ build tools, nothing else to install. From PowerShell:

```powershell
rustup toolchain install nightly-2026-11-13 --profile minimal --component rustc-dev,rust-src,llvm-tools
git clone https://github.com/0xtlt/forge.git; cd forge
cargo build --release -p rustc_codegen_forge -p forge-tool
.\target\release\forge.exe setup
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
forge doctor
```

Forge unwinds on MSVC with `__CxxFrameHandler3` funclets, as rustc+LLVM do: units built with `panic = "unwind"` (Cargo's default, and every test) go through Forge too. See [Engineering notes → Windows x64 MSVC](docs/engineering-notes.md#windows-x64-msvc).

**Native Windows x64 GNU (experimental, from source):** requires a MinGW-w64 GNU toolchain (`x86_64-pc-windows-gnu`). From PowerShell:

```powershell
$tc = 'nightly-2026-11-13-x86_64-pc-windows-gnu'
rustup toolchain install $tc --profile minimal --component rustc-dev,rust-src,llvm-tools
git clone https://github.com/0xtlt/forge.git; cd forge
$env:RUSTUP_TOOLCHAIN = $tc
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
cargo build --release -p rustc_codegen_forge -p forge-tool
.\scripts\windows\package-release.ps1 -Destination .\target\forge-dist
.\target\forge-dist\forge.exe setup
```

Keep `$env:FORGE_EXPERIMENTAL_WINDOWS = '1'` set when invoking `forge` on a Windows host (or cross-compiling to `windows-x64`). See [Engineering notes → Windows x64 GNU](docs/engineering-notes.md#windows-x64-gnu) for details.

### From source

`rust-toolchain.toml` pins `nightly-2026-11-13` for developing Forge itself. Prebuilt releases also ship plugins for stable Rust `1.101.0`, `1.100.1` and `1.99.1` (build any of them locally with `RUSTC_BOOTSTRAP=1 cargo +<version> build --release -p rustc_codegen_forge --target-dir target-stable` and register it with `forge setup --backend target-stable/release/librustc_codegen_forge.{dylib,so}`).

```sh
git clone https://github.com/0xtlt/forge.git && cd forge
cargo build --release -p rustc_codegen_forge -p forge-tool
target/release/forge setup     # installs the plugin and forge in ~/.forge, and says if PATH needs a change
forge doctor                   # one pass/warn/FAIL line per check, exits 1 if the install is broken
```

### Nix (Flakes)

Run Forge directly with flakes, install it into your profile, or add it as a flake input:

```sh
nix run github:0xtlt/forge -- --forge-version
nix run github:0xtlt/forge -- build --release
nix profile add github:0xtlt/forge       # or `nix profile install` on older Nix versions
```

In another project's `flake.nix`:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    forge.url = "github:0xtlt/forge";
  };

  outputs = { nixpkgs, forge, ... }: {
    devShells.x86_64-linux.default =
      let pkgs = import nixpkgs { system = "x86_64-linux"; overlays = [ forge.overlays.default ]; };
      in pkgs.mkShell { packages = [ pkgs.forge ]; };
  };
}
```

`packages.<system>.default` (and `pkgs.forge` from `overlays.default`) bundles `forge`, `librustc_codegen_forge`, and pins the bundled nightly toolchain from `rust-toolchain.toml` via `FORGE_CARGO`/`FORGE_RUSTC`/`FORGE_BACKEND`. Use `forge-unwrapped` if you want to select a custom toolchain or respect a project's `rust-toolchain.toml`.

The flake supports x86-64 Linux, ARM64 Linux, and Apple Silicon macOS. Update a profile installation with `nix profile upgrade forge`, or update the Forge input in your project's flake. The Nix build disables `forge self-update`.

## Quick start

In any Rust project:

```sh
forge build --release          # cargo build, with the Forge backend and the shared store
forge test --fast              # each test in its own process, in parallel
forge test --fast --minimal    # silent on success, diagnostics on failure
forge watch                    # re-runs `forge check` whenever a source file changes
```

Every other Cargo command works too (`forge run`, `forge clippy`, `forge doc`, `forge install`, ...). See the [CLI reference](docs/cli.md).

Profile-guided optimization is built in: build with `FORGE_PGO_GEN=<dir>`, run the program, then build again with `FORGE_PGO_USE=<dir>`. See [Profile-guided optimization](docs/cli.md#profile-guided-optimization-pgo).

### Turbo mode (`FORGE_TURBO=true`)

Set `FORGE_TURBO=true` (or `1`) to opt into Forge's preview speedups with one switch. These features are being hardened to become default-on in a future release, and any individual variable can still override `FORGE_TURBO` (for example, `FORGE_TURBO=true FORGE_FAST_NOOP=0`).

```sh
FORGE_TURBO=true forge build --release
```

| Flag | Values | What it enables |
|---|---|---|
| `FORGE_FAST_NOOP` | `1` \| `shadow` \| `0` | Direct no-op build seal: skips spawning Cargo when a build/check is provably clean (`shadow` runs Cargo and logs any disagreement) |
| `FORGE_CGU_CACHE` | `1` \| `verify` \| `0` | Per-CGU function opt/codegen cache at `O1+`: reuses unchanged function bodies on incremental edits (`verify` checks byte-for-byte parity) |
| `FORGE_LINKER` | `auto` \| `wild` \| `mold` \| `lld` \| `system` | Fast linker selection with automatic fallback (`auto` tries `wild`, then `mold`, then `rust-lld` on Linux GNU; explicit `FORGE_LINKER`, `FORGE_NO_LLD=1`, and `[build] linker` in `config.toml` take precedence over `FORGE_TURBO`) |

See [CLI reference -> Environment variables](docs/cli.md#environment-variables) for full precedence and troubleshooting details (`forge doctor` shows the active `turbo` state).

## Why Forge?

- **Native Rust backend, no libLLVM.** Forge lowers rustc's MIR to its own SSA IR, optimizes it, and emits AArch64, x86-64 and WebAssembly machine code directly. The plugin links 0 MB of `libLLVM`.
- **Shared copy-on-write store.** A crate compiled once is reused by every checkout that needs the same build, as a copy-on-write clone on macOS APFS, Linux filesystems with reflink support and Windows Dev Drives (ReFS), and a plain copy elsewhere. An optional S3-compatible remote cache (AWS S3, Cloudflare R2, MinIO, Tigris, Garage, and others — embedded via `rustls` backed by `aws-lc-rs` and statically linked `zstd`, with zero system `curl` or `openssl-sys` runtime dependency) can layer behind the local store for teams and CI. On `synbench`, a second git worktree builds in **0.17 s** where Cargo takes 7.11 s (**42× faster**). On `realworld`, warm one-line edits are **2.2× faster** (0.25 s) and no-op rebuilds take **34 ms**.
- **Smaller, faster binaries.** Compared with rustc + LLVM 23.1.5: **−20% to −52%** binary size and **−21% to −28%** run time on the headline benchmarks. Forge has also compiled `rustc` itself: **72 s** to build and link, an **89 MB** binary (LLVM: 232 MB).
- **Native hosts.** macOS on Apple Silicon, and on Intel from source (no prebuilt release). Linux on arm64 and x86-64 (glibc). Windows x64 is experimental (`FORGE_EXPERIMENTAL_WINDOWS=1`).
- **20 targets out of the box, plus 2 experimental.** macOS, static `linux-musl` (cross-linked with the bundled `rust-lld`, nothing to install), Linux glibc, iOS, tvOS, watchOS, visionOS, Mac Catalyst, Android, `wasm32-unknown-unknown`, `wasm32-wasip1`, `wasm32-wasip1-threads` (threads and atomics) and `wasm32-wasip2` (WASI 0.2 components). WebAssembly 2.0 is the baseline, with the Wasm 3.0 features `relaxed-simd`, `tail-call`, `atomics` and `exception-handling` (`panic=unwind`) on request; legacy Wasm 1.0/MVP builds fall back to LLVM. Windows MSVC and GNU need `FORGE_EXPERIMENTAL_WINDOWS=1`. See [Cross-compilation](docs/cross-compilation.md).

The headline numbers come from [forge.prismsdk.dev](https://forge.prismsdk.dev/) (Apple M4 Pro, `nightly-2026-11-13`, interleaved medians). [Benchmarks](docs/benchmarks.md) covers the method and the full tables. On the `v0.2.0` release candidate (`79eb21bc`, 2026-12-11), the 13 single-file programs of `bench/programs` run at 0.955× LLVM's time on an Apple M4 Pro and 0.964× on a Zen 4 Ryzen, and 20 crypto, hash and auto-vectorization kernels at 0.991× and 0.761×. On x86-64, AVX-512 (F, VL, BW, DQ, IFMA) is now exposed to run-time feature detection by default.

## Built-in tools

These ship inside the one `forge` binary, so there is nothing else to install or compile.

| Command | What it does | Replaces |
|---|---|---|
| [`forge docker`](docs/docker.md) | Writes a multi-stage Dockerfile with cached dependency layers, compiled by Forge in the image | `cargo-chef` |
| [`forge watch`](docs/cli.md#forge-watch) | Re-runs commands when sources change (FSEvents / inotify / ReadDirectoryChangesW, no polling) | `cargo-watch` |
| [`forge test --fast`](docs/cli.md#forge-test---fast) | Runs each test in its own process, in parallel, with retries, timeouts and JUnit output | `cargo-nextest` |
| [`forge size`](docs/cli.md#forge-size--forge-bloat) / `bloat` | Breaks down sections, functions and crates of ELF, Mach-O, PE and Wasm files, and diffs them against a baseline | `cargo-bloat` |
| [`forge timings`](docs/cli.md#forge-timings) | Shows per-crate build time, store hits, backend phases and the critical path, with an HTML timeline | `cargo build --timings` |
| [`forge audit`](docs/cli.md#forge-audit) | Checks against RustSec advisories, checks licenses, writes a CycloneDX / SPDX SBOM | `cargo-audit`, `cargo-deny` |
| [`forge unused`](docs/cli.md#forge-unused) / [`outdated`](docs/cli.md#forge-outdated) | Finds unused dependencies and newer releases on crates.io | `cargo-machete`, `cargo-outdated` |
| [`forge dist`](docs/cli.md#forge-dist) / [`cross`](docs/cli.md#forge-cross) | Builds reproducible release archives with `SHA256SUMS` for many targets in one command | `cargo-dist`, `cross` |
| [`forge store`](docs/cli.md#forge-store) `verify` / `gc` / `s3 check` | Rehashes and quarantines damaged store entries, prunes old ones, and checks S3 remote cache connectivity | `sccache` |
| [`forge cache doctor`](docs/cli.md#forge-cache-doctor) | Reports workspace incremental storage and previews optional local budgets on Linux and macOS | — |
| [`forge du`](docs/cli.md#forge-du) | Shows how much disk space a `target/` really uses, counting shared clones once | — |
| [`forge doctor`](docs/cli.md#forge-doctor) | Checks the installation and says how to fix each problem | — |

## Documentation

| Guide | Contents |
|---|---|
| [CLI reference](docs/cli.md) | Every command and flag: Cargo commands, built-in tools, store, setup, IR tools |
| [Docker](docs/docker.md) | `forge docker init / build / prepare / cook`, BuildKit caches, static `scratch` and `distroless` images |
| [CI](docs/ci.md) | Cold builds vs Cargo, caching the store between runs, GitHub Actions recipes, recommended settings |
| [Cross-compilation](docs/cross-compilation.md) | The supported targets, zero-setup musl, Windows, WebAssembly, Apple and Android, `forge dist` / `forge cross` |
| [Security](docs/security.md) | Store integrity and permissions, backend trust checks, stack protector, `forge audit` |
| [Architecture](docs/architecture.md) | Crate map, the compilation pipeline, whole-program LTO, environment variables |
| [Benchmarks](docs/benchmarks.md) | Method and results: Cargo vs MBX vs Forge, LLVM 23.1.5, `rustc` built by Forge, the `v0.2.0` release candidate on Apple M4 Pro, Zen 4 and GitHub Actions |
| [Official rustc tests](docs/rustc-tests.md) | Upstream `core`, `alloc`, `std`, and `rust-lang/rust` `tests/ui` pass rates on Linux x86-64 and macOS arm64, and the runner |
| [Engineering notes](docs/engineering-notes.md) | The detailed design and measurement log (unwinding, debug info, Linux, Windows, store internals) |
| [Scalar `f16`](docs/f16.md) | Half-precision support and how to validate it |
| [x86-64 CPU features](docs/x86-64-cpu-features.md) | Which CPU features run-time detection reports under Forge, which stay masked and why, and `FORGE_X86_EXPOSE` |

Per-crate notes: [`forge-opt`](crates/forge-opt/README.md) (optimizer passes) and [`forge-aarch64`](crates/forge-aarch64/README.md) (AArch64 backend). Design rationale: [ARCHITECTURE.md](ARCHITECTURE.md).

## Status

Forge ships prebuilt backends for **stable Rust (`1.101.0`, `1.100.1` and `1.99.1`)** and **nightly (`nightly-2026-11-13`)** and picks the matching plugin automatically for the active toolchain (selecting `1.101.0` when `rustup`'s default is `stable` and there is no `rust-toolchain.toml`; projects pinned to `1.100.1`, `1.99.1` or `nightly-2026-11-13` via `rust-toolchain.toml`, `RUSTUP_TOOLCHAIN`, or `forge +<toolchain>` automatically load their matching plugin). On stable toolchains (`1.101.0`, `1.100.1`, `1.99.1`), `RUSTC_BOOTSTRAP=1` is scoped strictly to the wrapped `rustc`/`rustdoc` invocations that load `-Zcodegen-backend=...` (plus Cargo's internal read-only `-Zunstable-options` config/`--unit-graph` queries when needed) — it is never exposed to the main Cargo build, `build.rs`, user proc-macros, LLVM-fallback crates, or `rustc` probes. Stable builds are for stable Rust code: because `RUSTC_BOOTSTRAP=1` is set on Forge-compiled crates (and not on build scripts or LLVM-fallback crates), use `forge +nightly-2026-11-13` or a `rust-toolchain.toml` for crates that use `#![feature(...)]`. Anything Forge cannot compile yet falls back to LLVM, one crate at a time, with one `forge: warning:` line naming the crate and the reason. That fallback covers build scripts, proc-macros by default, and a few crates such as `portable-atomic`'s 128-bit atomics. `forge build --llvm` compiles everything with LLVM.

To develop Forge itself, use the [mise](https://mise.jdx.dev/) tasks (`mise run dev`, `mise run test`, `mise run build` and `mise run clean`), or enter the Nix development shell with `nix develop`. Run the Nix test suite with `nix flake check`.

When bumping the nightly in `rust-toolchain.toml`, run `nix flake check --all-systems --no-build` to verify the pinned inputs can resolve the new toolchain. If the nightly is missing, run `nix flake update rust-overlay`, commit the updated `flake.lock` with the toolchain bump, and repeat the evaluation. Run `nix flake check` on a supported host to build and test the new pin.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option. Report security issues as described in [SECURITY.md](SECURITY.md).
