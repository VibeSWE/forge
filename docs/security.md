# Security

Forge shares compiled code between projects and loads a plugin into rustc. This page covers what protects those two paths, which exploit mitigations the backend implements, and how `forge audit` checks your dependencies.

## Store integrity

Every file in the store is named by the BLAKE3 digest of its bytes (`v2/blobs/<blake3>`). Every unit manifest records the digest and size of each output it restores.

- **Verified on every hit.** A store hit checks everything it restores before anything reaches `target/`. A damaged or tampered entry counts as a miss, and the unit is compiled again. A missing or truncated file is also a miss, never an error.
- **`forge store verify`** rehashes the whole store and the C/C++ object cache, and checks every manifest against the files it names. Anything that fails, or does not belong in the layout (a symlink, a stray file), moves to `<store>/v2/quarantine`. The command exits 1 when it finds something. `--dry-run` only reports.
- **`FORGE_STORE_VERIFY=1`** does the same during builds: an entry that fails verification is quarantined and reported.
- Builds never read from the quarantine. `forge store gc` empties it by age, and evicts quarantined files with the least recently used units above `--max-size` (or `[store] max_size`), after binaries, test harnesses and other final links.

### Permissions and paths

- Store directories are created private to their owner (`0700`).
- Manifests, logs and LLVM fallback markers are written `0600`, through fresh temporary files that are renamed into place.
- `$FORGE_HOME`, when Forge creates it, is private to its owner (`0700`), and so are the `scheduler/` and `cache/` directories Forge creates in it. The scheduler's lock and state files (CPU slots, `mem.lock`, `mem.mark`, `mem-state.tsv`, `mem-active/`) are created `0600`, so no other account can hold a build's slot or rewrite the memory table. An existing `$FORGE_HOME` keeps its mode; an existing `scheduler/` of yours that others can enter, as earlier versions created it, is made `0700`.
- Store files are opened without following symbolic links (`O_NOFOLLOW`). On macOS, clones are made with `CLONE_NOFOLLOW`.
- Only lowercase hex BLAKE3 keys and blob names are accepted, so no entry can name a path outside the store.
- Temporary files for IR tools (`forge disasm`) go in a fresh private directory, never in a path in a shared `/tmp` that another user could plant.

### Store configuration

Persistent store paths (`[store] path` and `[store.projects]`) live exclusively in `$FORGE_HOME/config.toml`, never in repository-local or ancestor `.forge/config.toml` files:

- **Why repo-local `.forge/config.toml` is unsupported.** Store manifests are not cryptographically signed; trust relies on the store residing in a user-private directory. Auto-discovering `.forge/config.toml` from a cloned git repository or shared parent directory (such as `/tmp`) would let an untrusted checkout or another local user redirect `store.path` to an attacker-controlled store (serving trojanized compiled outputs without invoking `rustc`) or point GC and store layout creation at an arbitrary user directory.
- **File verification and atomic writes.** `config.toml` is ignored if `FORGE_HOME` is a relative path (preventing `FORGE_HOME=.forge` from reading a repo-local `./.forge/config.toml`). On Unix, `$FORGE_HOME` itself must be owned by the current user (`geteuid()`) and not writable by other users, and `$FORGE_HOME/config.toml` is opened with `O_NOFOLLOW` and accepted only if it is a regular file with `nlink() == 1` (not hardlinked), owned by `geteuid()`, and not writable by other users either. Not writable by other users means: never world-writable (`0o002`), and group-writable (`0o020`) only by root's group (gid 0, on every Unix including macOS, but not inside a Linux user namespace) or, on Linux, by your private group (see [Backend trust](#backend-trust)). A file that fails these checks is ignored with a warning on stderr and Forge falls back to `$FORGE_HOME/store`. `forge store config set`/`unset` writes `$FORGE_HOME/config.toml` atomically through a `0600` temporary file in `$FORGE_HOME` (`0700`) and renames it into place.

### What the key covers

A unit's key is a domain-separated BLAKE3 digest over everything that determines rustc's output: rustc's version and path, the plugin's content hash, every argument and `RUSTFLAGS`, the environment Cargo sets for the crate, the hash of every source file rustc read and every `env!` variable it looked up, the build script's output, and the identity of every `--extern`. Each dependency carries an id derived from its own key and content, so a key covers the whole dependency graph below it. A dependency that was not built through `forge`, or was modified since, has no valid id. Nothing that links against it is stored.

Known limits (same as Cargo's fingerprints): the key cannot see files, network calls or the clock that a build script or proc-macro reads without declaring them. The system linker, SDK and system libraries are identified by path, not content. Full details: [Engineering notes → Design](engineering-notes.md#design).

### Remote S3 cache trust boundary

A shared S3-compatible cache bucket is a **build-artifact trust boundary** (the same model as `sccache` or Bazel remote caches): any principal with `s3:PutObject` access to the bucket can supply compiled artifacts for matching unit keys.

- **Separate CI permissions (`s3:ListBucket` required for all principals).** Grant pull-request or untrusted CI runners read-only IAM permissions (`s3:GetObject` and `s3:ListBucket`) with `read_only = true` (`FORGE_STORE_S3_READ_ONLY=1`), and restrict write permissions (`s3:PutObject`, alongside `s3:GetObject` and `s3:ListBucket`) to trusted `main` or release workflows. `s3:ListBucket` is required for both read-only and read-write principals so S3 returns HTTP `404` rather than `403` for missing cache keys (`forge store s3 check` probes a missing key to verify this).
- **Credential handling.** Credentials are rejected if placed in `$FORGE_HOME/config.toml` and must be supplied via `FORGE_STORE_S3_*` environment variables or the AWS credential chain (`AWS_*` env vars, WebIdentity OIDC, ECS/EKS container credentials, static key profiles in `~/.aws/credentials` via `AWS_PROFILE` — for SSO, assume-role, or `credential_process`, export credentials via `aws configure export-credentials` or `AWS_*` env vars — or opt-in EC2 IMDS when `AWS_EC2_METADATA_DISABLED=false`, `AWS_METADATA_ENDPOINT`, or `AWS_EXECUTION_ENV` is set so laptops are not probed by default). All requests are signed in-process with AWS SigV4 via `object_store` over `rustls` (backed by `aws-lc-rs`) with statically linked `zstd` (zero system `curl` or `openssl-sys` runtime dependency, and credentials never appear in `argv`). `FORGE_STORE_S3_*` variables are excluded from unit cache keys and stripped from child `rustc` / `rustdoc` environments; `AWS_*` variables are intentionally NOT stripped from child `rustc` / `rustdoc` processes so crates using `option_env!("AWS_*")` and doctests behave identically to `cargo` (prefer `FORGE_STORE_S3_*` credentials when you want cache credentials hidden from proc-macros and `rustc`). Note that Cargo invokes `build.rs` build scripts directly rather than through `RUSTC_WRAPPER`, so build scripts still inherit `FORGE_STORE_S3_*` if set in the shell — use `read_only = true` (`FORGE_STORE_S3_READ_ONLY=1`) or scoped CI jobs with read-only IAM credentials when building untrusted code.
- **Compile-time `env!()` / `option_env!()` disclosure.** Any environment variable read at compile time by a crate via `env!()` or `option_env!()` is recorded in the unit manifest and may be embedded in `.rlib` metadata uploaded to the shared bucket. Do not bake secret values via `env!()` / `option_env!()` in builds that push to a shared cache.
- **Unit manifest keying (`k1` last-writer-wins).** Remote unit manifests are stored at `<prefix>/v2/units/<aa>/<k1>.json.zst`, so last writer wins across branches with identical `k1` and different `k2`. Readers always verify `k2` against local inputs and fall back to local compilation on mismatch, so a different branch cannot cause stale code to be restored, though concurrent branches sharing a prefix can overwrite each other's `k1` entry.
- **Transport and download validation.** HTTPS via `rustls` (backed by `aws-lc-rs`) is enforced by default; plain `http://` is permitted only for loopback hosts (`localhost`, `127.0.0.1`, `[::1]`) or when `allow_http = true` is explicitly configured. Downloaded manifests and blobs enforce size-aware wall-clock timeouts alongside per-chunk stall timeouts, streaming compressed byte caps before buffering, streaming Zstandard decompression caps with bounded `window_log_max` (preventing zip bombs and decoder RAM spikes), strict v2 manifest schema and relative-path checks, and full streaming BLAKE3 verification to staged files on disk before anything enters local L1. Tampered or corrupt objects are discarded and fall back to local compilation.
- **Host-specific and linked artifacts excluded.** Only non-link compilation units (`rlib`, `lib`, `rmeta`) are fetched from or uploaded to S3. Host-linked artifacts (executables, test binaries, `dylib`/`cdylib`/`staticlib`, proc-macros, build scripts) stay in local L1 because system libraries, glibc, and SDKs are keyed by path rather than content. Units compiled with `-C target-cpu=native` also depend on the local CPU model and are never fetched from or uploaded to S3.

## Backend trust

`forge` loads its plugin into rustc only if no other user could have replaced it. The plugin file and every directory above it must belong to you or to root, and must not be writable by others.

- Writable by root's group (gid 0) is fine, on every Unix including macOS, except inside a Linux user namespace (below). The same group rules apply to `$FORGE_HOME/config.toml` and to the parent of the private temporary directory, which before allowed no group writes at all.
- Writable by your group is fine on Linux when it is your private group: your primary group, with no other member and no other account using it as its primary group, in an account database Forge can read in full (`/etc/passwd` and `/etc/group`, and systemd-userdb record files, including their `perMachine` and `binding` sections). Every group is untrusted when `nsswitch.conf` names LDAP, NIS, SSSD (unless it is installed but not set up, below) or another source for `passwd`, `group` or `initgroups`, has more than one line for one of them, or has one not written `name: sources`; when a file or directory Forge needs cannot be read; or when a userdb service other than systemd's own (such as systemd-homed's) answers. A group password in `/etc/group` makes the group shared; `x` there points to `/etc/gshadow`, which only root can read, and Forge assumes it holds no password (`groupadd` writes `!`). This is what Ubuntu's and Fedora's default `umask 002` leaves behind.
- SSSD that is installed but not set up leaves your private group trusted. Ubuntu Desktop installs it and names it (`sss`) in `nsswitch.conf` by default, but its service does not start without a configuration, so it can name no account or member. Forge ignores the `sss` source only when all of this holds:
  - `/etc/sssd/sssd.conf` does not exist, and `/etc/sssd/conf.d` is empty or does not exist.
  - The socket `/var/lib/sss/pipes/nss` does not exist, and the cache directory `/var/lib/sss/mc` is empty.
  - `/var/lib/sss`, `/var/lib/sss/pipes` and `/var/lib/sss/mc` exist (otherwise SSSD may keep its socket and cache somewhere else).
  - Forge can inspect every one of these paths without an error, and none is a symbolic link, broken or not, `/etc/sssd` included.

  If any of this fails (a permission denied, for example), Forge takes SSSD to be in use, and your private group is untrusted.
- Inside a user namespace (bubblewrap, Flatpak, toolbox, rootless containers), there is no private group: the account files there may list only you while your group is shared outside. Nor is gid 0 root's group there: `unshare -Ur` maps it from your own group, and `/proc/self/gid_map` only names a group of the parent namespace, which may itself be a user namespace (`unshare -Ur unshare -Ur` gives `0 0 1`, Podman's `keep-id` `1001 0 1`). So whenever `/proc/self/gid_map` is not the initial user namespace's identity map (`0 0 4294967295`), or cannot be read, no group is trusted for writes, gid 0 included. Files whose owner the namespace does not map show as `overflowuid` (65534), root's included. Only the directories above your home directory may belong to it: whoever owns those already controls your home directory. Anything else owned by `overflowuid` is untrusted.

- If the check fails, the build falls back to LLVM and `forge doctor` reports `FAIL`.
- `forge setup` refuses to install such a plugin.
- `FORGE_ALLOW_UNTRUSTED_BACKEND=1` overrides both checks, with a warning.

## Exploit mitigations

| Mitigation | Status |
|---|---|
| Non-executable stack | ELF objects always carry an empty `.note.GNU-stack` |
| PIE, RELRO, `/NXCOMPAT`, `/DYNAMICBASE` | rustc's own link step applies them, as with LLVM |
| Overflow checks, debug assertions | Applied (they are MIR, which Forge compiles) |
| `-Z stack-protector=strong` / `all` | Implemented (see below) |
| `-C control-flow-guard`, `-Z cf-protection`, `-Z branch-protection`, `-Z sanitizer` | **Not implemented.** The backend prints a warning for each. Use `forge build --llvm` |

### Stack protector

```sh
RUSTFLAGS="-Zstack-protector=strong" forge build --release
```

After optimization, the backend decides from each function's final body:

| Mode | Protected functions |
|---|---|
| `strong` | Every function that keeps a stack slot: arrays, aggregates, address-taken locals, including those inlined from other functions |
| `all` | Every function that returns |
| `basic` | Byte buffers of 8 bytes or more. Only available in hand-written Forge IR, because this rustc has no `basic` mode |

The prologue stores the guard in a canary slot placed above every other slot. Each `return` compares it first, and on mismatch branches to a cold call of the failure handler. A protected function makes no tail calls.

| Platform | Guard | Failure handler |
|---|---|---|
| Darwin (both architectures), Linux AArch64 | `__stack_chk_guard` (through the GOT) | `__stack_chk_fail` |
| Linux x86-64 | `%fs:0x28` | `__stack_chk_fail` |
| Windows MSVC | `__security_cookie` | `__security_check_cookie` |
| MinGW | `__stack_chk_guard` | `__stack_chk_fail` |

`tests/run_stack_protector.sh` builds a program with an unchecked copy into a stack buffer for each mode. In bounds it runs, and past the buffer it aborts in `__stack_chk_fail`. The implementation is in `crates/forge-codegen/src/stack_protect.rs`.

## Debug info

With `-Cdebuginfo` (Cargo's dev profile, or `debug = "line-tables-only"`), Forge writes **DWARF 4 line tables**: `.debug_line`, plus one compile unit per codegen unit in `.debug_info` with one subprogram per function. Mach-O objects carry them in `__DWARF` (`dsymutil` works as usual), and ELF objects in `.debug_*` sections.

- Panic backtraces show `file:line:column` for Forge-compiled frames, and `b file.rs:N` resolves in lldb.
- Whole-program builds keep line tables (`debug = "line-tables-only"` or `debug = true` in the release profile).
- There are no variable, type or inlined-function records yet.
- Without `-Cdebuginfo`, release binaries are byte-identical to a build without debug support.

`tests/run_debuginfo.sh` checks `dwarfdump --verify`, backtraces and lldb breakpoints.

## Dependency auditing: `forge audit`

`forge audit` covers what `cargo audit`, `cargo deny`'s license check and an SBOM generator do, with nothing extra to install.

```sh
forge audit                                   # RustSec advisories, exit 1 if vulnerable
forge audit --licenses                        # + missing, unknown and copyleft licenses
forge audit --deny-warnings                   # also fail on informational advisories
forge audit --sbom cyclonedx > sbom.cdx.json  # CycloneDX 1.5 JSON
forge audit --sbom spdx --sbom-out sbom.spdx.json   # SPDX 2.3 JSON, and audit as well
```

- The [RustSec advisory database](https://github.com/rustsec/advisory-db) is cloned into `$FORGE_HOME/advisory-db` and refreshed at most once an hour. `--no-fetch` stays offline, and `--db DIR` reads another copy.
- Silence an advisory with `--ignore RUSTSEC-YYYY-NNNN`, or in `.cargo/audit.toml`:

  ```toml
  [advisories]
  ignore = ["RUSTSEC-2018-0001"]
  ```

- `--json` produces machine-readable output for CI.

All options: [CLI reference → `forge audit`](cli.md#forge-audit).
