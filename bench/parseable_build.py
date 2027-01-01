#!/usr/bin/env python3
r"""Build a Linux rolling_scale candidate from a trusted, installed Forge home.

Use separate output directories for each compiler. Example from Forge's root:

  python3 bench/parseable_build.py ../parseable /opt/forge-up /tmp/up --pgo
  python3 bench/parseable_build.py ../parseable /opt/forge-fork /tmp/fork --pgo
  python3 bench/parseable_compare.py --cycles 3 --cpu 7 --require-instructions \
      --output rolling.jsonl up=/tmp/up/rolling_scale fork=/tmp/fork/rolling_scale
  python3 bench/parseable_gate.py --baseline up --candidate fork rolling.jsonl

Repeat with --workload merge-dense and merge-sparse on the comparison command.
Keep the source revision, Rust toolchain, PGO mode and CPU identical on both sides.
Use a clean checkout with dependencies fetched. Run the comparisons after all builds.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

# Parseable's ./dev clears inherited PGO variables. Set them for the requested
# pass only, after ./dev has selected the matching Rust driver and backend.
LAUNCH = """#!/usr/bin/env bash
set -eu
export FORGE_TIME=1
case "$BENCH_PASS" in
  gen) export FORGE_PGO_GEN="$BENCH_PROFILES" FORGE_PGO_ATOMIC=1 ;;
  use) export FORGE_PGO_USE="$BENCH_PROFILES" ;;
  plain) ;;
  *) exit 2 ;;
esac
exec "$BENCH_FORGE" "$@" --no-store --no-llvm-fallback
"""


def digest(path):
    with path.open("rb") as src:
        result = sha256()
        for block in iter(lambda: src.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parseable", type=Path)
    parser.add_argument("forge_home", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pgo", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    repo, home, out = (p.resolve() for p in (args.parseable, args.forge_home, args.out))
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=repo):
        parser.error("use a clean Parseable checkout")
    version = (repo / "rust-toolchain.toml").read_text()
    rust = re.search(r'^channel\s*=\s*"([0-9.]+)"', version, re.M)
    if not rust:
        parser.error("expected a pinned stable Rust toolchain")
    rust = rust[1]
    forge = home / "bin/forge"
    plugin = Path("librustc_codegen_forge.so")
    backend = home / "backend" / rust / plugin
    if not backend.is_file():
        backend = home / "backend" / plugin
    if not (backend.is_file() and os.access(forge, os.X_OK)):
        parser.error("missing executable or Linux backend in Forge home")
    out.mkdir(parents=True, exist_ok=False)
    profiles = out / "profiles"
    profiles.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FORGE_", "PARSEABLE_"))}
    env.update(RUSTUP_TOOLCHAIN=rust, CARGO_NET_OFFLINE="true", BENCH_PROFILES=str(profiles),
               BENCH_FORGE=str(forge), PARSEABLE_DEV_TOOL="forge")
    # Source-built Forge drivers can depend on the Rust toolchain's shared LLVM.
    rustup = shutil.which("rustup") or Path.home() / ".cargo/bin/rustup"
    rustc = subprocess.check_output([rustup, "which", "--toolchain", rust, "rustc"], text=True).strip()
    lib = str(Path(rustc).parent.parent / "lib")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [lib, env.get("LD_LIBRARY_PATH")]))
    meta = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "forge_sha256": digest(forge), "backend_sha256": digest(backend), "rust": rust,
        "pgo": args.pgo, "jobs": args.jobs,
    }
    for step in (["gen", "use"] if args.pgo else ["plain"]):
        root = out / step
        launcher = root / "bin/forge"
        launcher.parent.mkdir(parents=True)
        launcher.write_text(LAUNCH)
        launcher.chmod(0o700)
        (root / "backend").symlink_to(home / "backend", target_is_directory=True)
        target = root / "target"
        env.update(PARSEABLE_FORGE_HOME=str(root), CARGO_TARGET_DIR=str(target), BENCH_PASS=step)
        log = root / "build.log"
        before = time.monotonic()
        with log.open("w") as stream:
            result = subprocess.run(["./dev", "build", "--locked", "--release", "-p", "parseable-promql",
                                     "--bench", "rolling_scale", "-j", str(args.jobs)],
                                    cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"build failed, see {log}")
        text = log.read_text()
        meta[step + "_seconds"] = time.monotonic() - before
        matches = [p for p in target.rglob("rolling_scale-*") if p.is_file() and os.access(p, os.X_OK)]
        if len(matches) != 1 or not re.search(r'rolling_scale\S*: whole program of (?:[2-9]|[1-9]\d+) crates', text):
            raise SystemExit(f"expected one Forge whole-program benchmark, see {log}")
        binary = out / ("instrumented" if step == "gen" else "rolling_scale")
        subprocess.run(["strip", "-o", binary, matches[0]], check=True)
        if step == "gen":
            counts = re.findall(r'pgo-gen: instrumented (\d+) fns', text)
            if not counts:
                raise SystemExit(f"no instrumentation, see {log}")
            meta["instrumented"] = max(map(int, counts))
            subprocess.run([binary, "100000000"], env=dict(env, FORGE_PGO_GEN_OUT=str(profiles)), cwd=out, check=True)
            meta["profiles"] = {p.name: digest(p) for p in profiles.glob("*.fprof")}
            if not meta["profiles"]:
                raise SystemExit("no training profiles")
        elif step == "use":
            n = meta["instrumented"]
            if not re.search(rf'pgo: matched {n}/{n} fns \([1-9]\d* hot, \d+ cold, 0 mismatched\)', text):
                raise SystemExit(f"incomplete PGO match, see {log}")
            if meta["profiles"] != {p.name: digest(p) for p in profiles.glob("*.fprof")}:
                raise SystemExit("profile changed during use")
    meta["sha256"] = digest(out / "rolling_scale")
    (out / "build.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
