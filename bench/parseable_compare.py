#!/usr/bin/env python3
r"""Linux rolling_scale comparison, one pinned process per observation.

Example:
  python3 bench/parseable_compare.py --cpu 7 --cycles 3 --require-instructions \
    --output results.jsonl upstream=/tmp/upstream fork=/tmp/fork

Supply distinct, already-built rolling_scale executables. GNU strip measures a
temporary copy. The actual runs execute the original inputs. For PGO use the
optimized binaries. A process writing a native profile invalidates the block.
Run from the same filesystem for every experiment. Spill files use the cwd.
One cycle runs N blocks for even N and 2N for odd N, balancing positions and
immediate predecessors. Each block runs each compiler once. Only the summary
marks a complete experiment. Merge p50/p99 measure decoded reply merges and
row p50/p99 measure insertion batches. Wall time includes process startup.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time

WORKLOADS = ["1000000", "100000000", "150000000", "merge-dense", "merge-sparse"]


def schedule(names):
    n = len(names)
    base = [0] + [(i + 1) // 2 if i % 2 else -(i // 2) for i in range(1, n)]
    blocks = [[names[(x + k) % n] for x in base] for k in range(n)]
    if n % 2:
        blocks += [block[::-1] for block in blocks]
    return blocks


def parse_metrics(stdout, workload):
    lines = [s for s in stdout.splitlines() if s.startswith(("rows=", "shards="))]
    if len(lines) != 1:
        raise ValueError(f"expected one benchmark line: {stdout!r}")
    line = lines[0]
    pairs = re.findall(r"\b(\w+)=(\S+)", line)
    fields = dict(pairs)
    rss = re.findall(r"\bVmHWM:\s+(\d+)\s+kB\b", line)
    keys = ("p50_ns", "p99_ns", "alloc_bytes", "peak_state")
    if len(fields) != len(pairs) or len(rss) != 1 or any(not fields.get(k, "").isdigit() for k in keys):
        raise ValueError(f"missing, invalid or duplicated metric: {line}")
    out = {k: int(fields[k]) for k in keys}
    out["VmHWM_KiB"] = int(rss[0])
    if not 0 < out["p50_ns"] <= out["p99_ns"] or not out["VmHWM_KiB"]:
        raise ValueError(f"invalid latency or memory: {line}")
    if workload.isdigit():
        if fields.get("rows") != workload or fields.get("batch") != "10000":
            raise ValueError(f"wrong workload: {line}")
        units = {"ns": 1e-9, "µs": 1e-6, "ms": 1e-3, "s": 1}
        duration = re.fullmatch(r"(\d+(?:\.\d+)?)(ns|µs|ms|s)", fields.get("elapsed", ""))
        if not duration or not 0 < float(duration[1]) < math.inf:
            raise ValueError(f"invalid Rust duration: {line}")
        out["elapsed_s"] = float(duration[1]) * units[duration[2]]
    else:
        # Three shards, 87 groups, 1441 steps. Sparse mode selects 1 in 64.
        expected = "5875" if workload == "merge-sparse" else "376101"
        shape = tuple(fields.get(k) for k in ("shards", "groups", "steps", "partial_points"))
        if shape != ("3", "87", "1441", expected):
            raise ValueError(f"wrong merge workload: {line}")
    return out


def open_counter(pid, event):
    # perf_event_open for the child task only. Count from exec to exit,
    # including its threads, excluding kernel and hypervisor work.
    nr = {"aarch64": 241, "x86_64": 298}.get(platform.machine())
    if nr is None:
        raise OSError("unknown perf_event_open syscall")
    attr = ctypes.create_string_buffer(128)
    flags = 1 | 2 | 32 | 64 | (1 << 12)  # disabled, inherit, exclude kernel/hv, enable_on_exec
    struct.pack_into("IIQQQQQ", attr, 0, 0, 128, event, 0, 0, 3, flags)
    fd = ctypes.CDLL(None, use_errno=True).syscall(nr, ctypes.byref(attr), pid, -1, -1, 8)
    if fd < 0:
        raise OSError(os.strerror(ctypes.get_errno()))
    return fd


def observe(path, workload):
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr, tempfile.TemporaryDirectory() as profiles:
        gate, release = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                os.close(release)
                os.dup2(stdout.fileno(), 1)
                os.dup2(stderr.fileno(), 2)
                env = dict(os.environ, FORGE_PGO_GEN_OUT=profiles)
                if os.read(gate, 1):
                    os.execve(path, [path, workload], env)
            except OSError as exc:
                os.write(2, str(exc).encode())
            finally:
                os._exit(127)
        os.close(gate)
        fds, errors = {}, {}
        try:
            for name, code in (("instructions", 1), ("cycles", 0), ("branches", 4), ("branch_misses", 5)):
                try:
                    fds[name] = open_counter(pid, code)
                except OSError as exc:
                    errors[name] = str(exc)
            start = time.monotonic()
            os.write(release, b"x")
            _, status, usage = os.wait4(pid, 0)
            wall = time.monotonic() - start
            stdout.seek(0)
            line = stdout.read().decode().strip()
            stderr.seek(0)
            diagnostics = stderr.read().decode(errors="replace").strip()
            if status or diagnostics:
                raise RuntimeError(f"{path} exited {os.waitstatus_to_exitcode(status)}, stderr={diagnostics!r}, stdout={line!r}")
            if any(Path(profiles).glob("*.fprof")):
                raise RuntimeError(f"{path} emitted a Forge profile. Supply a non-instrumented executable.")
            metrics = parse_metrics(line, workload)
            metrics.update(wall_s=wall, user_s=usage.ru_utime, system_s=usage.ru_stime,
                           involuntary_switches=usage.ru_nivcsw)
            for name, fd in fds.items():
                data = os.read(fd, 24)
                if len(data) != 24:
                    errors[name] = "incomplete counter read"
                    continue
                value, enabled, running = struct.unpack("QQQ", data)
                if not 0 < running <= enabled:
                    errors[name] = "counter did not run"
                    continue
                metrics[name] = round(value * enabled / running)
                metrics[name + "_coverage"] = running / enabled
            return dict(metrics=metrics, stdout=line, counter_errors=errors)
        finally:
            os.close(release)
            for fd in fds.values():
                os.close(fd)


def describe(path):
    with tempfile.TemporaryDirectory() as directory:
        stripped = Path(directory) / "stripped"
        subprocess.run(["strip", "-o", stripped, path], check=True)
        return dict(path=path, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                    stripped_bytes=stripped.stat().st_size)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("binaries", nargs="+", metavar="LABEL=PATH")
    p.add_argument("--cpu", type=int, default=7)
    p.add_argument("--workload", choices=WORKLOADS, default="150000000")
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--warmups", type=int, default=0)
    p.add_argument("--require-instructions", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if sys.platform != "linux" or args.cpu not in os.sched_getaffinity(0):
        p.error("choose an available Linux CPU")
    if args.cycles < 1 or args.warmups < 0 or len(args.binaries) < 2:
        p.error("use >=2 binaries, >=1 cycle and >=0 warmups")
    binaries = {}
    for spec in args.binaries:
        label, sep, path = spec.partition("=")
        if not label or not sep or label in binaries or not Path(path).is_file() or not os.access(path, os.X_OK):
            p.error(f"expected unique LABEL=EXECUTABLE: {spec}")
        binaries[label] = str(Path(path).resolve())
    if len(set(binaries.values())) != len(binaries):
        p.error("duplicate executable paths")
    os.sched_setaffinity(0, {args.cpu})
    blocks = schedule(list(binaries))
    info = {name: describe(path) for name, path in binaries.items()}
    if len({meta["sha256"] for meta in info.values()}) != len(binaries):
        p.error("duplicate executable contents")
    samples = {name: [] for name in binaries}
    with args.output.open("x", encoding="utf8") as out:
        def record(**data):
            print(json.dumps(data, ensure_ascii=False), file=out, flush=True)
        record(kind="environment", platform=platform.platform(), cwd=os.getcwd(), cpu=args.cpu,
               workload=args.workload, cycles=args.cycles, warmups=args.warmups, blocks=blocks, binaries=info)
        for i, order in enumerate([list(binaries)] * args.warmups + blocks * args.cycles, -args.warmups):
            block = {}
            for name in order:
                sample = observe(binaries[name], args.workload)
                if args.require_instructions and not sample["metrics"].get("instructions"):
                    sys.exit(f"{name}: missing instructions: {sample['counter_errors']}")
                block[name] = sample
            # A failed observation must never leave an unpaired run in the output.
            for position, (name, sample) in enumerate(block.items()):
                record(kind="warmup" if i < 0 else "run", block=i, position=position, name=name, **sample)
                if i >= 0:
                    samples[name].append(sample["metrics"])
        for name, path in binaries.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != info[name]["sha256"]:
                sys.exit(f"{name} executable changed during the comparison")
        summary = {}
        for name, rows in samples.items():
            common = set.intersection(*(set(r) for r in rows))
            summary[name] = dict(runs=len(rows), stripped_bytes=info[name]["stripped_bytes"],
                                 medians={k: statistics.median(r[k] for r in rows) for k in sorted(common)})
        record(kind="summary", results=summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
