#!/usr/bin/env python3
"""Paired regression gate over parseable_compare.py JSONL.

Example: parseable_gate.py --baseline upuse --candidate pgofinal final-*.jsonl tmpfs.jsonl

Effects are candidate/baseline - 1 within each block, so negative is better.
Each file is one experiment. Files are never pooled. The gate uses the median
paired effect. The interval is a distribution-free order-statistic interval for
that median, and it assumes independent blocks. Intervals are per metric, with no
multiplicity correction. They describe the runs supplied, not other machines.

Exit status: 0 pass, 1 gate rejected, 2 unusable or incomplete input.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys


class InputError(ValueError):
    pass


def metric_keys(workload):
    # Only rolling workloads print their own elapsed time. Merges have wall time.
    return ["p50_ns", "p99_ns", "instructions", "cycles",
            "elapsed_s" if workload.isdigit() else "wall_s", "VmHWM_KiB", "alloc_bytes"]


def positive(value, where):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise InputError(f"{where}: missing or non-positive value {value!r}")
    return value


def load(path, baseline, candidate, min_blocks):
    """Return one fully validated experiment, with values in block order."""
    try:
        records = [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]
        kinds = [r["kind"] for r in records]
        if len(records) < 3 or kinds[0] != "environment" or kinds[-1] != "summary":
            raise InputError("incomplete run: expected environment, samples and summary")
        env, samples = records[0], records[1:-1]
        names, blocks = list(env["binaries"]), env["blocks"]
        for name in (baseline, candidate):
            if name not in names:
                raise InputError(f"no binary named {name!r} (have {names})")
        if any(sorted(block) != sorted(names) for block in blocks):
            raise InputError("a scheduled block does not contain every binary exactly once")
        warmups = env["warmups"]
        plan = [names] * warmups + blocks * env["cycles"]
        expected = [("warmup" if i < 0 else "run", i, position, name)
                    for i, order in enumerate(plan, -warmups) for position, name in enumerate(order)]
        actual = [(r["kind"], r["block"], r["position"], r["name"]) for r in samples]
        if actual != expected:
            at = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                      min(len(actual), len(expected)))
            raise InputError(f"samples do not match the schedule at sample {at} "
                             f"({len(actual)} present, {len(expected)} scheduled)")
        count = len(plan) - warmups
        if count < min_blocks:
            raise InputError(f"{count} paired blocks, need at least {min_blocks}")
        keys = metric_keys(env["workload"])
        values = {name: {key: [] for key in keys} for name in (baseline, candidate)}
        for r in samples:
            if r["kind"] != "run" or r["name"] not in values:
                continue
            where, metrics = f"block {r['block']} {r['name']}", r["metrics"]
            for key in keys:
                values[r["name"]][key].append(positive(metrics.get(key), f"{where} {key}"))
            for key in ("instructions", "cycles"):
                # Anything below 1 is a multiplexed estimate, not a full count.
                if metrics.get(key + "_coverage") != 1:
                    raise InputError(f"{where} {key}: counter coverage is not 1")
        binaries = {name: (env["binaries"][name]["sha256"],
                           positive(env["binaries"][name]["stripped_bytes"], f"{name} stripped_bytes"))
                    for name in values}
        return dict(path=str(path), workload=env["workload"], cwd=env["cwd"], blocks=count,
                    values=values, binaries=binaries)
    except InputError as exc:
        raise InputError(f"{path}: {exc}") from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise InputError(f"{path}: malformed input: {type(exc).__name__}: {exc}") from exc


def median_interval(values):
    """Narrowest symmetric order-statistic interval with >=95% coverage.

    Below six values 95% is impossible. Use the range and its real coverage.
    """
    n = len(values)
    coverage = lambda k: 1 - 2 * sum(math.comb(n, i) for i in range(k)) / 2**n
    k = max((k for k in range(1, n // 2 + 1) if coverage(k) >= 0.95), default=1)
    ordered = sorted(values)
    return ordered[k - 1], ordered[n - k], coverage(k)


def effect(metric, before, after, limit):
    ratios = [b / a for a, b in zip(before, after, strict=True)]
    median = statistics.median(ratios)
    low, high, coverage = median_interval(ratios)
    if median > 1 + limit:
        verdict = "FAIL" if low > 1 + limit else "FAIL (noisy)"
    else:
        verdict = "ok" if high <= 1 + limit else "ok (slowdown not excluded)"
    return dict(metric=metric, baseline=statistics.median(before), candidate=statistics.median(after),
                ratio=median, low=low, high=high, coverage=coverage, verdict=verdict)


def evaluate(experiments, baseline, candidate, limit):
    if any(e["binaries"] != experiments[0]["binaries"] for e in experiments):
        raise InputError("files measure different baseline or candidate binaries")
    (old_hash, old_size), (new_hash, new_size) = (experiments[0]["binaries"][n] for n in (baseline, candidate))
    if old_hash == new_hash:
        raise InputError("baseline and candidate are the same binary")
    rows, failures, by_workload = [], [], {}
    for e in experiments:
        before, after = e["values"][baseline], e["values"][candidate]
        effects = [effect(key, before[key], after[key], limit) for key in before]
        rows.append(effects)
        for x in effects:
            if x["verdict"].startswith("FAIL"):
                failures.append(f"{e['path']}: {x['metric']} {x['ratio'] - 1:+.3%}")
            if x["metric"] == "instructions":
                by_workload.setdefault(e["workload"], []).append(math.log(x["ratio"]))
    size = new_size / old_size
    if size > 1 + limit:
        failures.append(f"stripped_bytes {size - 1:+.3%}")
    # Weigh workloads equally, however many files cover each one.
    geomean = math.exp(statistics.fmean(map(statistics.fmean, by_workload.values())))
    if geomean >= 1:
        failures.append(f"no instruction improvement: geomean {geomean - 1:+.3%}")
    return dict(rows=rows, stripped=(old_size, new_size, size), geomean=geomean, failures=failures)


def report(experiments, result, baseline, candidate, limit):
    print(f"{candidate} vs {baseline}: paired candidate/baseline - 1, negative is better, limit {limit:+.2%}")
    for e, effects in zip(experiments, result["rows"]):
        print(f"\n{e['workload']}: {e['blocks']} blocks, {effects[0]['coverage']:.1%} median intervals"
              f"\n  file {e['path']}\n  cwd {e['cwd']}")
        print(f"  {'metric':<13}{'baseline':>16}{'candidate':>16}{'median':>10}  {'interval':<21} verdict")
        for x in effects:
            interval = f"[{x['low'] - 1:+.2%}, {x['high'] - 1:+.2%}]"
            print(f"  {x['metric']:<13}{x['baseline']:>16.10g}{x['candidate']:>16.10g}"
                  f"{x['ratio'] - 1:>+10.3%}  {interval:<21} {x['verdict']}")
    old, new, size = result["stripped"]
    print(f"\nstripped_bytes {old} -> {new} ({size - 1:+.3%}, exact)")
    print(f"instructions geomean over workloads {result['geomean'] - 1:+.3%}")
    unresolved = sum(x["verdict"].startswith("ok (") for effects in result["rows"] for x in effects)
    if unresolved:
        print(f"note: {unresolved} passing metrics are too noisy to exclude a slowdown above the limit")
    for failure in result["failures"]:
        print(f"FAIL {failure}")
    print("REJECT" if result["failures"] else "PASS")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--max-slowdown-pct", type=float, default=2.0, help="per-metric limit (default: 2)")
    p.add_argument("--min-blocks", type=int, default=6, help="paired blocks per file (default: 6)")
    args = p.parse_args(argv)
    if not math.isfinite(args.max_slowdown_pct) or args.max_slowdown_pct < 0 or args.min_blocks < 1:
        p.error("use a finite slowdown >=0 and >=1 blocks")
    if args.baseline == args.candidate:
        p.error("baseline and candidate must differ")
    if len({path.resolve() for path in args.files}) != len(args.files):
        p.error("the same file was given twice")
    limit = args.max_slowdown_pct / 100
    try:
        experiments = [load(path, args.baseline, args.candidate, args.min_blocks) for path in args.files]
        result = evaluate(experiments, args.baseline, args.candidate, limit)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report(experiments, result, args.baseline, args.candidate, limit)
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
