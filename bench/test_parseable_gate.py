"""Run with python -I bench/test_parseable_gate.py."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest


gate = runpy.run_path(str(Path(__file__).with_name("parseable_gate.py")))


def fixture(workload="150000000", blocks=6, warmups=0, **ratios):
    """A complete compare.py log. ratios maps a metric to candidate/baseline."""
    ratios = {"instructions": 0.9, **ratios}
    order = [["old", "new"], ["new", "old"]]
    binaries = {"old": dict(sha256="a", stripped_bytes=1000),
                "new": dict(sha256="b", stripped_bytes=round(1000 * ratios.pop("stripped_bytes", 1)))}
    records = [dict(kind="environment", workload=workload, cwd="/x", cycles=blocks // 2,
                    warmups=warmups, blocks=order, binaries=binaries)]
    for i in range(-warmups, blocks):
        for position, name in enumerate(["old", "new"] if i < 0 else order[i % 2]):
            metrics = {key: 1000 * (i + 10) for key in gate["metric_keys"](workload)}
            metrics.update(instructions_coverage=1.0, cycles_coverage=1.0)
            if name == "new":
                for key, ratio in ratios.items():
                    metrics[key] *= ratio[i] if isinstance(ratio, list) else ratio
            records.append(dict(kind="warmup" if i < 0 else "run", block=i, position=position,
                                name=name, metrics=metrics))
    return records + [dict(kind="summary", results={})]


class ParseableGateTest(unittest.TestCase):
    def run_gate(self, *logs, args=()):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i, log in enumerate(logs):
                path = Path(directory) / f"{i}.jsonl"
                path.write_text("".join(json.dumps(r) + "\n" for r in log))
                paths.append(str(path))
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                status = gate["main"](["--baseline", "old", "--candidate", "new", *args, *paths])
            return status, out.getvalue()

    def check(self, status, text, *logs, args=()):
        actual, out = self.run_gate(*logs, args=args)
        self.assertEqual(actual, status, out)
        self.assertIn(text, out)

    def test_passes_and_reports_each_workload(self):
        status, out = self.run_gate(fixture(warmups=1), fixture("merge-dense"))
        self.assertEqual(status, 0, out)
        for text in ("150000000: 6 blocks, 96.9%", "merge-dense", "p99_ns", "elapsed_s", "wall_s",
                     "VmHWM_KiB", "alloc_bytes", "stripped_bytes", "geomean over workloads -10.000%"):
            self.assertIn(text, out)

    def test_every_metric_is_gated(self):
        for key in gate["metric_keys"]("150000000") + ["stripped_bytes"]:
            with self.subTest(key):
                # The second workload keeps the instruction geomean below one.
                self.check(1, "FAIL", fixture(**{key: 1.03}), fixture("merge-dense", stripped_bytes=1.03
                                                                    if key == "stripped_bytes" else 1))
        self.check(0, "PASS", fixture(p99_ns=1.03), args=["--max-slowdown-pct", "4"])

    def test_effects_are_paired_and_noise_is_visible(self):
        self.check(1, "FAIL (noisy)", fixture(p99_ns=[0.5, 0.9, 1.1, 1.1, 1.2, 2]))
        self.check(0, "1 passing metrics are too noisy", fixture(p99_ns=[0.5, 0.9, 1, 1, 1.1, 2]))

    def test_requires_instruction_improvement(self):
        self.check(1, "no instruction improvement", fixture(instructions=1))
        self.check(1, "no instruction improvement", fixture(instructions=0.99), fixture("merge-dense", instructions=1.019))
        # Repeating a good workload must not outvote a bad one.
        good = fixture(instructions=0.99)
        self.check(1, "no instruction improvement", good, good, fixture("merge-dense", instructions=1.019))

    def test_rejects_incomplete_or_mismatched_input(self):
        def drop(key):
            return lambda log: log[3]["metrics"].pop(key)

        cases = {
            "missing sample": lambda log: log.pop(3),
            "missing pair": lambda log: log.__delitem__(slice(3, 5)),
            "duplicate sample": lambda log: log.insert(3, log[3]),
            "wrong block": lambda log: log[3].update(block=5),
            "swapped names": lambda log: (log[1].update(name="new"), log[2].update(name="old")),
            "no summary": lambda log: log.pop(),
            "missing metric": drop("p99_ns"),
            "missing instructions": drop("instructions"),
            "missing elapsed": drop("elapsed_s"),
            "missing coverage": drop("cycles_coverage"),
            "multiplexed": lambda log: log[3]["metrics"].update(instructions_coverage=0.8),
            "nan": lambda log: log[3]["metrics"].update(cycles=float("nan")),
            "zero": lambda log: log[3]["metrics"].update(cycles=0),
            "no candidate": lambda log: log[0]["binaries"].pop("new"),
            "same binary": lambda log: log[0]["binaries"]["new"].update(sha256="a"),
            "not an object": lambda log: log.insert(1, []),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                log = fixture()
                mutate(log)
                self.check(2, "error:", log)
        other = fixture("merge-dense")
        other[0]["binaries"]["new"]["sha256"] = "c"
        self.check(2, "different baseline or candidate", fixture(), other)
        self.check(2, "error:", [])

    def test_minimum_blocks(self):
        self.check(2, "4 paired blocks, need at least 6", fixture(blocks=4))
        self.check(0, "4 blocks, 87.5%", fixture(blocks=4), args=["--min-blocks", "4"])

    def test_median_interval(self):
        self.assertEqual(gate["median_interval"](range(6)), (0, 5, 0.96875))
        low, high, coverage = gate["median_interval"](range(12))
        self.assertEqual((low, high), (2, 9))
        self.assertAlmostEqual(coverage, 0.9614, places=4)


if __name__ == "__main__":
    unittest.main()
