"""Synthetic tests for the Parseable rolling_scale comparison harness."""
import collections
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import parseable_compare as compare
else:
    import parseable_compare as compare

METRICS = "p50_ns=145 p99_ns=209 VmHWM:\t 4448 kB alloc_bytes=408 peak_state=30"
ROW = "rows=1000000 steps=99 elapsed=1.5ms ns_per_row=1.50 batch=10000 " + METRICS
MERGE = "shards=3 groups=87 steps=1441 partial_points=5875 " + METRICS


class ParseableCompareTests(unittest.TestCase):
    def test_position_and_predecessor_balance(self):
        for n in range(2, 9):
            names = list(range(n))
            blocks = compare.schedule(names)
            repeats = 1 + n % 2
            for block in blocks:
                self.assertCountEqual(block, names)
            for position in zip(*blocks):
                self.assertCountEqual(position, names * repeats)
            edges = collections.Counter(pair for block in blocks for pair in zip(block, block[1:]))
            self.assertEqual(edges, {(a, b): repeats for a in names for b in names if a != b})

    def test_rust_duration_and_memory(self):
        for unit, scale in (("ns", 1e-9), ("µs", 1e-6), ("ms", 1e-3), ("s", 1)):
            metrics = compare.parse_metrics(ROW.replace("1.5ms", "1.5" + unit), "1000000")
            self.assertEqual(metrics, dict(p50_ns=145, p99_ns=209, VmHWM_KiB=4448,
                                           alloc_bytes=408, peak_state=30, elapsed_s=1.5 * scale))

    def test_distinguish_merge_workloads(self):
        sparse = compare.parse_metrics(MERGE, "merge-sparse")
        self.assertNotIn("elapsed_s", sparse)
        self.assertEqual(sparse, compare.parse_metrics(MERGE.replace("5875", "376101"), "merge-dense"))
        with self.assertRaises(ValueError):
            compare.parse_metrics(MERGE, "merge-dense")

    def test_reject_ambiguous_or_malformed_output(self):
        for line in (ROW + "\n" + ROW, ROW + " p50_ns=2", ROW.replace("VmHWM", "RSS"),
                     ROW.replace("209", "1"), ROW.replace("1.5ms", "1.5min"), MERGE, ""):
            with self.assertRaises(ValueError, msg=line):
                compare.parse_metrics(line, "1000000")


@unittest.skipUnless(sys.platform == "linux", "uses Linux child processes")
class SyntheticRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "result.jsonl"
        self.a = self.script("a", ":")
        self.b = self.script("b", "exit 0")
        self.argv = ["--output", str(self.out), "--cpu", "7", "--workload", "1000000",
                     "base=" + self.a, "fork=" + self.b]

        def describe(path):
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            return dict(path=path, sha256=digest, stripped_bytes=32)

        for mock in (patch.object(compare, "describe", describe),
                     patch.object(compare, "open_counter", side_effect=OSError("perf unavailable")),
                     patch.object(os, "sched_getaffinity", return_value={7})):
            mock.start()
            self.addCleanup(mock.stop)
        pin = patch.object(os, "sched_setaffinity")
        self.pin = pin.start()
        self.addCleanup(pin.stop)

    def script(self, name, extra):
        path = self.root / name
        path.write_text(f"#!/bin/sh\necho '{ROW}'\n{extra}\n")
        path.chmod(0o700)
        return str(path)

    def data(self):
        return [json.loads(line) for line in self.out.read_text().splitlines()]

    def test_jsonl_and_warmup_exclusion(self):
        with contextlib.redirect_stdout(io.StringIO()):
            compare.main(self.argv + ["--warmups", "1"])
        self.pin.assert_called_once_with(0, {7})
        rows = self.data()
        self.assertEqual([r["kind"] for r in rows], ["environment"] + ["warmup"] * 2 + ["run"] * 4 + ["summary"])
        self.assertEqual([(r["block"], r["position"], r["name"]) for r in rows[3:-1]],
                         [(0, 0, "base"), (0, 1, "fork"), (1, 0, "fork"), (1, 1, "base")])
        self.assertEqual(rows[-1]["results"]["base"]["runs"], 2)
        self.assertIn("instructions", rows[1]["counter_errors"])
        with self.assertRaises(FileExistsError):
            compare.main(self.argv)

    def test_missing_required_instructions(self):
        with self.assertRaisesRegex(SystemExit, "missing instructions"):
            compare.main(self.argv + ["--require-instructions"])
        self.assertEqual(len(self.data()), 1)

    def test_reject_duplicate_input(self):
        copy = self.script("copy", ":")
        for duplicate in ("base=" + self.b, "fork=" + self.a, "fork=" + copy):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                compare.main(self.argv[:-1] + [duplicate])
            self.assertFalse(self.out.exists())

    def test_failed_block_is_not_published(self):
        for command, reason in (("exit 2", "exited 2"), ("echo warning >&2", "warning"),
                                ('touch "$FORGE_PGO_GEN_OUT/out.fprof"', "emitted a Forge profile")):
            self.script("b", command)
            with self.assertRaisesRegex(RuntimeError, reason):
                compare.main(self.argv)
            self.assertEqual([row["kind"] for row in self.data()], ["environment"])
            self.out.unlink()


if __name__ == "__main__":
    unittest.main()
