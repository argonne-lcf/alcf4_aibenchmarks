#!/usr/bin/env python3
"""Unit tests for the torchtitan metrics parser."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "parse_torchtitan_metrics", Path(__file__).with_name("parse_torchtitan_metrics.py")
)
assert SPEC is not None and SPEC.loader is not None
parser = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(parser)


class ParseMetricsTest(unittest.TestCase):
    def _parse(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.log"
            path.write_text(
                "".join(
                    f"step: {step:2d}  loss: 1.00000  grad_norm: 1.0000  "
                    f"memory: 20.00GiB(30.00%)  tps: {tps}  "
                    f"tflops: 50.00  mfu: 10.00%\n"
                    for step, tps in rows
                )
            )
            return parser.parse(path)

    def test_excludes_nonpositive_tps(self):
        out = self._parse([(1, -5), (2, 100), (3, -3), (4, 200)])
        window = out["steps_2_20"]
        self.assertEqual(window["excluded_nonpositive_tps_steps"], [3])
        self.assertEqual(window["tps"], 150.0)
        self.assertEqual(window["n"], 2)

    def test_excludes_low_mad_outlier_from_mean_and_median(self):
        rows = [(step, 1000 + step) for step in range(2, 21)]
        rows[5] = (7, 400)
        window = self._parse(rows)["steps_2_20"]
        self.assertEqual(window["excluded_low_outlier_steps"], [7])
        self.assertNotIn(400, [window["tps"], window["median_tps"]])
        self.assertEqual(window["n"], 18)
        self.assertGreater(window["median_tps"], 900)
        self.assertAlmostEqual(window["tps"], window["median_tps"], delta=20)

    def test_mean_uses_only_retained_samples(self):
        rows = [(step, 1000) for step in range(2, 21)]
        rows[0] = (2, 100)
        window = self._parse(rows)["steps_2_20"]
        self.assertEqual(window["excluded_low_outlier_steps"], [2])
        self.assertEqual(window["tps"], 1000.0)
        self.assertEqual(window["n"], 18)


if __name__ == "__main__":
    unittest.main()
