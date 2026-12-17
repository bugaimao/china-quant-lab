"""Small deterministic tests for cross-stock extension. No network or quotes needed."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

from download import FILES
from expand import UNIVERSE, fetch_member
from extend import totals
from summarize_v2 import confidence, summarize


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.d = pd.DataFrame(
            {
                "day": pd.to_datetime(["2023-07-03"] * 2 + ["2023-07-04"] * 4),
                "y": [2, 1, 0, 1, 2, 0],
                "move": [5.0, 0.0, -4.0, 0.0, 1.0, -1.0],
                "cross": [3.0, 4.0, 3.0, 4.0, 6.0, 6.0],
                "delayed": [-2.0, np.nan, 2.0, 3.0, 4.0, 1.0],
                "later_cross": [4.0, 0.0, 5.0, 5.0, 6.0, 6.0],
                "stale_target": [False] * 6,
            }
        )
        self.p = np.array(
            [
                [0.1, 0.1, 0.8],
                [0.8, 0.1, 0.1],
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
                [0.15, 0.6, 0.25],
                [0.04, 0.9, 0.06],
            ]
        )
        self.cuts = [0.05, 0.2, 0.6, 0.75, 0.9]

    def test_manifest_disjoint(self):
        self.assertEqual(len(UNIVERSE), 289)
        self.assertEqual(len({e["symbol"] for e in UNIVERSE}), 289)
        self.assertEqual(UNIVERSE[:6], FILES)
        self.assertEqual(
            {e["symbol"] for e in UNIVERSE[6:53]},
            {e["symbol"] for e in sorted(UNIVERSE, key=lambda e: e["path"])[8::6]},
        )
        for a, b in zip(
            sorted(UNIVERSE, key=lambda e: e["offset"]),
            sorted(UNIVERSE, key=lambda e: e["offset"])[1:],
            strict=False,
        ):
            self.assertEqual(
                a["offset"] + 512 * (1 + (a["bytes"] + 511) // 512), b["offset"]
            )

    def test_cached_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            cache = data / "ranges"
            cache.mkdir()
            (cache / "512-515.part").write_bytes(b"test")
            fetch_member(
                (
                    {
                        "symbol": "X",
                        "path": "test.parquet",
                        "bytes": 4,
                        "offset": 512,
                        "sha256": hashlib.sha256(b"test").hexdigest(),
                    },
                    data,
                    None,
                )
            )
            self.assertEqual((data / "test.parquet").read_bytes(), b"test")

    def test_metrics_against_sklearn(self):
        day, _ = totals(self.d, self.p, self.cuts)
        row = summarize(day.assign(model="toy"), ["model"]).iloc[0]
        pred = self.p.argmax(1)
        self.assertAlmostEqual(row.accuracy, accuracy_score(self.d.y, pred))
        self.assertAlmostEqual(
            row.balanced_accuracy, balanced_accuracy_score(self.d.y, pred)
        )
        self.assertAlmostEqual(row.macro_f1, f1_score(self.d.y, pred, average="macro"))
        self.assertAlmostEqual(row.loss, log_loss(self.d.y, self.p))
        self.assertEqual(row.moving_n, 4)
        self.assertEqual(row.moving_hit, 0.75)
        self.assertEqual(row.signals, 3)
        self.assertAlmostEqual(row.signal_hit, 2 / 3)
        self.assertEqual(row.signal_moving_hit, 1.0)

    def test_delay_denominators(self):
        day, _ = totals(self.d, self.p, self.cuts)
        row = summarize(day.assign(model="toy"), ["model"]).iloc[0]
        self.assertEqual(row.pairs, 2)
        self.assertEqual(row.paired_bp, 4.5)
        self.assertEqual(row.later_bp, -2)
        self.assertEqual(row.later_net_bp, -6.5)
        self.assertAlmostEqual(row.net_bp, -1 / 3)

    def test_prior_abstains(self):
        day, bins = totals(self.d, self.p, None)
        row = summarize(day.assign(model="toy"), ["model"]).iloc[0]
        self.assertIsNone(bins)
        self.assertEqual(row.signals, 0)
        self.assertTrue(np.isnan(row.moving_hit))
        self.assertTrue(np.isnan(row.signal_hit))

    def test_buckets_reconcile(self):
        day, bins = totals(self.d, self.p, self.cuts)
        s = confidence(bins.assign(model="toy", sample="holdout"))
        self.assertEqual(s.n.sum(), 6)
        self.assertAlmostEqual(s.coverage.sum(), 1)
        self.assertEqual(s.loc[s.bin == "90-95", "n"].item(), day.signals.sum())


if __name__ == "__main__":
    unittest.main()
