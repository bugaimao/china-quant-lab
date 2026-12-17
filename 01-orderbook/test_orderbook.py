"""Run without raw data via python -m unittest -v."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from download import FILES, verify
from experiment import BookNet, batch, daily_loss_difference, markouts
from quotes import FEATURES, WINDOW, features, sample_index, split


class QuoteTests(unittest.TestCase):
    def test_hash_refuses_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample"
            path.write_bytes(b"not a parquet")
            with self.assertRaises(ValueError):
                verify(path, FILES[0]["sha256"])

    def test_timestamp_gap_breaks_window(self):
        t = np.arange(30) * 15
        t[14:] += 90 * 60
        ok = np.ones(30, bool)
        idx = sample_index(t, ok, ok)
        self.assertEqual(idx[0], WINDOW)
        self.assertTrue(np.all((idx < 13) | (idx >= 14 + WINDOW)))
        self.assertIn(14 + WINDOW, idx)

    def test_stale_input_and_unquoted_target(self):
        t = np.arange(30) * 15
        ok = np.ones(30, bool)
        quoted = ok.copy()
        ok[10] = False
        quoted[25] = False
        idx = sample_index(t, ok, quoted)
        self.assertIn(9, idx)  # stale but still two-sided target
        self.assertFalse(np.any((idx >= 10) & (idx <= 19)))
        self.assertNotIn(24, idx)

    def test_flow_and_depth(self):
        bid = np.array([[10, 9], [10, 9], [11, 10]], float)
        ask = bid + [2, 4]
        bv = np.array([[10, 20], [20, 20], [10, 5]], float)
        av = np.array([[10, 5], [10, 5], [12, 10]], float)
        x, mid, spread = features(bid, ask, bv, av, np.zeros(3))
        self.assertAlmostEqual(x[1, 0], 1 / 3)
        self.assertAlmostEqual(x[1, 4], 10 / 50)
        self.assertAlmostEqual(x[2, 4], 20 / 52)
        self.assertAlmostEqual(x[1, 9], 25 / 55)
        self.assertEqual(mid[2], 12)
        self.assertTrue(np.all(spread == 2))
        bv[2, 0] *= 100
        other = features(bid, ask, bv, av, np.zeros(3))[0]
        # Row zero is intentionally unavailable for prediction.
        np.testing.assert_array_equal(x[1], other[1])

    def test_model_ignores_future(self):
        x = torch.randn(15, len(FEATURES))
        net = BookNet().eval()
        ends = torch.tensor([9, 11])
        before = net(batch(x, ends))
        x[12:] += 100
        after = net(batch(x, ends))
        self.assertEqual(tuple(after.shape), (2, 3))
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_holdout(self):
        df = pd.DataFrame(
            {
                "symbol": [FILES[0]["symbol"], FILES[-1]["symbol"]] * 3,
                "day": pd.to_datetime(
                    ["2022-01-04"] * 2 + ["2023-01-03"] * 2 + ["2023-07-03"] * 2
                ),
            }
        )
        parts = split(df, 12)
        self.assertEqual([s.index.tolist() for s in parts], [[0], [2], [4], [5]])

    def test_cost_sign_and_delay(self):
        data = pd.DataFrame(
            {
                "move": [-2.0, 3.0, -50.0],
                "cross": [4.0, 3.0, 1.0],
                "delayed": [1.0, np.nan, 1.0],
            }
        )
        result = markouts(data, np.array([-0.9, 0.8, -0.1]), 0.5)
        self.assertEqual(result["same_grid_bp"], 2.5)
        self.assertEqual(result["paired_bp"], 2.0)
        self.assertEqual(result["delayed_bp"], -1.0)
        self.assertEqual(result["after_cross_bp"], -1.0)

    def test_paired_loss_sign(self):
        data = pd.DataFrame({"day": [1, 1, 2], "y": [1, 1, 1]})
        p = np.tile([0.1, 0.8, 0.1], (3, 1))
        q = np.tile([0.3, 0.4, 0.3], (3, 1))
        pair = daily_loss_difference(data, p, q)
        self.assertEqual(pair["win_days"], 2)
        self.assertAlmostEqual(pair["mean"], -np.log(2))


if __name__ == "__main__":
    unittest.main()
