"""Independent rank, budget, leakage and statistical invariants for the guarded study."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyze_v3 import bounds, hac
from data_v2 import ALL
from example_orders import synthetic
from replay_v3 import policy
from run_v2 import MASKS
from screen_orders import freeze, load_json, make_plan
from soft_model import tilt


class AttributionTests(unittest.TestCase):
    def test_tied_and_missing_ranks(self):
        np.testing.assert_allclose(tilt([2.0, 2.0, 1.0]), [1.25, 1.25, 0.5])
        np.testing.assert_equal(tilt([7.0, 7.0]), [1.0, 1.0])
        np.testing.assert_equal(tilt([np.nan, 1.0]), [0.5, 1.5])

    def test_each_budget_and_exclusion(self):
        rng = np.random.default_rng(19)
        for omit in [None, *MASKS]:
            score = rng.normal(size=len(ALL))
            history = rng.normal(0, 0.012, (60, len(ALL)))
            weights = {
                name: policy(name, score, -score, history, omit)
                for name in ("long", "screen", "allocation", "soft", "trend")
            }
            for w in weights.values():
                self.assertTrue((w >= 0).all())
                if omit:
                    self.assertTrue((w[MASKS[omit]] == 0).all())
            for mask in MASKS.values():
                for key, anchor in (("soft", "long"), ("allocation", "screen")):
                    self.assertAlmostEqual(
                        weights[key][mask].sum(), weights[anchor][mask].sum()
                    )
            if omit is None:
                self.assertEqual((weights["screen"] > 0).sum(), 9)
                self.assertEqual((weights["soft"] > 0).sum(), 12)

    def test_soft_slot_is_shared_but_hash_is_distinct(self):
        bars, calendar, book, master = synthetic()
        args = (bars, calendar, book, master, *calendar[-2:])
        screen = make_plan(*args)
        soft = make_plan(*args, strategy="soft")
        self.assertEqual(screen, make_plan(*args, strategy="screen"))
        self.assertEqual(soft["strategy"], "soft")
        self.assertEqual(soft["profile"], "guarded")
        self.assertEqual(soft["slot"], screen["slot"])
        self.assertNotEqual(soft["plan_hash"], screen["plan_hash"])
        self.assertEqual(len(soft["signal_weights"]), 12)
        self.assertEqual(len(soft["raw_target"]), 12)
        with tempfile.TemporaryDirectory() as folder:
            path = freeze(soft, Path(folder))
            self.assertEqual(path, freeze(soft, Path(folder)))
            with self.assertRaises(ValueError):
                freeze(screen, Path(folder))
            self.assertEqual(load_json(path), soft)
        with self.assertRaises(ValueError):
            make_plan(*args, strategy="unknown")

    def test_circular_bootstrap_against_direct_indices(self):
        values = np.random.default_rng(13).normal(size=79)
        starts = np.random.default_rng(994).integers(0, 79, (3000, 4))
        idx = ((starts[:, :, None] + np.arange(20)) % 79).reshape(3000, -1)[:, :79]
        expected = np.quantile(values[idx].mean(axis=1), [0.025, 0.975])
        np.testing.assert_allclose(bounds(values, 20), expected, atol=1e-13)

    def test_hac_against_full_kernel(self):
        rng = np.random.default_rng(31)
        x = rng.standard_normal((50, 3))
        y = rng.standard_normal(50)
        coef, se, _ = hac(y, x, 5)
        a = np.column_stack([np.ones(len(y)), x])
        estimate = np.linalg.lstsq(a, y, rcond=None)[0]
        np.testing.assert_allclose(coef, estimate)
        u = (y - a @ estimate)[:, None] * a
        kernel = np.maximum(
            0, 1 - np.abs(np.subtract.outer(np.arange(50), np.arange(50))) / 6
        )
        inv = np.linalg.inv(a.T @ a)
        cov = inv @ u.T @ kernel @ u @ inv * (50 / 46)
        np.testing.assert_allclose(se**2, np.diag(cov))
        with self.assertRaises(ValueError):
            hac(y, np.column_stack([x, x]), 5)


if __name__ == "__main__":
    unittest.main()
