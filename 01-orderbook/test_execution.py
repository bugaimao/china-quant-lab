import unittest

import numpy as np
import pandas as pd

from execution import FULL, TIMES, cost, first_price, sweep
from execution_eval import totals
from hurdle import placebo


class ExecutionTests(unittest.TestCase):
    def test_depth_and_partial(self):
        p = np.array([[10.0, 10.01], [11.0, 10.99], [10.0, 10.0]])
        v = np.array([[100, 400], [300, 500], [200, 299]])
        np.testing.assert_allclose(sweep(p, v), [10.008, 10.996, np.nan])
        self.assertTrue(np.isnan(sweep(p, v, fraction=0.25)).all())

    def test_retry_with_deadline(self):
        x = np.array(
            [[10.0, np.nan, 9.0, 8.0, np.nan], [2.0, np.nan, np.nan, np.nan, np.nan]]
        )
        px, i = first_price(x, 1)
        np.testing.assert_allclose(px, [9, np.nan])
        np.testing.assert_equal(i, [2, -1])
        self.assertTrue(np.isnan(first_price(x, 4)[0]).all())

    def test_fee_boundaries(self):
        date = np.array([20220428, 20220429, 20230825, 20230828])
        np.testing.assert_allclose(cost(10.0, 10.0, -1, date), [20.2, 20.1, 20.1, 15.1])
        np.testing.assert_allclose(cost(100.0, 100.0, 1, date), [2.7, 2.6, 2.6, 2.6])
        self.assertGreater(
            cost(10.0, 9.99, -1, 20230901), cost(10.0, 10.0, -1, 20230901)
        )

    def test_unfillable_in_denominator(self):
        z = pd.DataFrame(
            {
                "mid": [10.0, 12.0, 15.0],
                "early": [5.0, 3.0, 8.0],
                "late": [2.0, np.nan, 8.0],
            }
        )
        x = totals(z, np.array([True, True, False]), z.early, z.late)
        self.assertEqual(x.saved.sum(), -94)
        self.assertEqual(x.n.sum(), 3)
        self.assertEqual(x.changed.sum(), 1)
        self.assertEqual(x.right.sum(), 1)

    def test_matched_random_control(self):
        z = pd.DataFrame(
            {
                "day": [1, 1, 1],
                "side": [1, 1, -1],
                "early": [5, 7, 9],
                "late": [4, 5, 10],
            }
        )
        np.testing.assert_allclose(placebo(z, [True, False, True]), [0.5, 1.0, -1.0])

    def test_arrival_separation(self):
        self.assertFalse(
            set(FULL) & {"early", "late", "early_grid", "late_grid", "day", "symbol"}
        )
        self.assertEqual(len(TIMES), 45)
        self.assertGreaterEqual(min(np.diff(TIMES)), 5)
        self.assertTrue(all(t + 2 <= 690 or (t >= 780 and t + 2 < 897) for t in TIMES))
