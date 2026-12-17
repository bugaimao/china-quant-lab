import unittest

import numpy as np
import pandas as pd

from clock_controls import conditional
from clock_study import payoffs, policies
from execution_policy import combine


class ClockTest(unittest.TestCase):
    def test_predictions_do_not_consume_prices_after_arrival(self):
        f = np.array([-1, 1.0, 2, 2.0, 1.3, 3.0])
        s = np.array([5.0, 3.0, 0.0, 2.0, 1.3, 2.9])
        m = np.array([20.0, 10.0, 8.0, 10.0, 100.0, 4.0])
        for rule, a in policies(f, s, m).items():
            if rule in ("early", "original"):
                continue
            for i, result in enumerate(a):
                score, h = combine(f[i], s[i], m[i], rule)
                self.assertEqual(result, score > h)
        self.assertFalse(policies(f, s, m)["tick"][3])
        with self.assertRaises(ValueError):
            combine(2, 3, 10, "invalid")

    def test_failed_wait_is_not_charged_slip(self):
        raw, net, _ = payoffs(
            np.array([1.0, 5.0, np.nan, np.nan]), np.array([2.0, np.nan, 3.0, np.nan])
        )
        np.testing.assert_allclose(raw, [-1, -95, 97, 0])
        np.testing.assert_allclose(net, [-2, -95, 96, 0])

    def test_conditional_control(self):
        z = pd.DataFrame(
            {
                "fast": [2.0, 2.0, 0.0, 0.0],
                "slow": [2.0, 0.0, 4.0, 0.0],
                "mid": 20.0,
                "early": [4.0, 10.0, 5.0, 7.0],
                "late": 0.0,
                "early30": [4.0, 10.0, 5.0, 7.0],
                "late30": 0.0,
                "symbol": "sz",
                "day": 20231010,
                "side": [1, 1, -1, -1],
            }
        )
        a = conditional(z).set_index("rule")
        self.assertEqual(a.at["average", "extra"], 1)
        self.assertEqual(a.at["average", "removed"], 1)
        self.assertEqual(a.at["average", "actual"], 7 / 4)
        self.assertEqual(a.at["average", "matched"], 11 / 4)
        self.assertEqual(a.at["joint", "matched"], 6 / 4)
