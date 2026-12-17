import unittest
import numpy as np
import pandas as pd

from alerts import MODELS, mark, measure


class AlertTests(unittest.TestCase):
    def test_cutoff_excludes_today(self):
        days = pd.date_range("2024-01-01", periods=254)
        x = pd.DataFrame(
            {
                "date": days.repeat(6),
                "code": np.tile(list("abcdef"), len(days)),
                "target": np.repeat(1.0, len(days) * 6),
            }
        )
        for k in MODELS:
            x[k] = np.tile(np.arange(1, 7), len(days))
        x.loc[x.date == days[-2], "target"] = 50.0
        z = mark(x)
        self.assertEqual(len(z), 12)
        self.assertEqual(z.q90.max(), 1.0)
        self.assertEqual(z.event.sum(), 6)
        self.assertEqual(set(z.loc[z.Risk_alert, "code"]), set("cdef"))
        t = measure(z).iloc[0]
        self.assertEqual(t.alerts, 8)
        self.assertEqual(t.hits, 4)
        self.assertAlmostEqual(t.precision, 0.5)

    def test_high_current_target_cannot_change_ranking(self):
        x = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=253).repeat(6),
                "code": np.tile(list("abcdef"), 253),
                "target": 1.0,
            }
        )
        for k in MODELS:
            x[k] = 1.0
        before = mark(x)
        x.loc[x.index[-1], "target"] = 1e8
        after = mark(x)
        pd.testing.assert_frame_equal(
            before.filter(like="_alert"), after.filter(like="_alert")
        )
