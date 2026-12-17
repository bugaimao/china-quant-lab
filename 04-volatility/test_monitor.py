"""Synthetic and aggregate checks for the fixed-budget lunch monitor."""

import unittest

import numpy as np
import pandas as pd

from alerts_v3 import measures, paired
from budget import ledger, slots
from features import FULL
from monitor import DIRECT, MODELS, prepare, rank_slots, replay
from recalibrate import recalibrate


def synthetic():
    rng = np.random.default_rng(71)
    days = pd.bdate_range("2018-01-02", periods=560)
    frame = pd.DataFrame(
        {"date": days.repeat(6), "code": np.tile(list("fedcba"), len(days))}
    )
    for key in FULL + ["target"]:
        frame[key] = rng.lognormal(size=len(frame))
    return frame


class MonitorTests(unittest.TestCase):
    def test_last_day_labels_never_enter_predictions(self):
        panel = synthetic()
        day = panel.date.max()
        before = replay(panel, day)
        panel.loc[panel.date == day, "target"] = np.nan
        after = replay(panel, day)
        pd.testing.assert_frame_equal(before, after)
        self.assertEqual(int(after.alert.sum()), 4)
        self.assertTrue(after.probability.between(0, 1).all())

    def test_threshold_and_history_exclude_today(self):
        panel = synthetic()
        day = panel.date.max()
        z = prepare(panel)
        a = z[z.date == day]
        panel.loc[panel.date == day, "target"] = 1e9
        b = prepare(panel).loc[a.index]
        pd.testing.assert_frame_equal(a[DIRECT], b[DIRECT])
        past = panel[(panel.code == "c") & (panel.date < day)].target.clip(lower=1)
        self.assertAlmostEqual(
            a.loc[a.code == "c", "q90"].item(), past.tail(252).quantile(0.90)
        )

    def test_ties_by_code(self):
        panel = synthetic().tail(12)
        flags = rank_slots(panel, 1.0)
        self.assertEqual(set(panel.loc[flags, "code"]), set("abcd"))
        self.assertEqual(flags.sum(), 8)
        with self.assertRaises(ValueError):
            rank_slots(panel, np.nan)

    def test_limits_and_zero_event_days(self):
        panel = synthetic().tail(12)
        panel["event"] = [0] * 6 + [1] * 5 + [0]
        for name in MODELS:
            panel[name + "_flag"] = rank_slots(panel, 1.0)
            panel[name] = 0.25
        panel["History"] = 0.25
        row = measures(panel).iloc[0]
        self.assertEqual(row.hits, 3)
        self.assertEqual(row.misses, 2)
        self.assertEqual(row.capacity, 4)
        self.assertEqual(row.capacity_recall, 0.75)
        self.assertEqual(row.precision, 3 / 8)
        self.assertEqual(row.recall, 3 / 5)
        self.assertTrue((paired(panel)[["lo", "hi", "delta"]] == 0).all().all())


class BudgetTests(unittest.TestCase):
    def test_cutoffs_and_credit(self):
        self.assertEqual(slots(0, 2), (4, 0))
        self.assertEqual(slots(2, 2), (6, 0))
        self.assertEqual(slots(5, 2), (8, 1))
        self.assertEqual(slots(12, 0.75), (4, 12))
        self.assertEqual(slots(4, 0.75), (3, 5))
        self.assertEqual(slots(4, 1.5), (4, 4))
        with self.assertRaises(ValueError):
            slots(-1, 2)

    def test_prefix_and_reset(self):
        dates = pd.to_datetime(
            [
                "2025-12-25",
                "2025-12-26",
                "2025-12-29",
                "2025-12-30",
                "2025-12-31",
                "2026-01-05",
            ]
        )
        df = pd.DataFrame(
            {
                "date": dates.repeat(9),
                "code": np.tile(np.arange(9), 6),
                "market_shock": np.repeat([0.4, 0.3, 2, 0.2, 0.3, 2], 9),
            }
        )
        t = ledger(df, 12)
        self.assertEqual(t.slots.tolist(), [3, 3, 6, 3, 3, 4])
        self.assertEqual(t.balance.tolist(), [1, 2, 0, 1, 2, 0])
        pd.testing.assert_frame_equal(t.iloc[:-1], ledger(df.iloc[:-9], 12))

    def test_rank_preserved(self):
        history = pd.DataFrame(
            {
                "probability": [0.05, 0.1, 0.4, 0.6, 0.7, 0.9],
                "event": [0, 0, 0, 1, 0, 1],
            }
        )
        p, slope, _ = recalibrate(history, np.array([0.1, 0.4, 0.7]))
        self.assertGreater(slope, 0)
        self.assertTrue((np.diff(p) > 0).all())


if __name__ == "__main__":
    unittest.main()
