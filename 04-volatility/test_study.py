import unittest

import numpy as np
import pandas as pd

from features import AM, FULL, PM, make_daily, panel
from study import qlike, walk, weights


def bars():
    minutes = np.r_[AM, PM]
    dates = pd.date_range("2019-01-01", periods=36)
    times = dates.repeat(len(minutes)) + pd.to_timedelta(
        np.tile(minutes, len(dates)), unit="m"
    )
    return pd.DataFrame(
        {
            "timestamp": times,
            "volume": 20.0,
            "close": np.exp(np.tile(minutes >= PM[0], len(dates)) * 0.01),
        }
    )


class Protocol(unittest.TestCase):
    def test_zero_morning_volume(self):
        x = bars()
        x.loc[x.timestamp.dt.normalize() == x.timestamp.min().normalize(), "volume"] = 0
        self.assertEqual(len(make_daily(x)), 35)
        self.assertEqual(len(make_daily(x, active_only=False)), 36)

    def test_lunch_jump_once(self):
        z = make_daily(bars())
        np.testing.assert_allclose(z.target, 10000)
        np.testing.assert_allclose(z.am, 0)
        self.assertTrue(np.isnan(z.lag22.iloc[21]))
        self.assertAlmostEqual(z.lag22.iloc[22], 10000)

    def test_missing_target_does_not_drop_peer(self):
        x = bars()
        a = make_daily(x)
        b = make_daily(x.iloc[:-1])
        self.assertTrue(np.isnan(b.target.iloc[-1]))
        before = panel({"a": a, "b": a})
        after = panel({"a": a, "b": b})
        pd.testing.assert_frame_equal(before[FULL], after[FULL])

    def test_future_cannot_change_features(self):
        x = bars()
        a = make_daily(x)
        x.loc[x.index[-24:], "close"] *= 1.2
        b = make_daily(x)
        self.assertNotEqual(a.target.iloc[-1], b.target.iloc[-1])
        pd.testing.assert_frame_equal(
            a.drop(columns="target"), b.drop(columns="target")
        )

    def test_perfect_forecast(self):
        y = np.arange(1.0, 10.0)
        self.assertEqual(qlike(y, y).sum(), 0)
        val = pd.DataFrame({"HAR_AM": y, "Tree_full": y, "target": y})
        for w, factor in weights(val):
            self.assertAlmostEqual(factor, 1)

    def test_outer_target_is_never_fit(self):
        rng = np.random.default_rng(64)
        dates = pd.date_range("2017-01-01", "2020-12-31", freq="2D")
        z = pd.DataFrame(rng.uniform(size=(len(dates), len(FULL))), columns=FULL)
        z["date"], z["code"], z["target"] = dates, "a", 1 + z.am
        a, _ = walk(z, last=2020)
        z.loc[z.date.dt.year == 2020, "target"] *= 100
        b, _ = walk(z, last=2020)
        pd.testing.assert_frame_equal(
            a.drop(columns="target"), b.drop(columns="target")
        )


if __name__ == "__main__":
    unittest.main()
