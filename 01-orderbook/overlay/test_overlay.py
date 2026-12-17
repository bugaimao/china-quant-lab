"""Synthetic tape tests. All fixtures are invented."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import overlay as sim


def tape():
    morning = pd.date_range(
        "2023-08-28 09:30:15", periods=62, freq="15s", tz="Asia/Shanghai"
    )
    afternoon = pd.date_range(
        "2023-08-28 14:40:15", periods=3, freq="15s", tz="Asia/Shanghai"
    )
    t = morning.append(afternoon)
    q = pd.DataFrame(
        {
            "available_at": t,
            "source_event_time": t,
            "symbol": "000001.SZ",
            "stale": False,
            "missing_depth": False,
        }
    )
    q["bid_price_1"] = 20.0
    q.loc[58:61, "bid_price_1"] = [20.8, 20.6, 20.5, 20.4]
    q["ask_price_1"] = q.bid_price_1 + 0.01
    for i in range(1, 6):
        q[f"bid_volume_{i}"] = 1200
        q[f"ask_volume_{i}"] = 1800
    return q


def read(q):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "000001.SZ.parquet"
        q.to_parquet(path, index=False)
        return sim.extract(path).iloc[0].to_dict()


class TestOverlay(unittest.TestCase):
    def test_stock_sale_uses_fresh_bid_at_lock(self):
        q = tape()
        q.loc[62:, "ask_price_1"] = np.nan
        q.loc[62:, "missing_depth"] = True
        q.loc[62:, "bid_price_1"] = 21.0
        r = read(q)
        t = sim.execute(r, sim.Config("continued", gate="buy"))
        self.assertFalse(t["failed"])
        self.assertAlmostEqual(t["gross"], (21.0 - 20.51) * 900)
        self.assertTrue(sim.execute(r, sim.CASES[0])["failed"])

    def test_locked_loss_and_mark(self):
        q = tape()
        q.loc[62:, "missing_depth"] = True
        q.loc[62:, "bid_price_1"] = np.nan
        r = read(q)
        t = sim.execute(r, sim.Config("continued", gate="buy"))
        self.assertTrue(t["failed"])
        self.assertAlmostEqual(t["gross"], -20.51 * 900 * 0.2)
        m = sim.execute(r, sim.Config("mark", gate="buy", failed_reserve=0))
        self.assertAlmostEqual(m["gross"], (20.01 - 20.51) * 900)

    def test_fee_schedule(self):
        self.assertAlmostEqual(sim.fees("2022-04-28", 10000, False), 5.2)
        self.assertAlmostEqual(sim.fees("2022-04-29", 10000, False), 5.1)
        self.assertAlmostEqual(sim.fees("2023-08-27", 10000, True), 15.1)
        self.assertAlmostEqual(sim.fees("2023-08-28", 10000, True), 10.1)
        self.assertAlmostEqual(sim.fees("2023-08-28", 30000, False), 7.8)

    def test_inventory(self):
        self.assertEqual(
            [sim.lot(m) for m in (1.0, 20.0, 20.1, 201.0)], [5000, 1000, 900, 0]
        )

    def test_no_future_feature(self):
        q = tape()
        first = read(q)
        q.loc[60:, "ask_price_1"] += 2.0
        second = read(q)
        for key in ["qty", "eligible", "shock", "pull", "imb", "spread", "mid"]:
            self.assertEqual(first[key], second[key])
        self.assertEqual(first["sale_15_100"], 20.5)
        self.assertEqual(first["sale_30_100"], 20.4)
        self.assertNotEqual(first["buy_15_100"], second["buy_15_100"])

    def test_touch_and_retry(self):
        q = tape()
        q.loc[62, "ask_volume_1"] = 100
        r = read(q)
        self.assertEqual(r["wait_15_100"], 15)
        self.assertNotIn("sale_15_50", r)
        trade = sim.execute(r, sim.CASES[0])
        self.assertTrue(trade["retry"])
        self.assertAlmostEqual(trade["gross"], 900 * (20.5 - 20.01))
        self.assertLess(trade["pnl"], trade["gross"])

    def test_stale_or_no_bid_yields_zero(self):
        q = tape()
        q.loc[60, "source_event_time"] = q.loc[59, "available_at"]
        self.assertFalse(sim.execute(read(q), sim.CASES[0])["filled"])
        q = tape()
        q.loc[60, "bid_volume_1"] = 0
        self.assertEqual(sim.execute(read(q), sim.CASES[0])["pnl"], 0)

    def test_unclosed_freezes_inventory(self):
        q = tape()
        q.loc[62:, "missing_depth"] = True
        q.loc[62:, "ask_price_1"] = np.nan
        r = read(q)
        r["relative"] = 200
        z = sim.replay(pd.DataFrame([r, {**r, "day": "2023-08-29"}]), sim.CASES[0])
        self.assertEqual(len(z), 1)
        self.assertTrue(z.failed.iloc[0])
        self.assertLess(z.pnl.iloc[0], -20.5 * 900 * 0.2)

    def test_past_only_grid(self):
        q = tape()
        q.loc[35, "source_event_time"] = q.loc[36, "available_at"]
        with self.assertRaises(ValueError):
            read(q)

    def test_median_excludes_bad_rows(self):
        x = pd.DataFrame(
            [
                {"day": "2022-01-01", "symbol": s, "shock": k, "eligible": s != "X"}
                for s, k in zip("ABCDX", [10, 20, 30, 150, 1000], strict=True)
            ]
        )
        self.assertEqual(sim.panel(x).relative.tolist(), [-15, -5, 5, 125])
        self.assertTrue(sim.panel(x.iloc[:3]).empty)

    def test_resampled_day_includes_unfilled(self):
        z = pd.DataFrame(
            {"day": ["2022-01-01"] * 2, "budget": [20000, 20000], "pnl": [40, 0]}
        )
        self.assertEqual(sim.bounds(z, ["2022-01-01"]), (10, 10, 1))


if __name__ == "__main__":
    unittest.main()
