"""Offline tests of portfolio constraints and multi-leg execution."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data_v2 import ALL
from engine import prepare, simulate, MULT
from learn import predict, FEATURES, screened_target
from audit_v2 import reconcile
from test_engine import fixture
from run_v2 import MASKS, balance, signal
from spread import match_pair


class PortfolioTests(unittest.TestCase):
    def test_industry_and_notionals(self):
        rng = np.random.default_rng(23)
        for _ in range(60):
            score = rng.normal(size=len(ALL))
            history = rng.normal(0, .005, (60, len(ALL)))
            w = balance(score, history)
            self.assertLessEqual(abs(w.sum()), 1e-12)
            self.assertLessEqual(abs(w).sum(), 1.5 + 1e-12)
            self.assertLessEqual(max(abs(w)), .30 + 1e-12)
            for mask in MASKS.values():
                self.assertLessEqual(abs(w[mask]).sum(), .55 + 1e-12)
            np.testing.assert_allclose(balance(score + .5, history), w, atol=1e-12)
            w2 = balance(score, history, omit="base")
            self.assertTrue((w2[MASKS["base"]] == 0).all())

    def test_no_signal_means_cash(self):
        x = np.random.default_rng(9).normal(0, .01, (60, len(ALL)))
        for score in [np.zeros(len(ALL)), np.full(len(ALL), np.nan)]:
            np.testing.assert_equal(balance(score, x), 0.)

    def test_trailing_signal(self):
        x = pd.DataFrame(np.random.default_rng(32).normal(size=(300, len(ALL))))
        y = signal(x)
        x.iloc[200:] += 10
        np.testing.assert_equal(y[:200], signal(x)[:200])
        self.assertTrue(np.isnan(y[:89]).all())

    def test_label_exit_embargo(self):
        rng = np.random.default_rng(2026)
        x = rng.normal(size=(200, len(ALL), len(FEATURES)))
        y = rng.normal(size=(200, len(ALL)))
        dates = np.arange(0, 1000, 5)
        initial, audit = predict(x, y, dates)
        self.assertTrue((audit.t - audit.last_exit == 4).all())
        self.assertTrue(np.isnan(initial[:101]).all())
        y[130:] *= -100
        revised, _ = predict(x, y, dates)
        np.testing.assert_allclose(initial[:132], revised[:132], equal_nan=True)
        self.assertFalse(np.allclose(initial[132:], revised[132:]))

    def test_independent_ledger(self):
        data = fixture()
        data["volume"] = 10000
        market = prepare(data, MULT)
        positions = {}
        daily = simulate(market, kind="long", position_log=positions, audit=True)
        audit = reconcile(market, positions, daily)
        self.assertLess(audit.peak_pnl_error.max(), .0001)
        daily.iloc[1, daily.columns.get_loc("net")] += .0001
        with self.assertRaises(ArithmeticError):
            reconcile(market, positions, daily)

    def test_matched_filter(self):
        history = np.random.default_rng(123).normal(0, .01, (60, len(ALL)))
        for label, mask in MASKS.items():
            keep = ~mask
            values = np.arange(len(ALL))
            screened = screened_target(values, history, keep)
            constant = screened_target(values, history, keep, False)
            self.assertEqual(np.count_nonzero(constant), keep.sum())
            self.assertEqual(np.count_nonzero(screened), keep.sum()-int(keep.sum()/4+.5))
            self.assertFalse(screened[mask].any())
            self.assertEqual(screened[np.flatnonzero(keep)[0]], 0)
            missing = np.full_like(values, np.nan, dtype=float)
            np.testing.assert_equal(screened_target(missing, history, keep), 0.)
            np.testing.assert_equal(screened_target(missing, history, keep, False), constant)

    def test_pair_netting(self):
        q = {k: SimpleNamespace(open=100, settle=100, volume=1000, left=3)
             for k in ("a","b","c")}
        old = {"a": 4, "b": -4}
        new = {"a": 4, "c": -4}
        end, gross, traded, participation, failed = match_pair(old, new, q, q, 10)
        self.assertEqual(end, new)
        self.assertEqual(gross, 0)
        self.assertEqual(traded, 8000)
        self.assertEqual(participation, .004)
        self.assertFalse(failed)

    def test_pair_missing_open_rejects_whole_roll(self):
        q = {k: SimpleNamespace(open=100, settle=100, volume=1000, left=3)
             for k in ("a","b","c")}
        old, new = {"a": 4, "b": -4}, {"b": 4, "c": -4}
        today = {**q, "a": SimpleNamespace(open=np.nan, settle=101, volume=0, left=2)}
        end, gross, amount, _, blocked = match_pair(old, new, q, today, 10)
        self.assertEqual(end, old)
        self.assertEqual(gross, 40)
        self.assertEqual(amount, 0)
        self.assertTrue(blocked)
        with self.assertRaises(ValueError):
            match_pair(old, {"a": 4}, q, q, 10)


if __name__ == "__main__":
    unittest.main()
