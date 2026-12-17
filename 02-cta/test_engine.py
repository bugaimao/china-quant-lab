"""Offline adversarial checks. Only synthetic quotes are used here."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from engine import CAPITAL, ROOTS, allocate, book_leg, contract_month, prepare, simulate


def fixture():
    days = pd.bdate_range("2015-06-01", "2016-02-12")
    rows = []
    for j, day in enumerate(days):
        for i, symbol in enumerate(ROOTS):
            for k, expiry in enumerate(["1605", "1609"]):
                settle = (100 + i) * (1 + k) * (1 + .001 * j)
                interest = 1000 if (j < 158) == (k == 0) else 200
                rows.append([day, symbol + expiry, symbol, settle, settle, interest, 100])
    return pd.DataFrame(rows, columns="date code root settle open oi volume".split())


class LedgerTests(unittest.TestCase):
    def test_two_leg_roll_no_basis_jump(self):
        a = book_leg(SimpleNamespace(open=101, settle=110), 100, 2, 0, 5, .035)
        b = book_leg(SimpleNamespace(open=200, settle=203), 200, 0, 1, 5, .035)
        self.assertEqual(a[1] + b[1], 25)
        self.assertEqual(a[2] + b[2], 2010)

    def test_reversal_and_rejection(self):
        q = SimpleNamespace(open=102, settle=103)
        self.assertEqual(book_leg(q, 100, -2, 3, 10, .035), (3, -10, 5100, False))
        self.assertEqual(book_leg(q, 100, -2, 3, 10, .015), (-2, -60, 0, True))
        q.open = np.nan
        self.assertEqual(book_leg(q, 100, 1, 0, 10, .035), (1, 30, 0, True))

    def test_expiry_and_sizing(self):
        self.assertEqual(contract_month("au2501") - contract_month("au2412"), 1)
        x = np.random.default_rng(3).normal(0, .002, (60, len(ROOTS)))
        w = allocate(np.ones(len(ROOTS)), x)
        self.assertLessEqual(np.abs(w).sum(), 1.5000001)
        self.assertLessEqual(np.abs(w).max(), .30)
        np.testing.assert_equal(allocate(np.zeros(len(ROOTS)), x), 0.)

    def test_chained_returns_and_accounting(self):
        m = prepare(fixture())
        self.assertLess(np.nanmax(abs(m.returns)), .002)
        x = simulate(m, kind="long", liquidate=True)
        self.assertEqual(x.turnover.iloc[0], 0.)
        self.assertGreater(x.turnover.iloc[1], 0.)
        self.assertEqual(x.exposure.iloc[-1], 0.)
        self.assertGreater(x.rolls.sum(), 0)
        np.testing.assert_allclose(x[ROOTS].sum(axis=1), x.net, atol=1e-10)
        np.testing.assert_allclose(x.gross - x.net, x.turnover * .0002, atol=1e-10)
        self.assertGreater((1 + x.net).prod() * CAPITAL, CAPITAL)

    def test_blocked_roll_holds_old_leg(self):
        data = fixture()
        m = prepare(data)
        # Reject all orders to close the near leg on the first roll date.
        baseline = simulate(m, kind="long")
        day = baseline[baseline.rolls > 0].index[0]
        mask = data.date.eq(day) & data.code.str.endswith("1605")
        data.loc[mask, "open"] = np.nan
        x = simulate(prepare(data), kind="long")
        self.assertEqual(x.loc[day, "rolls"], 0)
        self.assertEqual(x.loc[day, "rejected"], len(ROOTS))
        self.assertEqual(x.loc[day, "turnover"], 0)
        self.assertGreater(x.loc[day, "exposure"], 0)

    def test_no_future_rewrite(self):
        data = fixture()
        original = simulate(prepare(data), kind="trend", liquidate=False)
        mask = data.date > "2016-01-20"
        data.loc[mask, ["settle", "open"]] *= 1.5
        perturbed = simulate(prepare(data), kind="trend", liquidate=False)
        pd.testing.assert_frame_equal(original.loc[:"2016-01-20"], perturbed.loc[:"2016-01-20"])

    def test_no_same_day_fills(self):
        m = prepare(fixture())
        with self.assertRaises(ValueError):
            simulate(m, lag=0)
        x = simulate(m, kind="long", lag=2)
        self.assertEqual(x.turnover.iloc[:2].sum(), 0.)
        self.assertGreater(x.turnover.iloc[2], 0.)


if __name__ == "__main__":
    unittest.main()
