"""Synthetic broker and market faults. No external services are used."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import pandas as pd

from example_orders import synthetic
from screen_orders import (
    ANCHOR,
    freeze,
    instrument_rules,
    load_json,
    make_plan,
    panel_window,
    preview_open,
    reconcile,
    validate_calendar,
)


class OrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.dates, cls.account, cls.master = synthetic()
        cls.day = cls.dates[-1]
        cls.plan = make_plan(
            cls.data, cls.dates, cls.account, cls.master, ANCHOR, cls.day
        )
        cls.ref = cls.plan["reference_settle"]
        cls.events, cls.result = preview_open(cls.plan, cls.day, cls.ref, cls.ref)

    def make(self, book=None, master=None):
        return make_plan(
            self.data,
            self.dates,
            book or self.account,
            self.master if master is None else master,
            ANCHOR,
            self.day,
        )

    def test_delayed_calendar_rejected(self):
        with self.assertRaises(ValueError):
            validate_calendar(self.dates + ["2016-01-06"], ANCHOR, "2016-01-06")
        with self.assertRaises(ValueError):
            validate_calendar(self.dates[::-1], ANCHOR, self.day)
        with self.assertRaises(ValueError):
            validate_calendar(self.dates[1:], ANCHOR, self.day)
        with self.assertRaises(ValueError):
            preview_open(self.plan, "2016-01-06", self.ref, self.ref)

    def test_bad_data(self):
        window, _ = validate_calendar(self.dates, ANCHOR, self.day)
        bad = self.data.copy()
        bad.loc[10, "prev"] += 1
        duplicate = pd.concat([self.data, self.data.iloc[:1]], ignore_index=True)
        future = self.data.copy()
        future.loc[11, "date"] = self.day
        for data in (
            bad,
            duplicate,
            future,
            self.data.loc[self.data.date != ANCHOR],
            self.data.loc[self.data.date != self.dates[15]],
            self.data.drop(index=[11]),
        ):
            with self.assertRaises(ValueError):
                panel_window(data, window)

    def test_book_and_master(self):
        for change in [
            {"equity_cny": 0},
            {"equity_cny": float("nan")},
            {"available_cny": -1},
            {"settlement_confirmed": False},
            {"as_of": self.day},
            {"pending_orders": 1},
            {"positions": {"bu1604": -1}},
            {"positions": {"bu1604": True}},
            {"positions": {"bu1604": 3, "bu1605": 2}},
            {"positions": {"zz1601": 1}},
        ]:
            with self.assertRaises(ValueError):
                self.make({**self.account, **change})
        for master in [
            self.master.iloc[:-1],
            self.master.assign(margin_rate=0),
            self.master.assign(max_lots=-1),
            self.master.assign(multiplier=123),
            self.master.assign(execution="2016-01-06"),
        ]:
            with self.assertRaises(ValueError):
                instrument_rules(
                    master, dict.fromkeys(self.master.code), ANCHOR, self.day
                )

    def test_forced_modes_and_limits(self):
        self.assertFalse(self.make({**self.account, "mode": "hold"})["orders"])
        self.assertFalse(self.make({**self.account, "mode": "exit"})["target"])
        no_cash = self.make({**self.account, "available_cny": 0})
        self.assertTrue(all(o["side"] == "CLOSE_LONG" for o in no_cash["orders"]))
        capped = self.make(master=self.master.assign(max_lots=2))
        self.assertLessEqual(max(capped["target"].values()), 2)
        banned = self.make(master=self.master.assign(open_allowed=0))
        self.assertTrue(all(o["side"] == "CLOSE_LONG" for o in banned["orders"]))
        self.assertLessEqual(self.plan["limits"]["stressed_gross"], 1.5)
        self.assertLessEqual(self.plan["limits"]["stressed_margin"], 0.4)

    def test_roll_and_gap(self):
        self.assertEqual(self.plan["screened_out"], ["ag", "au", "cu"])
        self.assertIn("bu1605", self.result["actual_from_reports"])
        self.assertNotIn("bu1604", self.result["actual_from_reports"])
        self.assertTrue(self.result["target_met"])
        for px in (None, 0, float("nan"), self.ref["bu1604"] * 1.05):
            events, result = preview_open(
                self.plan, self.day, self.ref, {**self.ref, "bu1604": px}
            )
            self.assertEqual(len(events), 2)
            self.assertFalse(result["target_met"])
            self.assertEqual(result["actual_from_reports"], {"bu1604": 12})
            self.assertEqual(list(result["states"].values()).count("BLOCKED"), 9)
        with self.assertRaises(ValueError):
            preview_open(self.plan, self.day, {}, self.ref)

    def test_partial_duplicate_and_reject(self):
        partial = {**self.events[0], "state": "PARTIAL", "filled": 3, "event_id": "p"}
        check = reconcile(self.plan, self.day, [partial, partial])
        self.assertEqual(check["actual_from_reports"]["ag1605"], 5)
        self.assertIn("WAIT_CLOSE", check["states"].values())
        self.assertEqual(
            reconcile(self.plan, self.day, [partial] + self.events), self.result
        )
        self.assertEqual(reconcile(self.plan, self.day, self.events * 2), self.result)
        for reports in [
            [partial, {**partial, "filled": 4}],
            [partial, {**partial, "filled": 2, "event_id": "z"}],
            [{**self.events[0], "filled": 2000}],
            [{**self.events[0], "plan_hash": "stale"}],
            [self.events[2]],
            [self.events[0], {**self.events[0], "event_id": "dup"}],
        ]:
            with self.assertRaises(ValueError):
                reconcile(self.plan, self.day, reports)

    def test_tamper_or_conflicting_snapshot(self):
        changed = deepcopy(self.plan)
        changed["orders"][0]["lots"] += 1
        with self.assertRaises(ValueError):
            reconcile(changed, self.day, [])
        with tempfile.TemporaryDirectory() as folder:
            dest = freeze(self.plan, Path(folder))
            self.assertEqual(dest, freeze(self.make(), Path(folder)))
            amended = self.make({**self.account, "available_cny": 1})
            with self.assertRaises(ValueError):
                freeze(amended, Path(folder))
            self.assertEqual(load_json(dest), self.plan)
            bad = Path(folder) / "book.json"
            bad.write_text('{"key":1,"key":2}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json(bad)

    def test_pre_delivery_override(self):
        bars, _, book, master = synthetic()
        cal = list(pd.bdate_range(end="2016-03-15", periods=121).strftime("%Y-%m-%d"))
        bars["date"] = bars.date.map(dict(zip(self.dates[:-1], cal)))
        master = master.assign(as_of="2016-03-15", execution="2016-03-16")
        book["as_of"] = "2016-03-15"
        doc = make_plan(
            bars, cal + ["2016-03-16"], book, master, "2016-03-15", "2016-03-16"
        )
        self.assertEqual(doc["status"], "EXPIRY_EXIT")
        self.assertEqual(doc["target"], {"ag1605": 8})
        self.assertEqual(doc["orders"][0]["code"], "bu1604")

    def test_phase(self):
        bars = self.data.copy()
        last = bars.loc[bars.date.eq(ANCHOR)].copy()
        last["prev"] = last.settle
        last["date"] = self.day
        bars = pd.concat([bars, last], ignore_index=True)
        doc = make_plan(
            bars,
            self.dates + ["2016-01-06"],
            {**self.account, "as_of": self.day},
            self.master.assign(as_of=self.day, execution="2016-01-06"),
            self.day,
            "2016-01-06",
        )
        self.assertEqual(doc["phase"], 1)
        self.assertEqual(doc["orders"], [])


if __name__ == "__main__":
    unittest.main()
