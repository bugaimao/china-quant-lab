import hashlib
import json
import sqlite3
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from execution_policy import FEATURES, decide, features, load_model, register, stamp


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.req = json.loads(
            Path(__file__).with_name("sample_order.json").read_bytes()
        )
        self.now = stamp(self.req["current"]["at"])
        self.model = {
            "version": "sz500-v1",
            "features": FEATURES,
            "cutoff": "2023-06-30",
            "trees": [[[0.0]]] * 100,
            "base": 1.0,
        }

    def choose(self):
        return decide(self.model, self.req, self.now)["delay_seconds"]

    def test_threshold_and_deadline(self):
        self.assertEqual(self.choose(), 15)
        self.model["base"] = 1.001
        self.assertEqual(self.choose(), 60)
        d = decide(self.model, self.req, self.now)
        self.assertEqual(stamp(d["expires"]) - self.now, timedelta(seconds=120))

    def test_equivalent_midprices(self):
        def book(bid, ask):
            return ([[bid, 1500]], [[ask, 750]])

        for tick in range(100, 3500):
            x = features(book(tick, tick + 3), book(tick + 1, tick + 2), 1, 600)
            self.assertEqual(x[1], 0)
            self.assertEqual(x[10], 0)

    def test_idempotent_parent(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        self.assertTrue(
            register(db, self.model, "abc", self.req, self.now)["new_decision"]
        )
        self.assertFalse(
            register(db, self.model, "abc", self.req, self.now)["new_decision"]
        )
        self.req["side"] = "BUY"
        with self.assertRaisesRegex(ValueError, "conflict"):
            register(db, self.model, "abc", self.req, self.now)

    def test_check_event_clock(self):
        for seconds in (-16, 1):
            self.req["current"]["event"] = (
                self.now + timedelta(seconds=seconds)
            ).isoformat()
            self.assertRaises(ValueError, self.choose)

    def test_order_protection(self):
        for key, value in [
            ("shares", 100),
            ("symbol", "000012.SZ"),
            ("sellable", 499),
            ("risk_approved", False),
            ("session_open", False),
            ("side", "SHORT"),
        ]:
            self.assertRaises(
                ValueError, decide, self.model, {**self.req, key: value}, self.now
            )

    def test_latency_bound(self):
        for offset in (-1, 15, 80):
            self.assertRaises(
                ValueError,
                decide,
                self.model,
                self.req,
                self.now + timedelta(seconds=offset),
            )

    def test_invalid_quotes(self):
        for book in (
            [],
            [[1000, 0]],
            [[100, 1], [110, 1]],
            [[1002, 50]],
            [[100.0, 30]],
        ):
            self.req["current"]["bid"] = book
            self.assertRaises(ValueError, self.choose)

    def test_hash_and_damaged_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.json"
            self.model["trees"][0] = [[0, 1.0, 0, 1, False], [1.0]]
            p.write_text(json.dumps(self.model))
            self.assertRaises(ValueError, load_model, p, "abc")
            self.assertRaises(
                ValueError, load_model, p, hashlib.sha256(p.read_bytes()).hexdigest()
            )
