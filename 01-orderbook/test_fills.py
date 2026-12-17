import json
import unittest
from pathlib import Path
from fill_audit import calculate
from execution_policy import decide, stamp


class FillTests(unittest.TestCase):
    def setUp(self):
        src = Path(__file__)
        self.r = json.loads(src.with_name("sample_fills.json").read_bytes())
        req = json.loads(src.with_name("sample_order.json").read_bytes())
        self.d = decide(
            {"base": 0, "trees": [], "version": "test", "cutoff": "2023-06-30"},
            req,
            stamp(self.r["arrival"]),
        )

    def test_sign_and_charges(self):
        out = calculate(self.d, self.r)
        self.assertAlmostEqual(out["full_cost_bp"], 1205 * 10000 / 500250)
        self.assertAlmostEqual(out["saving_vs_quoted_early_bp"], -200 * 10000 / 500250)
        self.d["side"] = self.r["side"] = "BUY"
        self.r["early_total_fen"] = 500755
        self.assertAlmostEqual(
            calculate(self.d, self.r)["saving_vs_quoted_early_bp"], 200 * 10000 / 500250
        )

    def test_missing_late_partial_early(self):
        for fills in [
            [],
            self.r["fills"][:1],
            [{**self.r["fills"][0], "at": "2023-09-05T10:02:15+08:00", "qty": 500}],
        ]:
            result = calculate(self.d, dict(self.r, fills=fills))
            self.assertEqual(result["status"], "REVIEW")
            self.assertIsNone(result["saving_vs_quoted_early_bp"])
        self.d["delay_seconds"] = 60
        self.d["earliest"] = "2023-09-05T10:01:00+08:00"
        self.assertEqual(calculate(self.d, self.r)["premature_shares"], 500)

    def test_invalid(self):
        for changes in [
            {"fees_fen": -1},
            {"bid_fen": 999},
            {"symbol": "000005.SZ"},
            {"fills": [self.r["fills"][1]] * 2},
        ]:
            self.assertRaises(ValueError, calculate, self.d, {**self.r, **changes})
        self.r["fills"][0]["qty"] = 301
        self.assertRaises(ValueError, calculate, self.d, self.r)
