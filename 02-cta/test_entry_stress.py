import unittest
from types import SimpleNamespace

from replay_orders import execution_prices, replay


class FillClockTests(unittest.TestCase):
    def test_only_dependent_entries_are_shifted(self):
        plan = {
            "orders": [
                {"code": "ag1604", "depends_on": []},
                {"code": "ag1606", "depends_on": ["exit"]},
            ]
        }
        today = {
            "ag1604": SimpleNamespace(open=100, close=80),
            "ag1606": SimpleNamespace(open=105, close=115),
        }
        self.assertEqual(
            execution_prices(plan, today, False), {"ag1604": 100, "ag1606": 105}
        )
        self.assertEqual(
            execution_prices(plan, today, True), {"ag1604": 100, "ag1606": 115}
        )
        plan["orders"][1]["depends_on"] = []
        self.assertEqual(execution_prices(plan, today, True)["ag1606"], 105)

    def test_protect_reference(self):
        for guard, fee, delayed in [
            (True, -1, False),
            (False, 2, True),
            (False, 5, False),
        ]:
            self.assertRaises(
                ValueError,
                replay,
                None,
                None,
                1,
                guard,
                fee_bp=fee,
                delayed_entry=delayed,
            )
