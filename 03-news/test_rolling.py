"""Small calendar and score examples for the reviewer queue."""

import unittest

import numpy as np

from corpus import Story, prepare
from rolling import paired, queue, split, support


class QueueTests(unittest.TestCase):
    def test_embargo(self):
        stories = [
            Story(day, "", "", "", "", "")
            for day in (
                "2021-12-24",
                "2021-12-25",
                "2022-01-01",
                "2022-03-31",
                "2022-04-01",
            )
        ]
        q1, q2 = list(split(stories))
        self.assertEqual(len(q1[1]), 1)
        self.assertEqual(q1[2], stories[2:4])
        self.assertEqual(q2[1], stories[:3])
        self.assertEqual(q2[2], stories[-1:])

    def test_support_sign(self):
        a = np.array([[1.0, 0.0, 2.0], [3.0, 4.0, 2.0]])
        np.testing.assert_array_equal(support(a, np.array([2, 0])), [1.0, -1.0])
        self.assertEqual(a[0, 2], 2.0)

    def test_carry_uses_same_daily_slots(self):
        days = np.array(["2023-01-01"] * 3 + ["2023-01-02"] + ["2023-01-03"] * 2)
        s = np.array([0.2, 0.1, 0.3, 2.0, 1.0, 0.2])
        np.testing.assert_array_equal(queue(days, s, 2), [0, 0, -1, 0, 0, 0])
        delay = queue(days, s, 2, 2)
        np.testing.assert_array_equal(delay, [0, 0, 1, -1, 0, 0])
        for d in np.unique(days):
            actual = days.astype("datetime64[D]") + delay
            used = ((delay >= 0) & (actual == np.datetime64(d))).sum()
            self.assertEqual(used, min(2, (days == d).sum()))

    def test_year_end_and_expiry(self):
        for pair in [("2022-12-31", "2023-01-01"), ("2023-01-01", "2023-01-04")]:
            days = np.array([pair[0], *pair])
            np.testing.assert_array_equal(
                queue(days, [0.1, 0.2, 4.0], 1, 2), [0, -1, 0]
            )

    def test_order_and_ties(self):
        with self.assertRaises(ValueError):
            queue(np.array(["2023-01-02", "2023-01-01"]), [1.0, 2.0], 1)
        days = np.array(["2023-01-01"] * 3)
        np.testing.assert_array_equal(queue(days, [0.2] * 3, 2), [0, 0, -1])

    def test_paired_null(self):
        days = np.array(["2023-01-01", "2023-01-02"])
        np.testing.assert_array_equal(paired(days, [0.0, 0.0], [1, 1]), [0.0, 0.0])

    def test_text_only_does_not_erase_company(self):
        docs = [
            {
                "data_id": i,
                "publish_time": "2023-03-01",
                "title": name,
                "content": "SH600001盈利上升",
                "company": [
                    {"company_name": name, "label_1": "财务", "sentiment": "正面"}
                ],
            }
            for i, name in enumerate(["甲甲公司", "乙乙公司"])
        ]
        self.assertEqual(len(prepare(docs)[0]), 1)
        self.assertEqual(len(prepare(docs, mask_reference_company=False)[0]), 2)


if __name__ == "__main__":
    unittest.main()
