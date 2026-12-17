"""Network-free tests. All headlines are invented fixtures."""

import unittest
from random import Random

import numpy as np

from corpus import History, Story, checked, mask, period, prepare, tickers
from model import Classifier, flags
from run import grouped_delta, review_stats


def fake(title, day="2022-01-01", code="SH600000", name="甲公司"):
    return {
        "data_id": title,
        "publish_time": day,
        "title": title,
        "content": code,
        "company": [{"company_name": name, "label_1": "财务", "sentiment": "正面"}],
    }


class CorpusTests(unittest.TestCase):
    def test_integrity(self):
        with self.assertRaises(ValueError):
            checked(b"[]")

    def test_tickers(self):
        self.assertEqual(
            tickers("ＳＺ００２００１、688001.sh、002001.SZ"), {"002001", "688001"}
        )
        self.assertFalse(
            tickers("600000.SZ 000001.SH 600000 5000000.SH XSH600001 SH6000019")
        )
        self.assertEqual(mask("SH600001盈利98.3%"), mask("000001.SZ盈利68%"))

    def test_annual_boundary(self):
        self.assertEqual(
            [period(d) for d in ["2021-12-31", "2022-01-01", "2023-01-01"]],
            ["train", "dev", "test"],
        )

    def test_prefix_search(self):
        rng = Random(42)
        history = History()
        history.add(set("ABCDE"))
        self.assertTrue(history.match(set("ABCD")))
        self.assertFalse(history.match(set("ABCF")))
        for _ in range(100):
            group = set(rng.sample(range(45), rng.randint(1, 44)))
            exists = any(
                len(group & old) / len(group | old) >= 0.8 for old in history.rows
            )
            self.assertEqual(exists, history.match(group))
            history.add(group)

    def test_future_template_does_not_replace_past(self):
        old = fake("甲公司归母净利大增78%")
        later = fake("乙公司归母净利大增12%", "2023-01-01", "SH600001", "乙公司")
        docs = [later, old, fake("作废", "NaT"), fake("合计", code="SH600002 SZ300005")]
        rows, counts = prepare(docs)
        self.assertEqual(rows, prepare([old])[0])
        self.assertEqual(counts["test_near"], 1)
        self.assertEqual(counts["missing_date"], 1)
        self.assertEqual(counts["not_one_code"], 1)

    def test_seen_is_frozen_at_end_of_dev(self):
        docs = [
            fake("突发投资纠纷", "2023-01-01"),
            fake("年度净利增长显著", "2023-02-20"),
        ]
        self.assertEqual([x.seen for x in prepare(docs)[0]], [False, False])


class ClassifierTests(unittest.TestCase):
    def test_review_threshold_tie(self):
        y = np.array(["正面", "负面", "负面"])
        pred = {
            "tone": np.array(["负面", "负面", "负面"]),
            "gap": np.array([0.1, 0.1, 0.9]),
        }
        stats = review_stats(y, pred, 0.1)
        self.assertEqual(stats["flagged"], 2)
        self.assertEqual(stats["flagged_errors"], 1)
        self.assertEqual(stats["unflagged_accuracy"], 1.0)

    def test_context(self):
        self.assertIn("亏损/negative_change", flags("亏损同比减少12%"))
        self.assertNotIn("净利/negative_change", flags("亏损同比减少12%"))
        self.assertIn("pct/minus", flags("净利润同比-45.1%"))

    def test_no_holdout_fit(self):
        rows = [
            Story("2021-10-01", "600000", s, s, t, t)
            for s, t in [
                ("净利润增厚", "A"),
                ("净利润预增", "A"),
                ("员工增持", "B"),
                ("拟增持", "B"),
            ]
        ]
        m = Classifier("semantic").fit(rows)
        result = m.predict([("罕见事件", "罕见内容")])
        self.assertEqual(result["tone"].shape, (1,))
        self.assertNotIn("罕", m.title.vocabulary_)
        self.assertNotIn("罕", m.doc.vocabulary_)

    def test_paired_identity(self):
        rows = [Story("2023-02-01", str(i // 2), "", "", "", "") for i in range(6)]
        y = np.array(["正面", "负面", "中立"] * 2)
        stats = grouped_delta(rows, y, y, y, "tone", reps=20)
        self.assertEqual(stats["codes"], 3)
        self.assertEqual([stats[k] for k in ("delta", "low", "high")], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
