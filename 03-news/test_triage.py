import unittest

import numpy as np

from triage import measure, queues


class Triage(unittest.TestCase):
    def test_future_arrivals_do_not_displace_prior_choices(self):
        days = ["1", "1", "1", "2", "2", "3"]
        score = [1.0, 1.0, 2.0, 4.0, 0.0, 10.0]
        short = queues(days[:3], score[:3], 2)
        long = queues(days, score, 2)
        np.testing.assert_equal(short, long[:3])
        np.testing.assert_equal(long, [True, False, True, True, True, True])

    def test_random_baseline_is_matched_by_date(self):
        age = ["a"] * 10 + ["b"]
        bad = np.array([True, True] + [False] * 8 + [True])
        flags = queues(age, np.zeros(11), 1)
        stats = measure(age, bad, flags, np.ones(11, bool))
        self.assertAlmostEqual(stats["random_expected"], 1.2)
        self.assertEqual(stats["caught"], 2)
        self.assertAlmostEqual(stats["coverage"], 2 / 3)

    def test_bad_capacity(self):
        with self.assertRaises(ValueError):
            queues(["1"], [0], 0)


if __name__ == "__main__":
    unittest.main()
