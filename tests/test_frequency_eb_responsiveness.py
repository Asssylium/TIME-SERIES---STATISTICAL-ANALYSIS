"""Focused tests for the responsiveness comparison metrics."""

import unittest

import numpy as np

from scripts.research.compare_frequency_eb_responsiveness import _top3_metrics


class ResponsivenessMetricsTests(unittest.TestCase):
    def test_metrics_use_pick_sets_and_paid_occurrences(self):
        actual = np.zeros((4, 100), dtype=np.int16)
        actual[0, [0, 1]] = [2, 1]
        actual[1, 2] = 1
        actual[2, [1, 3]] = [1, 2]
        picks = np.array([
            [0, 1, 2],
            [2, 0, 1],
            [0, 1, 3],
            [4, 5, 6],
        ])

        metrics = _top3_metrics(actual, picks)

        self.assertEqual(metrics["paid_occurrences"], 7)
        self.assertEqual(metrics["unique_top3_sets"], 3)
        self.assertEqual(metrics["modal_set_share_pct"], 50.0)
        self.assertAlmostEqual(metrics["exact_repeat_transition_pct"], 100 / 3)
        self.assertAlmostEqual(metrics["mean_consecutive_overlap"], 5 / 3)

    def test_metrics_reject_mismatched_pick_rows(self):
        with self.assertRaises(ValueError):
            _top3_metrics(np.zeros((2, 100)), np.zeros((1, 3), dtype=int))


if __name__ == "__main__":
    unittest.main()
