"""Fixed change detector, leak cutoff, shrinkage gate and repeated payout."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.frequency90_change_point import (
    bh_detect, conditional_rate_pvalues, score_before_target,
)
from src.diagnostics import evaluate_payouts


CONFIG = json.loads((Path(__file__).resolve().parents[1] /
                     "scripts/research/frequency90_change_point_config.json").read_text())


class ChangePointTests(unittest.TestCase):
    def test_bh_screens_100_candidates(self):
        values = np.ones(100)
        values[7], values[8] = 1e-5, .02
        selected = bh_detect(values, .10)
        self.assertEqual(np.flatnonzero(selected).tolist(), [7])

    def test_conditional_test_uses_observed_draw_exposure(self):
        recent = np.zeros(100, dtype=int)
        older = np.zeros(100, dtype=int)
        recent[7] = 12
        older[7] = 0
        pvalues = conditional_rate_pvalues(recent, older, 30, 60)
        self.assertLess(pvalues[7], .001)
        self.assertEqual(pvalues[8], 1)

    def test_undetected_candidates_keep_baseline_and_target_cannot_leak(self):
        dates = pd.date_range("2024-01-01", periods=91)
        target = dates[-1]
        counts = np.zeros((91, 100), dtype=int)
        counts[:90, 7] = 27
        counts[90, 99] = 27
        scores, detected, details = score_before_target(dates, counts, target, CONFIG)
        self.assertFalse(detected.any())
        self.assertTrue(details["detection_eligible"])
        self.assertEqual(scores[7], 27)
        self.assertEqual(scores[8], 0)
        altered = counts.copy()
        altered[90] = 0
        altered[90, 7] = 27
        changed, _, _ = score_before_target(dates, altered, target, CONFIG)
        np.testing.assert_array_equal(scores, changed)

    def test_detected_shift_adapts_halfway_toward_recent_rate(self):
        dates = pd.date_range("2024-01-01", periods=91)
        counts = np.zeros((91, 100), dtype=int)
        counts[:60, 1] = 27
        counts[60:90, 7] = 27
        counts[90, 99] = 27
        scores, detected, details = score_before_target(dates, counts, dates[-1], CONFIG)
        self.assertTrue(detected[7])
        self.assertTrue(detected[1])
        self.assertEqual(details["detected_rising_endings"], 1)
        self.assertEqual(details["detected_falling_endings"], 1)
        self.assertAlmostEqual(scores[7], 9 + .5 * (27 - 9))
        self.assertAlmostEqual(scores[1], 18 + .5 * (0 - 18))
        self.assertEqual(scores[8], 0)

    def test_sparse_history_keeps_exact_baseline_score(self):
        dates = pd.to_datetime(["2024-01-01", "2024-02-01", "2024-02-02", "2024-02-03"])
        counts = np.zeros((4, 100), dtype=int)
        counts[0, 1] = 27
        counts[1:3, 7] = 27
        counts[3, 99] = 27
        scores, detected, details = score_before_target(dates, counts, dates[-1], CONFIG)
        self.assertFalse(details["detection_eligible"])
        self.assertFalse(detected.any())
        self.assertEqual(scores[1], 27 / 3)
        self.assertEqual(scores[7], 54 / 3)

    def test_repeated_paid_occurrences_reconcile(self):
        actual = np.zeros((1, 100), dtype=int)
        actual[0, 7], actual[0, 8] = 2, 25
        chosen = np.zeros((1, 100), dtype=bool)
        chosen[0, [7, 8, 9]] = True
        payout = evaluate_payouts(actual, chosen, payout_mode="per_occurrence",
                                  stake=27000, gross_payout=99000).per_day
        self.assertEqual(int(payout.paid_occurrences[0]), 27)
        self.assertEqual(int(payout.profit[0]), 27 * 99000 - 3 * 27000)


if __name__ == "__main__":
    unittest.main()
