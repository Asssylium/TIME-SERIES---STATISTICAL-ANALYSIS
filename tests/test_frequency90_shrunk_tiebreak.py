"""Cutoffs, tie-only behavior, and repeated payout for the fixed tie-break."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.frequency90_shrunk_tiebreak import rank_with_tiebreak
from scripts.research.frequency90_topk_walkforward import rank_before_target
from src.diagnostics import evaluate_payouts


CONFIG = json.loads((Path(__file__).resolve().parents[1] /
                     "scripts/research/frequency90_shrunk_tiebreak_config.json").read_text())


class ShrunkTieBreakTests(unittest.TestCase):
    def history(self, old_bonus: int):
        dates = pd.to_datetime(["2023-07-01", "2024-01-01", "2024-01-02"])
        counts = np.zeros((3, 100), dtype=int)
        counts[0, 3], counts[0, 99] = old_bonus, 27 - old_bonus
        counts[1, [0, 1, 2, 3, 4]] = [10, 8, 4, 4, 1]
        counts[2, 50] = 27
        return dates, counts, pd.Timestamp("2024-01-02")

    def test_long_history_changes_only_exact_primary_tie(self):
        dates, counts, target = self.history(27)
        baseline = rank_before_target(dates, counts, target, 90)
        candidate, short_counts, posterior = rank_with_tiebreak(dates, counts, target, CONFIG)
        np.testing.assert_array_equal(baseline[:3], [0, 1, 2])
        np.testing.assert_array_equal(candidate[:3], [0, 1, 3])
        self.assertGreaterEqual(posterior[3] - posterior[2], CONFIG["tiebreak_min_posterior_gap_occurrences_per_draw"])
        self.assertTrue(np.all(np.diff(short_counts[candidate]) <= 0))

    def test_weak_long_history_keeps_lower_number(self):
        dates, counts, target = self.history(1)
        candidate, _, _ = rank_with_tiebreak(dates, counts, target, CONFIG)
        np.testing.assert_array_equal(candidate[:3], [0, 1, 2])

    def test_target_result_cannot_change_forecast(self):
        dates, counts, target = self.history(27)
        first, _, _ = rank_with_tiebreak(dates, counts, target, CONFIG)
        altered = counts.copy()
        altered[2] = 0
        altered[2, 3] = 27
        second, _, _ = rank_with_tiebreak(dates, altered, target, CONFIG)
        np.testing.assert_array_equal(first, second)

    def test_repeated_occurrences_use_per_occurrence_payout(self):
        actual = np.zeros((1, 100), dtype=int)
        actual[0, 3], actual[0, 50] = 2, 25
        selected = np.zeros((1, 100), dtype=bool)
        selected[0, [3, 50, 51]] = True
        payout = evaluate_payouts(actual, selected, payout_mode="per_occurrence",
                                  stake=27000, gross_payout=99000).per_day
        self.assertEqual(int(payout.paid_occurrences[0]), 27)
        self.assertEqual(int(payout.profit[0]), 27 * 99000 - 3 * 27000)


if __name__ == "__main__":
    unittest.main()
