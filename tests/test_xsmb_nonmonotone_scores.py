"""Causal tier transitions, lag-1 count, whole-draw null, and paid repeats."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.xsmb_nonmonotone_scores import (
    date_shuffle_null, summarize_shuffle_null, tier_positions, transition_cumulative,
    transition_score_before_target, window_occurrences,
)
from src.data_loader import NUMBER_COLUMNS
from src.diagnostics import evaluate_payouts


CONFIG = json.loads((Path(__file__).resolve().parents[1] /
                     "scripts/research/xsmb_nonmonotone_scores_config.json").read_text())


class NonmonotoneScoresTests(unittest.TestCase):
    def test_tiers_partition_all_paid_slots(self):
        groups = tier_positions()
        self.assertEqual(sorted(np.concatenate(list(groups.values())).tolist()), list(range(27)))
        self.assertEqual(len(groups["prize3"]), 6)
        self.assertEqual(len(groups["special"]), 1)

    def test_tier_digit_score_uses_only_earlier_transitions(self):
        dates = pd.date_range("2024-01-01", periods=4)
        tails = np.tile(np.arange(27, dtype=np.int16), (4, 1))
        tails[1] = (tails[1] + 11) % 100
        tails[2] = (tails[2] + 22) % 100
        groups = tier_positions()
        spec = {**CONFIG, "digit_transition": {**CONFIG["digit_transition"],
                                                "minimum_training_transitions_per_tier": 1}}
        cumulative = transition_cumulative(dates, tails, groups)
        scores, training = transition_score_before_target(dates, tails, cumulative, dates[3], spec, groups)
        self.assertAlmostEqual(scores.sum(), 27)
        self.assertEqual(training["special"], 2)
        changed = tails.copy()
        changed[3] = 99
        other_cumulative = transition_cumulative(dates, changed, groups)
        other_scores, _ = transition_score_before_target(dates, changed, other_cumulative, dates[3], spec, groups)
        np.testing.assert_array_equal(scores, other_scores)

    def test_missing_calendar_day_does_not_create_transition(self):
        dates = pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-04"])
        tails = np.zeros((3, 27), dtype=np.int16)
        cumulative = transition_cumulative(dates, tails, tier_positions())
        self.assertEqual(int(cumulative[-1, 0, 0].sum()), 1)

    def test_lag1_uses_repeated_counts_and_lower_id_ties(self):
        previous = np.zeros(100, dtype=int)
        previous[[7, 8, 9]] = [2, 2, 1]
        self.assertEqual(np.argsort(-previous, kind="stable")[:3].tolist(), [7, 8, 9])
        actual = np.zeros((1, 100), dtype=int)
        actual[0, 7], actual[0, 8] = 2, 25
        selected = np.zeros((1, 100), dtype=bool)
        selected[0, [7, 8, 9]] = True
        payout = evaluate_payouts(actual, selected, payout_mode="per_occurrence",
                                  stake=27000, gross_payout=99000).per_day
        self.assertEqual(int(payout.paid_occurrences[0]), 27)

    def test_null_selects_best_window_within_each_permutation(self):
        dates = pd.date_range("2023-01-01", periods=366)
        counts = np.zeros((len(dates), 100), dtype=np.uint8)
        counts[np.arange(len(dates)), np.arange(len(dates)) % 100] = 27
        frame = pd.DataFrame(counts, index=dates, columns=NUMBER_COLUMNS)
        spec = {**CONFIG, "date_shuffle_null": {**CONFIG["date_shuffle_null"], "permutations": 5}}
        targets = pd.DatetimeIndex([dates[-1]])
        permutations, summary = date_shuffle_null(frame, targets, spec)
        columns = [f"paid_{window}d" for window in CONFIG["date_shuffle_null"]["windows_calendar_days"]]
        self.assertEqual(len(permutations), 5)
        np.testing.assert_array_equal(permutations.best_paid_occurrences, permutations[columns].max(axis=1))
        observed = window_occurrences(dates, counts, targets, CONFIG["date_shuffle_null"]["windows_calendar_days"], 3)
        self.assertEqual(summary["observed_paid_by_window"]["90"], observed[90])

    def test_fixed_window_tail_is_separate_from_best_window_tail(self):
        frame = pd.DataFrame({"paid_90d": [8, 9, 10, 11],
                              "best_paid_occurrences": [10, 11, 12, 13]})
        summary = summarize_shuffle_null(frame, {90: 11, 30: 10}, [30, 90])
        self.assertEqual(summary["null_fixed_90d_mean_paid_occurrences"], 9.5)
        self.assertEqual(summary["null_fixed_90d_at_least_observed"], 1)
        self.assertEqual(summary["empirical_fixed_90d_tail_probability"], 2 / 5)
        self.assertEqual(summary["null_best_at_least_observed"], 3)
        self.assertEqual(summary["empirical_best_window_tail_probability"], 4 / 5)


if __name__ == "__main__":
    unittest.main()
