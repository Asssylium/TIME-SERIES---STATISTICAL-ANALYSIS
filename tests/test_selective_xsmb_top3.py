"""Focused tests for the isolated selective Top-3 experiment."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.selective_xsmb_top3 import (
    build_daily, choose_year, frequency_scores, metrics,
)
from src.data_loader import NUMBER_COLUMNS
from src.diagnostics import evaluate_payouts


class SelectiveTop3Tests(unittest.TestCase):
    def test_frequency_excludes_target_and_obeys_calendar_cutoff(self):
        dates = pd.to_datetime(["2024-01-01", "2024-01-15", "2024-02-02"])
        counts = np.zeros((3, 100), dtype=int)
        counts[0, 1], counts[1, 2], counts[2, 3] = 27, 27, 27
        scores = frequency_scores(dates, counts, pd.Timestamp("2024-02-02"), [30, 90, 365], 0)
        self.assertEqual(scores[0, 1], 0)
        self.assertEqual(scores[0, 2], 27)
        self.assertEqual(scores[1, 3], 0)
        self.assertAlmostEqual(frequency_scores(dates, counts, pd.Timestamp("2024-02-02"),
                                              [30, 90, 365], 90)[0, 3], 90 * .27 / 91)

    def test_choice_ignores_current_year_and_abstains_below_adjusted_threshold(self):
        config = {"prior_years": 2, "minimum_prior_draws": 4, "top_k": 3,
                  "stake_per_number_vnd": 27000, "gross_payout_per_occurrence_vnd": 99000,
                  "uncertainty": {"block_length": 2, "resamples": 500,
                                  "familywise_one_sided_alpha": .05, "seed": 1}}
        rows = []
        for date in pd.date_range("2022-12-29", periods=4):
            for strategy in ("frequency_90d", "poisson_prize_90d"):
                rows.append({"date": str(date.date()), "year": date.year,
                             "strategy": strategy, "paid_occurrences": 0})
        frame = pd.DataFrame(rows)
        choice = choose_year(frame, 2023, config)
        self.assertEqual(choice["chosen"], "no_forecast")
        self.assertEqual(choice["prior_draws"], 3)
        config["minimum_prior_draws"] = 3
        self.assertEqual(choose_year(frame, 2023, config)["reason"],
                         "no_adjusted_lower_bound_above_break_even")
        frame.loc[frame.year.eq(2023), "paid_occurrences"] = 1000
        self.assertEqual(choose_year(frame, 2023, config)["chosen"], "no_forecast")
        frame.loc[frame.year.eq(2022) & frame.strategy.eq("poisson_prize_90d"),
                  "paid_occurrences"] = 2
        self.assertEqual(choose_year(frame, 2023, config)["chosen"], "poisson_prize_90d")

    def test_repeats_and_gross_payout_reconcile(self):
        actual = np.zeros((1, 100), dtype=int)
        actual[0, 0], actual[0, 1], actual[0, 2] = 2, 1, 24
        selected = np.zeros_like(actual)
        selected[0, [0, 1, 3]] = 1
        payout = evaluate_payouts(actual, selected, payout_mode="per_occurrence")
        self.assertEqual(payout.summary["occurrences"], 3)
        self.assertEqual(payout.summary["cost"], 81000)
        self.assertEqual(payout.summary["receipts"], 297000)
        self.assertEqual(payout.summary["profit"], 216000)
        frame = pd.DataFrame([{"date": "2024-01-01", "paid_occurrences": 3,
                               "repeat_occurrences": 1, "hit": 1,
                               "cost_vnd": 81000, "receipts_vnd": 297000,
                               "profit_vnd": 216000}])
        self.assertEqual(metrics(frame, "test", 1)["repeat_occurrences"], 1)

    def test_daily_cache_counts_repeated_occurrences(self):
        dates = pd.date_range("2023-01-01", periods=367)
        counts = np.zeros((len(dates), 100), dtype=np.uint8)
        counts[:, 99] = 27
        counts[-1, 0], counts[-1, 1], counts[-1, 99] = 2, 1, 24
        frame = pd.DataFrame(counts, index=dates, columns=NUMBER_COLUMNS)
        with tempfile.TemporaryDirectory() as temp:
            scores = np.zeros(100)
            scores[[0, 1, 3]] = [3, 2, 1]
            np.savez_compressed(Path(temp) / f"{dates[-1]:%Y-%m-%d}.npz", prize=scores)
            config = {"evaluation_start_year": 2024, "evaluation_end_year": 2024,
                      "prior_years": 0, "top_k": 3,
                      "frequency_windows_calendar_days": [30, 90, 365],
                      "uniform_prior_observed_days": [0],
                      "blend_candidates": {"equal": [1/3, 1/3, 1/3]},
                      "stake_per_number_vnd": 27000,
                      "gross_payout_per_occurrence_vnd": 99000}
            result = build_daily(frame, Path(temp), config)
        poisson = result.loc[result.strategy.eq("poisson_prize_90d")].iloc[0]
        self.assertEqual(poisson.paid_occurrences, 3)
        self.assertEqual(poisson.repeat_occurrences, 1)
        self.assertEqual(poisson.profit_vnd, 216000)


if __name__ == "__main__":
    unittest.main()
