"""Cutoff, payout, and chronology tests for fixed-ranking Top-K research."""

import unittest

import numpy as np
import pandas as pd

from scripts.research.frequency90_topk_walkforward import (
    build_daily, choose_k, marginal_ranks, metrics, rank_before_target,
)
from src.data_loader import NUMBER_COLUMNS
from src.diagnostics import evaluate_payouts


class Frequency90TopKTests(unittest.TestCase):
    def test_ranking_uses_only_earlier_calendar_window(self):
        dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-04-01"])
        counts = np.zeros((3, 100), dtype=int)
        counts[0, 9], counts[1, 2], counts[2, 9] = 27, 27, 27
        order = rank_before_target(dates, counts, pd.Timestamp("2024-04-01"), 90)
        self.assertEqual(order[0], 2)
        self.assertEqual(order[1], 0)  # Target-day count at 09 cannot enter.
        self.assertNotEqual(order[0], 9)

    def test_daily_k_prefixes_preserve_repeated_occurrences(self):
        dates = pd.date_range("2023-01-01", periods=92)
        counts = np.zeros((92, 100), dtype=np.uint8)
        counts[:-1, 0] = 27
        counts[-1, 0], counts[-1, 1], counts[-1, 2] = 2, 1, 24
        frame = pd.DataFrame(counts, index=dates, columns=NUMBER_COLUMNS)
        config = {"candidate_k": list(range(1, 11)), "decision_history_start_year": 2023,
                  "test_end_year": 2023, "ranking_window_calendar_days": 90,
                  "stake_per_number_vnd": 27000, "gross_payout_per_occurrence_vnd": 99000}
        result = build_daily(frame, config)
        self.assertEqual(result.date.nunique(), 2)
        target = result.loc[result.date.eq(str(dates[-1].date()))].set_index("k")
        self.assertEqual(target.loc[1, "picks"], "00")
        self.assertTrue(target.loc[3, "picks"].startswith(target.loc[1, "picks"]))
        self.assertEqual(target.loc[1, "paid_occurrences"], 2)
        self.assertEqual(target.loc[1, "repeat_occurrences"], 1)
        self.assertEqual(target.loc[1, "net_profit_vnd"], 171000)
        config["test_start_year"] = 2023
        marginal = marginal_ranks(result, config)
        self.assertEqual(int(marginal.marginal_net_profit_vnd.sum()),
                         int(result.loc[result.k.eq(10), "net_profit_vnd"].sum()))

    def test_selection_uses_prior_years_and_ties_choose_smaller_k(self):
        config = {"lookback_years": 2, "minimum_prior_draws": 3,
                  "candidate_k": [1, 2, 3], "fallback_k_if_history_insufficient": 3}
        rows = []
        for date in pd.date_range("2022-12-29", periods=4):
            for k in (1, 2, 3):
                rows.append({"date": str(date.date()), "year": date.year,
                             "k": k, "net_profit_vnd": {1: -10, 2: 10, 3: 10}[k]})
        daily = pd.DataFrame(rows)
        self.assertEqual(choose_k(daily, 2023, config)["chosen_k"], 2)
        daily.loc[daily.year.eq(2023), "net_profit_vnd"] = 1000000
        self.assertEqual(choose_k(daily, 2023, config)["chosen_k"], 2)
        config["minimum_prior_draws"] = 4
        self.assertEqual(choose_k(daily, 2023, config)["chosen_k"], 3)

    def test_payout_and_drawdown_with_repeats(self):
        actual = np.zeros((2, 100), dtype=int)
        actual[0, 0], actual[0, 2] = 2, 25
        actual[1, 2] = 27
        selected = np.zeros_like(actual)
        selected[:, 0] = 1
        payout = evaluate_payouts(actual, selected, payout_mode="per_occurrence")
        self.assertEqual(payout.per_day.paid_occurrences.tolist(), [2, 0])
        self.assertEqual(payout.per_day.profit.tolist(), [171000, -27000])
        rows = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "k": [1, 1],
                             "paid_occurrences": [2, 0], "repeat_occurrences": [1, 0],
                             "hit": [1, 0], "stake_vnd": [27000, 27000],
                             "receipts_vnd": [198000, 0], "net_profit_vnd": [171000, -27000]})
        summary = metrics(rows, "test", 2)
        self.assertEqual(summary["net_profit_vnd"], 144000)
        self.assertEqual(summary["max_drawdown_vnd"], 27000)
        self.assertEqual(summary["longest_losing_streak_draws"], 1)


if __name__ == "__main__":
    unittest.main()
