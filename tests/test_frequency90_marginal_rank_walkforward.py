"""Date-cutoff, rank-gate, gap, and payout checks for marginal Top-K research."""

import unittest

import numpy as np
import pandas as pd

from scripts.research.frequency90_marginal_rank_walkforward import (
    choose_ranks, daily_rule, metrics, rank_outcomes, verify_payouts,
)
from src.data_loader import NUMBER_COLUMNS


class MarginalRankTests(unittest.TestCase):
    def setUp(self):
        self.config = {"candidate_ranks": list(range(1, 11)), "lookback_years": 2,
                       "minimum_prior_draws": 3, "test_start_year": 2023,
                       "test_end_year": 2023, "stake_per_number_vnd": 27000,
                       "gross_payout_per_occurrence_vnd": 99000,
                       "uncertainty": {"block_length_draws": 2, "resamples": 400,
                                       "one_sided_familywise_alpha": .05, "seed": 12}}

    def prior(self):
        rows = []
        for date in pd.date_range("2022-12-29", periods=4):
            for rank in range(1, 11):
                rows.append({"date": str(date.date()), "year": date.year,
                             "rank": rank, "number": f"{rank:02d}",
                             "rank_occurrences": int(rank in (1, 7)) if date.year == 2022 else 0})
        return pd.DataFrame(rows)

    def test_rank_gate_can_skip_middle_and_ignore_target_year(self):
        frame = self.prior()
        choice, detail = choose_ranks(frame, 2023, self.config)
        self.assertEqual(choice["selected_ranks"], "1 7")
        self.assertEqual(choice["prior_draws"], 3)
        self.assertTrue([row for row in detail if row["rank"] == 7][0]["selected"])
        frame.loc[frame.year.eq(2023), "rank_occurrences"] = 100
        self.assertEqual(choose_ranks(frame, 2023, self.config)[0]["selected_ranks"], "1 7")
        self.config["minimum_prior_draws"] = 4
        self.assertEqual(choose_ranks(frame, 2023, self.config)[0]["selected_ranks"], "")

    def test_abstains_when_no_rank_clears_bound(self):
        frame = self.prior()
        frame["rank_occurrences"] = 0
        choice, detail = choose_ranks(frame, 2023, self.config)
        self.assertEqual(choice["pick_count"], 0)
        self.assertEqual(choice["reason"], "no_rank_lower_bound_above_break_even")
        self.assertTrue(all(not row["selected"] for row in detail))

    def test_nested_topk_preserves_repeat_and_gapped_payout(self):
        topk = pd.DataFrame([{"date": "2023-01-01", "year": 2023, "k": k,
                              "picks": " ".join(f"{i:02d}" for i in range(1, k + 1)),
                              "paid_occurrences": 2 + (1 if k >= 7 else 0)}
                             for k in range(1, 11)])
        outcomes = rank_outcomes(topk)
        self.assertEqual(outcomes.loc[outcomes["rank"].eq(1), "rank_occurrences"].iloc[0], 2)
        self.assertEqual(outcomes.loc[outcomes["rank"].eq(7), "rank_occurrences"].iloc[0], 1)
        choice = pd.DataFrame([{"year": 2023, "selected_ranks": "1 7"}])
        result = daily_rule(outcomes, choice, self.config)
        self.assertEqual(result.picks.iloc[0], "01 07")
        self.assertEqual(result.paid_occurrences.iloc[0], 3)
        self.assertEqual(result.net_profit_vnd.iloc[0], 243000)
        actual = np.zeros((1, 100), dtype=np.uint8)
        actual[0, 1], actual[0, 7], actual[0, 99] = 2, 1, 24
        frequency = pd.DataFrame(actual, index=pd.to_datetime(["2023-01-01"]), columns=NUMBER_COLUMNS)
        verify_payouts(result, frequency, self.config)
        self.assertEqual(metrics(result)["max_drawdown_vnd"], 0)


if __name__ == "__main__":
    unittest.main()
