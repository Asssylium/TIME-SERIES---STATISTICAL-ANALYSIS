"""Causal online vote, tie, and repeated-payout checks."""

import unittest

import numpy as np
import pandas as pd

from scripts.research.online_xsmb_top3_ensemble import (
    ADAPTIVE, EQUAL, adaptive_weights, add_payouts, replay, vote_top3,
)
from src.data_loader import NUMBER_COLUMNS


class OnlineEnsembleTests(unittest.TestCase):
    def setUp(self):
        self.config = {"model_order": ["frequency_90d", "frequency_365d", "poisson_prize_90d"],
                       "top_k": 3, "stake_per_number_vnd": 27000,
                       "gross_payout_per_occurrence_vnd": 99000,
                       "online_update": {"prior_settled_draws": 90,
                                         "recency_half_life_observed_draws": 30,
                                         "neutral_prior_draw_equivalents": 30,
                                         "softmax_temperature": 6.0}}

    def test_weights_use_only_prior_rewards_and_shrink_toward_equal(self):
        np.testing.assert_allclose(adaptive_weights(np.empty((0, 3)), self.config), [1/3] * 3)
        winning = np.tile([2.0, 0.0, 0.0], (40, 1))
        weights = adaptive_weights(winning, self.config)
        self.assertGreater(weights[0], weights[1])
        self.assertLess(weights[0], 1)
        np.testing.assert_allclose(weights.sum(), 1)

    def test_weighted_votes_can_combine_models_and_ties_use_number(self):
        picks = [np.array([1, 2, 3]), np.array([2, 4, 5]), np.array([6, 7, 8])]
        np.testing.assert_array_equal(vote_top3(picks, np.full(3, 1/3)), [2, 1, 3])
        weighted = vote_top3(picks, np.array([.1, .1, .8]))
        np.testing.assert_array_equal(weighted, [6, 7, 8])

    def test_target_reward_cannot_change_its_own_forecast(self):
        dates = ["2024-01-01", "2024-01-02"]
        picks = ["01 02 03", "04 05 06", "07 08 09"]
        rows = [{"date": date, "year": 2024, "strategy": model, "picks": choice,
                 "paid_occurrences": 2 if model == "frequency_90d" else 0}
                for date in dates for model, choice in zip(self.config["model_order"], picks)]
        model_daily = pd.DataFrame(rows)
        actual = np.zeros((2, 100), dtype=np.uint8)
        actual[:, 99] = 27
        frequency = pd.DataFrame(actual, index=pd.to_datetime(dates), columns=NUMBER_COLUMNS)
        first = replay(model_daily, frequency, self.config)
        changed = model_daily.copy()
        changed.loc[changed.date.eq(dates[0]), "paid_occurrences"] = [0, 0, 2]
        second = replay(changed, frequency, self.config)
        before = first.loc[first.date.eq(dates[0]) & first.strategy.eq(ADAPTIVE)].iloc[0]
        after = second.loc[second.date.eq(dates[0]) & second.strategy.eq(ADAPTIVE)].iloc[0]
        self.assertEqual(before.picks, after.picks)
        self.assertEqual(before.prior_settled_draws_used, 0)
        self.assertEqual(before.weight_frequency_90d, after.weight_frequency_90d)
        later_before = first.loc[first.date.eq(dates[1]) & first.strategy.eq(ADAPTIVE)].iloc[0]
        later_after = second.loc[second.date.eq(dates[1]) & second.strategy.eq(ADAPTIVE)].iloc[0]
        self.assertNotEqual(later_before.weight_frequency_90d, later_after.weight_frequency_90d)
        self.assertEqual(later_before.settled_through, dates[0])

    def test_ensemble_payout_preserves_repeated_occurrences(self):
        date = "2024-01-01"
        frequency_values = np.zeros((1, 100), dtype=np.uint8)
        frequency_values[0, [1, 2, 99]] = [2, 1, 24]
        frequency = pd.DataFrame(frequency_values, index=pd.to_datetime([date]), columns=NUMBER_COLUMNS)
        daily = pd.DataFrame([{"date": date, "year": 2024, "strategy": EQUAL,
                               "picks": "01 02 03", "paid_occurrences": 3}])
        settled = add_payouts(daily, frequency, self.config).iloc[0]
        self.assertEqual(settled.stake_vnd, 81000)
        self.assertEqual(settled.receipts_vnd, 297000)
        self.assertEqual(settled.net_profit_vnd, 216000)


if __name__ == "__main__":
    unittest.main()
