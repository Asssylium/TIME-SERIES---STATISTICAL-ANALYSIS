"""Focused controls for the objective-by-refit replay."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.xsmb_objective_refit import refit_boundaries, summarize, training_at_boundary
from src.count_features import COUNT_TARGET
from src.diagnostics import evaluate_payouts


CONFIG = json.loads((Path(__file__).resolve().parents[1] /
                     "scripts/research/xsmb_objective_refit_config.json").read_text())


class ObjectiveRefitTests(unittest.TestCase):
    def test_complete_prior_target_groups_and_calendar_cutoff(self):
        origins = pd.to_datetime(["2022-12-30", "2022-12-31", "2023-01-01", "2023-12-30", "2023-12-31"])
        index = pd.MultiIndex.from_product([origins, [f"{n:02d}" for n in range(100)]])
        y = np.zeros((len(origins), 100), dtype=int)
        y[:, 7] = 27
        dataset = pd.DataFrame({"number_id": np.tile(np.arange(100), len(origins)), COUNT_TARGET: y.ravel()}, index=index)
        config = {"training_target_window_calendar_days": 365, "minimum_training_draws": 2}
        x, labels, groups, days = training_at_boundary(dataset, pd.Timestamp("2024-01-01"), config)
        self.assertEqual(len(x), 300)
        self.assertEqual(labels.sum(), 81)
        np.testing.assert_array_equal(groups, [100, 100, 100])
        self.assertEqual(days.tolist(), [pd.Timestamp("2022-12-31"), pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-30")])

    def test_annual_and_monthly_refits_are_calendar_locked(self):
        dates = pd.to_datetime(["2024-01-03", "2024-01-31", "2024-02-01", "2025-01-02"])
        self.assertEqual(refit_boundaries(dates, "annual"), [pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")])
        self.assertEqual(refit_boundaries(dates, "monthly"), [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01"), pd.Timestamp("2025-01-01")])

    def test_repeated_occurrences_and_payout(self):
        actual = np.zeros((1, 100), dtype=int)
        actual[0, 7], actual[0, 8] = 2, 25
        selected = np.zeros((1, 100), dtype=bool)
        selected[0, [7, 8, 9]] = True
        payout = evaluate_payouts(actual, selected, payout_mode="per_occurrence", stake=27000, gross_payout=99000).per_day
        self.assertEqual(int(payout.paid_occurrences[0]), 27)
        self.assertEqual(int(payout.profit[0]), 27 * 99000 - 3 * 27000)

    def test_all_arms_must_share_dates(self):
        names = ["frequency_90d", "poisson_annual", "poisson_monthly", "ranker_annual", "ranker_monthly"]
        rows = [{"date": "2024-01-01", "year": 2024, "strategy": name, "picks": "00 01 02",
                 "paid_occurrences": 1, "stake_vnd": 81000, "receipts_vnd": 99000, "net_profit_vnd": 18000}
                for name in names]
        rows.append({**rows[-1], "date": "2024-01-02"})
        with self.assertRaisesRegex(ValueError, "Unequal target dates"):
            summarize(pd.DataFrame(rows), CONFIG)


if __name__ == "__main__":
    unittest.main()
