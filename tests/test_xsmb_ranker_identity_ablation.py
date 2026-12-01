"""Identity-only ablation guards and paired payout tests."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.xsmb_ranker_identity_ablation import (
    fit_ranker, ranker_features, summarize,
)
from src.diagnostics import evaluate_payouts


CONFIG = json.loads((Path(__file__).resolve().parents[1] /
                     "scripts/research/xsmb_ranker_identity_ablation_config.json").read_text())


class IdentityAblationTests(unittest.TestCase):
    def test_only_explicit_id_is_removed(self):
        x = pd.DataFrame({"number_id": [17, 18], "candidate_tens": [1, 1],
                          "candidate_units": [7, 8], "rolling_rate_30d": [.2, .3]})
        without = ranker_features(x, with_id=False)
        self.assertEqual(without.columns.tolist(), ["candidate_tens", "candidate_units", "rolling_rate_30d"])
        self.assertEqual(ranker_features(x, with_id=True).columns.tolist(), x.columns.tolist())

    def test_no_id_ranker_can_fit_grouped_occurrence_target(self):
        rng = np.random.default_rng(7)
        groups = np.full(12, 100)
        x = pd.DataFrame({"number_id": np.tile(np.arange(100), 12),
                          "candidate_tens": np.tile(np.arange(100) // 10, 12),
                          "candidate_units": np.tile(np.arange(100) % 10, 12),
                          "history": rng.normal(size=1200)})
        labels = np.zeros((12, 100), dtype=int)
        labels[:, 7], labels[:, 18] = 2, 25
        config = {**CONFIG, "model_parameters": {**CONFIG["model_parameters"],
                                                   "n_estimators": 3, "min_child_samples": 5}}
        model = fit_ranker(x, labels.ravel(), groups, config, with_id=False)
        self.assertNotIn("number_id", model.feature_name_)
        self.assertTrue(np.isfinite(model.predict(ranker_features(x.iloc[:100], with_id=False))).all())

    def test_repeated_occurrences_are_paid_and_dates_must_match(self):
        actual = np.zeros((1, 100), dtype=int)
        actual[0, 7], actual[0, 18] = 2, 25
        selected = np.zeros((1, 100), dtype=bool)
        selected[0, [7, 18, 19]] = True
        payout = evaluate_payouts(actual, selected, payout_mode="per_occurrence", stake=27000, gross_payout=99000).per_day
        self.assertEqual(int(payout.paid_occurrences[0]), 27)
        self.assertEqual(int(payout.profit[0]), 27 * 99000 - 3 * 27000)
        rows = [{"date": "2024-01-01", "year": 2024, "strategy": name,
                 "paid_occurrences": 1, "stake_vnd": 81000, "receipts_vnd": 99000,
                 "net_profit_vnd": 18000} for name in CONFIG["arms"]]
        rows[-1]["date"] = "2024-01-02"
        with self.assertRaisesRegex(ValueError, "Unequal eligible dates"):
            summarize(pd.DataFrame(rows), CONFIG)


if __name__ == "__main__":
    unittest.main()
