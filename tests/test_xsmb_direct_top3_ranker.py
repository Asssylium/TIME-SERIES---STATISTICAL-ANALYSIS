"""Groupwise Top-3 objective, annual cutoff, and ranker fit tests."""

import unittest

import numpy as np
import pandas as pd

from scripts.research.xsmb_direct_top3_ranker import (
    fit_annual_ranker, soft_topk_objective, soft_topk_probabilities, training_groups,
)
from src.count_features import COUNT_TARGET


class DirectRankerTests(unittest.TestCase):
    def test_soft_top3_probabilities_and_count_gradient(self):
        scores = np.zeros((1, 100))
        probabilities = soft_topk_probabilities(scores, k=3, temperature=1)
        self.assertAlmostEqual(probabilities.sum(), 3, places=10)
        labels = np.zeros(100)
        labels[7], labels[8] = 2, 25
        gradient, hessian = soft_topk_objective(labels, scores.ravel(), k=3,
                                                temperature=1, hessian_floor=.001)
        self.assertLess(gradient[7], gradient[9])
        self.assertLess(gradient[8], gradient[7])
        self.assertAlmostEqual(gradient.sum(), 0, places=10)
        self.assertTrue(np.all(hessian > 0))
        shifted = scores.copy()
        shifted[0, 7] += 1e-5
        loss = lambda value: -np.dot(labels, soft_topk_probabilities(value, k=3, temperature=1).ravel())
        self.assertAlmostEqual((loss(shifted) - loss(scores)) / 1e-5, gradient[7], places=5)

    def test_training_groups_use_complete_past_target_dates(self):
        origins = pd.to_datetime(["2023-12-28", "2023-12-29", "2024-01-01"])
        index = pd.MultiIndex.from_product([origins, [f"{n:02d}" for n in range(100)]],
                                           names=["date", "number"])
        labels = np.zeros((3, 100), dtype=int)
        labels[:, 1] = 27
        data = pd.DataFrame({"number_id": np.tile(np.arange(100), 3),
                             COUNT_TARGET: labels.ravel()}, index=index)
        config = {"training_target_window_calendar_days": 365, "minimum_training_draws": 2}
        x, y, groups, chosen_origins = training_groups(data, 2024, config)
        self.assertEqual(len(x), 200)
        self.assertEqual(y.sum(), 54)
        np.testing.assert_array_equal(groups, [100, 100])
        self.assertEqual(chosen_origins.max(), pd.Timestamp("2023-12-29"))

    def test_lightgbm_ranker_accepts_grouped_custom_objective(self):
        rng = np.random.default_rng(1)
        groups = np.full(12, 100)
        x = pd.DataFrame({"number_id": np.tile(np.arange(100), 12),
                          "signal": rng.normal(size=1200)})
        labels = np.zeros((12, 100), dtype=int)
        labels[:, 7], labels[:, 8] = 2, 25
        config = {"top_k": 3, "objective": {"soft_selection_temperature": 1.0,
                                             "hessian_floor": .001},
                  "model_parameters": {"n_estimators": 3, "num_leaves": 3,
                                       "min_child_samples": 5, "verbosity": -1,
                                       "random_state": 42, "n_jobs": 1}}
        model = fit_annual_ranker(x, labels.ravel(), groups, config)
        predictions = model.predict(x.iloc[:100])
        self.assertEqual(predictions.shape, (100,))
        self.assertTrue(np.isfinite(predictions).all())


if __name__ == "__main__":
    unittest.main()
