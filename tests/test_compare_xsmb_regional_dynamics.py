from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scripts.research.compare_xsmb_regional_dynamics import (
    DrawPanel,
    _regional_counts,
    _serial_overlap,
    distribution_comparison,
)
from src.regional_prize_features import REGIONAL_PRIZE_COLUMNS


class HistoricalDynamicsComparisonTests(unittest.TestCase):
    def test_regional_counts_preserve_all_18_occurrences(self) -> None:
        row = {
            column: f"{index % 100:02d}"
            for index, column in enumerate(REGIONAL_PRIZE_COLUMNS)
        }
        source = pd.DataFrame([row, row])

        counts = _regional_counts(source)

        self.assertEqual(counts.shape, (2, 100))
        np.testing.assert_array_equal(counts.sum(axis=1), np.array([18, 18]))

    def test_between_filters_without_changing_draw_identity(self) -> None:
        counts = np.zeros((3, 100), dtype=np.int64)
        panel = DrawPanel(
            name="test",
            dates=pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"]),
            stations=np.array(["a", "b", "a"], dtype=object),
            counts=counts,
            outcomes_per_draw=18,
        )

        selected = panel.between(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"))

        self.assertEqual(selected.dates.tolist(), panel.dates[1:].tolist())
        self.assertEqual(selected.stations.tolist(), ["b", "a"])
        np.testing.assert_array_equal(selected.counts, panel.counts[1:])

    def test_distribution_comparison_is_zero_for_identical_panels(self) -> None:
        counts = np.tile(np.arange(1, 101, dtype=np.int64), (3, 1))
        dates = pd.date_range("2024-01-01", periods=3)
        left = DrawPanel("left", dates, np.array(["a"] * 3), counts, 5050)
        right = DrawPanel("right", dates, np.array(["b"] * 3), counts.copy(), 5050)

        result = distribution_comparison([left, right]).iloc[0]

        self.assertAlmostEqual(result["number_share_corr"], 1.0)
        self.assertAlmostEqual(result["max_share_difference_pp"], 0.0)
        self.assertAlmostEqual(result["cramers_v"], 0.0)

    def test_serial_pairs_never_cross_station_boundaries(self) -> None:
        counts = np.zeros((4, 100), dtype=np.int64)
        counts[0, 1] = counts[1, 1] = 18
        counts[2, 2] = counts[3, 2] = 18
        panel = DrawPanel(
            name="regional",
            dates=pd.DatetimeIndex(
                ["2024-01-01", "2024-01-08", "2024-01-02", "2024-01-09"]
            ),
            stations=np.array(["a", "a", "b", "b"], dtype=object),
            counts=counts,
            outcomes_per_draw=18,
        )

        overlap, _, _, pairs = _serial_overlap(
            panel, permutations=99, rng=np.random.default_rng(7)
        )

        self.assertEqual(pairs, 2)
        self.assertEqual(overlap, 1.0)


if __name__ == "__main__":
    unittest.main()
