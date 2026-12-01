"""Target cutoffs and shrinkage invariants for the exploratory structured rule."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.xsmb_tens_units_shrinkage import score_before_target


CONFIG = json.loads((Path(__file__).resolve().parents[1] /
                     "scripts/research/xsmb_tens_units_shrinkage_config.json").read_text())


class TensUnitsShrinkageTests(unittest.TestCase):
    def test_target_date_is_excluded_and_repeated_occurrences_preserved(self):
        dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
        counts = np.zeros((3, 100), dtype=int)
        counts[0, 7], counts[1, 18], counts[2, 91] = 27, 27, 27
        target = pd.Timestamp("2024-01-03")
        first = score_before_target(dates, counts, target, CONFIG)
        changed = counts.copy()
        changed[2] = 0
        changed[2, 19] = 27
        second = score_before_target(dates, changed, target, CONFIG)
        np.testing.assert_array_equal(first, second)
        self.assertAlmostEqual(first.sum(), 27)
        self.assertGreater(first[7], first[50])

    def test_future_draw_is_excluded_and_observed_day_window_is_calendar_based(self):
        dates = pd.to_datetime(["2023-01-01", "2024-01-01", "2024-01-02"])
        counts = np.zeros((3, 100), dtype=int)
        counts[:, 7] = 27
        scores = score_before_target(dates, counts, pd.Timestamp("2024-01-02"), CONFIG)
        self.assertAlmostEqual(scores.sum(), 27)
        altered = counts.copy()
        altered[0, 7], altered[0, 55] = 0, 27
        np.testing.assert_array_equal(scores, score_before_target(dates, altered, pd.Timestamp("2024-01-02"), CONFIG))


if __name__ == "__main__":
    unittest.main()
