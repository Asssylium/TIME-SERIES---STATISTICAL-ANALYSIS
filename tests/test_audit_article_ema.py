"""Check the exploratory EMA's forecast timing and calendar-gap decay."""

import unittest

import numpy as np
import pandas as pd

from scripts.research.audit_article_ema import HALF_LIFE_DAYS, causal_scores


class ArticleEmaTests(unittest.TestCase):
    def test_target_is_excluded_and_gap_uses_calendar_time(self) -> None:
        dates = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-12"])
        counts = np.zeros((3, 100), dtype=np.int64)
        counts[0, 0] = counts[1, 1] = counts[2, 2] = 27
        frequency, ema = causal_scores(dates, counts)
        self.assertEqual(frequency[0].sum(), 0)
        self.assertEqual(ema[0].sum(), 0)
        self.assertEqual(frequency[1, 0], 27)
        self.assertAlmostEqual(ema[1, 0], 27 * 2 ** (-1 / HALF_LIFE_DAYS))
        self.assertAlmostEqual(ema[2, 0], 27 * 2 ** (-11 / HALF_LIFE_DAYS))
        self.assertAlmostEqual(ema[2, 1], 27 * 2 ** (-10 / HALF_LIFE_DAYS))
        self.assertEqual(ema[2, 2], 0)
        changed = counts.copy()
        changed[2, 2] = 0
        changed[2, 3] = 27
        future_frequency, future_ema = causal_scores(dates, changed)
        np.testing.assert_array_equal(frequency, future_frequency)
        np.testing.assert_array_equal(ema, future_ema)


if __name__ == "__main__":
    unittest.main()
