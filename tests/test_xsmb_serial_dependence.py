"""Focused tests for frozen within-year serial-correlation inference."""

import unittest

import numpy as np
import pandas as pd

from scripts.research.xsmb_serial_dependence import average_autocorrelations, tail_table


class SerialDependenceTests(unittest.TestCase):
    def test_autocorrelation_uses_within_year_pairs(self):
        first = np.arange(100, dtype=float)
        second = first[::-1]
        counts = np.repeat(np.r_[first, second, 0.0][:, None], 100, axis=1)
        years = np.r_[np.full(100, 2020), np.full(100, 2021), 2022]
        actual = average_autocorrelations(counts, years, (1,))
        self.assertGreater(actual[0], .99)

    def test_single_year_matches_pearson_on_lagged_pairs(self):
        series = np.array([1., 4., 2., 9., 3., 8., 5.])
        counts = np.repeat(series[:, None], 100, axis=1)
        actual = average_autocorrelations(counts, np.full(len(series), 2020), (1,))
        self.assertAlmostEqual(actual[0], np.corrcoef(series[:-1], series[1:])[0, 1])

    def test_two_sided_tail_and_sum_use_the_same_shuffles(self):
        observed = np.array([2., 0., 0., 0., 0., 0.])
        shuffled = np.zeros((4, 6))
        shuffled[:, 0] = [0., .5, 1., 1.5]
        table = tail_table(observed, shuffled, "later")
        self.assertEqual(table.loc[0, "null_mean"], .75)
        self.assertEqual(table.loc[0, "null_at_least_as_extreme"], 0)
        self.assertEqual(table.loc[0, "add_one_two_sided_tail_probability"], .2)
        self.assertEqual(table.iloc[-1].lag_observed_draws, "sum")
        self.assertEqual(table.iloc[-1].add_one_two_sided_tail_probability, .2)


if __name__ == "__main__":
    unittest.main()
