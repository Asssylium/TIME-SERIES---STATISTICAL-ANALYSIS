import unittest

import pandas as pd

from scripts.research.frequency90_poisson_eb_tiebreak_backtest import summarize


class Frequency90PoissonEBBacktestTests(unittest.TestCase):
    def test_summarizes_changed_pick_appearances_and_paired_roi(self) -> None:
        daily = pd.DataFrame([{
            "date": "2026-01-01",
            "changed": True,
            "replaced_occurrences": 2,
            "replacement_occurrences": 1,
            "baseline_occurrences": 4,
            "variant_occurrences": 3,
        }])
        result = summarize(daily, "test")
        self.assertEqual(result["changed_days"], 1)
        self.assertEqual(result["replaced_pick_occurrences_on_changed_days"], 2)
        self.assertEqual(result["replacement_pick_occurrences_on_changed_days"], 1)
        self.assertEqual(result["changed_pick_occurrence_delta"], -1)
        self.assertEqual(result["top3_occurrence_delta"], -1)
        self.assertEqual(result["stake_vnd_each_rule"], 81_000)
        self.assertEqual(result["baseline_net_vnd"], 315_000)
        self.assertEqual(result["variant_net_vnd"], 216_000)


if __name__ == "__main__":
    unittest.main()
