import json
from pathlib import Path
import tempfile
import unittest
from datetime import datetime, timezone

import pandas as pd

from scripts.operations.score_shadow_model_comparison import (
    forecast_status,
    score_forecasts,
)
from scripts.research.freeze_shadow_forecast import validate_prospective_target


class ShadowModelComparisonTests(unittest.TestCase):
    def test_only_allows_current_day_before_deadline_for_recording(self) -> None:
        before_deadline = datetime(2026, 12, 8, 10, tzinfo=timezone.utc)
        validate_prospective_target(pd.Timestamp("2026-12-08"), before_deadline)
        with self.assertRaisesRegex(ValueError, "never backfilled"):
            validate_prospective_target(pd.Timestamp("2026-12-07"), before_deadline)
        after_deadline = datetime(2026, 12, 8, 11, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, "deadline"):
            validate_prospective_target(pd.Timestamp("2026-12-08"), after_deadline)

    def test_scores_common_settled_draw_and_keeps_future_day_pending(self) -> None:
        settled = {
            "target_date": "2026-11-22",
            "recorded_at_utc": "2026-11-22T07:24:07+00:00",
            "last_source_draw": "2026-11-21",
            "source_sha256": "snapshot-nov22",
            "forecasts": {
                "frequency90": {"top3": ["34", "48", "06"]},
                "no_number_id": {"top3": ["76", "72", "96"]},
            },
        }
        pending = {
            "target_date": "2026-12-08",
            "recorded_at_utc": "2026-12-08T04:35:09+00:00",
            "last_source_draw": "2026-12-07",
            "source_sha256": "snapshot-dec08",
            "paper_trial_comparison": {
                "baseline": "frequency90",
                "challenger": "no_number_id",
                "same_source_snapshot": True,
                "source_sha256": "snapshot-dec08",
            },
            "forecasts": {
                "frequency90": {"top3": ["04", "14", "75"]},
                "no_number_id": {"top3": ["09", "04", "03"]},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for record in (settled, pending):
                (path / f"{record['target_date']}.json").write_text(json.dumps(record), encoding="utf-8")
            actual = [0] * 100
            actual[48], actual[76], actual[96] = 1, 0, 2
            actuals = {"2026-11-22": actual, "2026-12-08": [1] * 100}
            daily, summary = score_forecasts(
                path, actuals, now=datetime(2026, 12, 8, 10, tzinfo=timezone.utc)
            )

        self.assertEqual(daily.status.tolist(), ["settled", "pending"])
        nov22 = daily.iloc[0]
        dec08 = daily.iloc[1]
        self.assertEqual(nov22.frequency90_paid_occurrences, 1)
        self.assertEqual(nov22.no_number_id_paid_occurrences, 2)
        self.assertEqual(nov22.frequency90_disagreeing_pick_occurrences, 1)
        self.assertEqual(nov22.no_number_id_disagreeing_pick_occurrences, 2)
        self.assertTrue(pd.isna(dec08.frequency90_paid_occurrences))
        self.assertTrue(pd.isna(dec08.no_number_id_paid_occurrences))
        self.assertEqual(summary["settled_paired_days"], 1)
        self.assertEqual(summary["pending_paired_days"], 1)
        self.assertEqual(summary["paid_occurrence_delta_challenger_minus_baseline"], 1)

    def test_rejects_timestamp_after_draw_deadline(self) -> None:
        invalid = {
            "target_date": "2026-11-22",
            "recorded_at_utc": "2026-11-22T11:00:00+00:00",
            "last_source_draw": "2026-11-21",
            "source_sha256": "snapshot",
            "forecasts": {
                "frequency90": {"top3": ["34", "48", "06"]},
                "no_number_id": {"top3": ["76", "72", "96"]},
            },
        }
        self.assertEqual(forecast_status(invalid)[0], "invalid")
        invalid["recorded_at_utc"] = "2026-11-21T10:59:00+00:00"
        self.assertEqual(forecast_status(invalid)[0], "invalid")
        invalid["recorded_at_utc"] = "2026-11-21T18:00:00+00:00"
        self.assertEqual(forecast_status(invalid)[0], "pending")


if __name__ == "__main__":
    unittest.main()
