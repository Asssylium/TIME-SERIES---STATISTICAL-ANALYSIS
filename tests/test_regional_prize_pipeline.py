from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from scripts.research.research_regional_top3_strategies import (
    History,
    confidence_study,
    strategies,
)
from scripts.research.research_regional_hierarchical import causal_history
from scripts.operations.forecast_regional_hierarchical import scheduled_provinces
from src.count_features import COUNT_TARGET
from src.regional_prize_features import (
    REGIONAL_DRAW_COUNT,
    REGIONAL_PRIZE_COLUMNS,
    REGIONAL_PRIZE_WIDTHS,
    build_regional_prize_feature_dataset,
    normalize_regional_prize_source,
)
from src.regional_hierarchical import (
    RegionalHierarchicalCountPredictor,
    estimate_station_prior_draws,
    hierarchical_expected_counts,
    regional_count_rows,
)
from src.regional_tier_digit import (
    RegionalTierDigitPredictor,
    TIER_SLOT_COUNTS,
    detect_digit_regime_start,
    regional_tier_count_rows,
)
from src.regional_prize_models import RegionalPrizePoissonPredictor


def _raw_region(
    region: str = "xsmn",
    dates: pd.DatetimeIndex | None = None,
    province: str = "Test Province",
    slug: str = "test-province",
) -> pd.DataFrame:
    dates = dates if dates is not None else pd.date_range("2024-09-03", periods=20, freq="7D")
    rows: list[dict[str, str]] = []
    for draw_index, date in enumerate(dates):
        row = {
            "region": region,
            "province": province,
            "province_slug": slug,
            "date": date.strftime("%Y-%m-%d"),
        }
        for slot, column in enumerate(REGIONAL_PRIZE_COLUMNS):
            width = REGIONAL_PRIZE_WIDTHS[column]
            if region == "xsmt" and column == "special" and date <= pd.Timestamp("2017-03-31"):
                width = 5
            modulus = 10**width
            row[column] = f"{(draw_index * 137 + slot * 29) % modulus:0{width}d}"
        rows.append(row)
    return pd.DataFrame(rows)


class RegionalPrizeFeatureTests(unittest.TestCase):
    def test_normalization_preserves_zeros_and_allows_shared_dates(self) -> None:
        raw = _raw_region(dates=pd.DatetimeIndex(["2025-01-07"]))
        second = raw.copy()
        second["province"] = "Other Province"
        second["province_slug"] = "other-province"
        source = normalize_regional_prize_source(
            pd.concat([raw, second], ignore_index=True), region="xsmn"
        )

        self.assertEqual(len(source), 2)
        self.assertEqual(source.loc[0, "special"], "000000")
        self.assertEqual(source.loc[0, "prize8"], "93")
        self.assertTrue(pd.api.types.is_datetime64_dtype(source["date"]))

    def test_xsmt_historical_special_width_transition(self) -> None:
        raw = _raw_region(
            region="xsmt",
            dates=pd.DatetimeIndex(["2017-03-31", "2017-04-01"]),
        )
        source = normalize_regional_prize_source(raw, region="xsmt")
        self.assertEqual(len(source.loc[0, "special"]), 5)
        self.assertEqual(len(source.loc[1, "special"]), 6)

        invalid = raw.copy()
        invalid.loc[1, "special"] = invalid.loc[1, "special"][-5:]
        with self.assertRaisesRegex(ValueError, "expected 6 digits"):
            normalize_regional_prize_source(invalid, region="xsmt")

    def test_features_target_next_observed_draw_without_future_leakage(self) -> None:
        raw = _raw_region()
        source = normalize_regional_prize_source(raw, region="xsmn")
        dataset = build_regional_prize_feature_dataset(source, "test-province")
        dates = pd.DatetimeIndex(dataset.index.get_level_values(0).unique())

        self.assertEqual(dates[0], pd.Timestamp("2024-09-10"))
        self.assertEqual(len(dataset), (len(raw) - 1) * 100)
        self.assertTrue(
            dataset.groupby(level=0)[COUNT_TARGET].sum().eq(REGIONAL_DRAW_COUNT).all()
        )

        changed = raw.copy()
        for column in REGIONAL_PRIZE_COLUMNS:
            width = REGIONAL_PRIZE_WIDTHS[column]
            changed.loc[len(changed) - 1, column] = "9" * width
        changed_source = normalize_regional_prize_source(changed, region="xsmn")
        changed_dataset = build_regional_prize_feature_dataset(
            changed_source, "test-province"
        )
        assert_frame_equal(
            dataset.drop(columns=COUNT_TARGET),
            changed_dataset.drop(columns=COUNT_TARGET),
        )
        assert_frame_equal(
            dataset.iloc[:-100],
            changed_dataset.iloc[:-100],
        )

    def test_poisson_fit_predict_contract_and_sum(self) -> None:
        source = normalize_regional_prize_source(_raw_region(), region="xsmn")
        dataset = build_regional_prize_feature_dataset(source, "test-province")
        dates = dataset.index.get_level_values(0)
        target_dates = pd.DatetimeIndex(dates.unique())
        prediction_date = target_dates[-1]
        train = dataset.loc[
            (dates >= prediction_date - pd.Timedelta(days=90))
            & (dates < prediction_date)
        ]
        inference = dataset.loc[dates == prediction_date].drop(columns=COUNT_TARGET)

        model = RegionalPrizePoissonPredictor(
            history_days=90,
            n_estimators=3,
            min_child_samples=1,
        ).fit(train)
        scores = model.predict_scores(inference)

        self.assertEqual(len(scores), 100)
        self.assertAlmostEqual(float(scores.sum()), REGIONAL_DRAW_COUNT, places=10)
        self.assertGreaterEqual(model.training_draws_, 12)
        self.assertEqual(len(model.predict(inference, top_k=3)), 3)
        self.assertTrue(np.isfinite(scores.to_numpy()).all())


class RegionalHierarchicalModelTests(unittest.TestCase):
    def test_target_date_outcome_cannot_change_prediction(self) -> None:
        raw = _raw_region()
        source = normalize_regional_prize_source(raw, region="xsmn")
        target = source["date"].max()
        model = RegionalHierarchicalCountPredictor(
            region_half_life_days=180,
            station_half_life_days=365,
            station_prior_draws=50,
        ).fit(source, target_date=target)
        expected = model.predict_scores("test-province")

        changed = raw.copy()
        for column, width in REGIONAL_PRIZE_WIDTHS.items():
            changed.loc[len(changed) - 1, column] = "9" * width
        changed_source = normalize_regional_prize_source(changed, region="xsmn")
        changed_model = RegionalHierarchicalCountPredictor(
            region_half_life_days=180,
            station_half_life_days=365,
            station_prior_draws=50,
        ).fit(changed_source, target_date=target)

        np.testing.assert_allclose(
            expected.to_numpy(),
            changed_model.predict_scores("test-province").to_numpy(),
        )
        self.assertAlmostEqual(float(expected.sum()), REGIONAL_DRAW_COUNT)

    def test_station_posterior_shrinks_toward_region(self) -> None:
        first = _raw_region(
            dates=pd.date_range("2024-01-01", periods=20, freq="7D"),
            province="First",
            slug="first",
        )
        second = _raw_region(
            dates=pd.date_range("2024-01-02", periods=20, freq="7D"),
            province="Second",
            slug="second",
        )
        for column, width in REGIONAL_PRIZE_WIDTHS.items():
            first[column] = "0" * width
            second[column] = "9" * width
        source = normalize_regional_prize_source(
            pd.concat([first, second], ignore_index=True), region="xsmn"
        )
        target = pd.Timestamp("2024-06-01")

        weak_shrink = RegionalHierarchicalCountPredictor(
            station_prior_draws=1,
        ).fit(source, target_date=target)
        strong_shrink = RegionalHierarchicalCountPredictor(
            station_prior_draws=10_000,
        ).fit(source, target_date=target)

        weak_gap = (
            weak_shrink.predict_scores("first")["00"]
            - weak_shrink.predict_scores("first")["99"]
        )
        strong_gap = (
            strong_shrink.predict_scores("first")["00"]
            - strong_shrink.predict_scores("first")["99"]
        )
        self.assertGreater(weak_gap, strong_gap)
        self.assertGreater(strong_gap, 0)

    def test_empirical_bayes_prefers_strong_pooling_for_identical_stations(self) -> None:
        first = _raw_region(province="First", slug="first")
        second = _raw_region(province="Second", slug="second")
        source = normalize_regional_prize_source(
            pd.concat([first, second], ignore_index=True), region="xsmn"
        )

        prior_draws = estimate_station_prior_draws(
            source, through=source["date"].max()
        )

        self.assertGreater(prior_draws, 100)

    def test_research_recurrence_matches_production_model(self) -> None:
        source = normalize_regional_prize_source(_raw_region(), region="xsmn")
        actual = regional_count_rows(source)
        region_counts, region_exposure = causal_history(
            source, actual, half_life_days=180, by_station=False
        )
        station_counts, station_exposure = causal_history(
            source, actual, half_life_days=None, by_station=True
        )
        row = len(source) - 1
        expected = hierarchical_expected_counts(
            region_counts[row],
            float(region_exposure[row]),
            station_counts[row],
            float(station_exposure[row]),
            uniform_prior_draws=50,
            station_prior_draws=100,
        )
        model = RegionalHierarchicalCountPredictor(
            region_half_life_days=180,
            station_half_life_days=None,
            uniform_prior_draws=50,
            station_prior_draws=100,
        ).fit(source, target_date=source.loc[row, "date"])

        np.testing.assert_allclose(
            expected, model.predict_scores("test-province").to_numpy()
        )

    def test_parallel_draws_do_not_leak_into_same_date_history(self) -> None:
        first = _raw_region(
            dates=pd.DatetimeIndex(["2024-01-01", "2024-01-08"]),
            province="First",
            slug="first",
        )
        second = _raw_region(
            dates=pd.DatetimeIndex(["2024-01-01", "2024-01-08"]),
            province="Second",
            slug="second",
        )
        source = normalize_regional_prize_source(
            pd.concat([first, second], ignore_index=True), region="xsmn"
        )
        actual = regional_count_rows(source)

        counts, exposure = causal_history(
            source, actual, half_life_days=None, by_station=False
        )

        np.testing.assert_array_equal(counts[:2], np.zeros((2, 100)))
        np.testing.assert_array_equal(counts[2], actual[:2].sum(axis=0))
        np.testing.assert_array_equal(counts[3], actual[:2].sum(axis=0))
        np.testing.assert_array_equal(exposure, np.array([0, 0, 36, 36]))

    def test_schedule_inference_uses_each_provinces_recent_weekday(self) -> None:
        monday = _raw_region(
            dates=pd.date_range("2024-01-01", periods=8, freq="7D"),
            province="Monday",
            slug="monday",
        )
        tuesday = _raw_region(
            dates=pd.date_range("2024-01-02", periods=8, freq="7D"),
            province="Tuesday",
            slug="tuesday",
        )
        source = normalize_regional_prize_source(
            pd.concat([monday, tuesday], ignore_index=True), region="xsmn"
        )

        inferred = scheduled_provinces(source, pd.Timestamp("2024-03-04"))

        self.assertEqual(inferred, ["monday"])


class RegionalTierDigitModelTests(unittest.TestCase):
    def test_tier_tensor_preserves_slot_multiplicity_and_draw_total(self) -> None:
        source = normalize_regional_prize_source(_raw_region(), region="xsmn")

        counts = regional_tier_count_rows(source)

        np.testing.assert_array_equal(
            counts.sum(axis=2),
            np.broadcast_to(TIER_SLOT_COUNTS, counts.shape[:2]),
        )
        np.testing.assert_array_equal(
            counts.sum(axis=(1, 2)), np.full(len(source), REGIONAL_DRAW_COUNT)
        )

    def test_target_date_cannot_change_tier_digit_prediction(self) -> None:
        raw = _raw_region()
        source = normalize_regional_prize_source(raw, region="xsmn")
        target = source["date"].max()
        model = RegionalTierDigitPredictor(
            half_life_days=180,
            digit_prior_draws=100,
            interaction_prior_draws=100,
            station_prior_draws=100,
        ).fit(source, target_date=target)
        expected, lower = model.predict_scores("test-province")

        changed = raw.copy()
        for column, width in REGIONAL_PRIZE_WIDTHS.items():
            changed.loc[len(changed) - 1, column] = "9" * width
        changed_source = normalize_regional_prize_source(changed, region="xsmn")
        changed_model = RegionalTierDigitPredictor(
            half_life_days=180,
            digit_prior_draws=100,
            interaction_prior_draws=100,
            station_prior_draws=100,
        ).fit(changed_source, target_date=target)
        changed_expected, changed_lower = changed_model.predict_scores("test-province")

        np.testing.assert_allclose(expected, changed_expected)
        np.testing.assert_allclose(lower, changed_lower)
        self.assertAlmostEqual(float(expected.sum()), REGIONAL_DRAW_COUNT)

    def test_causal_change_detector_finds_large_planted_digit_shift(self) -> None:
        dates = pd.date_range("2024-01-01", periods=80, freq="D")
        raw = _raw_region(dates=dates)
        for column, width in REGIONAL_PRIZE_WIDTHS.items():
            raw.loc[:39, column] = "0" * width
            raw.loc[40:, column] = "9" * width
        source = normalize_regional_prize_source(raw, region="xsmn")

        regime_start = detect_digit_regime_start(
            source,
            target_date=pd.Timestamp("2024-03-21"),
            window_days=80,
        )

        self.assertEqual(regime_start, pd.Timestamp("2024-02-10"))

    def test_ev_gate_abstains_when_lower_bound_does_not_clear_price(self) -> None:
        source = normalize_regional_prize_source(_raw_region(), region="xsmn")
        model = RegionalTierDigitPredictor(
            half_life_days=None,
            digit_prior_draws=1_000,
            interaction_prior_draws=1_000,
            station_prior_draws=1_000,
        ).fit(source, target_date=pd.Timestamp("2025-02-01"))

        bets = model.predict_bets("test-province")

        self.assertEqual(bets, [])


class RegionalStrategyResearchTests(unittest.TestCase):
    def test_history_excludes_target_day(self) -> None:
        counts = np.zeros((3, 100), dtype=np.int64)
        counts[0, 1] = 18
        counts[1, 2] = 18
        counts[2, 3] = 18
        history = History.create(
            days=np.array([10, 11, 12], dtype=np.int64),
            counts=counts,
            exposures=np.full(3, 18, dtype=np.int64),
        )

        rates, draws = history.rate(target_day=12, window=2)

        self.assertEqual(draws, 2)
        self.assertAlmostEqual(rates[1], 0.5)
        self.assertAlmostEqual(rates[2], 0.5)
        self.assertEqual(rates[3], 0.0)

    def test_strategy_catalog_is_unique_and_predeclared(self) -> None:
        catalog = strategies()
        names = [candidate.name for candidate in catalog]

        self.assertEqual(len(catalog), 64)
        self.assertEqual(len(names), len(set(names)))

    def test_confidence_study_handles_zero_holdout_coverage(self) -> None:
        predictions = pd.DataFrame(
            {
                "strategy": ["candidate"] * 4,
                "year": [2023, 2024, 2025, 2026],
                "top3_expected_occurrences": [1.0, 2.0, 0.1, 0.1],
                "paid_occurrences_top1": [0, 1, 0, 0],
                "paid_occurrences_top2": [0, 1, 0, 0],
                "paid_occurrences": [0, 1, 0, 0],
            }
        )

        study = confidence_study(predictions, "candidate")
        zero_coverage = study.loc[
            study["period"].eq("2025")
            & study["target_coverage"].eq(0.25)
            & study["pick_count"].eq(1)
        ].iloc[0]

        self.assertEqual(zero_coverage["played_draws"], 0)
        self.assertTrue(pd.isna(zero_coverage["roi"]))


if __name__ == "__main__":
    unittest.main()
