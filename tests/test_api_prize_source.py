"""The live API source must retain ordered prizes for Prize Poisson."""

import unittest
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

from api import index as api
from src.data_loader import XSMBDataLoader
from src.factored_eb_model import FactoredEBConfig, FactoredEBPredictor, extract_slot_digits_and_counts
from src.prize_features import PRIZE_WIDTHS, RAW_PRIZE_URL, normalize_prizes


class ApiPrizeSourceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.raw = pd.DataFrame({
            name: rng.integers(0, 10**width, 105).astype(str)
            for name, width in PRIZE_WIDTHS.items()
        })
        self.raw.insert(0, "date", pd.date_range("2026-01-01", periods=105).strftime("%Y-%m-%d"))
        self.frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(self.raw)
        api._load_raw.cache_clear()
        api._load_matrices.cache_clear()
        self.addCleanup(api._load_raw.cache_clear)
        self.addCleanup(api._load_matrices.cache_clear)

    def load_source(self, loader):
        # Reproduce the two real feed formats without network access.
        if loader.url in (RAW_PRIZE_URL, api.LOCAL_PRIZE_CSV.resolve().as_uri()):
            return self.raw.copy()
        return self.frequency.reset_index()

    def test_live_prize_forecast_uses_ordered_prizes(self):
        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source):
            response = api.app.test_client().post("/api/forecast", json={
                "source": "live", "model": "poisson_prize_90d", "top_k": 3,
            })
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual(result["target_date"], "2026-04-16")
        self.assertEqual(len(result["forecasts"]["poisson_prize_90d"]), 3)
        self.assertEqual(result["analytics"]["schema_version"], "1.0")
        self.assertEqual(result["analytics"]["models"], [])

    def test_api_default_issues_plain_frequency_90d_top3(self):
        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source):
            response = api.app.test_client().post("/api/forecast", json={"source": "live"})
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual(result["model"], "plain_frequency_90d")
        self.assertEqual(result["top_k"], 3)
        self.assertEqual(result["data_through_date"], "2026-04-15")
        history = self.frequency.loc[self.frequency.index >= pd.Timestamp("2026-01-16")].sum(axis=0)
        expected = np.argsort(-history.to_numpy(), kind="stable")[:3]
        self.assertEqual([item["number"] for item in result["forecasts"]["plain_frequency_90d"]],
                         [f"{number:02d}" for number in expected])

    def test_issued_frequency_matches_retained_daily_benchmark(self):
        root = Path(__file__).resolve().parents[1]
        source = root / "data/processed/xsmb_prizes_2026-11-06.csv"
        raw = XSMBDataLoader(url=source.resolve().as_uri()).load_data()
        frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(raw)
        reference = pd.read_csv(root / "reports/research/frequency90_change_point_2022_2026/daily.csv")
        expected = reference.loc[
            reference.strategy.eq("frequency_90d") & reference.date.between("2026-10-01", "2026-10-31")
        ].set_index("date")
        with patch.object(api, "_load_raw", return_value=raw):
            response = api.app.test_client().post("/api/forecast", json={
                "source": "live", "target_date": "2026-10-01", "target_end_date": "2026-10-31",
            })
        self.assertEqual(response.status_code, 200, response.get_json())
        results = response.get_json()["results"]
        self.assertEqual(len(results), len(expected))
        for item in results:
            self.assertEqual(" ".join(pick["number"] for pick in item["forecasts"]["plain_frequency_90d"]),
                             expected.loc[item["target_date"], "picks"])
        series = response.get_json()["analytics"]["models"][0]["series"]
        self.assertEqual(
            {row["date"]: row["forecast_numbers"] for row in series},
            {item["target_date"]: [pick["number"] for pick in item["forecasts"]["plain_frequency_90d"]]
             for item in results},
        )
        for row in series:
            actual = set(frequency.loc[pd.Timestamp(row["date"])].loc[lambda counts: counts > 0].index)
            self.assertEqual(set(row["hit_numbers"]), actual & set(row["forecast_numbers"]))

    def test_new_models_use_frozen_scores_and_causal_history(self):
        prizes = normalize_prizes(self.raw)
        dates, tens, units, counts, tiers = extract_slot_digits_and_counts(prizes.reset_index())
        target = pd.Timestamp("2026-04-16")
        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source):
            client = api.app.test_client()
            for model in ("plain_frequency_90d", "factored_eb"):
                with self.subTest(model=model):
                    response = client.post("/api/forecast", json={"source": "live", "model": model, "top_k": 3})
                    self.assertEqual(response.status_code, 200, response.get_json())
                    result = response.get_json()
                    self.assertEqual(result["data_through_date"], "2026-04-15")
                    scores = np.asarray(result["all_100_scores"])
                    self.assertEqual(scores.shape, (100,))
                    if model == "factored_eb":
                        self.assertAlmostEqual(scores.sum(), 27.0)
                        eb_forecast = FactoredEBPredictor(FactoredEBConfig(
                            grouping="pooled", window_calendar_days=365, alpha=5000.0,
                        )).predict_for_origin(dates, tens, units, tiers, target)
                        expected = eb_forecast.expected_counts
                        self.assertEqual(result["gated_picks"], [f"{n:02d}" for n in eb_forecast.gated_indices])
                        self.assertAlmostEqual(result["uniformity_pvalue"], eb_forecast.uniformity_pvalue)
                    else:
                        history = counts[(dates >= target - pd.Timedelta(days=90)) & (dates < target)].sum(axis=0)
                        expected = history
                        self.assertEqual(result["model_parameters"]["score_unit"], "historical_occurrences")
                        self.assertEqual(scores.sum(), 27 * result["window_observed_draws"])
                    np.testing.assert_allclose(scores, expected)
                    self.assertEqual(len(result["forecasts"][model]), 3)
                    for pick in result["forecasts"][model]:
                        self.assertEqual(pick["score"], scores[int(pick["number"])])
                    self.assertEqual(result["analytics"]["models"], [])

    def test_new_models_query_historical_range_and_skip_missing_draws(self):
        missing_raw = self.raw.loc[self.raw.date != "2026-04-11"].reset_index(drop=True)

        def load_missing_source(loader):
            return missing_raw.copy()

        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=load_missing_source):
            client = api.app.test_client()
            for model in ("plain_frequency_90d", "factored_eb", "poisson_prize_90d"):
                with self.subTest(model=model):
                    body = {"source": "live", "model": model, "top_k": 3,
                            "target_date": "2026-04-10", "target_end_date": "2026-04-13"}
                    response = client.post("/api/forecast", json=body)
                    self.assertEqual(response.status_code, 200, response.get_json())
                    result = response.get_json()
                    self.assertEqual([item["target_date"] for item in result["results"]], ["2026-04-10", "2026-04-13"])
                    self.assertEqual(result["excluded_dates"], ["2026-04-11", "2026-04-12"])
                    self.assertEqual(result["analytics"]["models"][0]["model_id"], model)
                    self.assertEqual(len(result["analytics"]["models"][0]["series"]), 2)
                    self.assertEqual(
                        {row["date"]: row["forecast_numbers"]
                         for row in result["analytics"]["models"][0]["series"]},
                        {item["target_date"]: [pick["number"] for pick in item["forecasts"][model]]
                         for item in result["results"]},
                    )
                    for row in result["analytics"]["models"][0]["series"]:
                        actual = set(self.frequency.loc[pd.Timestamp(row["date"])].loc[lambda counts: counts > 0].index)
                        self.assertEqual(set(row["hit_numbers"]), actual & set(row["forecast_numbers"]))
                    bad = client.post("/api/forecast", json={**body, "target_date": "2026-04-12", "target_end_date": None})
                    self.assertEqual(bad.status_code, 400)
                    self.assertIn("preceding calendar draw", bad.get_json()["error"])

    def test_api_rejects_invalid_or_over_year_ranges(self):
        client = api.app.test_client()
        base = {"source": "live", "model": "plain_frequency_90d"}
        cases = [
            ("2026-04-12", "2026-04-12", "must be after"),
            ("2026-04-13", "2026-04-12", "must be after"),
            ("2026-01-01", "2027-01-01", "at most 365 calendar days"),
        ]
        for start, end, message in cases:
            with self.subTest(start=start, end=end):
                response = client.post("/api/forecast", json={
                    **base, "target_date": start, "target_end_date": end,
                })
                self.assertEqual(response.status_code, 400)
                self.assertIn(message, response.get_json()["error"])

    def test_sources_expose_live_and_local_prize_feeds(self):
        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source):
            response = api.app.test_client().get("/api/sources")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["sources"], [{
            "id": "live",
            "label": "Live GitHub data feed",
            "kind": "remote",
            "first_date": "2026-01-01",
            "last_date": "2026-04-15",
            "next_date": "2026-04-16",
            "days": 105,
        }, {
            "id": "local",
            "label": "Local editable prize CSV",
            "kind": "local",
            "first_date": "2026-01-01",
            "last_date": "2026-04-15",
            "next_date": "2026-04-16",
            "days": 105,
        }])

    def test_local_source_forecasts_and_refreshes_without_live_data(self):
        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source):
            client = api.app.test_client()
            result = client.post("/api/forecast", json={"source": "local"})
            self.assertEqual(result.status_code, 200, result.get_json())
            self.assertEqual(result.get_json()["source"], "local")
            self.assertEqual(result.get_json()["target_date"], "2026-04-16")
            refresh = client.post("/api/sources/refresh", json={"source": "local"})
            self.assertEqual(refresh.status_code, 200, refresh.get_json())
            self.assertEqual(refresh.get_json()["source"]["id"], "local")

    def test_local_chart_range_works_when_github_fetch_fails(self):
        def load_with_github_failure(loader):
            if loader.url == RAW_PRIZE_URL:
                raise OSError("GitHub unavailable")
            return self.load_source(loader)

        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=load_with_github_failure):
            client = api.app.test_client()
            sources = client.get("/api/sources")
            self.assertEqual(sources.status_code, 200)
            live, local = sources.get_json()["sources"]
            self.assertIn("GitHub unavailable", live["error"])
            self.assertEqual(local["next_date"], "2026-04-16")
            chart = client.post("/api/forecast", json={
                "source": "local", "model": "plain_frequency_90d", "top_k": 3,
                "target_date": "2026-03-01", "target_end_date": "2026-03-30",
            })
            self.assertEqual(chart.status_code, 200, chart.get_json())
            self.assertEqual(chart.get_json()["source"], "local")
            self.assertEqual(chart.get_json()["result_count"], 30)
            self.assertEqual(len(chart.get_json()["analytics"]["models"][0]["series"]), 30)

    def test_local_file_append_moves_forecast_cutoff_after_refresh(self):
        with TemporaryDirectory() as directory:
            local_file = Path(directory) / "xsmb.csv"
            self.raw.iloc[:-1].to_csv(local_file, index=False)
            with patch.object(api, "LOCAL_PRIZE_CSV", local_file):
                client = api.app.test_client()
                before = client.get("/api/sources").get_json()["sources"][1]
                self.assertEqual(before["last_date"], "2026-04-14")
                self.raw.to_csv(local_file, index=False)
                refreshed = client.post("/api/sources/refresh", json={"source": "local"})
                self.assertEqual(refreshed.status_code, 200, refreshed.get_json())
                revision = refreshed.get_json()["source_revision"]
                self.assertEqual(refreshed.get_json()["source"]["next_date"], "2026-04-16")
                forecast = client.post("/api/forecast", json={
                    "source": "local", "source_revision": revision,
                })
                self.assertEqual(forecast.status_code, 200, forecast.get_json())
                self.assertEqual(forecast.get_json()["target_date"], "2026-04-16")
                malformed = self.raw.copy()
                malformed.loc[104, "special"] = "not-a-prize"
                malformed.to_csv(local_file, index=False)
                rejected = client.post("/api/sources/refresh", json={"source": "local"})
                self.assertEqual(rejected.status_code, 400)
                self.assertIn("Invalid prize value", rejected.get_json()["error"])

    def test_local_file_append_updates_chart_cutoff_without_explicit_refresh(self):
        with TemporaryDirectory() as directory:
            local_file = Path(directory) / "xsmb.csv"
            self.raw.iloc[:-1].to_csv(local_file, index=False)
            with patch.object(api, "LOCAL_PRIZE_CSV", local_file):
                client = api.app.test_client()
                before = client.get("/api/sources").get_json()["sources"][1]
                self.assertEqual(before["last_date"], "2026-04-14")
                self.raw.to_csv(local_file, index=False)
                after = client.get("/api/sources").get_json()["sources"][1]
                self.assertEqual(after["last_date"], "2026-04-15")
                chart = client.post("/api/forecast", json={
                    "source": "local", "model": "plain_frequency_90d", "top_k": 3,
                    "target_date": "2026-04-15",
                })
                self.assertEqual(chart.status_code, 200, chart.get_json())
                self.assertEqual(chart.get_json()["target_date"], "2026-04-15")

    def test_local_confirmation_settles_only_against_local_source(self):
        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source):
            client = api.app.test_client()
            confirmed = client.post("/api/confirmed/confirm", json={
                "source": "local", "model_id": "plain_frequency_90d", "top_k": 3,
                "target_date": "2026-04-15", "data_through_date": "2026-04-14",
                "numbers": ["01", "02", "03"],
            })
            self.assertEqual(confirmed.status_code, 200, confirmed.get_json())
            record = confirmed.get_json()["record"]
            self.assertEqual(record["source"], "local")
            settled = client.post("/api/confirmed/settle", json={
                "source": "local", "forecasts": [record],
            })
            self.assertEqual(settled.status_code, 200, settled.get_json())
            self.assertEqual(settled.get_json()["source"], "local")
            self.assertEqual(settled.get_json()["records"][0]["status"], "settled")
            wrong_source = client.post("/api/confirmed/settle", json={
                "source": "live", "forecasts": [record],
            })
            self.assertEqual(wrong_source.status_code, 400)

    def test_source_refresh_pulls_and_validates_a_new_revision(self):
        with patch.object(
            XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source,
        ) as load:
            response = api.app.test_client().post("/api/sources/refresh")
        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertEqual(load.call_count, 2)
        self.assertEqual(payload["source"]["last_date"], "2026-04-15")
        self.assertTrue(payload["source_revision"])
        self.assertEqual(payload["refresh"], {
            "previous_last_date": "2026-04-15",
            "current_last_date": "2026-04-15",
            "added_days": 0,
            "changed": False,
        })

    def test_prize_poisson_range_refits_each_historical_date_without_future_labels(self):
        calls = []
        constructor_calls = []

        class RecordingPredictor:
            def __init__(self, *args, **kwargs):
                constructor_calls.append((args, kwargs))

            def fit(self, train):
                self.train = train
                return self

            def predict_scores(self, inference):
                calls.append((self.train.copy(), inference.copy()))
                return pd.Series(np.arange(100, dtype=float), index=inference.index)

        with (
            patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source),
            patch.object(api, "PrizeLGBMPredictor", RecordingPredictor),
        ):
            response = api.app.test_client().post("/api/forecast", json={
                "source": "live",
                "model": "poisson_prize_90d",
                "top_k": 3,
                "target_date": "2026-04-10",
                "target_end_date": "2026-04-12",
            })

        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual(result["target_start_date"], "2026-04-10")
        self.assertEqual(result["target_end_date"], "2026-04-12")
        self.assertEqual(result["result_count"], 3)
        self.assertEqual([item["target_date"] for item in result["results"]], [
            "2026-04-10", "2026-04-11", "2026-04-12",
        ])
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(constructor_calls), 3)
        for args, kwargs in constructor_calls:
            self.assertEqual(args, ("poisson",))
            self.assertEqual(kwargs, {
                "history_days": 90,
                "n_jobs": 1,
                "n_estimators": 100,
            })
        self.assertEqual(result["model_parameters"], {
            "history_days": 90,
            "n_estimators": 100,
        })
        analytics = result["analytics"]
        self.assertEqual(analytics["schema_version"], "1.0")
        self.assertEqual(analytics["period"], {
            "start_date": "2026-04-10", "end_date": "2026-04-12",
        })
        self.assertEqual(analytics["models"][0]["model_id"], "poisson_prize_90d")
        self.assertEqual(len(analytics["models"][0]["series"]), 3)
        self.assertEqual(
            [row["forecast_numbers"] for row in analytics["models"][0]["series"]],
            [[pick["number"] for pick in item["forecasts"]["poisson_prize_90d"]]
             for item in result["results"]],
        )
        for row in analytics["models"][0]["series"]:
            actual = set(self.frequency.loc[pd.Timestamp(row["date"])].loc[lambda counts: counts > 0].index)
            self.assertEqual(set(row["hit_numbers"]), actual & set(row["forecast_numbers"]))
        for target_text, (train, inference) in zip(
            ["2026-04-10", "2026-04-11", "2026-04-12"], calls, strict=True,
        ):
            target = pd.Timestamp(target_text)
            training_labels = train.index.get_level_values(0) + pd.Timedelta(days=1)
            self.assertTrue((training_labels < target).all())
            self.assertTrue((training_labels >= target - pd.Timedelta(days=90)).all())
            self.assertEqual(inference.index.get_level_values(0).unique().tolist(), [
                target - pd.Timedelta(days=1),
            ])

    def test_prize_poisson_accepts_one_historical_target(self):
        with (
            patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source),
            patch.object(api, "PrizeLGBMPredictor") as predictor,
        ):
            fitted = predictor.return_value.fit.return_value
            fitted.predict_scores.return_value = pd.Series(
                np.arange(100, dtype=float),
                index=pd.MultiIndex.from_product([
                    [pd.Timestamp("2026-04-09")], [f"{number:02d}" for number in range(100)]
                ]),
            )
            response = api.app.test_client().post("/api/forecast", json={
                "source": "live",
                "model": "poisson_prize_90d",
                "target_date": "2026-04-10",
            })

        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["target_date"], "2026-04-10")

    def test_prize_poisson_rejects_single_target_without_previous_day(self):
        missing_raw = self.raw.loc[
            self.raw["date"] != "2026-02-16"
        ].reset_index(drop=True)

        def load_missing_source(loader):
            if loader.url == RAW_PRIZE_URL:
                return missing_raw.copy()
            frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(missing_raw)
            return frequency.reset_index()

        inference_dates = []

        class RecordingPredictor:
            def __init__(self, *args, **kwargs):
                pass

            def fit(self, train):
                return self

            def predict_scores(self, inference):
                inference_dates.extend(
                    inference.index.get_level_values(0).unique().tolist()
                )
                return pd.Series(np.arange(100, dtype=float), index=inference.index)

        with (
            patch.object(
                XSMBDataLoader, "load_data", autospec=True,
                side_effect=load_missing_source,
            ),
            patch.object(api, "PrizeLGBMPredictor", RecordingPredictor),
        ):
            response = api.app.test_client().post("/api/forecast", json={
                "source": "live",
                "model": "poisson_prize_90d",
                "target_date": "2026-02-17",
            })

        self.assertEqual(response.status_code, 400, response.get_json())
        self.assertIn("preceding calendar draw", response.get_json()["error"])
        self.assertEqual(inference_dates, [])

    def test_prize_models_share_range_dates_and_list_skips(self):
        # Reproduce the four missing February draw dates in the retained source.
        missing_dates = {"2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19"}
        raw = self.raw.loc[~self.raw.date.isin(missing_dates)].reset_index(drop=True)

        class RecordingPredictor:
            def __init__(self, *args, **kwargs):
                pass

            def fit(self, train):
                return self

            def predict_scores(self, inference):
                return pd.Series(np.arange(100, dtype=float), index=inference.index)

        def load_missing_source(loader):
            return raw.copy()

        with (
            patch.object(XSMBDataLoader, "load_data", autospec=True,
                         side_effect=load_missing_source),
            patch.object(api, "PrizeLGBMPredictor", RecordingPredictor),
        ):
            client = api.app.test_client()
            results = {}
            for model in ("plain_frequency_90d", "poisson_prize_90d"):
                response = client.post("/api/forecast", json={
                    "source": "live", "model": model, "top_k": 3,
                    "target_date": "2026-02-15", "target_end_date": "2026-02-22",
                })
                self.assertEqual(response.status_code, 200, response.get_json())
                results[model] = response.get_json()

        expected = ["2026-02-15", "2026-02-21", "2026-02-22"]
        excluded = ["2026-02-16", "2026-02-17", "2026-02-18",
                    "2026-02-19", "2026-02-20"]
        for model, payload in results.items():
            with self.subTest(model=model):
                self.assertEqual([row["target_date"] for row in payload["results"]], expected)
                self.assertEqual(payload["excluded_dates"], excluded)
                self.assertEqual([row["date"] for row in payload["analytics"]["models"][0]["series"]], expected)
                self.assertTrue(all(row["forecast_horizon_days"] == 1 for row in payload["results"]))

    def test_prize_poisson_rejects_range_beyond_next_unseen_date(self):
        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source):
            response = api.app.test_client().post("/api/forecast", json={
                "source": "live",
                "model": "poisson_prize_90d",
                "target_date": "2026-04-16",
                "target_end_date": "2026-04-17",
            })
        self.assertEqual(response.status_code, 400)
        self.assertIn("latest forecastable date", response.get_json()["error"])

    def confirm_top3(self):
        with (
            patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source),
            patch.object(api, "datetime", wraps=datetime) as clock,
        ):
            clock.now.return_value = datetime(2026, 4, 16, 10, 59, tzinfo=timezone.utc)
            response = api.app.test_client().post("/api/confirmed/confirm", json={
                "source": "live",
                "model_id": "poisson_prize_90d",
                "top_k": 3,
                "target_date": "2026-04-16",
                "data_through_date": "2026-04-15",
                "numbers": ["01", "02", "03"],
            })
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["record"]

    def test_stale_source_and_cutoff_cannot_make_late_confirmations_prospective(self):
        body = {"source": "live", "model_id": "plain_frequency_90d", "top_k": 3,
                "target_date": "2026-04-16", "data_through_date": "2026-04-15",
                "numbers": ["01", "02", "03"]}
        client = api.app.test_client()
        with (
            patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source),
            patch.object(api, "datetime", wraps=datetime) as clock,
        ):
            for instant in (datetime(2026, 4, 16, 11, tzinfo=timezone.utc),
                            datetime(2026, 4, 17, 3, tzinfo=timezone.utc)):
                with self.subTest(instant=instant):
                    clock.now.return_value = instant
                    response = client.post("/api/confirmed/confirm", json=body)
                    self.assertEqual(response.status_code, 200, response.get_json())
                    self.assertEqual(response.get_json()["record"]["confirmation_kind"], "retrospective")
            clock.now.return_value = datetime(2026, 4, 15, 16, tzinfo=timezone.utc)
            response = client.post("/api/confirmed/confirm", json=body)
            self.assertEqual(response.status_code, 400, response.get_json())

    def test_december_3_saved_december_11_stays_out_of_prospective_totals(self):
        frequency = self.frequency.copy()
        frequency.index = pd.date_range(end="2026-12-02", periods=len(frequency))
        with (
            patch.object(api, "_load_matrices", return_value=(frequency, frequency.gt(0))),
            patch.object(api, "datetime", wraps=datetime) as clock,
        ):
            clock.now.return_value = datetime(2026, 12, 11, 8, tzinfo=timezone.utc)
            response = api.app.test_client().post("/api/confirmed/confirm", json={
                "source": "live", "model_id": "plain_frequency_90d", "top_k": 3,
                "target_date": "2026-12-03", "data_through_date": "2026-12-02",
                "numbers": ["01", "02", "03"],
            })
        self.assertEqual(response.status_code, 200, response.get_json())
        record = response.get_json()["record"]
        self.assertEqual(record["confirmation_kind"], "retrospective")
        result_day = frequency.iloc[-1].copy()
        extended = pd.concat([frequency, pd.DataFrame([result_day],
            index=pd.DatetimeIndex(["2026-12-03"]))])
        payload = api._confirmed_analytics_payload([record], extended)
        self.assertEqual(payload["analytics"]["prospective_settled_count"], 0)
        self.assertEqual(payload["analytics"]["retrospective_settled_count"], 1)
        self.assertEqual(payload["analytics"]["models"], [])
        self.assertEqual(payload["retrospective_analytics"]["models"][0]["summary"]["days"], 1)

    def test_legacy_stale_confirmation_is_reclassified_during_settlement(self):
        record = self.confirm_top3()
        record["confirmed_at_utc"] = "2026-04-17T03:00:00+00:00"
        record["confirmation_id"] = api._confirmation_digest(record)
        raw = pd.concat([self.raw, self.raw.tail(1).assign(date="2026-04-16")], ignore_index=True)
        with patch.object(XSMBDataLoader, "load_data", return_value=raw):
            response = api.app.test_client().post("/api/confirmed/settle", json={"forecasts": [record]})
        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertEqual(payload["records"][0]["confirmation_kind"], "retrospective")
        self.assertEqual(payload["analytics"]["models"], [])
        self.assertEqual(payload["retrospective_analytics"]["models"][0]["summary"]["days"], 1)
        self.assertEqual(record["confirmation_kind"], "prospective")

    def test_confirmation_accepts_prospective_top3_and_rejects_ineligible_target(self):
        record = self.confirm_top3()
        self.assertEqual(record["target_date"], "2026-04-16")
        self.assertEqual(record["numbers"], ["01", "02", "03"])
        self.assertEqual(record["record_version"], 2)
        self.assertEqual(record["confirmation_kind"], "prospective")
        self.assertEqual(len(record["confirmation_id"]), 64)

        invalid = [
            {
                "source": "live", "model_id": "poisson_prize_90d", "top_k": 5,
                "target_date": "2026-04-16", "data_through_date": "2026-04-15",
                "numbers": ["01", "02", "03", "04", "05"],
            },
            {"source": "live", "model_id": "poisson_prize_90d", "top_k": 3,
             "target_date": "2026-04-17", "data_through_date": "2026-04-16",
             "numbers": ["01", "02", "03"]},
        ]
        for body in invalid:
            with self.subTest(body=body), patch.object(
                XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source,
            ):
                response = api.app.test_client().post("/api/confirmed/confirm", json=body)
            self.assertEqual(response.status_code, 400, response.get_json())

    def test_retrospective_confirmations_settle_each_model_against_actual_draw(self):
        records = []
        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source):
            client = api.app.test_client()
            for model in ("poisson_prize_90d", "plain_frequency_90d", "factored_eb"):
                response = client.post("/api/confirmed/confirm", json={
                    "source": "live", "model_id": model, "top_k": 3,
                    "target_date": "2026-04-15", "data_through_date": "2026-04-14",
                    "numbers": ["01", "02", "03"],
                })
                self.assertEqual(response.status_code, 200, response.get_json())
                record = response.get_json()["record"]
                self.assertEqual(record["confirmation_kind"], "retrospective")
                records.append(record)
            response = client.post("/api/confirmed/settle", json={"source": "live", "forecasts": records})
        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertEqual(payload["analytics"]["retrospective_count"], 3)
        self.assertEqual(payload["analytics"]["settled_count"], 3)
        self.assertEqual(payload["analytics"]["models"], [])
        self.assertEqual({item["model_id"] for item in payload["retrospective_analytics"]["models"]},
                         {"poisson_prize_90d", "plain_frequency_90d", "factored_eb"})
        actual = self.frequency.loc[pd.Timestamp("2026-04-15")]
        expected_occurrences = sum(int(actual[f"{n:02d}"]) for n in (1, 2, 3))
        for row in payload["records"]:
            self.assertEqual(row["paid_occurrences"], expected_occurrences)
            self.assertEqual(row["receipts"], expected_occurrences * 99_000)
            self.assertEqual(row["profit"], expected_occurrences * 99_000 - 81_000)

    def test_confirmed_settlement_scores_only_saved_forecast(self):
        record = self.confirm_top3()
        result = {"date": "2026-04-16", **{name: "99" for name in PRIZE_WIDTHS}}
        result["special"] = "1"
        extended = pd.concat([self.raw, pd.DataFrame([result])], ignore_index=True)

        def load_extended(loader):
            return extended.copy()

        with patch.object(
            XSMBDataLoader, "load_data", autospec=True, side_effect=load_extended,
        ):
            response = api.app.test_client().post("/api/confirmed/settle", json={
                "source": "live", "forecasts": [record],
            })

        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertEqual(payload["analytics"]["basis"], "user_confirmed_top3_forecasts")
        self.assertEqual(payload["analytics"]["confirmed_count"], 1)
        self.assertEqual(payload["analytics"]["settled_count"], 1)
        settled = payload["records"][0]
        self.assertEqual(settled["status"], "settled")
        self.assertEqual(settled["hits"], 1)
        self.assertEqual(settled["paid_occurrences"], 1)
        self.assertEqual(settled["stake"], 81_000)
        self.assertEqual(settled["profit"], 18_000)
        model = payload["analytics"]["models"][0]
        self.assertEqual(model["model_id"], "poisson_prize_90d")
        self.assertEqual(model["summary"]["days"], 1)
        self.assertEqual(model["summary"]["hit_rate"], 1.0)
        self.assertEqual(model["series"][0]["numbers"], ["01", "02", "03"])

    def test_confirmed_settlement_keeps_unavailable_draw_pending(self):
        record = self.confirm_top3()
        with patch.object(
            XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source,
        ):
            response = api.app.test_client().post("/api/confirmed/settle", json={
                "source": "live", "forecasts": [record],
            })
        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertEqual(payload["records"][0]["status"], "pending")
        self.assertEqual(payload["analytics"]["settled_count"], 0)
        self.assertEqual(payload["analytics"]["pending_count"], 1)
        self.assertEqual(payload["analytics"]["models"], [])

    def test_confirmed_settlement_rejects_changed_numbers(self):
        record = self.confirm_top3()
        record["numbers"] = ["04", "05", "06"]
        response = api.app.test_client().post("/api/confirmed/settle", json={
            "source": "live", "forecasts": [record],
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("integrity", response.get_json()["error"])

    def test_legacy_browser_confirmation_remains_settleable(self):
        record = self.confirm_top3()
        legacy = {key: value for key, value in record.items()
                  if key not in ("confirmation_id", "confirmation_kind")}
        legacy["record_version"] = 1
        legacy["confirmation_id"] = api._confirmation_digest(legacy)
        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source):
            response = api.app.test_client().post("/api/confirmed/settle", json={
                "source": "live", "forecasts": [legacy],
            })
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["records"][0]["status"], "pending")

    def test_live_raw_feed_still_produces_frequency_matrices(self):
        with patch.object(XSMBDataLoader, "load_data", autospec=True, side_effect=self.load_source):
            frequency, binary = api._load_matrices("live")
        pd.testing.assert_frame_equal(frequency, self.frequency)
        pd.testing.assert_frame_equal(binary, self.frequency.gt(0).astype("uint8"))
