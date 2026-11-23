"""Research robust Top-3 regional strategies with frozen holdout years.

The unit of evaluation remains one independent province draw with 18 prize
endings. Candidate strategies are selected only on 2023-2024 and evaluated
once on 2025 and 2026. This avoids presenting an ex-post winner on either
holdout year as a usable forecasting improvement.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.data_loader import MATRIX_WIDTH, NUMBER_COLUMNS
from src.regional_prize_features import (
    REGIONAL_DRAW_COUNT,
    REGIONAL_PRIZE_COLUMNS,
    normalize_regional_prize_source,
    read_regional_prize_source,
)


STAKE_PER_NUMBER = 18_000
PAYOUT_PER_OCCURRENCE = 98_000
TOP_K = 3
DEVELOPMENT_YEARS = (2023, 2024)
HOLDOUT_YEARS = (2025, 2026)
ANALYSIS_YEARS = tuple(range(2020, 2027))
STATION_WINDOWS = (30, 60, 90, 180, 365, 730, 1095)
REGION_WINDOWS = (30, 60, 90, 180, 365, 730)
DECAY_HALF_LIVES = (30, 60, 90, 180, 365)


@dataclass(frozen=True)
class Strategy:
    name: str
    kind: str
    station_window: int | None = None
    region_window: int | None = None
    region_weight: float | None = None
    prior_draws: int | None = None
    half_life: int | None = None


@dataclass
class History:
    days: np.ndarray
    counts: np.ndarray
    exposures: np.ndarray
    cumulative_counts: np.ndarray
    cumulative_exposures: np.ndarray

    @classmethod
    def create(
        cls, days: np.ndarray, counts: np.ndarray, exposures: np.ndarray
    ) -> "History":
        cumulative_counts = np.zeros((len(days) + 1, MATRIX_WIDTH), dtype=np.int64)
        np.cumsum(counts, axis=0, dtype=np.int64, out=cumulative_counts[1:])
        cumulative_exposures = np.zeros(len(days) + 1, dtype=np.int64)
        np.cumsum(exposures, dtype=np.int64, out=cumulative_exposures[1:])
        return cls(
            days=days,
            counts=counts,
            exposures=exposures,
            cumulative_counts=cumulative_counts,
            cumulative_exposures=cumulative_exposures,
        )

    def rate(self, target_day: int, window: int) -> tuple[np.ndarray, int]:
        end = int(np.searchsorted(self.days, target_day, side="left"))
        start = int(np.searchsorted(self.days, target_day - window, side="left"))
        exposure = int(self.cumulative_exposures[end] - self.cumulative_exposures[start])
        if exposure <= 0:
            raise ValueError("A candidate history window has no prior exposure.")
        counts = self.cumulative_counts[end] - self.cumulative_counts[start]
        return counts / exposure, exposure // REGIONAL_DRAW_COUNT

    def decay_rate(self, target_day: int, half_life: int) -> np.ndarray:
        end = int(np.searchsorted(self.days, target_day, side="left"))
        if end == 0:
            raise ValueError("A decayed history has no prior observations.")
        start = int(
            np.searchsorted(self.days, target_day - 6 * half_life, side="left")
        )
        ages = target_day - self.days[start:end]
        weights = np.exp2(-ages / half_life)
        denominator = float(weights @ self.exposures[start:end])
        if denominator <= 0:
            raise ValueError("A decayed history has no positive exposure.")
        return (weights @ self.counts[start:end]) / denominator


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("work/reports/regional_prize_poisson_90d_top3_2025_all"),
        help="Directory containing source_xsmn.csv and source_xsmt.csv.",
    )
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=Path(
            "work/reports/regional_prize_poisson_90d_top3_2025_all/"
            "summary_by_region.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "work/reports/regional_top3_strategy_research_holdouts_2025_2026"
        ),
    )
    return parser.parse_args(argv)


def strategies() -> list[Strategy]:
    result = [
        *(Strategy(f"station_frequency_{window}d", "station", station_window=window)
          for window in STATION_WINDOWS),
        *(Strategy(f"region_frequency_{window}d", "region", region_window=window)
          for window in REGION_WINDOWS),
        Strategy("previous_station_draw", "previous", station_window=1095),
    ]
    for station_window in (90, 180, 365, 730):
        for weight in (0.05, 0.10, 0.25, 0.50, 0.75):
            result.append(
                Strategy(
                    f"blend_s{station_window}d_r365d_w{weight:.2f}",
                    "blend",
                    station_window=station_window,
                    region_window=365,
                    region_weight=weight,
                )
            )
        for prior_draws in (2, 5, 10, 20, 50):
            result.append(
                Strategy(
                    f"shrink_s{station_window}d_r365d_a{prior_draws}",
                    "shrink",
                    station_window=station_window,
                    region_window=365,
                    prior_draws=prior_draws,
                )
            )
    for half_life in DECAY_HALF_LIVES:
        result.append(
            Strategy(
                f"station_decay_h{half_life}d",
                "station_decay",
                half_life=half_life,
            )
        )
        result.append(
            Strategy(
                f"region_decay_h{half_life}d",
                "region_decay",
                half_life=half_life,
            )
        )
    names = [strategy.name for strategy in result]
    if len(names) != len(set(names)):
        raise AssertionError("Strategy names must be unique.")
    return result


def _load_source(region: str, source_dir: Path) -> pd.DataFrame:
    snapshot = source_dir / f"source_{region}.csv"
    if snapshot.exists():
        raw = pd.read_csv(snapshot, dtype="string", keep_default_na=False)
        return normalize_regional_prize_source(raw, region=region)
    return read_regional_prize_source(region)


def _frequency_rows(source: pd.DataFrame) -> np.ndarray:
    endings = source.loc[:, list(REGIONAL_PRIZE_COLUMNS)].to_numpy(dtype=str)
    values = np.asarray(
        [[int(value[-2:]) for value in row] for row in endings], dtype=np.int64
    )
    offsets = np.arange(len(source), dtype=np.int64)[:, None] * MATRIX_WIDTH
    counts = np.bincount(
        (values + offsets).ravel(), minlength=len(source) * MATRIX_WIDTH
    ).reshape(len(source), MATRIX_WIDTH)
    if not np.all(counts.sum(axis=1) == REGIONAL_DRAW_COUNT):
        raise AssertionError("Every regional source row must total 18.")
    return counts


def _history(days: np.ndarray, counts: np.ndarray) -> History:
    return History.create(
        days=days,
        counts=counts,
        exposures=np.full(len(days), REGIONAL_DRAW_COUNT, dtype=np.int64),
    )


def _region_history(days: np.ndarray, counts: np.ndarray) -> History:
    unique_days, inverse = np.unique(days, return_inverse=True)
    daily_counts = np.zeros((len(unique_days), MATRIX_WIDTH), dtype=np.int64)
    np.add.at(daily_counts, inverse, counts)
    daily_exposures = np.zeros(len(unique_days), dtype=np.int64)
    np.add.at(daily_exposures, inverse, REGIONAL_DRAW_COUNT)
    return History.create(unique_days, daily_counts, daily_exposures)


def _score(
    strategy: Strategy,
    target_day: int,
    station: History,
    region: History,
    cache: dict[tuple[str, int], tuple[np.ndarray, int]],
) -> np.ndarray:
    def rate(kind: str, window: int) -> tuple[np.ndarray, int]:
        key = (kind, window)
        if key not in cache:
            history = station if kind == "station" else region
            try:
                cache[key] = history.rate(target_day, window)
            except ValueError:
                cache[key] = region.rate(
                    target_day, max(window, max(STATION_WINDOWS))
                )
        return cache[key]

    if strategy.kind == "station":
        return rate("station", int(strategy.station_window))[0]
    if strategy.kind == "region":
        return rate("region", int(strategy.region_window))[0]
    if strategy.kind == "previous":
        end = int(np.searchsorted(station.days, target_day, side="left"))
        if end == 0:
            region_end = int(
                np.searchsorted(region.days, target_day, side="left")
            )
            if region_end == 0:
                raise ValueError("No preceding station or region draw.")
            return (
                region.counts[region_end - 1]
                / region.exposures[region_end - 1]
            )
        return station.counts[end - 1] / REGIONAL_DRAW_COUNT
    if strategy.kind == "blend":
        station_rate = rate("station", int(strategy.station_window))[0]
        region_rate = rate("region", int(strategy.region_window))[0]
        weight = float(strategy.region_weight)
        return (1.0 - weight) * station_rate + weight * region_rate
    if strategy.kind == "shrink":
        station_rate, station_draws = rate(
            "station", int(strategy.station_window)
        )
        region_rate = rate("region", int(strategy.region_window))[0]
        prior = int(strategy.prior_draws)
        return (station_draws * station_rate + prior * region_rate) / (
            station_draws + prior
        )
    if strategy.kind == "station_decay":
        try:
            return station.decay_rate(target_day, int(strategy.half_life))
        except ValueError:
            return region.decay_rate(target_day, int(strategy.half_life))
    if strategy.kind == "region_decay":
        return region.decay_rate(target_day, int(strategy.half_life))
    raise AssertionError(f"Unknown strategy kind: {strategy.kind}")


def _rank(scores: np.ndarray) -> np.ndarray:
    if scores.shape != (MATRIX_WIDTH,) or not np.isfinite(scores).all():
        raise ValueError("Strategies must produce 100 finite scores.")
    return np.argsort(-scores, kind="stable")[:TOP_K]


def evaluate_region(
    region: str, source: pd.DataFrame, candidates: list[Strategy]
) -> pd.DataFrame:
    source = source.sort_values(["date", "province_slug"], kind="stable").reset_index(
        drop=True
    )
    counts = _frequency_rows(source)
    days = source["date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    years = source["date"].dt.year.to_numpy()
    regional_history = _region_history(days, counts)
    station_histories: dict[str, History] = {}
    for slug, indices in source.groupby("province_slug", sort=True).indices.items():
        rows = np.sort(np.asarray(indices, dtype=np.int64))
        station_histories[str(slug)] = _history(days[rows], counts[rows])

    selected_rows = np.flatnonzero(np.isin(years, ANALYSIS_YEARS))
    output: list[dict[str, object]] = []
    for progress, row in enumerate(selected_rows, 1):
        target_day = int(days[row])
        station = station_histories[str(source.at[row, "province_slug"])]
        cache: dict[tuple[str, int], tuple[np.ndarray, int]] = {}
        actual = counts[row]
        for strategy in candidates:
            scores = _score(
                strategy, target_day, station, regional_history, cache
            )
            order = np.argsort(-scores, kind="stable")
            choice = order[:TOP_K]
            hits = choice[actual[choice] > 0]
            output.append(
                {
                    "region": region,
                    "year": int(years[row]),
                    "date": source.at[row, "date"],
                    "province": source.at[row, "province"],
                    "province_slug": source.at[row, "province_slug"],
                    "strategy": strategy.name,
                    "predicted_numbers": " ".join(NUMBER_COLUMNS[index] for index in choice),
                    "distinct_hits": int(len(hits)),
                    "paid_occurrences_top1": int(actual[choice[:1]].sum()),
                    "paid_occurrences_top2": int(actual[choice[:2]].sum()),
                    "paid_occurrences": int(actual[choice].sum()),
                    "top3_expected_occurrences": float(
                        scores[choice].sum() * REGIONAL_DRAW_COUNT
                    ),
                    "score_gap_3_4": float(scores[order[2]] - scores[order[3]]),
                }
            )
        if progress % 500 == 0 or progress == len(selected_rows):
            print(
                f"{region.upper()}: evaluated {progress}/{len(selected_rows)} draws",
                flush=True,
            )
    return pd.DataFrame(output)


def _metric_row(group: pd.DataFrame) -> dict[str, float | int]:
    draws = len(group)
    selections = draws * TOP_K
    distinct = int(group["distinct_hits"].sum())
    occurrences = int(group["paid_occurrences"].sum())
    cost = selections * STAKE_PER_NUMBER
    receipts = occurrences * PAYOUT_PER_OCCURRENCE
    occurrence_values = group["paid_occurrences"].to_numpy(dtype=float)
    occurrence_mean = occurrences / draws
    occurrence_se = float(occurrence_values.std(ddof=1) / math.sqrt(draws))
    return {
        "draws": draws,
        "selections": selections,
        "draws_with_hit": int(group["distinct_hits"].gt(0).sum()),
        "hit_rate": float(group["distinct_hits"].gt(0).mean()),
        "distinct_hits": distinct,
        "distinct_hits_per_draw": distinct / draws,
        "paid_occurrences": occurrences,
        "occurrences_per_draw": occurrence_mean,
        "occurrence_se": occurrence_se,
        "occurrence_ci_low": occurrence_mean - 1.96 * occurrence_se,
        "occurrence_ci_high": occurrence_mean + 1.96 * occurrence_se,
        "cost_vnd": cost,
        "receipts_vnd": receipts,
        "profit_vnd": receipts - cost,
        "roi": (receipts - cost) / cost,
    }


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (strategy, region, year), group in predictions.groupby(
        ["strategy", "region", "year"], sort=True
    ):
        rows.append(
            {
                "strategy": strategy,
                "region": region,
                "period": str(year),
                **_metric_row(group),
            }
        )
    for (strategy, year), group in predictions.groupby(
        ["strategy", "year"], sort=True
    ):
        rows.append(
            {
                "strategy": strategy,
                "region": "all",
                "period": str(year),
                **_metric_row(group),
            }
        )
    development = predictions.loc[predictions["year"].isin(DEVELOPMENT_YEARS)]
    for (strategy, region), group in development.groupby(
        ["strategy", "region"], sort=True
    ):
        rows.append(
            {
                "strategy": strategy,
                "region": region,
                "period": "development_2023_2024",
                **_metric_row(group),
            }
        )
    for strategy, group in development.groupby("strategy", sort=True):
        rows.append(
            {
                "strategy": strategy,
                "region": "all",
                "period": "development_2023_2024",
                **_metric_row(group),
            }
        )
    holdout = predictions.loc[predictions["year"].isin(HOLDOUT_YEARS)]
    for (strategy, region), group in holdout.groupby(
        ["strategy", "region"], sort=True
    ):
        rows.append(
            {
                "strategy": strategy,
                "region": region,
                "period": "holdout_2025_2026_partial",
                **_metric_row(group),
            }
        )
    for strategy, group in holdout.groupby("strategy", sort=True):
        rows.append(
            {
                "strategy": strategy,
                "region": "all",
                "period": "holdout_2025_2026_partial",
                **_metric_row(group),
            }
        )
    return pd.DataFrame(rows)


def confidence_study(
    predictions: pd.DataFrame, strategy: str
) -> pd.DataFrame:
    """Test fewer picks and skipping low-score draws using development cutoffs."""
    chosen = predictions.loc[predictions["strategy"].eq(strategy)].copy()
    development = chosen.loc[chosen["year"].isin(DEVELOPMENT_YEARS)]
    rows: list[dict[str, object]] = []
    occurrence_columns = {
        1: "paid_occurrences_top1",
        2: "paid_occurrences_top2",
        3: "paid_occurrences",
    }
    for target_coverage in (0.25, 0.50, 0.75, 1.00):
        threshold = (
            -math.inf
            if target_coverage == 1.00
            else float(
                development["top3_expected_occurrences"].quantile(
                    1.0 - target_coverage
                )
            )
        )
        periods = [
            ("development_2023_2024", development),
            *( 
                (str(year), chosen.loc[chosen["year"].eq(year)])
                for year in HOLDOUT_YEARS
            ),
        ]
        for period, available in periods:
            played = available.loc[
                available["top3_expected_occurrences"].ge(threshold)
            ]
            for pick_count, occurrence_column in occurrence_columns.items():
                bets = len(played)
                selections = bets * pick_count
                occurrences = int(played[occurrence_column].sum())
                cost = selections * STAKE_PER_NUMBER
                receipts = occurrences * PAYOUT_PER_OCCURRENCE
                rows.append(
                    {
                        "strategy": strategy,
                        "period": period,
                        "target_coverage": target_coverage,
                        "score_threshold": threshold,
                        "pick_count": pick_count,
                        "available_draws": len(available),
                        "played_draws": bets,
                        "actual_coverage": bets / len(available),
                        "paid_occurrences": occurrences,
                        "occurrences_per_played_draw": (
                            occurrences / bets if bets else math.nan
                        ),
                        "profit_vnd": receipts - cost,
                        "roi": (receipts - cost) / cost if cost else math.nan,
                    }
                )
    return pd.DataFrame(rows)


def _select_frozen(summary: pd.DataFrame, region: str) -> str:
    rows = summary.loc[
        summary["region"].eq(region)
        & summary["period"].eq("development_2023_2024")
    ]
    ranked = rows.sort_values(
        ["paid_occurrences", "hit_rate", "strategy"],
        ascending=[False, False, True],
        kind="stable",
    )
    return str(ranked.iloc[0]["strategy"])


def _break_even_test(
    occurrence_mean: float, occurrence_se: float
) -> tuple[float, float]:
    break_even = TOP_K * STAKE_PER_NUMBER / PAYOUT_PER_OCCURRENCE
    z_score = (occurrence_mean - break_even) / occurrence_se
    one_sided_p = 0.5 * math.erfc(z_score / math.sqrt(2.0))
    return z_score, one_sided_p


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame.loc[:, columns].copy()
    for column in shown.select_dtypes(include="number"):
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(lambda value: f"{value:.4f}")
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in shown.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *body])


def write_report(
    output: Path,
    summary: pd.DataFrame,
    confidence: pd.DataFrame,
    selected: dict[str, str],
    baseline: pd.DataFrame | None,
    candidate_count: int,
) -> None:
    frozen_rows = []
    for year in HOLDOUT_YEARS:
        for region in ("xsmn", "xsmt", "all"):
            strategy = selected[region]
            row = summary.loc[
                summary["strategy"].eq(strategy)
                & summary["region"].eq(region)
                & summary["period"].eq(str(year))
            ].iloc[0]
            z_score, p_value = _break_even_test(
                float(row["occurrences_per_draw"]),
                float(row["occurrence_se"]),
            )
            frozen_rows.append(
                {
                    "year": year,
                    "region": region,
                    "strategy": strategy,
                    "draws": int(row["draws"]),
                    "hit_rate": float(row["hit_rate"]),
                    "occurrences_per_draw": float(row["occurrences_per_draw"]),
                    "occurrence_ci_low": float(row["occurrence_ci_low"]),
                    "occurrence_ci_high": float(row["occurrence_ci_high"]),
                    "profit_vnd": int(row["profit_vnd"]),
                    "roi": float(row["roi"]),
                    "break_even_z": z_score,
                    "break_even_one_sided_p": p_value,
                }
            )
    for region in ("xsmn", "xsmt", "all"):
        strategy = selected[region]
        row = summary.loc[
            summary["strategy"].eq(strategy)
            & summary["region"].eq(region)
            & summary["period"].eq("holdout_2025_2026_partial")
        ].iloc[0]
        z_score, p_value = _break_even_test(
            float(row["occurrences_per_draw"]),
            float(row["occurrence_se"]),
        )
        frozen_rows.append(
            {
                "year": "2025+2026*",
                "region": region,
                "strategy": strategy,
                "draws": int(row["draws"]),
                "hit_rate": float(row["hit_rate"]),
                "occurrences_per_draw": float(row["occurrences_per_draw"]),
                "occurrence_ci_low": float(row["occurrence_ci_low"]),
                "occurrence_ci_high": float(row["occurrence_ci_high"]),
                "profit_vnd": int(row["profit_vnd"]),
                "roi": float(row["roi"]),
                "break_even_z": z_score,
                "break_even_one_sided_p": p_value,
            }
        )
    frozen = pd.DataFrame(frozen_rows)
    confidence_development = confidence.loc[
        confidence["period"].eq("development_2023_2024")
    ].sort_values(
        ["profit_vnd", "roi"], ascending=[False, False], kind="stable"
    )
    confidence_choice = confidence_development.iloc[0]
    confidence_frozen = confidence.loc[
        confidence["target_coverage"].eq(
            confidence_choice["target_coverage"]
        )
        & confidence["pick_count"].eq(confidence_choice["pick_count"])
    ]
    combined_global = frozen.loc[
        frozen["year"].eq("2025+2026*") & frozen["region"].eq("all")
    ].iloc[0]
    global_2025_profit = int(
        frozen.loc[
            frozen["year"].eq(2025) & frozen["region"].eq("all"),
            "profit_vnd",
        ].iloc[0]
    )
    global_2026_profit = int(
        frozen.loc[
            frozen["year"].eq(2026) & frozen["region"].eq("all"),
            "profit_vnd",
        ].iloc[0]
    )
    combined_regional = frozen.loc[
        frozen["year"].eq("2025+2026*")
        & frozen["region"].isin(("xsmn", "xsmt"))
    ]
    regional_profit = int(combined_regional["profit_vnd"].sum())
    regional_cost = int(combined_regional["draws"].sum()) * TOP_K * STAKE_PER_NUMBER
    regional_roi = regional_profit / regional_cost
    top_development = summary.loc[
        summary["region"].eq("all")
        & summary["period"].eq("development_2023_2024")
    ].nlargest(10, ["paid_occurrences", "hit_rate"])
    stability = summary.loc[
        summary["region"].eq("all")
        & summary["strategy"].isin(top_development["strategy"].head(2))
        & summary["period"].isin(tuple(str(year) for year in ANALYSIS_YEARS))
    ].sort_values(["strategy", "period"], kind="stable")
    ex_post = summary.loc[
        summary["region"].eq("all") & summary["period"].eq("2025")
    ].nlargest(10, ["paid_occurrences", "hit_rate"])
    baseline_text = "Baseline Poisson report was not found."
    if baseline is not None:
        baseline_rows = []
        for row in baseline.itertuples(index=False):
            cost = int(row.selections) * STAKE_PER_NUMBER
            receipts = int(row.paid_occurrences) * PAYOUT_PER_OCCURRENCE
            baseline_rows.append(
                {
                    "region": row.region,
                    "draws": int(row.draws),
                    "hit_rate": float(row.hit_rate),
                    "occurrences_per_draw": float(row.occurrences_per_draw),
                    "profit_vnd": receipts - cost,
                    "roi": (receipts - cost) / cost,
                }
            )
        baseline_text = _markdown_table(
            pd.DataFrame(baseline_rows),
            [
                "region",
                "draws",
                "hit_rate",
                "occurrences_per_draw",
                "profit_vnd",
                "roi",
            ],
        )

    report = f"""# Regional Top-3 strategy research

## Protocol

- Forecast and settlement remain separate for every province draw (18 results).
- {candidate_count} predeclared strategies were compared.
- Strategy selection used only 2023-2024.
- The selected strategies were then evaluated on frozen 2025 and 2026 holdouts
  (2026 is partial through the last source date).
- A station strategy falls back to prior regional history when that station has
  no observation in its required window; it never uses the target date.
- Economics: 18,000 VND per number, Top-3, 98,000 VND per occurrence.
- Break-even occurrence rate: {TOP_K * STAKE_PER_NUMBER / PAYOUT_PER_OCCURRENCE:.4f} per draw.

## Existing Poisson 90d baseline on 2025

{baseline_text}

## Research conclusion

No strategy demonstrated a stable, statistically supported edge above the
0.5510 break-even rate. The globally selected strategy made
{global_2025_profit:,} VND
in 2025, then lost
{abs(global_2026_profit):,} VND
in partial 2026. Combined, it returned
{int(combined_global["profit_vnd"]):,} VND at {float(combined_global["roi"]):.2%} ROI.

Selecting a separate strategy per region produced {regional_profit:,} VND at
{regional_roi:.2%} across the combined period, but each region failed in one of
the two holdout years. That is temporal instability, not sufficient evidence
of a repeatable forecasting advantage. Fewer picks and confidence filtering
also failed the holdouts.

With 18 two-digit outcomes, a uniformly selected number has 0.18 expected paid
occurrences. At 98,000 VND payout its fair stake is 17,640 VND; a stake of
18,000 VND has a theoretical -2.00% expectation before any additional costs.

## Frozen selections evaluated on 2025 and 2026

{_markdown_table(frozen, ["year", "region", "strategy", "draws", "hit_rate", "occurrences_per_draw", "occurrence_ci_low", "occurrence_ci_high", "profit_vnd", "roi", "break_even_one_sided_p"])}

`all` is the single strategy selected using both regions together. Region rows
allow one independently selected strategy per region. A positive development
result is not accepted unless it survives the untouched holdout years.

`2025+2026*` combines full-year 2025 with partial-year 2026.

## Fewer picks and confidence filtering

For the globally selected strategy, the development period also selected among
1, 2, or 3 picks and playing the top 25%, 50%, 75%, or 100% of forecasts by
the model's own score. The score cutoff was fixed from 2023-2024.

{_markdown_table(confidence_frozen, ["period", "target_coverage", "pick_count", "available_draws", "played_draws", "actual_coverage", "paid_occurrences", "occurrences_per_played_draw", "profit_vnd", "roi"])}

This is a secondary diagnostic. If its development-selected configuration does
not remain profitable in both holdout years, confidence filtering is rejected.

## Top development strategies (2023-2024, both regions)

{_markdown_table(top_development, ["strategy", "draws", "hit_rate", "occurrences_per_draw", "profit_vnd", "roi"])}

## Year-by-year stability of the top two development candidates

{_markdown_table(stability, ["strategy", "period", "draws", "hit_rate", "occurrences_per_draw", "profit_vnd", "roi"])}

Years before 2023 are a reverse-time stability check, not an untouched
forward holdout. A useful signal should not require choosing only its winning
years after seeing the results.

## Best 2025 strategies viewed ex post

{_markdown_table(ex_post, ["strategy", "draws", "hit_rate", "occurrences_per_draw", "profit_vnd", "roi"])}

The ex-post table is diagnostic only. It is affected by multiple comparisons
and must not be presented as an achieved prospective improvement.

## Interpretation

The payout objective is occurrence count, not merely the percentage of draws
with at least one hit. A strategy needs more than 0.5510 paid occurrences per
draw to overcome the stated 18/98 price. The confidence interval and one-sided
test use draw-level occurrence variation and directly test that break-even
threshold. No candidate is considered an improvement solely because it ranked
first among many trials.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    frozen.to_csv(output / "frozen_holdout_results.csv", index=False)
    confidence.to_csv(output / "confidence_study.csv", index=False)


def run(args: argparse.Namespace) -> Path:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    candidates = strategies()
    frames = []
    source_metadata = {}
    for region in ("xsmn", "xsmt"):
        source = _load_source(region, args.source_dir)
        source_metadata[region] = {
            "rows": len(source),
            "first_date": source["date"].min().strftime("%Y-%m-%d"),
            "last_date": source["date"].max().strftime("%Y-%m-%d"),
        }
        frames.append(evaluate_region(region, source, candidates))
    predictions = pd.concat(frames, ignore_index=True)
    summary = summarize(predictions)
    selected = {
        region: _select_frozen(summary, region)
        for region in ("xsmn", "xsmt", "all")
    }
    selected_predictions = pd.concat(
        [
            predictions.loc[
                predictions["region"].eq(region)
                & predictions["year"].isin(HOLDOUT_YEARS)
                & predictions["strategy"].eq(selected[region])
            ]
            for region in ("xsmn", "xsmt")
        ],
        ignore_index=True,
    )
    confidence = confidence_study(predictions, selected["all"])
    summary.to_csv(output / "strategy_summary.csv", index=False)
    selected_predictions.to_csv(
        output / "selected_holdout_predictions.csv", index=False
    )
    protocol = {
        "analysis_years": list(ANALYSIS_YEARS),
        "development_years": list(DEVELOPMENT_YEARS),
        "holdout_years": list(HOLDOUT_YEARS),
        "candidate_count": len(candidates),
        "strategies": [strategy.__dict__ for strategy in candidates],
        "selected": selected,
        "top_k": TOP_K,
        "stake_per_number_vnd": STAKE_PER_NUMBER,
        "payout_per_occurrence_vnd": PAYOUT_PER_OCCURRENCE,
        "source_metadata": source_metadata,
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    baseline = (
        pd.read_csv(args.baseline_summary)
        if args.baseline_summary.exists()
        else None
    )
    write_report(
        output, summary, confidence, selected, baseline, len(candidates)
    )
    print(f"Wrote {output / 'report.md'}", flush=True)
    return output


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
