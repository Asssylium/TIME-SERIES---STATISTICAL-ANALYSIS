"""Compare historical XSMB, XSMN, and XSMT draw dynamics.

The comparison uses a common date range and normalizes every draw to a
distribution over 00..99. It is diagnostic: it tests whether number identity,
station identity, or the immediately preceding draw contains a reproducible
signal that would justify transferring the daily XSMB model unchanged.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.data_loader import MATRIX_WIDTH, XSMBDataLoader
from src.regional_prize_features import (
    REGIONAL_DRAW_COUNT,
    REGIONAL_PRIZE_COLUMNS,
    normalize_regional_prize_source,
)


ANALYSIS_START = pd.Timestamp("2020-01-01")
SPLIT_DATE = pd.Timestamp("2023-07-01")
PERMUTATIONS = 999
SEED = 20261118


@dataclass(frozen=True)
class DrawPanel:
    name: str
    dates: pd.DatetimeIndex
    stations: np.ndarray
    counts: np.ndarray
    outcomes_per_draw: int

    def between(self, start: pd.Timestamp, end: pd.Timestamp) -> "DrawPanel":
        mask = (self.dates >= start) & (self.dates <= end)
        return DrawPanel(
            name=self.name,
            dates=self.dates[mask],
            stations=self.stations[mask],
            counts=self.counts[mask],
            outcomes_per_draw=self.outcomes_per_draw,
        )


def _regional_counts(source: pd.DataFrame) -> np.ndarray:
    endings = source.loc[:, list(REGIONAL_PRIZE_COLUMNS)].to_numpy(dtype=str)
    values = np.asarray(
        [[int(value[-2:]) for value in row] for row in endings], dtype=np.int64
    )
    offsets = np.arange(len(source), dtype=np.int64)[:, None] * MATRIX_WIDTH
    counts = np.bincount(
        (values + offsets).ravel(), minlength=len(source) * MATRIX_WIDTH
    ).reshape(len(source), MATRIX_WIDTH)
    if not np.all(counts.sum(axis=1) == REGIONAL_DRAW_COUNT):
        raise AssertionError("Every regional draw must contain 18 outcomes.")
    return counts


def load_xsmb(path: Path) -> DrawPanel:
    raw = pd.read_csv(path, dtype="string", keep_default_na=False)
    prize_columns = tuple(column for column in raw.columns if column != "date")
    frequency, _ = XSMBDataLoader(
        prize_columns=prize_columns
    ).preprocess_and_build_matrices(raw)
    return DrawPanel(
        name="xsmb",
        dates=frequency.index,
        stations=np.full(len(frequency), "xsmb", dtype=object),
        counts=frequency.to_numpy(dtype=np.int64),
        outcomes_per_draw=27,
    )


def load_regional(region: str, path: Path) -> DrawPanel:
    raw = pd.read_csv(path, dtype="string", keep_default_na=False)
    source = normalize_regional_prize_source(raw, region=region)
    return DrawPanel(
        name=region,
        dates=pd.DatetimeIndex(source["date"]),
        stations=source["province_slug"].to_numpy(dtype=object),
        counts=_regional_counts(source),
        outcomes_per_draw=REGIONAL_DRAW_COUNT,
    )


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    x = np.asarray(left, dtype=float).ravel()
    y = np.asarray(right, dtype=float).ravel()
    x -= x.mean()
    y -= y.mean()
    denominator = math.sqrt(float(x @ x) * float(y @ y))
    return float((x @ y) / denominator) if denominator else math.nan


def _permutation_correlation(
    left: np.ndarray,
    right: np.ndarray,
    *,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    observed = _pearson(left, right)
    null = np.empty(permutations, dtype=float)
    flat = np.asarray(right).ravel()
    for index in range(permutations):
        null[index] = _pearson(left, rng.permutation(flat))
    p_value = (1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (
        permutations + 1
    )
    return observed, float(p_value)


def _aggregate_stability(
    panel: DrawPanel,
    *,
    split: pd.Timestamp,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    early = panel.counts[panel.dates < split].sum(axis=0, dtype=np.int64)
    late = panel.counts[panel.dates >= split].sum(axis=0, dtype=np.int64)
    return _permutation_correlation(
        early / early.sum(), late / late.sum(), permutations=permutations, rng=rng
    )


def _station_stability(
    panel: DrawPanel,
    *,
    split: pd.Timestamp,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float, int]:
    if panel.name == "xsmb":
        return math.nan, math.nan, 1
    early_mask = panel.dates < split
    late_mask = ~early_mask
    early_region = panel.counts[early_mask].sum(axis=0, dtype=np.int64)
    late_region = panel.counts[late_mask].sum(axis=0, dtype=np.int64)
    early_region_rate = early_region / early_region.sum()
    late_region_rate = late_region / late_region.sum()
    stations = sorted(set(panel.stations[early_mask]) & set(panel.stations[late_mask]))
    left_rows: list[np.ndarray] = []
    right_rows: list[np.ndarray] = []
    for station in stations:
        first = panel.counts[early_mask & (panel.stations == station)].sum(axis=0)
        second = panel.counts[late_mask & (panel.stations == station)].sum(axis=0)
        left_rows.append(first / first.sum() - early_region_rate)
        right_rows.append(second / second.sum() - late_region_rate)
    left = np.asarray(left_rows)
    right = np.asarray(right_rows)
    observed = _pearson(left, right)
    null = np.empty(permutations, dtype=float)
    for iteration in range(permutations):
        shuffled = np.asarray(
            [rng.permutation(row) for row in right], dtype=float
        )
        null[iteration] = _pearson(left, shuffled)
    p_value = (1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (
        permutations + 1
    )
    return observed, float(p_value), len(stations)


def _serial_overlap(
    panel: DrawPanel,
    *,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, int]:
    presence = panel.counts > 0
    groups = [
        np.flatnonzero(panel.stations == station)
        for station in sorted(set(panel.stations))
    ]

    def statistic(right_orders: list[np.ndarray] | None = None) -> tuple[float, float]:
        overlaps: list[np.ndarray] = []
        expected: list[np.ndarray] = []
        for group_index, rows in enumerate(groups):
            ordered = rows[np.argsort(panel.dates[rows], kind="stable")]
            if len(ordered) < 2:
                continue
            left = ordered[:-1]
            right = ordered[1:] if right_orders is None else right_orders[group_index]
            overlaps.append(np.logical_and(presence[left], presence[right]).sum(axis=1))
            expected.append(
                presence[left].sum(axis=1) * presence[right].sum(axis=1) / MATRIX_WIDTH
            )
        observed_values = np.concatenate(overlaps)
        expected_values = np.concatenate(expected)
        return float(observed_values.mean()), float((observed_values - expected_values).mean())

    mean_overlap, excess = statistic()
    null = np.empty(permutations, dtype=float)
    for iteration in range(permutations):
        orders: list[np.ndarray] = []
        for rows in groups:
            ordered = rows[np.argsort(panel.dates[rows], kind="stable")]
            orders.append(rng.permutation(ordered)[: max(0, len(ordered) - 1)])
        _, null[iteration] = statistic(orders)
    p_value = (1 + np.count_nonzero(null >= excess)) / (permutations + 1)
    pairs = sum(max(0, len(rows) - 1) for rows in groups)
    return mean_overlap, excess, float(p_value), pairs


def structural_metrics(panel: DrawPanel) -> dict[str, object]:
    presence = panel.counts > 0
    distinct = presence.sum(axis=1)
    repeated_occurrences = panel.outcomes_per_draw - distinct
    gaps: list[int] = []
    for station in sorted(set(panel.stations)):
        dates = np.sort(panel.dates[panel.stations == station].to_numpy(dtype="datetime64[D]"))
        if len(dates) > 1:
            gaps.extend(np.diff(dates).astype(int).tolist())
    null_distinct = MATRIX_WIDTH * (
        1.0 - (1.0 - 1.0 / MATRIX_WIDTH) ** panel.outcomes_per_draw
    )
    expected_variance = panel.outcomes_per_draw * 0.01 * 0.99
    variance_ratio = float(panel.counts.var(axis=0, ddof=1).mean() / expected_variance)
    return {
        "panel": panel.name,
        "draws": len(panel.dates),
        "stations": len(set(panel.stations)),
        "outcomes_per_draw": panel.outcomes_per_draw,
        "median_gap_days": float(np.median(gaps)),
        "mean_distinct": float(distinct.mean()),
        "uniform_null_distinct": null_distinct,
        "mean_duplicate_occurrences": float(repeated_occurrences.mean()),
        "draws_with_duplicate_rate": float((repeated_occurrences > 0).mean()),
        "count_variance_ratio": variance_ratio,
    }


def signal_metrics(
    panel: DrawPanel,
    *,
    split: pd.Timestamp,
    permutations: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    total = panel.counts.sum(axis=0, dtype=np.int64)
    shares = total / total.sum()
    aggregate_corr, aggregate_p = _aggregate_stability(
        panel, split=split, permutations=permutations, rng=rng
    )
    station_corr, station_p, stable_stations = _station_stability(
        panel, split=split, permutations=permutations, rng=rng
    )
    overlap, overlap_excess, overlap_p, pairs = _serial_overlap(
        panel, permutations=permutations, rng=rng
    )
    return {
        "panel": panel.name,
        "max_number_share_deviation_pp": float(np.abs(shares - 0.01).max() * 100),
        "number_share_rmse_pp": float(np.sqrt(np.mean((shares - 0.01) ** 2)) * 100),
        "split_half_number_corr": aggregate_corr,
        "split_half_number_p": aggregate_p,
        "station_effect_corr": station_corr,
        "station_effect_p": station_p,
        "stations_in_split_test": stable_stations,
        "consecutive_pairs": pairs,
        "mean_consecutive_distinct_overlap": overlap,
        "overlap_excess_vs_independence": overlap_excess,
        "overlap_one_sided_p": overlap_p,
    }


def yearly_stability(panel: DrawPanel) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    years = sorted(set(panel.dates.year))
    rates = {
        year: panel.counts[panel.dates.year == year].sum(axis=0).astype(float)
        for year in years
    }
    for year in years:
        rates[year] /= rates[year].sum()
    for first, second in zip(years, years[1:]):
        rows.append(
            {
                "panel": panel.name,
                "first_year": first,
                "second_year": second,
                "number_share_corr": _pearson(rates[first], rates[second]),
            }
        )
    return pd.DataFrame(rows)


def distribution_comparison(panels: list[DrawPanel]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for left_index, left in enumerate(panels):
        for right in panels[left_index + 1 :]:
            a = left.counts.sum(axis=0, dtype=np.int64).astype(float)
            b = right.counts.sum(axis=0, dtype=np.int64).astype(float)
            table = np.vstack([a, b])
            column_totals = table.sum(axis=0)
            grand = float(column_totals.sum())
            expected = table.sum(axis=1, keepdims=True) @ (column_totals[None, :] / grand)
            chi_square = float(((table - expected) ** 2 / expected).sum())
            rows.append(
                {
                    "left": left.name,
                    "right": right.name,
                    "number_share_corr": _pearson(a / a.sum(), b / b.sum()),
                    "max_share_difference_pp": float(
                        np.abs(a / a.sum() - b / b.sum()).max() * 100
                    ),
                    "cramers_v": math.sqrt(chi_square / grand),
                }
            )
    return pd.DataFrame(rows)


def _markdown(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame.loc[:, columns].copy()
    for column in shown.select_dtypes(include="number"):
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.5f}"
            )
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in shown.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *body])


def write_report(
    output: Path,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    structural: pd.DataFrame,
    signals: pd.DataFrame,
    yearly: pd.DataFrame,
    comparisons: pd.DataFrame,
    current_training: pd.DataFrame,
    permutations: int,
    seed: int,
) -> None:
    regional_station_signal = signals.loc[signals["panel"].isin(("xsmn", "xsmt"))]
    station_replicates = bool(
        regional_station_signal["station_effect_p"].lt(0.05).all()
        and regional_station_signal["station_effect_corr"].gt(0).all()
    )
    serial_replicates = bool(signals["overlap_one_sided_p"].lt(0.05).all())
    recommendation = (
        "A persistent province-number effect was detected in both regions, so a "
        "hierarchical province model is warranted."
        if station_replicates
        else "Province-number effects did not replicate in both regions. Use regional "
        "pooling with strong shrinkage; do not fit an independent high-capacity model "
        "for every province."
    )
    serial_text = (
        "Immediate-repeat effects replicated in every panel."
        if serial_replicates
        else "Immediate-repeat effects did not replicate in every panel, so last-draw "
        "and Markov features should not receive large weight."
    )
    report = f"""# XSMB versus XSMN/XSMT historical dynamics

## Protocol

- Common analysis period: **{start:%Y-%m-%d} through {end:%Y-%m-%d}**.
- Each row is one independently settled draw: one daily XSMB draw or one
  province-level XSMN/XSMT draw.
- All identity statistics use normalized 00-99 shares, so 27 versus 18 prize
  outcomes does not mechanically create a difference.
- Discovery/replication split: **{SPLIT_DATE:%Y-%m-%d}**.
- Permutation tests: **{permutations}**, seed **{seed}**.

## Structural differences

{_markdown(structural, ["panel", "draws", "stations", "outcomes_per_draw", "median_gap_days", "mean_distinct", "uniform_null_distinct", "mean_duplicate_occurrences", "draws_with_duplicate_rate", "count_variance_ratio"])}

XSMB is one daily series with 27 outcomes. XSMN/XSMT are panels of independent
province series with 18 outcomes and roughly weekly station gaps. Therefore an
XSMB feature meaning "yesterday" is not equivalent to the previous province
draw in a regional model.

## Reproducible-signal diagnostics

{_markdown(signals, ["panel", "max_number_share_deviation_pp", "number_share_rmse_pp", "split_half_number_corr", "split_half_number_p", "station_effect_corr", "station_effect_p", "consecutive_pairs", "overlap_excess_vs_independence", "overlap_one_sided_p"])}

- `split_half_number_corr` asks whether numbers that were high before the split
  remained high afterward.
- `station_effect_corr` asks whether a province-specific deviation from its
  regional average repeated after the split.
- `overlap_excess_vs_independence` asks whether consecutive draws shared more
  distinct numbers than their observed draw sizes imply under independence.

## Year-to-year number-share stability

{_markdown(yearly, ["panel", "first_year", "second_year", "number_share_corr"])}

## Cross-panel 00-99 distribution differences

{_markdown(comparisons, ["left", "right", "number_share_corr", "max_share_difference_pp", "cramers_v"])}

`cramers_v` is an effect size. With many outcomes, a tiny difference can be
statistically detectable without being forecast-useful.

## Model decision

**Do not transfer the current daily XSMB model unchanged.** {recommendation}
{serial_text}

The current regional Poisson backtest fits every province separately. Its
90-day training window actually contained:

{_markdown(current_training, ["region", "prediction_rows", "min_training_draws", "mean_training_draws", "max_training_draws"])}

That is too little province-level history for a high-capacity LightGBM model to
learn stable 00-99 effects, especially because the split-half province effects
above are approximately zero.

Use a regional hierarchical count model with this target and indexing:

1. One target is one `(region, province, draw_date)` row containing 18 counts.
2. History is measured in prior province draws, not assumed daily rows.
3. The predictive mean is a strongly shrunk mixture of uniform, regional, and
   province rates; region supplies most weight when a province has few draws.
4. Normalize predicted expected counts to sum to 18 before ranking Top-K.
5. Select all hyperparameters on earlier years and require the same frozen
   configuration to beat the 0.5510 Top-3 break-even rate in multiple later
   periods. If it does not, retain uniform/pooled rates as the honest baseline.

This is a different data model and estimator, but it is not evidence that
lottery outcomes are predictably profitable. It primarily prevents the XSMB
daily model from overfitting sparse province histories.
"""
    (output / "report.md").write_text(report, encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    panels = [
        load_xsmb(args.xsmb_source),
        load_regional("xsmn", args.regional_source_dir / "source_xsmn.csv"),
        load_regional("xsmt", args.regional_source_dir / "source_xsmt.csv"),
    ]
    common_end = min(panel.dates.max() for panel in panels)
    panels = [panel.between(args.start, common_end) for panel in panels]
    if any(len(panel.dates) < 365 for panel in panels):
        raise ValueError("Every panel needs at least 365 draws in the common period.")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    structural = pd.DataFrame(structural_metrics(panel) for panel in panels)
    signals = pd.DataFrame(
        signal_metrics(
            panel,
            split=args.split,
            permutations=args.permutations,
            rng=rng,
        )
        for panel in panels
    )
    yearly = pd.concat([yearly_stability(panel) for panel in panels], ignore_index=True)
    comparisons = distribution_comparison(panels)
    current_predictions = pd.read_csv(args.current_regional_predictions)
    current_training_rows: list[dict[str, object]] = []
    for region, group in current_predictions.groupby("region", sort=True):
        training_draws = group["training_draws"].astype(int)
        current_training_rows.append(
            {
                "region": region,
                "prediction_rows": len(group),
                "min_training_draws": int(training_draws.min()),
                "mean_training_draws": float(training_draws.mean()),
                "max_training_draws": int(training_draws.max()),
            }
        )
    all_training = current_predictions["training_draws"].astype(int)
    current_training_rows.append(
        {
            "region": "all",
            "prediction_rows": len(current_predictions),
            "min_training_draws": int(all_training.min()),
            "mean_training_draws": float(all_training.mean()),
            "max_training_draws": int(all_training.max()),
        }
    )
    current_training = pd.DataFrame(current_training_rows)
    structural.to_csv(output / "structural_metrics.csv", index=False)
    signals.to_csv(output / "signal_metrics.csv", index=False)
    yearly.to_csv(output / "yearly_stability.csv", index=False)
    comparisons.to_csv(output / "distribution_comparison.csv", index=False)
    current_training.to_csv(output / "current_model_training.csv", index=False)
    protocol = {
        "analysis_start": args.start.strftime("%Y-%m-%d"),
        "analysis_end": common_end.strftime("%Y-%m-%d"),
        "split_date": args.split.strftime("%Y-%m-%d"),
        "permutations": args.permutations,
        "seed": args.seed,
        "sources": {
            "xsmb": str(args.xsmb_source.resolve()),
            "xsmn": str((args.regional_source_dir / "source_xsmn.csv").resolve()),
            "xsmt": str((args.regional_source_dir / "source_xsmt.csv").resolve()),
            "current_regional_predictions": str(
                args.current_regional_predictions.resolve()
            ),
        },
        "source_sha256": {
            "xsmb": hashlib.sha256(args.xsmb_source.read_bytes()).hexdigest(),
            "xsmn": hashlib.sha256(
                (args.regional_source_dir / "source_xsmn.csv").read_bytes()
            ).hexdigest(),
            "xsmt": hashlib.sha256(
                (args.regional_source_dir / "source_xsmt.csv").read_bytes()
            ).hexdigest(),
            "current_regional_predictions": hashlib.sha256(
                args.current_regional_predictions.read_bytes()
            ).hexdigest(),
        },
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    write_report(
        output,
        start=args.start,
        end=common_end,
        structural=structural,
        signals=signals,
        yearly=yearly,
        comparisons=comparisons,
        current_training=current_training,
        permutations=args.permutations,
        seed=args.seed,
    )
    print(f"Wrote {output / 'report.md'}", flush=True)
    return output


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--xsmb-source", type=Path, default=Path("data/raw/xsmb_2026-11-05.csv")
    )
    parser.add_argument(
        "--regional-source-dir",
        type=Path,
        default=Path("work/reports/regional_prize_poisson_90d_top3_2025_all"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("work/reports/xsmb_vs_xsmn_xsmt_dynamics_2020_2026"),
    )
    parser.add_argument(
        "--current-regional-predictions",
        type=Path,
        default=Path(
            "work/reports/regional_prize_poisson_90d_top3_2025_all/"
            "daily_predictions.csv"
        ),
    )
    parser.add_argument("--start", type=pd.Timestamp, default=ANALYSIS_START)
    parser.add_argument("--split", type=pd.Timestamp, default=SPLIT_DATE)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    if args.permutations < 99:
        parser.error("--permutations must be at least 99")
    if args.split <= args.start:
        parser.error("--split must be later than --start")
    return args


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
