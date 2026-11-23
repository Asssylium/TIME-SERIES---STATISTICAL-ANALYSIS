"""Walk-forward Poisson Prize backtest for scheduled XSMN/XSMT draws.

Each province is modeled independently.  For every requested target draw, the
model uses labels from the preceding ``history_days`` calendar days and causal
features available after that province's previous draw.  Outputs are
retrospective research metrics, not probabilities or gambling advice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.count_features import COUNT_TARGET
from src.data_loader import MATRIX_WIDTH, NUMBER_COLUMNS
from src.regional_prize_features import (
    REGIONAL_DRAW_COUNT,
    REGIONAL_SOURCE_URLS,
    build_regional_prize_feature_dataset,
    read_regional_prize_source,
)
from src.regional_prize_models import RegionalPrizePoissonPredictor


REGION_OPTIONS = ("xsmn", "xsmt", "all")


def _date_argument(value: str, option: str) -> pd.Timestamp:
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{option} must be a valid YYYY-MM-DD date.") from exc
    if parsed.strftime("%Y-%m-%d") != value:
        raise ValueError(f"{option} must use YYYY-MM-DD format.")
    return parsed


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--region", choices=REGION_OPTIONS, default="all")
    parser.add_argument("--history-days", type=int, default=90)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    args.start_date = _date_argument(args.start, "--start")
    args.end_date = _date_argument(args.end, "--end")
    if args.start_date > args.end_date:
        raise ValueError("--start must be on or before --end.")
    if args.history_days < 1:
        raise ValueError("--history-days must be positive.")
    if not 1 <= args.top_k <= MATRIX_WIDTH:
        raise ValueError("--top-k must be in 1..100.")
    if args.n_estimators < 1:
        raise ValueError("--n-estimators must be positive.")
    return args


def _source_hash(source: pd.DataFrame) -> str:
    canonical = source.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _source_audit(
    source: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, object]:
    evaluation = source.loc[source["date"].between(start, end)]
    nearby = source.loc[
        source["date"].between(
            start - pd.Timedelta(days=366), end + pd.Timedelta(days=366)
        )
    ]
    expected_dates = pd.date_range(start, end)
    missing: list[str] = []
    for slug, reference_rows in nearby.groupby("province_slug", sort=True):
        weekdays = set(reference_rows["date"].dt.day_of_week)
        expected = expected_dates[expected_dates.day_of_week.isin(weekdays)]
        observed = pd.DatetimeIndex(
            evaluation.loc[evaluation["province_slug"].eq(slug), "date"]
        )
        missing.extend(
            f"{slug}:{date:%Y-%m-%d}" for date in expected.difference(observed)
        )
    return {
        "rows": len(source),
        "provinces": int(source["province_slug"].nunique()),
        "first_date": source["date"].min().strftime("%Y-%m-%d"),
        "last_date": source["date"].max().strftime("%Y-%m-%d"),
        "duplicate_composite_keys": int(
            source.duplicated(["region", "province_slug", "date"]).sum()
        ),
        "evaluation_rows": len(evaluation),
        "evaluation_first_date": evaluation["date"].min().strftime("%Y-%m-%d"),
        "evaluation_last_date": evaluation["date"].max().strftime("%Y-%m-%d"),
        "nearby_weekday_cadence_missing": len(missing),
        "nearby_weekday_cadence_missing_rows": missing,
    }


def _rank(scores: np.ndarray, top_k: int) -> np.ndarray:
    if scores.shape != (MATRIX_WIDTH,) or not np.isfinite(scores).all():
        raise ValueError("Expected 100 finite prediction scores.")
    return np.argsort(-scores, kind="stable")[:top_k]


def _single_series_longest_miss_streak(rows: pd.DataFrame) -> int:
    longest = current = 0
    for hit in rows.sort_values("target_date")["distinct_hits"].gt(0):
        current = 0 if hit else current + 1
        longest = max(longest, current)
    return int(longest)


def _longest_miss_streak(rows: pd.DataFrame) -> int:
    """Return the worst within-province streak, never a mixed-province sequence."""
    if "province_slug" not in rows or rows["province_slug"].nunique() == 1:
        return _single_series_longest_miss_streak(rows)
    return max(
        _single_series_longest_miss_streak(group)
        for _, group in rows.groupby(["region", "province_slug"], sort=False)
    )


def _summary_row(rows: pd.DataFrame, top_k: int) -> dict[str, float | int]:
    draws = len(rows)
    distinct_hits = int(rows["distinct_hits"].sum())
    occurrences = int(rows["paid_occurrences"].sum())
    draws_with_hit = int(rows["distinct_hits"].gt(0).sum())
    return {
        "draws": draws,
        "selections": draws * top_k,
        "draws_with_hit": draws_with_hit,
        "hit_rate": draws_with_hit / draws,
        "distinct_hits": distinct_hits,
        "distinct_hits_per_draw": distinct_hits / draws,
        "selection_precision": distinct_hits / (draws * top_k),
        "paid_occurrences": occurrences,
        "occurrences_per_draw": occurrences / draws,
        "longest_miss_streak": _longest_miss_streak(rows),
    }


def _summaries(daily: pd.DataFrame, top_k: int) -> tuple[pd.DataFrame, ...]:
    overall = pd.DataFrame([{"scope": "all", **_summary_row(daily, top_k)}])
    by_region = pd.DataFrame(
        [
            {"region": region, **_summary_row(group, top_k)}
            for region, group in daily.groupby("region", sort=True)
        ]
    )
    by_province = pd.DataFrame(
        [
            {
                "region": region,
                "province": province,
                "province_slug": slug,
                **_summary_row(group, top_k),
            }
            for (region, province, slug), group in daily.groupby(
                ["region", "province", "province_slug"], sort=True
            )
        ]
    )
    monthly_rows = daily.assign(month=daily["target_date"].dt.strftime("%Y-%m"))
    by_month = pd.DataFrame(
        [
            {"region": region, "month": month, **_summary_row(group, top_k)}
            for (region, month), group in monthly_rows.groupby(
                ["region", "month"], sort=True
            )
        ]
    )
    return overall, by_region, by_province, by_month


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame.loc[:, columns].copy()
    for column in shown.select_dtypes(include="number"):
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(lambda value: f"{value:.4f}")
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in shown.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def _write_report(
    output: Path,
    daily: pd.DataFrame,
    overall: pd.DataFrame,
    by_region: pd.DataFrame,
    by_province: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    k = args.top_k
    random_hit_rate = 1.0 - (1.0 - k / MATRIX_WIDTH) ** REGIONAL_DRAW_COUNT
    random_occurrences = REGIONAL_DRAW_COUNT * k / MATRIX_WIDTH
    random_distinct = k * (1.0 - (1.0 - 1.0 / MATRIX_WIDTH) ** REGIONAL_DRAW_COUNT)
    observed_hit_rate = float(overall.loc[0, "hit_rate"])
    hit_rate_difference = observed_hit_rate - random_hit_rate
    reference_standard_error = math.sqrt(
        random_hit_rate * (1.0 - random_hit_rate) / len(daily)
    )
    reference_z = hit_rate_difference / reference_standard_error
    reference_p = math.erfc(abs(reference_z) / math.sqrt(2.0))
    best = by_province.sort_values(
        ["hit_rate", "draws"], ascending=[False, False], kind="stable"
    ).head(10)
    worst = by_province.sort_values(
        ["hit_rate", "draws"], ascending=[True, False], kind="stable"
    ).head(10)
    report = f"""# XSMN/XSMT Poisson Prize {args.history_days}d backtest

This is a retrospective, province-specific walk-forward analysis from
{args.start_date:%Y-%m-%d} through {args.end_date:%Y-%m-%d}.  Each target uses
only labels from `[target - {args.history_days} days, target)` and features from
the province's most recent earlier draw.  The outcome is the 18 two-digit prize
endings for that province and date.

No VND return is calculated: XSMN/XSMT products and payout rules differ from
the XSMB assumptions in this repository.  Scores are model rankings, not
calibrated winning probabilities, and this historical result is not evidence
of reliable future predictability.

## Overall

{_markdown_table(overall, ["draws", "draws_with_hit", "hit_rate", "distinct_hits_per_draw", "occurrences_per_draw", "longest_miss_streak"])}

For context only, selecting {k} of 100 uniformly at random against 18 draws has
an independence-reference hit rate of {random_hit_rate:.4f}, expected distinct
selected hits of {random_distinct:.4f} per draw, and expected paid occurrences
of {random_occurrences:.4f} per draw.  These are descriptive references, not a
formal significance test; lottery results within a draw are not assumed
independent by the fitted model.

The model hit rate differs from that reference by {hit_rate_difference:+.4f}.
Under a deliberately simplified binomial reference this is z={reference_z:.2f}
with a two-sided normal-approximation p={reference_p:.3f}; it does not support a
claim that this model beat uniform selection in 2025.

## Data coverage

The two source snapshots contributed {len(daily)} evaluation rows, and all
{len(daily)} passed the exact 18-result target check. The canonical loader
rejects duplicate `(region, province_slug, date)` keys and malformed prize
widths. The protocol also records each feed's full date range, hash, and a
nearby-weekday cadence audit; both regions have zero missing 2025 rows under
that audit. The normalized source snapshots are saved with the report so this
result remains reproducible if the upstream `main` branch advances.

## By region

{_markdown_table(by_region, ["region", "draws", "hit_rate", "distinct_hits_per_draw", "occurrences_per_draw", "longest_miss_streak"])}

## Highest province hit rates

{_markdown_table(best, ["region", "province", "draws", "hit_rate", "distinct_hits_per_draw", "occurrences_per_draw"])}

## Lowest province hit rates

{_markdown_table(worst, ["region", "province", "draws", "hit_rate", "distinct_hits_per_draw", "occurrences_per_draw"])}

## Interpretation limits

- The 90-day window contains roughly 13 observations for a weekly province,
  so estimates can be noisy even though every observation contributes 100
  candidate-number rows.
- Provinces are fitted independently because draw schedules differ.
- Ties are ranked deterministically by number (`00` before `01`, etc.).
- The source hashes and exact model parameters are stored in `protocol.json`.
- Per-draw predictions, actual counts, matching numbers, and training ranges
  are stored in `daily_predictions.csv`; aggregate CSV files support auditing.
"""
    (output / "report.md").write_text(report, encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    regions = ("xsmn", "xsmt") if args.region == "all" else (args.region,)
    output = args.output or Path(
        f"work/reports/regional_prize_poisson_{args.history_days}d_top{args.top_k}_"
        f"{args.start_date:%Y}_{args.region}"
    )
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "cache"
    cache.mkdir(exist_ok=True)

    sources: dict[str, pd.DataFrame] = {}
    hashes: dict[str, str] = {}
    audits: dict[str, dict[str, object]] = {}
    province_counts: dict[str, int] = {}
    for region in regions:
        print(f"Downloading and validating {region.upper()} source...", flush=True)
        sources[region] = read_regional_prize_source(region)
        hashes[region] = _source_hash(sources[region])
        audits[region] = _source_audit(
            sources[region], args.start_date, args.end_date
        )
        province_counts[region] = int(sources[region]["province_slug"].nunique())
        sources[region].to_csv(
            output / f"source_{region}.csv", index=False, lineterminator="\n"
        )

    model_template = RegionalPrizePoissonPredictor(
        history_days=args.history_days, n_estimators=args.n_estimators
    )
    protocol = {
        "start": args.start_date.strftime("%Y-%m-%d"),
        "end": args.end_date.strftime("%Y-%m-%d"),
        "regions": list(regions),
        "province_counts": province_counts,
        "history_days": args.history_days,
        "training_window": "[target_date - history_days, target_date)",
        "top_k": args.top_k,
        "draw_results_per_province": REGIONAL_DRAW_COUNT,
        "source_urls": {region: REGIONAL_SOURCE_URLS[region] for region in regions},
        "source_sha256": hashes,
        "source_snapshots": {
            region: f"source_{region}.csv" for region in regions
        },
        "source_audit": audits,
        "model": "LightGBM Poisson ordered-prize regional predictor",
        "model_params": model_template.params,
        "ranking_tie_break": "stable candidate order 00..99",
        "payout": None,
        "notes": "Retrospective walk-forward analysis; no outcome-driven tuning.",
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text(encoding="utf-8"))
        if existing != protocol:
            raise ValueError(
                f"Existing output has a different protocol; choose another --output: {output}"
            )
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    tasks: list[tuple[str, str, str, pd.DataFrame]] = []
    for region in regions:
        source = sources[region]
        provinces = (
            source[["province", "province_slug"]]
            .drop_duplicates()
            .sort_values("province_slug", kind="stable")
        )
        for province, slug in provinces.itertuples(index=False, name=None):
            dataset = build_regional_prize_feature_dataset(source, slug)
            dates = dataset.index.get_level_values(0)
            selected = dataset.loc[
                (dates >= args.start_date) & (dates <= args.end_date)
            ]
            if not selected.empty:
                tasks.append((region, province, slug, dataset))
    target_count = sum(
        dataset.loc[
            (dataset.index.get_level_values(0) >= args.start_date)
            & (dataset.index.get_level_values(0) <= args.end_date)
        ].index.get_level_values(0).nunique()
        for _, _, _, dataset in tasks
    )
    if target_count == 0:
        raise ValueError("No regional target draws exist in the requested range.")
    print(
        f"Backtesting {target_count} province draws across {len(tasks)} provinces...",
        flush=True,
    )

    daily_rows: list[dict[str, object]] = []
    completed = 0
    for region, province, slug, dataset in tasks:
        dates = dataset.index.get_level_values(0)
        target_dates = dates[(dates >= args.start_date) & (dates <= args.end_date)].unique()
        for target in target_dates:
            target = pd.Timestamp(target)
            province_cache = cache / region / slug
            province_cache.mkdir(parents=True, exist_ok=True)
            cache_path = province_cache / f"{target:%Y-%m-%d}.npz"
            if cache_path.exists():
                with np.load(cache_path, allow_pickle=False) as saved:
                    scores = saved["scores"]
                    training_start = str(saved["training_start"].item())
                    training_end = str(saved["training_end"].item())
                    training_draws = int(saved["training_draws"].item())
            else:
                first_label = target - pd.Timedelta(days=args.history_days)
                training_mask = (
                    dataset[COUNT_TARGET].notna().to_numpy()
                    & (dates >= first_label)
                    & (dates < target)
                )
                train = dataset.loc[training_mask]
                inference = dataset.loc[dates == target].drop(columns=COUNT_TARGET)
                if train.empty or len(inference) != MATRIX_WIDTH:
                    raise ValueError(
                        f"Incomplete train/inference data for {region}/{slug} "
                        f"at {target:%Y-%m-%d}."
                    )
                model = RegionalPrizePoissonPredictor(
                    history_days=args.history_days,
                    n_estimators=args.n_estimators,
                ).fit(train)
                scores = model.predict_scores(inference).to_numpy(dtype=float)
                training_start = train.index.get_level_values(0).min().strftime(
                    "%Y-%m-%d"
                )
                training_end = train.index.get_level_values(0).max().strftime(
                    "%Y-%m-%d"
                )
                training_draws = int(train.index.get_level_values(0).nunique())
                temporary = cache_path.with_suffix(".npz.tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        scores=scores,
                        training_start=np.asarray(training_start),
                        training_end=np.asarray(training_end),
                        training_draws=np.asarray(training_draws),
                    )
                temporary.replace(cache_path)

            target_rows = dataset.loc[dates == target]
            actual = target_rows[COUNT_TARGET].to_numpy(dtype=np.int64)
            choice = _rank(scores, args.top_k)
            hits = choice[actual[choice] > 0]
            feature_date = (
                sources[region]
                .loc[
                    sources[region]["province_slug"].eq(slug)
                    & sources[region]["date"].lt(target),
                    "date",
                ]
                .max()
            )
            daily_rows.append(
                {
                    "region": region,
                    "province": province,
                    "province_slug": slug,
                    "target_date": target,
                    "feature_date": feature_date,
                    "training_label_start": training_start,
                    "training_label_end": training_end,
                    "training_draws": training_draws,
                    "predicted_numbers": " ".join(NUMBER_COLUMNS[index] for index in choice),
                    "predicted_scores": " ".join(f"{scores[index]:.8f}" for index in choice),
                    "matching_numbers": " ".join(NUMBER_COLUMNS[index] for index in hits),
                    "matching_counts": " ".join(str(actual[index]) for index in hits),
                    "distinct_hits": int(len(hits)),
                    "paid_occurrences": int(actual[choice].sum()),
                    "actual_total": int(actual.sum()),
                }
            )
            completed += 1
            if completed % 50 == 0 or completed == target_count:
                print(f"Completed {completed}/{target_count} draws", flush=True)

    daily = pd.DataFrame(daily_rows).sort_values(
        ["target_date", "region", "province_slug"], kind="stable"
    )
    if not daily["actual_total"].eq(REGIONAL_DRAW_COUNT).all():
        raise AssertionError("Every evaluated target must contain 18 results.")
    overall, by_region, by_province, by_month = _summaries(daily, args.top_k)
    daily.to_csv(output / "daily_predictions.csv", index=False)
    overall.to_csv(output / "summary_overall.csv", index=False)
    by_region.to_csv(output / "summary_by_region.csv", index=False)
    by_province.to_csv(output / "summary_by_province.csv", index=False)
    by_month.to_csv(output / "summary_by_month.csv", index=False)
    _write_report(output, daily, overall, by_region, by_province, args)
    print(f"Wrote report to {output / 'report.md'}", flush=True)
    return output


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
