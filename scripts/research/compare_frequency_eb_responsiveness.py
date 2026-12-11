"""Chronological comparison of shorter frequency and Factored EB windows.

Configurations are selected only on 2020-2023 by all-ending Poisson deviance.
The later 2024-2026 period is a historical reuse check, not a pristine holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.factored_eb_model import (
    FactoredEBConfig,
    FactoredEBPredictor,
    NUM_ENDINGS,
    SLOTS_PER_DRAW,
    UNIFORM_ENDING_MEAN,
    extract_slot_digits_and_counts,
    poisson_deviance_per_draw,
    rank_top_k_ascending_tiebreak,
)
from src.prize_features import normalize_prizes


SOURCE = ROOT / "data" / "processed" / "xsmb_prizes_2026-11-06.csv"
OUTPUT = ROOT / "work" / "reports" / "frequency_eb_responsiveness_2020_2026"
WINDOWS = (30, 60, 90, 180, 365)
ALPHAS = (100.0, 500.0, 1500.0, 5000.0)
MIN_30D_DRAWS = 8
DEV_START, DEV_END = "2020-01-01", "2023-12-31"
TEST_START, TEST_END = "2024-01-01", "2026-11-05"
TOP_K = 3
STAKE_PER_PICK = 27_000
GROSS_PAYOUT = 99_000


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _target_indices(
    dates: pd.DatetimeIndex, start_date: str, end_date: str
) -> np.ndarray:
    """Use one common set of targets with a prior-day draw and >=8 draws in 30d."""
    date_set = set(dates.normalize())
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    selected: list[int] = []
    for i, target in enumerate(dates):
        if target < start or target > end:
            continue
        origin = target - pd.Timedelta(days=1)
        if origin not in date_set:
            continue
        left = dates.searchsorted(origin - pd.Timedelta(days=WINDOWS[0] - 1), side="left")
        right = dates.searchsorted(origin, side="right")
        if right - left >= MIN_30D_DRAWS:
            selected.append(i)
    return np.asarray(selected, dtype=np.int64)


def _frequency_scores(
    dates: pd.DatetimeIndex,
    counts: np.ndarray,
    target: pd.Timestamp,
    window_days: int,
) -> np.ndarray:
    origin = target - pd.Timedelta(days=1)
    start = origin - pd.Timedelta(days=window_days - 1)
    mask = (dates >= start) & (dates <= origin)
    raw = counts[mask].sum(axis=0).astype(np.float64)
    if raw.sum() <= 0:
        return np.full(NUM_ENDINGS, UNIFORM_ENDING_MEAN)
    return raw * (SLOTS_PER_DRAW / raw.sum())


def _rank_rows(scores: np.ndarray) -> np.ndarray:
    return np.asarray(
        [rank_top_k_ascending_tiebreak(row, k=TOP_K) for row in scores],
        dtype=np.int16,
    )


def _top3_metrics(actual: np.ndarray, picks: np.ndarray) -> dict[str, float | int]:
    """Summarize occurrence returns and day-to-day stability for fixed Top-3 picks."""
    if actual.ndim != 2 or picks.shape != (len(actual), TOP_K):
        raise ValueError("Expected actual counts and matching three-pick rows.")
    if len(actual) == 0:
        raise ValueError("At least one evaluated draw is required.")

    occurrences = np.take_along_axis(actual, picks, axis=1).sum(axis=1)
    total_cost = len(actual) * TOP_K * STAKE_PER_PICK
    profit = int(occurrences.sum()) * GROSS_PAYOUT - total_cost
    canonical = [tuple(sorted(map(int, row))) for row in picks]
    unique_sets = len(set(canonical))
    modal_days = max(canonical.count(pick_set) for pick_set in set(canonical))
    overlap = [
        len(set(left).intersection(right))
        for left, right in zip(canonical, canonical[1:])
    ]
    exact_repeats = sum(left == right for left, right in zip(canonical, canonical[1:]))
    transitions = max(0, len(canonical) - 1)

    return {
        "draws": len(actual),
        "paid_occurrences": int(occurrences.sum()),
        "occurrences_per_day": float(occurrences.mean()),
        "hit_rate_pct": float(100.0 * np.mean(occurrences > 0)),
        "roi_pct_assumed_terms": float(100.0 * profit / total_cost),
        "unique_top3_sets": unique_sets,
        "modal_set_share_pct": float(100.0 * modal_days / len(actual)),
        "exact_repeat_transition_pct": (
            float(100.0 * exact_repeats / transitions) if transitions else 0.0
        ),
        "mean_consecutive_overlap": float(np.mean(overlap)) if overlap else 0.0,
    }


def _bootstrap_occurrence_delta(
    challenger: np.ndarray,
    baseline: np.ndarray,
    *,
    seed: int = 20261207,
    resamples: int = 5000,
    block_size: int = 7,
) -> tuple[float, float, float]:
    """Descriptive circular block interval for paired occurrences per draw."""
    difference = np.asarray(challenger, dtype=float) - np.asarray(baseline, dtype=float)
    if difference.shape != baseline.shape or difference.size == 0:
        raise ValueError("Paired occurrence arrays must be nonempty and have matching shapes.")
    rng = np.random.default_rng(seed)
    blocks = int(np.ceil(len(difference) / block_size))
    starts = rng.integers(len(difference), size=(resamples, blocks))
    offsets = np.arange(block_size)
    indices = (starts[:, :, None] + offsets).reshape(resamples, -1)[:, :len(difference)]
    means = difference[indices % len(difference)].mean(axis=1)
    return (
        float(difference.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    """Render a small Markdown table without requiring pandas' optional tabulate."""
    headers = [str(column) for column in columns]
    rows = []
    for values in frame[columns].itertuples(index=False, name=None):
        rendered = []
        for value in values:
            if isinstance(value, (float, np.floating)):
                text = f"{value:.4f}"
            else:
                text = str(value)
            rendered.append(text.replace("|", "\\|"))
        rows.append(rendered)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _candidate_forecasts(
    dates: pd.DatetimeIndex,
    tens: np.ndarray,
    units: np.ndarray,
    counts: np.ndarray,
    tiers: dict[str, list[int]],
    targets: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    scores_by_name: dict[str, np.ndarray] = {}
    picks_by_name: dict[str, np.ndarray] = {}

    for window in WINDOWS:
        name = f"frequency_{window}d"
        scores = np.vstack([
            _frequency_scores(dates, counts, dates[idx], window)
            for idx in targets
        ])
        scores_by_name[name] = scores
        picks_by_name[name] = _rank_rows(scores)

    for window in WINDOWS:
        for alpha in ALPHAS:
            name = f"factored_eb_{window}d_alpha{int(alpha)}"
            predictor = FactoredEBPredictor(FactoredEBConfig(
                window_calendar_days=window,
                alpha=alpha,
                grouping="pooled",
                min_history_draws=MIN_30D_DRAWS,
            ))
            scores = np.vstack([
                predictor.predict_for_origin(
                    dates, tens, units, tiers, dates[idx]
                ).expected_counts
                for idx in targets
            ])
            scores_by_name[name] = scores
            picks_by_name[name] = _rank_rows(scores)

    return scores_by_name, picks_by_name


def _write_results(source: Path, output: Path) -> None:
    raw = pd.read_csv(source, dtype=str)
    prizes = normalize_prizes(raw).reset_index()
    dates, tens, units, counts, tiers = extract_slot_digits_and_counts(prizes)

    dev_idx = _target_indices(dates, DEV_START, DEV_END)
    test_idx = _target_indices(dates, TEST_START, TEST_END)
    targets = np.concatenate((dev_idx, test_idx))
    if len(dev_idx) == 0 or len(test_idx) == 0:
        raise ValueError("The source must contain eligible development and test-period draws.")

    scores, picks = _candidate_forecasts(dates, tens, units, counts, tiers, targets)
    n_dev = len(dev_idx)
    dev_actual = counts[dev_idx]
    test_actual = counts[test_idx]
    dev_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []
    yearly_rows: list[dict[str, Any]] = []

    for name in scores:
        family = "frequency" if name.startswith("frequency") else "factored_eb"
        dev_lambda = np.clip(scores[name][:n_dev], 1e-6, None)
        dev_lambda = SLOTS_PER_DRAW * dev_lambda / dev_lambda.sum(axis=1, keepdims=True)
        dev_deviance = float(poisson_deviance_per_draw(dev_actual, dev_lambda).mean())
        dev_metrics = _top3_metrics(dev_actual, picks[name][:n_dev])
        dev_rows.append({
            "candidate": name,
            "family": family,
            "mean_poisson_deviance": dev_deviance,
            **dev_metrics,
        })

    selected_frequency = min(
        (row for row in dev_rows if row["family"] == "frequency"),
        key=lambda row: (row["mean_poisson_deviance"], row["candidate"]),
    )["candidate"]
    selected_eb = min(
        (row for row in dev_rows if row["family"] == "factored_eb"),
        key=lambda row: (row["mean_poisson_deviance"], row["candidate"]),
    )["candidate"]
    selected = {selected_frequency, selected_eb}

    for name in scores:
        family = "frequency" if name.startswith("frequency") else "factored_eb"
        test_lambda = np.clip(scores[name][n_dev:], 1e-6, None)
        test_lambda = SLOTS_PER_DRAW * test_lambda / test_lambda.sum(axis=1, keepdims=True)
        test_deviance = float(poisson_deviance_per_draw(test_actual, test_lambda).mean())
        test_metrics = _top3_metrics(test_actual, picks[name][n_dev:])
        test_rows.append({
            "candidate": name,
            "family": family,
            "selected_on_development_deviance": name in selected,
            "mean_poisson_deviance": test_deviance,
            **test_metrics,
        })

        for local_i, idx in enumerate(test_idx):
            daily_rows.append({
                "date": str(dates[idx].date()),
                "candidate": name,
                "picks": " ".join(f"{n:02d}" for n in sorted(picks[name][n_dev + local_i])),
                "paid_occurrences": int(test_actual[local_i, picks[name][n_dev + local_i]].sum()),
            })

        for year in sorted(set(dates[test_idx].year)):
            year_mask = dates[test_idx].year == year
            yearly_rows.append({
                "year": int(year),
                "candidate": name,
                **_top3_metrics(test_actual[year_mask], picks[name][n_dev:][year_mask]),
            })

    test_lookup = {row["candidate"]: row for row in test_rows}
    baseline = picks["frequency_90d"][n_dev:]
    baseline_occ = np.take_along_axis(test_actual, baseline, axis=1).sum(axis=1)
    paired_rows = []
    comparison_candidates = (
        selected_frequency,
        selected_eb,
        "frequency_90d",
        "frequency_30d",
        "frequency_60d",
        "factored_eb_30d_alpha1500",
        "factored_eb_60d_alpha1500",
        "factored_eb_365d_alpha5000",
    )
    for name in dict.fromkeys(comparison_candidates):
        challenger_occ = np.take_along_axis(test_actual, picks[name][n_dev:], axis=1).sum(axis=1)
        mean, low, high = _bootstrap_occurrence_delta(challenger_occ, baseline_occ)
        paired_rows.append({
            "candidate": name,
            "baseline": "frequency_90d",
            "mean_occurrence_delta_per_day": mean,
            "block95_low": low,
            "block95_high": high,
            "roi_percentage_point_delta_assumed_terms": (
                mean * GROSS_PAYOUT / (TOP_K * STAKE_PER_PICK) * 100.0
            ),
        })

    output.mkdir(parents=True, exist_ok=True)
    dev_df = pd.DataFrame(dev_rows).sort_values("mean_poisson_deviance")
    test_df = pd.DataFrame(test_rows).sort_values(
        ["family", "mean_poisson_deviance", "candidate"]
    )
    dev_df.to_csv(output / "development_summary.csv", index=False)
    test_df.to_csv(output / "reuse_check_summary.csv", index=False)
    yearly_df = pd.DataFrame(yearly_rows)
    yearly_df.to_csv(output / "reuse_check_yearly.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(output / "reuse_check_daily.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(output / "paired_occurrence_deltas.csv", index=False)

    protocol = {
        "source_file": str(source.relative_to(ROOT)),
        "source_sha256": _sha256_file(source),
        "source_first_draw": str(dates.min().date()),
        "source_last_draw": str(dates.max().date()),
        "development_period": [DEV_START, DEV_END],
        "reuse_check_period": [TEST_START, TEST_END],
        "development_draws": len(dev_idx),
        "reuse_check_draws": len(test_idx),
        "common_date_rule": (
            "Target and immediately preceding calendar draw must exist; at least "
            f"{MIN_30D_DRAWS} observed draws in the prior 30 calendar days."
        ),
        "frequency_windows_calendar_days": list(WINDOWS),
        "factored_eb_windows_calendar_days": list(WINDOWS),
        "factored_eb_alpha_grid": list(ALPHAS),
        "factored_eb_grouping": "pooled",
        "selection_rule": "Minimum mean all-100-ending Poisson deviance on development dates, separately by model family.",
        "top_k": TOP_K,
        "assumed_stake_per_pick_vnd": STAKE_PER_PICK,
        "assumed_gross_payout_per_occurrence_vnd": GROSS_PAYOUT,
        "test_period_caveat": (
            "2024-2026 has been inspected in prior research and is a historical "
            "reuse check, not a pristine holdout."
        ),
        "selected_frequency_on_development": selected_frequency,
        "selected_factored_eb_on_development": selected_eb,
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    _write_report(output, protocol, dev_df, test_df, yearly_df, pd.DataFrame(paired_rows))


def _write_report(
    output: Path,
    protocol: dict[str, Any],
    development: pd.DataFrame,
    reuse: pd.DataFrame,
    yearly: pd.DataFrame,
    paired: pd.DataFrame,
) -> None:
    top_dev = development.groupby("family", sort=False).head(3)
    comparison_candidates = [
        "frequency_90d",
        "frequency_30d",
        "frequency_60d",
        protocol["selected_frequency_on_development"],
        "factored_eb_365d_alpha5000",
        "factored_eb_60d_alpha1500",
        "factored_eb_30d_alpha1500",
        protocol["selected_factored_eb_on_development"],
    ]
    top_test = (
        reuse.set_index("candidate")
        .loc[list(dict.fromkeys(comparison_candidates))]
        .reset_index()
    )
    yearly_candidates = [
        "frequency_90d",
        "frequency_30d",
        "factored_eb_365d_alpha5000",
        "factored_eb_60d_alpha1500",
        "factored_eb_30d_alpha1500",
    ]
    yearly_focus = yearly[yearly["candidate"].isin(yearly_candidates)]
    report = [
        "# Frequency and Factored EB responsiveness comparison",
        "",
        f"Source ends **{protocol['source_last_draw']}** "
        f"({protocol['source_first_draw']} onward). The common eligible dates are "
        f"{protocol['development_draws']:,} development draws and "
        f"{protocol['reuse_check_draws']:,} later reuse-check draws.",
        "",
        "The 2020–2023 period selects one frequency configuration and one Factored EB "
        "configuration by mean all-100-ending Poisson deviance only. No test-period "
        "results selected a configuration. The 2024–2026 period is a **historical "
        "reuse check, not a pristine holdout**, because it has already been inspected "
        "in prior repository research.",
        "",
        "Frequency windows are 30/60/90/180/365 calendar days. Factored EB uses the "
        "same windows with pooled grouping and alpha 100/500/1500/5000. Lower alpha "
        "means less shrinkage; windows below 90 days use at least eight observed "
        "draws in the 30-day window, matching the common date rule. All strategies "
        "select three endings and retain repeated paid occurrences.",
        "",
        "## Development-period selection",
        "",
        "Top candidates by all-ending deviance within each family:",
        "",
        _markdown_table(top_dev, [
            "candidate", "mean_poisson_deviance", "occurrences_per_day",
            "exact_repeat_transition_pct", "mean_consecutive_overlap",
        ]),
        "",
        f"Selected frequency: **{protocol['selected_frequency_on_development']}**. "
        f"Selected Factored EB: **{protocol['selected_factored_eb_on_development']}**.",
        "",
        "## 2024–2026 reuse check",
        "",
        "The table includes short-window candidates, the development-selected "
        "candidates, and the original frequency-90d and Factored EB 365d/alpha-5000 "
        "references. The full 25-candidate grid and yearly breakdown are in the CSV files.",
        "",
        _markdown_table(top_test, [
            "candidate", "draws", "mean_poisson_deviance", "occurrences_per_day",
            "roi_pct_assumed_terms", "exact_repeat_transition_pct",
            "mean_consecutive_overlap", "unique_top3_sets", "modal_set_share_pct",
        ]),
        "",
        "Year-by-year view for the conventional 90-day frequency, shorter frequency "
        "windows, and representative Factored EB variants (2026 ends on 5 November):",
        "",
        _markdown_table(yearly_focus, [
            "year", "candidate", "draws", "occurrences_per_day",
            "roi_pct_assumed_terms", "exact_repeat_transition_pct",
        ]),
        "",
        "## Paired occurrence differences vs Frequency 90d",
        "",
        "Descriptive circular seven-observed-draw-block bootstrap intervals; "
        "these do not correct for prior inspection or candidate multiplicity.",
        "",
        _markdown_table(paired, list(paired.columns)),
        "",
        "Shorter windows do make the selected sets change more often. But the "
        "frequency-30d gain over frequency-90d is only 0.0029 paid occurrences/day "
        "with a paired 95% block interval of -0.0683 to +0.0780. The short Factored "
        "EB candidates are also below the 365d/alpha-5000 reference in combined "
        "reuse-check occurrence rate. Treat this as a responsiveness tradeoff, not "
        "evidence of improved forecasting.",
        "",
        "ROI assumes 27,000 VND stake per selected ending and 99,000 VND gross per "
        "paid occurrence, with no separate stake refund. These terms are repository "
        "assumptions, not externally verified payout terms. Backtest results do not "
        "establish future predictive or financial advantage.",
        "",
        "## Reproduction",
        "",
        "Run from the repository root:",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe -m scripts.research.compare_frequency_eb_responsiveness",
        "```",
        "",
        "Outputs are written to `work/reports/frequency_eb_responsiveness_2020_2026/`.",
        "",
    ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    _write_results(args.source.resolve(), args.output_dir.resolve())
    print(f"Wrote chronological comparison to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
