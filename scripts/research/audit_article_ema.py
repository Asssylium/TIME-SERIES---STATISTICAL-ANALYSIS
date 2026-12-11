"""Exploratory, causal EMA comparison motivated by a generic time-series tutorial.

No parameters are selected from outcomes and no production forecast is changed.
All historical years in this repository have already been inspected, so this is
not an independent holdout or evidence of a future betting advantage.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import block_bootstrap_mean_interval
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-29.csv"
OUTPUT = ROOT / "reports/research/article_ema_audit_2022_2026"
HALF_LIFE_DAYS = 45
WINDOW_DAYS = 90
TOP_K = 3
STAKE_PER_PICK = 27_000
GROSS_PER_OCCURRENCE = 99_000
START = pd.Timestamp("2022-01-01")


def causal_scores(dates: pd.DatetimeIndex, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return pre-target 90-day counts and calendar-time decayed counts.

    Row i contains only rows strictly before i. The EMA state decays across
    missing calendar dates; missing draws are never inserted as zero outcomes.
    """
    if counts.shape != (len(dates), 100) or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Expected sorted unique dates and an N-by-100 count matrix.")
    if not np.array_equal(counts.sum(axis=1), np.full(len(dates), 27)) or (counts < 0).any():
        raise ValueError("Each observed draw must contain 27 nonnegative counts.")
    frequency = np.zeros(counts.shape, dtype=np.float64)
    ema = np.zeros(counts.shape, dtype=np.float64)
    state = np.zeros(100, dtype=np.float64)
    for i, target in enumerate(dates):
        left = dates.searchsorted(target - pd.Timedelta(days=WINDOW_DAYS), side="left")
        frequency[i] = counts[left:i].sum(axis=0, dtype=np.int64)
        if i:
            elapsed = (target - dates[i - 1]).days
            state *= 2.0 ** (-elapsed / HALF_LIFE_DAYS)
        ema[i] = state
        state += counts[i]
    return frequency, ema


def build_daily(frequency: pd.DataFrame) -> pd.DataFrame:
    dates = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    baseline, ema = causal_scores(dates, counts)
    rows = []
    for i, target in enumerate(dates):
        if target < START or i == 0 or dates[i - 1] != target - pd.Timedelta(days=1):
            continue
        left = dates.searchsorted(target - pd.Timedelta(days=WINDOW_DAYS), side="left")
        if i - left < 75:
            continue
        picks = [np.argsort(-score[i], kind="stable")[:TOP_K] for score in (baseline, ema)]
        row = {"date": target.strftime("%Y-%m-%d"), "year": target.year}
        for name, selected in zip(("frequency90", "ema45"), picks):
            paid = int(counts[i, selected].sum())
            row[f"{name}_picks"] = " ".join(f"{number:02d}" for number in selected)
            row[f"{name}_occurrences"] = paid
            row[f"{name}_profit_vnd"] = paid * GROSS_PER_OCCURRENCE - TOP_K * STAKE_PER_PICK
        rows.append(row)
    if not rows:
        raise ValueError("No eligible target dates.")
    return pd.DataFrame(rows)


def main() -> None:
    raw = pd.read_csv(SOURCE, dtype=str)
    prizes = normalize_prizes(raw)
    frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(prizes.reset_index())
    daily = build_daily(frequency)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUTPUT / "daily.csv", index=False)
    summary = daily.groupby("year").agg(
        draws=("date", "size"),
        frequency90_occurrences=("frequency90_occurrences", "sum"),
        ema45_occurrences=("ema45_occurrences", "sum"),
        frequency90_profit_vnd=("frequency90_profit_vnd", "sum"),
        ema45_profit_vnd=("ema45_profit_vnd", "sum"),
    ).reset_index()
    summary["ema45_minus_frequency90_occurrences"] = summary.ema45_occurrences - summary.frequency90_occurrences
    for name in ("frequency90", "ema45"):
        summary[f"{name}_roi_pct"] = 100 * summary[f"{name}_profit_vnd"] / (summary.draws * TOP_K * STAKE_PER_PICK)
    summary.to_csv(OUTPUT / "yearly.csv", index=False)
    provenance = {
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "first_target": daily.date.min(), "last_target": daily.date.max(),
        "eligible_draws": len(daily), "half_life_calendar_days": HALF_LIFE_DAYS,
        "frequency_window_calendar_days": WINDOW_DAYS,
        "minimum_observed_draws_in_window": 75, "top_k": TOP_K,
        "stake_per_pick_vnd": STAKE_PER_PICK,
        "gross_per_occurrence_vnd": GROSS_PER_OCCURRENCE,
        "historical_selection_warning": "Exploratory only; all evaluated years previously inspected.",
    }
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    difference = (daily.ema45_occurrences - daily.frequency90_occurrences).to_numpy()
    low, high = block_bootstrap_mean_interval(difference, block_length=7,
                                               n_resamples=5000, seed=20261210)
    overall = {"draws": len(daily), "paired_occurrences_per_draw_delta": float(difference.mean()),
               "descriptive_95pct_delta_interval": [low, high]}
    for name in ("frequency90", "ema45"):
        occurrences = int(daily[f"{name}_occurrences"].sum())
        profit = int(daily[f"{name}_profit_vnd"].sum())
        overall[name] = {"paid_occurrences": occurrences, "profit_vnd": profit,
                         "roi_pct": 100 * profit / (len(daily) * TOP_K * STAKE_PER_PICK)}
    (OUTPUT / "summary.json").write_text(json.dumps(overall, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print("Overall:", overall)


if __name__ == "__main__":
    main()
