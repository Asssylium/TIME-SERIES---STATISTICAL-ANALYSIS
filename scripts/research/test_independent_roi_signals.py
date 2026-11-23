"""Test distinct causal Top-3 signals against cached daily Poisson forecasts.

Protocol fixed before inspecting this script's outputs: choose the highest-ROI
non-Poisson candidate on 2020-2023; report its 2024-2026 performance without
reselection. The later years have been inspected in other project research,
so they are a reuse check, not a pristine holdout.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"
CACHE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
OUT = ROOT / "work/reports/independent_roi_signals_2026-11-22"
STAKE = 27_000
PAYOUT = 99_000
N = 100
K = 3


def rolling_sum(prefix: np.ndarray, dates: np.ndarray, day: np.datetime64, days: int) -> np.ndarray:
    stop = np.searchsorted(dates, day, side="left")
    start = np.searchsorted(dates, day - np.timedelta64(days, "D"), side="left")
    return prefix[stop] - prefix[start]


def score_candidates(history: np.ndarray, dates: np.ndarray, prefix: np.ndarray,
                     day: np.datetime64) -> dict[str, np.ndarray]:
    """All features use draws strictly before day; no target-day data."""
    h7 = rolling_sum(prefix, dates, day, 7).astype(float)
    h365 = rolling_sum(prefix, dates, day, 365).astype(float)
    h1095 = rolling_sum(prefix, dates, day, 1095).astype(float)
    tens = h365.reshape(10, 10).sum(axis=1)
    ones = h365.reshape(10, 10).sum(axis=0)
    digit365 = np.repeat(tens, 10) + np.tile(ones, 10)

    # Calendar hypothesis: a number may recur on the same weekday. Shrink the
    # noisier weekday subset toward its unconditional 730-day base rate.
    begin = np.searchsorted(dates, day - np.timedelta64(730, "D"), side="left")
    stop = np.searchsorted(dates, day, side="left")
    weekday = int(pd.Timestamp(day).day_of_week)
    prior_dates = pd.DatetimeIndex(dates[begin:stop])
    matching = prior_dates.day_of_week == weekday
    weekday_counts = history[begin:stop][matching].sum(axis=0).astype(float)
    overall730 = history[begin:stop].sum(axis=0).astype(float)
    weekday_score = weekday_counts + overall730 * (20.0 / max(stop - begin, 1))
    return {
        "digit365": digit365,
        "weekday730": weekday_score,
        "recency7": h7,
        "frequency365": h365,
        "frequency1095": h1095,
    }


def roi(occurrences: int, days: int) -> float:
    return PAYOUT * occurrences / (STAKE * K * days) - 1


def block_interval(values: np.ndarray, rng: np.random.Generator, repetitions: int = 5000) -> list[float]:
    n = len(values)
    starts = rng.integers(0, n, size=(repetitions, (n + 6) // 7))
    indexes = ((starts[:, :, None] + np.arange(7)) % n).reshape(repetitions, -1)[:, :n]
    return np.quantile(values[indexes].mean(axis=1) * PAYOUT / (K * STAKE), [0.025, 0.975]).tolist()


def main() -> None:
    raw = XSMBDataLoader(url=SOURCE.resolve().as_uri()).load_data()
    matrix, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    dates = matrix.index.to_numpy(dtype="datetime64[ns]")
    history = matrix.loc[:, list(NUMBER_COLUMNS)].to_numpy(dtype=np.int64)
    prefix = np.concatenate([np.zeros((1, N), dtype=np.int64), history.cumsum(axis=0)], axis=0)
    rows: list[dict[str, object]] = []
    cache_files = sorted(CACHE.glob("20??-??-??.npz"))
    if not cache_files:
        raise FileNotFoundError(f"No cached forecasts in {CACHE}")
    for path in cache_files:
        day = np.datetime64(path.stem)
        index = np.searchsorted(dates, day)
        if index == len(dates) or dates[index] != day:
            continue
        actual = history[index]
        with np.load(path, allow_pickle=False) as saved:
            poisson = saved["prize"].astype(float)
        scores = {"poisson": poisson, **score_candidates(history, dates, prefix, day)}
        for name, score in scores.items():
            if score.shape != (N,) or not np.isfinite(score).all():
                raise ValueError(f"Invalid {name} scores on {day}")
            picks = np.argsort(-score, kind="stable")[:K]
            rows.append({
                "date": path.stem, "year": int(path.stem[:4]), "model": name,
                "top3": " ".join(f"{value:02d}" for value in picks),
                "occurrences": int(actual[picks].sum()),
                "hit": int(np.any(actual[picks] > 0)),
            })
    daily = pd.DataFrame(rows)
    counts = daily.groupby("model").date.nunique()
    if len(counts) != 6 or counts.nunique() != 1 or daily.duplicated(["date", "model"]).any():
        raise ValueError("Unequal or duplicate daily model coverage")
    annual = daily.groupby(["model", "year"], as_index=False).agg(
        days=("date", "size"), occurrences=("occurrences", "sum"), hit_days=("hit", "sum"))
    annual["roi"] = annual.apply(lambda row: roi(row.occurrences, row.days), axis=1)
    periods = {"development_2020_2023": (2020, 2023), "reuse_check_2024_2026": (2024, 2026)}
    summaries = []
    for period, (first, last) in periods.items():
        subset = daily[daily.year.between(first, last)]
        for name, group in subset.groupby("model"):
            summaries.append({"period": period, "model": name, "days": len(group),
                              "occurrences": int(group.occurrences.sum()),
                              "hit_days": int(group.hit.sum()),
                              "roi": roi(int(group.occurrences.sum()), len(group))})
    summary = pd.DataFrame(summaries)
    dev = summary[(summary.period == "development_2020_2023") & (summary.model != "poisson")]
    chosen = dev.sort_values(["roi", "model"], ascending=[False, True]).iloc[0].model
    later = daily[daily.year >= 2024]
    pivot = later.pivot(index="date", columns="model", values="occurrences").sort_index()
    rng = np.random.default_rng(20261122)
    paired = {}
    for name in pivot.columns:
        if name == "poisson":
            continue
        delta = (pivot[name] - pivot["poisson"]).to_numpy(float)
        paired[name] = {"delta_roi": float(delta.mean() * PAYOUT / (K * STAKE)),
                        "seven_day_block_95_ci": block_interval(delta, rng)}
    absolute_intervals = {}
    for name in ("poisson", chosen, "digit365"):
        absolute_intervals[name] = [value - 1 for value in block_interval(
            pivot[name].to_numpy(float), rng)]
    # Negative-control null: any fixed Top-3 independent of future outcomes has
    # expected 3*27/100 paid occurrences/day, given 27 prizes per draw.
    random_expected_roi = PAYOUT * 27 / (STAKE * N) - 1
    result = {
        "protocol": "Five non-Poisson Top-3 rules fixed in code; choose max ROI in 2020-23, evaluate in 2024-26 without reselection",
        "source_last_draw": str(matrix.index.max().date()),
        "last_evaluated_draw": daily.date.max(),
        "development_choice": chosen,
        "paid_stake_per_pick_vnd": STAKE,
        "gross_payout_per_occurrence_vnd": PAYOUT,
        "random_expected_roi": random_expected_roi,
        "later_paired_vs_poisson": paired,
        "later_absolute_roi_seven_day_block_95_ci": absolute_intervals,
        "caveat": "2024-26 is not pristine: prior project experiments already inspected these outcomes and Poisson was previously selected.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT / "daily.csv", index=False)
    annual.to_csv(OUT / "annual.csv", index=False)
    summary.to_csv(OUT / "periods.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"choice": chosen, "days": len(pivot), "periods": summaries,
                      "paired": paired, "random_expected_roi": random_expected_roi}, indent=2))


if __name__ == "__main__":
    main()
