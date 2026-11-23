"""Chronological audit of simple, causal Poisson Top-3 rerankings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"
OUT = ROOT / "work/reports/repeat_reranking_test_2026-11-22"


def percentile(values: np.ndarray) -> np.ndarray:
    # Stable rank is also the Top-3 tie breaker, fixed before reading outcomes.
    order = np.argsort(values, kind="stable")
    ranks = np.empty(100, dtype=float)
    ranks[order] = np.arange(100)
    return ranks / 99


def main() -> None:
    raw = XSMBDataLoader(url=SOURCE.resolve().as_uri()).load_data()
    matrix, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    rows = []
    files = sorted(CACHE.glob("20??-??-??.npz"))
    for path in files:
        day = pd.Timestamp(path.stem)
        if day.year not in (2024, 2025, 2026) or day not in matrix.index:
            continue
        with np.load(path, allow_pickle=False) as saved:
            poisson = saved["prize"].copy()
            count = saved["count"].copy()
        actual = matrix.loc[day, list(NUMBER_COLUMNS)].to_numpy(int)
        history = matrix.loc[
            (matrix.index >= day - pd.Timedelta(days=90)) & (matrix.index < day),
            list(NUMBER_COLUMNS),
        ].to_numpy(int)
        features = {
            "poisson": poisson,
            "count_poisson": count,
            "frequency90": history.sum(axis=0),
            "repeat90": (history >= 2).sum(axis=0),
        }
        if any(values.shape != (100,) or not np.isfinite(values).all() for values in features.values()):
            raise ValueError(f"Bad scores: {day}")
        p = percentile(features["poisson"])
        candidates = {"poisson": features["poisson"]}
        for name in ("count_poisson", "frequency90", "repeat90"):
            candidates[name] = features[name]
            for weight in (0.25, 0.5, 0.75):
                candidates[f"poisson_{name}_{weight:g}"] = (1 - weight) * p + weight * percentile(features[name])
        for name, score in candidates.items():
            picks = np.argsort(-score, kind="stable")[:3]
            rows.append({
                "date": day.strftime("%Y-%m-%d"), "year": day.year,
                "model": name, "top3": " ".join(f"{i:02d}" for i in picks),
                "hit": int(np.any(actual[picks] > 0)),
                "occurrences": int(actual[picks].sum()),
                "repeat_captures": int(np.count_nonzero(actual[picks] >= 2)),
                "repeat_origin_occurrences": int(actual[picks][actual[picks] >= 2].sum()),
            })
    daily = pd.DataFrame(rows)
    summary = daily.groupby(["year", "model"], as_index=False).agg(
        draws=("hit", "size"), hit_days=("hit", "sum"),
        occurrences=("occurrences", "sum"), repeat_captures=("repeat_captures", "sum"),
        repeat_origin_occurrences=("repeat_origin_occurrences", "sum"),
    )
    baseline = summary[summary.model.eq("poisson")].set_index("year")
    for metric in ("hit_days", "occurrences", "repeat_captures"):
        summary[f"delta_{metric}"] = summary[metric] - summary.year.map(baseline[metric])
    # Pick one challenger from 2024 alone: repeat catches, subject to no more
    # than 5 fewer hit days than Poisson. Tie-break on hit days, then occurrences.
    development = summary[(summary.year.eq(2024)) & (~summary.model.eq("poisson"))]
    eligible = development[development.delta_hit_days.ge(-5)]
    selected = eligible.sort_values(
        ["repeat_captures", "hit_days", "occurrences", "model"],
        ascending=[False, False, False, True],
    ).iloc[0]
    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT / "daily.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(f"Cached days: {daily.groupby('year').date.nunique().to_dict()}")
    print(f"Selected on 2024 only: {selected.model}")
    print(summary[summary.model.isin(["poisson", selected.model])].to_string(index=False))
    print("Top 2024 candidates by repeat catches:")
    print(development.sort_values("repeat_captures", ascending=False).head(12).to_string(index=False))


if __name__ == "__main__":
    main()
