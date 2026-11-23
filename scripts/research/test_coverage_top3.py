"""Test pre-draw co-occurrence diversification of Poisson's Top-20 candidates."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import RAW_PRIZE_URL, normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
LATE = ROOT / "work/reports/diagnosis_nov06_21_all_90d/cache"
OUT = ROOT / "work/reports/coverage_top3_2026-11-22"
WEIGHTS = (0.5, 1.0, 2.0, 4.0)
COMBOS = np.asarray(list(combinations(range(20), 3)), dtype=int)


def main() -> None:
    raw = XSMBDataLoader(url=RAW_PRIZE_URL).load_data()
    matrix, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    scores = {}
    for path in sorted(ARCHIVE.glob("20??-??-??.npz")):
        day = pd.Timestamp(path.stem)
        if day.year in (2024, 2025, 2026) and day <= pd.Timestamp("2026-11-05"):
            with np.load(path, allow_pickle=False) as saved:
                scores[day] = saved["prize"].copy()
    for path in sorted(LATE.glob("2026-??-??.npz")):
        day = pd.Timestamp(path.stem)
        if pd.Timestamp("2026-11-06") <= day <= pd.Timestamp("2026-11-21"):
            with np.load(path, allow_pickle=False) as saved:
                scores[day] = saved["poisson"].copy()
    rows = []
    for day, poisson in sorted(scores.items()):
        actual = matrix.loc[day, list(NUMBER_COLUMNS)].to_numpy(int)
        order = np.argsort(-poisson, kind="stable")[:20]
        prior = matrix.loc[(matrix.index >= day - pd.Timedelta(days=365)) &
                           (matrix.index < day), list(NUMBER_COLUMNS)].to_numpy(int)
        presence = (prior[:, order] > 0).astype(float)
        rates = presence.mean(axis=0)
        joint = presence.T @ presence / len(presence)
        covariance = joint - np.outer(rates, rates)
        # Shrink noisy historical pair estimates halfway toward independence.
        covariance *= len(prior) / (len(prior) + 365)
        p = -np.expm1(-poisson[order])
        a, b, c = COMBOS.T
        marginal = p[a] + p[b] + p[c]
        redundant = covariance[a, b] + covariance[a, c] + covariance[b, c]
        picks = {"poisson": order[:3]}
        for weight in WEIGHTS:
            chosen = COMBOS[np.argmax(marginal - weight * redundant)]
            picks[f"coverage_{weight:g}"] = order[chosen]
        for name, selected in picks.items():
            counts = actual[selected]
            rows.append({"date": str(day.date()), "year": day.year, "model": name,
                         "top3": " ".join(f"{n:02d}" for n in selected),
                         "hit": int(np.any(counts > 0)),
                         "occurrences": int(counts.sum()),
                         "repeat_captures": int(np.count_nonzero(counts >= 2))})
    daily = pd.DataFrame(rows)
    summary = daily.groupby(["year", "model"], as_index=False).agg(
        draws=("hit", "size"), hit_days=("hit", "sum"),
        occurrences=("occurrences", "sum"), repeat_captures=("repeat_captures", "sum"),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT / "daily.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
