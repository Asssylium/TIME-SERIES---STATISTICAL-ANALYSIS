"""Quantify hit-day gain and per-pick occurrence cost of wider Poisson selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import RAW_PRIZE_URL, normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
LATE = ROOT / "work/reports/diagnosis_nov06_21_all_90d/cache"
OUT = ROOT / "work/reports/coverage_top3_2026-11-22"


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
    for day, score in sorted(scores.items()):
        actual = matrix.loc[day, list(NUMBER_COLUMNS)].to_numpy(int)
        order = np.argsort(-score, kind="stable")
        for k in range(3, 11):
            selected = actual[order[:k]]
            rows.append({"date": str(day.date()), "year": day.year, "k": k,
                         "hit": int(np.any(selected > 0)),
                         "occurrences": int(selected.sum()),
                         "repeat_captures": int(np.count_nonzero(selected >= 2))})
    daily = pd.DataFrame(rows)
    summary = daily.groupby(["year", "k"], as_index=False).agg(
        draws=("hit", "size"), hit_days=("hit", "sum"),
        occurrences=("occurrences", "sum"), repeat_captures=("repeat_captures", "sum"),
    )
    summary["miss_days"] = summary.draws - summary.hit_days
    summary["picks"] = summary.draws * summary.k
    summary["occurrences_per_pick"] = summary.occurrences / summary.picks
    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT / "topk_daily.csv", index=False)
    summary.to_csv(OUT / "topk_summary.csv", index=False)
    print(summary[summary.k.isin([3, 4, 5, 6])].to_string(index=False))


if __name__ == "__main__":
    main()
