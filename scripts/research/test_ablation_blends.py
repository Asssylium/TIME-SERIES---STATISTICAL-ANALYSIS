"""Test fixed rank blends of baseline and feature-ablated Poisson scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/reports/poisson_ablation_2026-11-22"
BASE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    result = np.empty(100, dtype=float)
    result[order] = np.arange(100)
    return result


def main() -> None:
    raw = XSMBDataLoader(url=SOURCE.resolve().as_uri()).load_data()
    matrix, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    rows = []
    for path in sorted((OUT / "cache").glob("20??-??-??.npz")):
        day = pd.Timestamp(path.stem)
        actual = matrix.loc[day, list(NUMBER_COLUMNS)].to_numpy(int)
        with np.load(path, allow_pickle=False) as alternatives:
            with np.load(BASE / path.name, allow_pickle=False) as baseline:
                scores = {"poisson": baseline["prize"].copy(),
                          "no_number_id": alternatives["no_number_id"].copy(),
                          "no_slot_tails": alternatives["no_slot_tails"].copy()}
        candidates = {"poisson": scores["poisson"]}
        for name in ("no_number_id", "no_slot_tails"):
            candidates[name] = scores[name]
            for weight in (0.25, 0.5, 0.75):
                candidates[f"poisson_{name}_{weight:g}"] = (
                    (1 - weight) * ranks(scores["poisson"]) + weight * ranks(scores[name])
                )
        for name, values in candidates.items():
            picks = np.argsort(-values, kind="stable")[:3]
            rows.append({"date": str(day.date()), "year": day.year, "model": name,
                         "hit": int(np.any(actual[picks] > 0)),
                         "occurrences": int(actual[picks].sum()),
                         "repeat_captures": int(np.count_nonzero(actual[picks] >= 2))})
    daily = pd.DataFrame(rows)
    summary = daily.groupby(["year", "model"], as_index=False).agg(
        draws=("hit", "size"), hit_days=("hit", "sum"),
        occurrences=("occurrences", "sum"), repeat_captures=("repeat_captures", "sum"),
    )
    daily.to_csv(OUT / "blend_daily.csv", index=False)
    summary.to_csv(OUT / "blend_summary.csv", index=False)
    print(summary.pivot(index="model", columns="year", values=["hit_days", "occurrences", "repeat_captures"]).to_string())


if __name__ == "__main__":
    main()
