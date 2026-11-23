"""Evaluate repeated-ending classifier as Top-3 and fixed Poisson rank blends."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/reports/repeat_classifier_2026-11-22"
BASE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    result = np.empty(100, dtype=float)
    result[order] = np.arange(100)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-number-id", action="store_true")
    args = parser.parse_args()
    cache = OUT / ("cache_with_id" if args.include_number_id else "cache")
    classifier_name = "repeat_classifier_with_id" if args.include_number_id else "repeat_classifier"
    suffix = "_with_id" if args.include_number_id else ""
    raw = XSMBDataLoader(url=SOURCE.resolve().as_uri()).load_data()
    matrix, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    rows = []
    for path in sorted(cache.glob("20??-??-??.npz")):
        day = pd.Timestamp(path.stem)
        actual = matrix.loc[day, list(NUMBER_COLUMNS)].to_numpy(int)
        with np.load(path, allow_pickle=False) as classifier:
            with np.load(BASE / path.name, allow_pickle=False) as baseline:
                p = baseline["prize"].copy()
                r = classifier["repeat_probability"].copy()
        candidates = {"poisson": p, classifier_name: r}
        for weight in (0.25, 0.5, 0.75):
            candidates[f"poisson_{classifier_name}_{weight:g}"] = (
                (1 - weight) * ranks(p) + weight * ranks(r)
            )
        for model_name, values in candidates.items():
            picks = np.argsort(-values, kind="stable")[:3]
            rows.append({"date": str(day.date()), "year": day.year, "model": model_name,
                         "hit": int(np.any(actual[picks] > 0)),
                         "occurrences": int(actual[picks].sum()),
                         "repeat_captures": int(np.count_nonzero(actual[picks] >= 2))})
    daily = pd.DataFrame(rows)
    summary = daily.groupby(["year", "model"], as_index=False).agg(
        draws=("hit", "size"), hit_days=("hit", "sum"),
        occurrences=("occurrences", "sum"), repeat_captures=("repeat_captures", "sum"),
    )
    daily.to_csv(OUT / f"daily{suffix}.csv", index=False)
    summary.to_csv(OUT / f"summary{suffix}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
