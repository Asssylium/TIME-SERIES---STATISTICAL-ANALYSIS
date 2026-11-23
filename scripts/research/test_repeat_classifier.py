"""Daily-refit no-ID classifier for next-draw endings occurring at least twice."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd

from src.count_features import COUNT_TARGET
from src.data_loader import XSMBDataLoader
from src.prize_features import build_prize_feature_dataset
from src.prize_models import PrizeLGBMPredictor


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"
BASELINE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
CACHE = ROOT / "work/reports/repeat_classifier_2026-11-22/cache"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-11-05")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-number-id", action="store_true")
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    raw = XSMBDataLoader(url=SOURCE.resolve().as_uri()).load_data()
    data = build_prize_feature_dataset(raw, include_unlabeled=True,
                                       start=start - pd.Timedelta(days=91))
    origins = data.index.get_level_values(0)
    targets = origins + pd.Timedelta(days=1)
    cols = [column for column in data if column != COUNT_TARGET and
            (args.include_number_id or column != "number_id")]
    params = {**PrizeLGBMPredictor("binary", history_days=90).params, "objective": "binary"}
    dates = [pd.Timestamp(path.stem) for path in sorted(BASELINE.glob("20??-??-??.npz"))
             if start <= pd.Timestamp(path.stem) <= end]
    cache = CACHE.parent / "cache_with_id" if args.include_number_id else CACHE
    cache.mkdir(parents=True, exist_ok=True)

    def fit_one(day: pd.Timestamp) -> None:
        path = cache / f"{day:%Y-%m-%d}.npz"
        if path.exists():
            return
        train = data.loc[(targets >= day - pd.Timedelta(days=90)) & (targets < day)
                         & data[COUNT_TARGET].notna().to_numpy()]
        inference = data.loc[origins == day - pd.Timedelta(days=1)]
        labels = (train[COUNT_TARGET].to_numpy(dtype=int) >= 2).astype(np.uint8)
        if len(inference) != 100 or labels.sum() < 10:
            raise ValueError(f"Insufficient training data at {day}")
        model = LGBMClassifier(**params)
        model.fit(train[cols].astype(float), labels,
                  categorical_feature=["number_id"] if args.include_number_id else [])
        score = model.predict_proba(inference[cols].astype(float))[:, 1]
        if score.shape != (100,) or not np.isfinite(score).all():
            raise ValueError(f"Invalid score at {day}")
        np.savez_compressed(path, repeat_probability=score)

    print(f"Loaded {len(data)} rows, {len(dates)} target days", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fit_one, day) for day in dates]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            if i % 25 == 0 or i == len(futures):
                print(f"Completed {i}/{len(futures)}", flush=True)


if __name__ == "__main__":
    main()
