"""Walk-forward Poisson Prize ablation: candidate ID and raw numeric slot tails."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd

from src.count_features import COUNT_TARGET
from src.data_loader import XSMBDataLoader
from src.prize_features import build_prize_feature_dataset
from src.prize_models import PrizeLGBMPredictor


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"
BASELINE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
CACHE = ROOT / "work/reports/poisson_ablation_2026-11-22/cache"
VARIANTS = ("no_number_id", "no_slot_tails")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-11-05")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    raw = XSMBDataLoader(url=SOURCE.resolve().as_uri()).load_data()
    data = build_prize_feature_dataset(
        raw, include_unlabeled=True,
        start=start - pd.Timedelta(days=91),
    )
    origins = data.index.get_level_values(0)
    targets = origins + pd.Timedelta(days=1)
    columns = [column for column in data if column != COUNT_TARGET]
    variants = {
        "no_number_id": [column for column in columns if column != "number_id"],
        "no_slot_tails": [column for column in columns if not (column.startswith("slot_") and column.endswith("_tail"))],
    }
    params = PrizeLGBMPredictor("poisson", history_days=90).params
    available = set(BASELINE.glob("20??-??-??.npz"))
    dates = [pd.Timestamp(path.stem) for path in sorted(available)
             if start <= pd.Timestamp(path.stem) <= end]
    CACHE.mkdir(parents=True, exist_ok=True)

    def fit_day(day: pd.Timestamp) -> str:
        path = CACHE / f"{day:%Y-%m-%d}.npz"
        if path.exists():
            return f"{day:%Y-%m-%d}: cached"
        origin = day - pd.Timedelta(days=1)
        lower = day - pd.Timedelta(days=90)
        train = data.loc[(targets >= lower) & (targets < day) & data[COUNT_TARGET].notna().to_numpy()]
        inference = data.loc[origins == origin]
        if len(inference) != 100 or train.empty:
            raise ValueError(f"Incomplete feature data at {day:%Y-%m-%d}")
        label = train[COUNT_TARGET].to_numpy(dtype=np.int64)
        scores = {}
        for name in VARIANTS:
            selected = variants[name]
            model = LGBMRegressor(**params)
            model.fit(train[selected].astype(float), label,
                      categorical_feature=["number_id"] if "number_id" in selected else [])
            predicted = model.predict(inference[selected].astype(float))
            if predicted.shape != (100,) or not np.isfinite(predicted).all():
                raise ValueError(f"Invalid scores for {name} at {day:%Y-%m-%d}")
            scores[name] = predicted
        np.savez_compressed(path, **scores)
        return f"{day:%Y-%m-%d}: fitted"

    print(f"Loaded {len(data)} feature rows; {len(dates)} targets", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fit_day, day) for day in dates]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            if i % 25 == 0 or i == len(futures):
                print(f"Completed {i}/{len(futures)}", flush=True)


if __name__ == "__main__":
    main()
