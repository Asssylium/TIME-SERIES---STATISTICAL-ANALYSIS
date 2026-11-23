"""Save a before-draw shadow comparison without overwriting an earlier record."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd

from src.count_features import COUNT_TARGET
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import RAW_PRIZE_URL, build_prize_feature_dataset, normalize_prizes
from src.prize_models import PrizeLGBMPredictor


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/reports/prospective_shadow_forecasts"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--url", default=RAW_PRIZE_URL)
    args = parser.parse_args()
    target = pd.Timestamp(args.target)
    path = OUT / f"{target:%Y-%m-%d}.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite prior forecast: {path}")
    raw = XSMBDataLoader(url=args.url).load_data()
    normalized = normalize_prizes(raw)
    if normalized.index.max() != target - pd.Timedelta(days=1):
        raise ValueError("Source must end exactly one day before target; no stale or post-draw data")
    frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(normalized.reset_index())
    data = build_prize_feature_dataset(raw, include_unlabeled=True,
                                       start=target - pd.Timedelta(days=91))
    origins = data.index.get_level_values(0)
    labels = origins + pd.Timedelta(days=1)
    train = data.loc[(labels >= target - pd.Timedelta(days=90)) &
                     (labels < target) & data[COUNT_TARGET].notna().to_numpy()]
    inference = data.loc[origins == target - pd.Timedelta(days=1)]
    if len(inference) != 100:
        raise ValueError("Expected exactly 100 inference candidates")
    standard = PrizeLGBMPredictor("poisson", history_days=90).fit(train)
    standard_score = standard.predict_scores(inference).to_numpy(float)
    columns = [column for column in train if column not in (COUNT_TARGET, "number_id")]
    no_id = LGBMRegressor(**PrizeLGBMPredictor("poisson", history_days=90).params)
    no_id.fit(train[columns].astype(float), train[COUNT_TARGET].to_numpy(dtype=np.int64),
              categorical_feature=[])
    no_id_score = no_id.predict(inference[columns].astype(float))
    history = frequency.loc[(frequency.index >= target - pd.Timedelta(days=90)) &
                            (frequency.index < target), list(NUMBER_COLUMNS)]
    scores = {"poisson": standard_score, "no_number_id": no_id_score,
              "frequency90": history.sum(axis=0).to_numpy(float)}
    forecast = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_date": target.strftime("%Y-%m-%d"),
        "last_source_draw": normalized.index.max().strftime("%Y-%m-%d"),
        "source_url": args.url,
        "source_sha256": hashlib.sha256(normalized.to_csv().encode()).hexdigest(),
        "training_labels": int(train.index.get_level_values(0).nunique()),
        "forecasts": {
            name: {"top3": [f"{n:02d}" for n in np.argsort(-score, kind="stable")[:3]],
                   "ranking": [f"{n:02d}" for n in np.argsort(-score, kind="stable")],
                   "scores": [float(value) for value in score]}
            for name, score in scores.items()
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as destination:
        json.dump(forecast, destination, indent=2)
        destination.write("\n")
    print(json.dumps({"file": str(path), "recorded_at_utc": forecast["recorded_at_utc"],
                      "top3": {name: result["top3"] for name, result in forecast["forecasts"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
