"""Save immutable, paired pre-draw forecasts for the Frequency 90d trial."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd

from src.count_features import COUNT_TARGET
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.forecast_timing import validate_prospective_timestamp
from src.prize_features import RAW_PRIZE_URL, build_prize_feature_dataset, normalize_prizes
from src.prize_models import PrizeLGBMPredictor


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/reports/prospective_shadow_forecasts"
FORECAST_CODE_FILES = (
    "scripts/research/freeze_shadow_forecast.py", "src/forecast_timing.py", "src/data_loader.py",
    "src/features.py", "src/count_features.py", "src/prize_features.py", "src/prize_models.py",
    "src/count_models.py", "src/regularized_models.py",
)


def validate_prospective_target(target: pd.Timestamp, now: datetime) -> None:
    """Only allow today's pre-draw record; never create a backfilled forecast."""
    validate_prospective_timestamp(target.date(), now)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--url", default=RAW_PRIZE_URL)
    parser.add_argument("--directory", type=Path, default=OUT)
    args = parser.parse_args()
    day = date.fromisoformat(args.target)
    if day.isoformat() != args.target:
        parser.error("--target must use YYYY-MM-DD.")
    target = pd.Timestamp(day)
    started = datetime.now(timezone.utc)
    validate_prospective_target(target, started)
    path = args.directory / f"{target:%Y-%m-%d}.json"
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
    columns = [column for column in train if column not in (COUNT_TARGET, "number_id")]
    params = PrizeLGBMPredictor("poisson", history_days=90).params
    no_id = LGBMRegressor(**params)
    no_id.fit(train[columns].astype(float), train[COUNT_TARGET].to_numpy(dtype=np.int64),
              categorical_feature=[])
    no_id_score = no_id.predict(inference[columns].astype(float))
    history = frequency.loc[(frequency.index >= target - pd.Timedelta(days=90)) &
                            (frequency.index < target), list(NUMBER_COLUMNS)]
    frequency_score = history.sum(axis=0).to_numpy(float)
    scores = {"frequency90": frequency_score, "no_number_id": no_id_score}
    source_hash = hashlib.sha256(normalized.to_csv().encode()).hexdigest()
    forecast = {
        "target_date": target.strftime("%Y-%m-%d"),
        "last_source_draw": normalized.index.max().strftime("%Y-%m-%d"),
        "source_url": args.url,
        "source_sha256": source_hash,
        "training_labels": int(train.index.get_level_values(0).nunique()),
        "paper_trial_comparison": {
            "baseline": "frequency90",
            "challenger": "no_number_id",
            "target_count_window_calendar_days": 90,
            "same_source_snapshot": True,
            "source_sha256": source_hash,
            "selection": "Top 3 by each model; all paid occurrences are counted.",
        },
        "protocol": {
            "model_parameters": params,
            "feature_columns": columns,
            "window_calendar_days": 90,
            "top_k": 3,
            "tie_break": "ascending ending",
            "code_sha256": {
                name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                for name in FORECAST_CODE_FILES
            },
            "environment": {name: version(name) for name in ("numpy", "pandas", "lightgbm", "scikit-learn")},
        },
        "forecasts": {
            name: {"top3": [f"{n:02d}" for n in np.argsort(-score, kind="stable")[:3]],
                   "ranking": [f"{n:02d}" for n in np.argsort(-score, kind="stable")],
                   "scores": [float(value) for value in score]}
            for name, score in scores.items()
        },
    }
    args.directory.mkdir(parents=True, exist_ok=True)
    completed = datetime.now(timezone.utc)
    validate_prospective_target(target, completed)
    forecast["recorded_at_utc"] = completed.isoformat()
    with path.open("x", encoding="utf-8") as destination:
        json.dump(forecast, destination, indent=2, allow_nan=False)
        destination.write("\n")
    print(json.dumps({"file": str(path), "recorded_at_utc": forecast["recorded_at_utc"],
                      "source_sha256": forecast["source_sha256"],
                      "top3": {name: result["top3"] for name, result in forecast["forecasts"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
