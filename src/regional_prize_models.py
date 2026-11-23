"""Poisson ordered-prize model for scheduled XSMN/XSMT province draws."""

from __future__ import annotations

from typing import Any

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from .count_features import COUNT_TARGET
from .data_loader import MATRIX_WIDTH, NUMBER_COLUMNS
from .regional_prize_features import (
    REGIONAL_DRAW_COUNT,
    REGIONAL_EXTRA_FEATURES,
)


_BASE_FEATURES = {
    "number_id",
    "frequency_today",
    "present_today",
    "gap_days",
    "seen_before",
    "history_draws",
    "co_occurrence_per_draw",
    "gap_observation_complete",
}


class RegionalPrizePoissonPredictor:
    """Estimate next scheduled province-draw counts from a 90-day label window."""

    def __init__(self, history_days: int = 90, **model_params: Any) -> None:
        if (
            isinstance(history_days, (bool, np.bool_))
            or not isinstance(history_days, (int, np.integer))
            or history_days < 1
        ):
            raise ValueError("history_days must be a positive integer.")
        self.history_days = int(history_days)
        self.params: dict[str, Any] = {
            "objective": "poisson",
            "n_estimators": 100,
            "learning_rate": 0.03,
            "num_leaves": 7,
            "min_child_samples": 200,
            "reg_lambda": 20.0,
            "random_state": 42,
            "n_jobs": 1,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
        }
        self.params.update(model_params)
        if self.params["objective"] != "poisson":
            raise ValueError("RegionalPrizePoissonPredictor requires objective='poisson'.")
        self.model_: LGBMRegressor | None = None
        self.feature_columns_: list[str] = []
        self.trained_through_: pd.Timestamp | None = None
        self.training_label_start_: pd.Timestamp | None = None
        self.training_draws_: int = 0

    @staticmethod
    def _validate(dataset: pd.DataFrame, *, require_target: bool) -> pd.DataFrame:
        if not isinstance(dataset, pd.DataFrame) or dataset.empty:
            raise ValueError("Expected a nonempty regional prize feature dataset.")
        if not isinstance(dataset.index, pd.MultiIndex) or dataset.index.nlevels != 2:
            raise ValueError("Dataset must have a (target_date, number) MultiIndex.")
        if not dataset.index.is_unique or not dataset.columns.is_unique:
            raise ValueError("Dataset indices and columns must be unique.")
        dates = dataset.index.get_level_values(0)
        if (
            not isinstance(dates, pd.DatetimeIndex)
            or dates.hasnans
            or dates.tz is not None
            or not dates.equals(dates.normalize())
        ):
            raise ValueError("Target dates must be timezone-naive daily dates.")
        numbers = dataset.index.get_level_values(1)
        if (
            set(numbers) != set(NUMBER_COLUMNS)
            or not dataset.groupby(level=0).size().eq(MATRIX_WIDTH).all()
        ):
            raise ValueError("Every target date must contain candidates 00..99.")
        if require_target and COUNT_TARGET not in dataset:
            raise ValueError(f"Missing target column: {COUNT_TARGET}")
        features = [column for column in dataset if column != COUNT_TARGET]
        required = _BASE_FEATURES | set(REGIONAL_EXTRA_FEATURES)
        rolling = {
            f"{prefix}_{window}d"
            for prefix in ("rolling_rate", "observed_draws")
            for window in (7, 14, 30, 60)
        }
        if set(features) != required | rolling:
            missing = sorted((required | rolling) - set(features))
            extra = sorted(set(features) - (required | rolling))
            raise ValueError(f"Unexpected regional feature contract; missing={missing}, extra={extra}.")
        for column in features:
            if not pd.api.types.is_numeric_dtype(dataset[column].dtype):
                raise ValueError(f"Feature {column!r} must be numeric.")
        if not np.isfinite(dataset[features].to_numpy(dtype=float)).all():
            raise ValueError("Regional prize features must be finite.")
        if not np.array_equal(dataset["number_id"].to_numpy(), numbers.astype(int)):
            raise ValueError("number_id must match the number index.")
        if COUNT_TARGET in dataset:
            target = dataset[COUNT_TARGET]
            labeled = target.dropna().to_numpy(dtype=float)
            if (
                not np.isfinite(labeled).all()
                or (labeled < 0).any()
                or (labeled > REGIONAL_DRAW_COUNT).any()
                or (labeled != np.floor(labeled)).any()
            ):
                raise ValueError("Regional targets must be integer counts in 0..18.")
            labeled_rows = target.notna().groupby(level=0).sum()
            if not labeled_rows.isin([0, MATRIX_WIDTH]).all():
                raise ValueError("Targets must be known or missing for a complete draw.")
            totals = target.groupby(level=0).sum(min_count=1)
            if not totals.loc[labeled_rows.eq(MATRIX_WIDTH)].eq(REGIONAL_DRAW_COUNT).all():
                raise ValueError("Labeled regional targets must sum to 18.")
        return dataset.sort_index()

    def fit(self, dataset: pd.DataFrame) -> "RegionalPrizePoissonPredictor":
        """Fit known target draws from the trailing calendar-day window."""
        data = self._validate(dataset, require_target=True)
        labeled = data.loc[data[COUNT_TARGET].notna()]
        if labeled.empty:
            raise ValueError("At least one labeled regional target draw is required.")
        target_dates = labeled.index.get_level_values(0)
        end = target_dates.max()
        first = end - pd.Timedelta(days=self.history_days - 1)
        train = labeled.loc[target_dates >= first]
        features = [column for column in train if column != COUNT_TARGET]
        model = LGBMRegressor(**self.params)
        model.fit(
            train[features].astype(float),
            train[COUNT_TARGET].to_numpy(dtype=np.int64),
            categorical_feature=["number_id"],
        )
        self.model_ = model
        self.feature_columns_ = features
        self.trained_through_ = end
        self.training_label_start_ = train.index.get_level_values(0).min()
        self.training_draws_ = int(train.index.get_level_values(0).nunique())
        return self

    def predict_scores(self, dataset: pd.DataFrame) -> pd.Series:
        """Return expected counts summing to 18 for each target draw."""
        if self.model_ is None or self.trained_through_ is None:
            raise NotFittedError("Fit before predicting.")
        data = self._validate(dataset, require_target=False)
        if data.index.get_level_values(0).min() <= self.trained_through_:
            raise ValueError("Prediction targets must follow the latest training label.")
        features = [column for column in data if column != COUNT_TARGET]
        if set(features) != set(self.feature_columns_):
            raise ValueError("Prediction features must match training features.")
        raw = np.asarray(
            self.model_.predict(data[self.feature_columns_].astype(float)), dtype=float
        ).reshape(-1, MATRIX_WIDTH)
        if not np.isfinite(raw).all() or (raw < 0).any() or (raw.max(axis=1) <= 0).any():
            raise ValueError("The regional model returned invalid expected counts.")
        scaled = raw / raw.max(axis=1, keepdims=True)
        expected = REGIONAL_DRAW_COUNT * scaled / scaled.sum(axis=1, keepdims=True)
        return pd.Series(
            expected.ravel(), index=data.index, name="expected_count"
        )

    def predict(self, dataset: pd.DataFrame, top_k: int = 3) -> list[tuple[str, float]]:
        """Rank one or more targets and return the latest target's Top-K."""
        if (
            isinstance(top_k, (bool, np.bool_))
            or not isinstance(top_k, (int, np.integer))
            or not 1 <= top_k <= MATRIX_WIDTH
        ):
            raise ValueError("top_k must be an integer in 1..100.")
        latest = dataset.index.get_level_values(0).max()
        rows = dataset.loc[dataset.index.get_level_values(0) == latest]
        scores = self.predict_scores(rows).droplevel(0)
        ranked = scores.sort_values(ascending=False, kind="stable").head(top_k)
        return [(str(number), float(score)) for number, score in ranked.items()]
