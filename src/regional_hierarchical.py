"""Hierarchical empirical-Bayes count forecasts for XSMN and XSMT.

The model treats each province draw as an 18-trial multinomial observation.
Its regional probability vector is estimated from all earlier draws in the
same region with a symmetric Dirichlet prior. A province posterior then
shrinks its own earlier counts toward that regional vector. No result on the
target date is visible during fitting, including parallel draws at other
provinces.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from sklearn.exceptions import NotFittedError

from .data_loader import MATRIX_WIDTH, NUMBER_COLUMNS
from .regional_prize_features import (
    REGIONAL_DRAW_COUNT,
    REGIONAL_METADATA_COLUMNS,
    REGIONAL_PRIZE_COLUMNS,
)


_REQUIRED_COLUMNS: Final = {
    *REGIONAL_METADATA_COLUMNS,
    *REGIONAL_PRIZE_COLUMNS,
}


def regional_count_rows(source: pd.DataFrame) -> np.ndarray:
    """Return one 00-99 count vector for every canonical regional source row."""
    if not isinstance(source, pd.DataFrame) or source.empty:
        raise ValueError("Expected a nonempty regional source table.")
    if set(source.columns) != _REQUIRED_COLUMNS:
        missing = sorted(_REQUIRED_COLUMNS - set(source.columns))
        extra = sorted(set(source.columns) - _REQUIRED_COLUMNS)
        raise ValueError(
            f"Invalid regional source schema; missing={missing}, unexpected={extra}."
        )
    endings = source.loc[:, list(REGIONAL_PRIZE_COLUMNS)].to_numpy(dtype=str)
    if not all(value.isdigit() for value in endings.ravel()):
        raise ValueError("Regional prize values must contain digits only.")
    values = np.asarray(
        [[int(value[-2:]) for value in row] for row in endings], dtype=np.int64
    )
    offsets = np.arange(len(source), dtype=np.int64)[:, None] * MATRIX_WIDTH
    counts = np.bincount(
        (values + offsets).ravel(), minlength=len(source) * MATRIX_WIDTH
    ).reshape(len(source), MATRIX_WIDTH)
    if not np.all(counts.sum(axis=1) == REGIONAL_DRAW_COUNT):
        raise AssertionError("Every regional draw must total 18 outcomes.")
    return counts


def _canonical_source(source: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(source, pd.DataFrame) or source.empty:
        raise ValueError("Expected a nonempty regional source table.")
    frame = source.copy(deep=True)
    if set(frame.columns) != _REQUIRED_COLUMNS:
        missing = sorted(_REQUIRED_COLUMNS - set(frame.columns))
        extra = sorted(set(frame.columns) - _REQUIRED_COLUMNS)
        raise ValueError(
            f"Invalid regional source schema; missing={missing}, unexpected={extra}."
        )
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any() or dates.dt.tz is not None:
        raise ValueError("Regional dates must be timezone-naive valid dates.")
    frame["date"] = dates
    if frame["region"].nunique() != 1:
        raise ValueError("Fit one region at a time.")
    if frame.duplicated(["region", "province_slug", "date"]).any():
        raise ValueError("Duplicate regional province draw key.")
    return frame.sort_values(["date", "province_slug"], kind="stable").reset_index(
        drop=True
    )


def _decay_weights(
    dates: pd.Series,
    target_date: pd.Timestamp,
    half_life_days: float | None,
) -> np.ndarray:
    if half_life_days is None:
        return np.ones(len(dates), dtype=float)
    ages = (
        target_date.to_datetime64().astype("datetime64[D]")
        - dates.to_numpy(dtype="datetime64[D]")
    ).astype(float)
    return np.exp2(-ages / half_life_days)


def estimate_station_prior_draws(
    source: pd.DataFrame,
    *,
    through: str | pd.Timestamp,
    uniform_prior_draws: float = 50.0,
    lower_draws: float = 0.1,
    upper_draws: float = 1_000_000.0,
) -> float:
    """Estimate province shrinkage via Dirichlet-multinomial marginal likelihood.

    The returned value is the fitted Dirichlet concentration expressed in
    equivalent 18-outcome province draws. A large value means the historical
    province distributions are indistinguishable from the pooled region rate.
    """
    if not math.isfinite(uniform_prior_draws) or uniform_prior_draws <= 0:
        raise ValueError("uniform_prior_draws must be finite and positive.")
    if not 0 < lower_draws < upper_draws:
        raise ValueError("Require 0 < lower_draws < upper_draws.")
    frame = _canonical_source(source)
    cutoff = pd.Timestamp(through)
    history = frame.loc[frame["date"].le(cutoff)].reset_index(drop=True)
    if history.empty or history["province_slug"].nunique() < 2:
        raise ValueError("Empirical-Bayes fitting needs at least two provinces.")
    counts = regional_count_rows(history)
    pooled = counts.sum(axis=0, dtype=np.int64).astype(float)
    prior_total = uniform_prior_draws * REGIONAL_DRAW_COUNT
    center = (pooled + prior_total / MATRIX_WIDTH) / (pooled.sum() + prior_total)
    station_counts = np.asarray(
        [
            counts[np.flatnonzero(history["province_slug"].eq(slug))].sum(axis=0)
            for slug in sorted(history["province_slug"].unique())
        ],
        dtype=float,
    )

    def negative_log_likelihood(log_concentration: float) -> float:
        concentration = math.exp(log_concentration)
        alpha = concentration * center
        totals = station_counts.sum(axis=1)
        log_likelihood = np.sum(
            gammaln(concentration)
            - gammaln(concentration + totals)
            + np.sum(gammaln(station_counts + alpha) - gammaln(alpha), axis=1)
        )
        return float(-log_likelihood)

    result = minimize_scalar(
        negative_log_likelihood,
        bounds=(
            math.log(lower_draws * REGIONAL_DRAW_COUNT),
            math.log(upper_draws * REGIONAL_DRAW_COUNT),
        ),
        method="bounded",
        options={"xatol": 1e-8},
    )
    if not result.success or not math.isfinite(result.x):
        raise RuntimeError("Dirichlet-multinomial concentration fit failed.")
    return float(math.exp(result.x) / REGIONAL_DRAW_COUNT)


def hierarchical_expected_counts(
    region_counts: np.ndarray,
    region_exposure: float,
    station_counts: np.ndarray,
    station_exposure: float,
    *,
    uniform_prior_draws: float,
    station_prior_draws: float,
) -> np.ndarray:
    """Combine sufficient statistics into 100 expected counts totaling 18."""
    regional = np.asarray(region_counts, dtype=float)
    station = np.asarray(station_counts, dtype=float)
    if regional.shape != (MATRIX_WIDTH,) or station.shape != (MATRIX_WIDTH,):
        raise ValueError("Count vectors must have shape (100,).")
    if (
        not np.isfinite(regional).all()
        or not np.isfinite(station).all()
        or (regional < 0).any()
        or (station < 0).any()
    ):
        raise ValueError("Count vectors must be finite and nonnegative.")
    for name, value in (
        ("region_exposure", region_exposure),
        ("station_exposure", station_exposure),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    for name, value in (
        ("uniform_prior_draws", uniform_prior_draws),
        ("station_prior_draws", station_prior_draws),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    uniform_total = uniform_prior_draws * REGIONAL_DRAW_COUNT
    region_probability = (
        regional + uniform_total / MATRIX_WIDTH
    ) / (region_exposure + uniform_total)
    station_prior_total = station_prior_draws * REGIONAL_DRAW_COUNT
    probability = (
        station_prior_total * region_probability + station
    ) / (station_prior_total + station_exposure)
    expected = REGIONAL_DRAW_COUNT * probability / probability.sum()
    if not np.isfinite(expected).all() or (expected <= 0).any():
        raise AssertionError("Hierarchical expected counts must be finite and positive.")
    return expected


class RegionalHierarchicalCountPredictor:
    """Predict 18 expected counts with regional pooling and province shrinkage."""

    def __init__(
        self,
        *,
        region_half_life_days: float | None = None,
        station_half_life_days: float | None = None,
        uniform_prior_draws: float = 50.0,
        station_prior_draws: float = 1_000.0,
    ) -> None:
        for name, value in (
            ("region_half_life_days", region_half_life_days),
            ("station_half_life_days", station_half_life_days),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be None or finite and positive.")
        for name, value in (
            ("uniform_prior_draws", uniform_prior_draws),
            ("station_prior_draws", station_prior_draws),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        self.region_half_life_days = region_half_life_days
        self.station_half_life_days = station_half_life_days
        self.uniform_prior_draws = float(uniform_prior_draws)
        self.station_prior_draws = float(station_prior_draws)
        self.target_date_: pd.Timestamp | None = None
        self.region_: str | None = None
        self.region_probability_: np.ndarray | None = None
        self.region_counts_: np.ndarray | None = None
        self.region_exposure_: float = 0.0
        self.station_counts_: dict[str, np.ndarray] = {}
        self.station_exposures_: dict[str, float] = {}
        self.available_stations_: set[str] = set()
        self.region_effective_draws_: float = 0.0

    def fit(
        self,
        source: pd.DataFrame,
        *,
        target_date: str | pd.Timestamp,
    ) -> "RegionalHierarchicalCountPredictor":
        """Fit only draws strictly earlier than ``target_date``."""
        frame = _canonical_source(source)
        target = pd.Timestamp(target_date)
        if target.tz is not None or target != target.normalize():
            raise ValueError("target_date must be a timezone-naive date.")
        self.available_stations_ = set(frame["province_slug"])
        history = frame.loc[frame["date"].lt(target)].reset_index(drop=True)
        if history.empty:
            raise ValueError("No regional draw exists before target_date.")
        counts = regional_count_rows(history).astype(float)
        region_weights = _decay_weights(
            history["date"], target, self.region_half_life_days
        )
        region_counts = region_weights @ counts
        region_exposure = float(region_weights.sum() * REGIONAL_DRAW_COUNT)
        uniform_total = self.uniform_prior_draws * REGIONAL_DRAW_COUNT
        region_probability = (
            region_counts + uniform_total / MATRIX_WIDTH
        ) / (region_exposure + uniform_total)

        station_counts: dict[str, np.ndarray] = {}
        station_exposures: dict[str, float] = {}
        for slug, indices in history.groupby("province_slug", sort=True).indices.items():
            rows = np.sort(np.asarray(indices, dtype=np.int64))
            weights = _decay_weights(
                history.loc[rows, "date"], target, self.station_half_life_days
            )
            station_counts[str(slug)] = weights @ counts[rows]
            station_exposures[str(slug)] = float(
                weights.sum() * REGIONAL_DRAW_COUNT
            )

        self.target_date_ = target
        self.region_ = str(frame["region"].iloc[0])
        self.region_probability_ = region_probability
        self.region_counts_ = region_counts
        self.region_exposure_ = region_exposure
        self.station_counts_ = station_counts
        self.station_exposures_ = station_exposures
        self.region_effective_draws_ = region_exposure / REGIONAL_DRAW_COUNT
        return self

    def predict_scores(self, province_slug: str) -> pd.Series:
        """Return 100 expected counts summing exactly to 18."""
        if self.region_probability_ is None or self.target_date_ is None:
            raise NotFittedError("Fit before predicting.")
        if province_slug not in self.available_stations_:
            raise ValueError(f"Unknown province_slug: {province_slug}")
        station_counts = self.station_counts_.get(
            province_slug, np.zeros(MATRIX_WIDTH, dtype=float)
        )
        station_exposure = self.station_exposures_.get(province_slug, 0.0)
        assert self.region_counts_ is not None
        expected = hierarchical_expected_counts(
            self.region_counts_,
            self.region_exposure_,
            station_counts,
            station_exposure,
            uniform_prior_draws=self.uniform_prior_draws,
            station_prior_draws=self.station_prior_draws,
        )
        return pd.Series(expected, index=NUMBER_COLUMNS, name="expected_count")

    def predict(self, province_slug: str, top_k: int = 3) -> list[tuple[str, float]]:
        """Return stable Top-K number rankings for one province draw."""
        if (
            isinstance(top_k, (bool, np.bool_))
            or not isinstance(top_k, (int, np.integer))
            or not 1 <= top_k <= MATRIX_WIDTH
        ):
            raise ValueError("top_k must be an integer in 1..100.")
        scores = self.predict_scores(province_slug)
        ranked = scores.sort_values(ascending=False, kind="stable").head(int(top_k))
        return [(str(number), float(score)) for number, score in ranked.items()]
