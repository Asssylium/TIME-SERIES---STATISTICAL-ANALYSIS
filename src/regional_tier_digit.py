"""Dynamic hierarchical prize-tier digit forecasts for XSMN and XSMT.

Each provincial draw contributes 18 categorical outcomes, but those outcomes
belong to nine prize tiers with different multiplicities.  This module models
the tens digit, units digit, and their 00-99 interaction separately per tier,
then shrinks province estimates toward the pooled region.  Fitting is strictly
causal: results on the target date are never visible.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.exceptions import NotFittedError

from .data_loader import MATRIX_WIDTH, NUMBER_COLUMNS
from .regional_prize_features import (
    REGIONAL_DRAW_COUNT,
    REGIONAL_METADATA_COLUMNS,
    REGIONAL_PRIZE_COLUMNS,
)


TIER_COLUMNS: Final = {
    "special": ("special",),
    "prize1": ("prize1",),
    "prize2": ("prize2",),
    "prize3": ("prize3_1", "prize3_2"),
    "prize4": tuple(f"prize4_{index}" for index in range(1, 8)),
    "prize5": ("prize5",),
    "prize6": ("prize6_1", "prize6_2", "prize6_3"),
    "prize7": ("prize7",),
    "prize8": ("prize8",),
}
TIER_NAMES: Final = tuple(TIER_COLUMNS)
TIER_SLOT_COUNTS: Final = np.asarray(
    [len(TIER_COLUMNS[tier]) for tier in TIER_NAMES], dtype=float
)
_REQUIRED_COLUMNS: Final = {
    *REGIONAL_METADATA_COLUMNS,
    *REGIONAL_PRIZE_COLUMNS,
}


def _canonical_source(source: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(source, pd.DataFrame) or source.empty:
        raise ValueError("Expected a nonempty regional source table.")
    if set(source.columns) != _REQUIRED_COLUMNS:
        missing = sorted(_REQUIRED_COLUMNS - set(source.columns))
        extra = sorted(set(source.columns) - _REQUIRED_COLUMNS)
        raise ValueError(
            f"Invalid regional source schema; missing={missing}, unexpected={extra}."
        )
    frame = source.copy(deep=True)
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


def regional_tier_count_rows(source: pd.DataFrame) -> np.ndarray:
    """Return ``(draw, tier, 100)`` count tensors preserving all 18 slots."""
    frame = _canonical_source(source)
    result = np.zeros((len(frame), len(TIER_NAMES), MATRIX_WIDTH), dtype=np.int16)
    offsets = np.arange(len(frame), dtype=np.int64)[:, None] * MATRIX_WIDTH
    for tier_index, tier in enumerate(TIER_NAMES):
        endings = frame.loc[:, list(TIER_COLUMNS[tier])].to_numpy(dtype=str)
        if not all(value.isdigit() for value in endings.ravel()):
            raise ValueError("Regional prize values must contain digits only.")
        values = np.asarray(
            [[int(value[-2:]) for value in row] for row in endings], dtype=np.int64
        )
        result[:, tier_index, :] = np.bincount(
            (values + offsets).ravel(), minlength=len(frame) * MATRIX_WIDTH
        ).reshape(len(frame), MATRIX_WIDTH)
    expected_totals = np.broadcast_to(TIER_SLOT_COUNTS, result.shape[:2])
    if not np.array_equal(result.sum(axis=2), expected_totals):
        raise AssertionError("Prize-tier counts do not preserve slot multiplicities.")
    if not np.all(result.sum(axis=(1, 2)) == REGIONAL_DRAW_COUNT):
        raise AssertionError("Every regional draw must total 18 outcomes.")
    return result


def digit_shift_test(
    old_pair_counts: np.ndarray,
    recent_pair_counts: np.ndarray,
    *,
    alpha: float,
    min_effect: float,
    min_outcomes: int,
) -> tuple[bool, float, float]:
    """Test a prespecified old/recent split using tens and units marginals."""
    old = np.asarray(old_pair_counts, dtype=float)
    recent = np.asarray(recent_pair_counts, dtype=float)
    if old.shape != (MATRIX_WIDTH,) or recent.shape != (MATRIX_WIDTH,):
        raise ValueError("Digit shift count vectors must have shape (100,).")
    if (old < 0).any() or (recent < 0).any():
        raise ValueError("Digit shift counts must be nonnegative.")
    if min(old.sum(), recent.sum()) < min_outcomes:
        return False, 1.0, 0.0
    old_grid = old.reshape(10, 10)
    recent_grid = recent.reshape(10, 10)
    results: list[tuple[float, float]] = []
    for old_digit, recent_digit in (
        (old_grid.sum(axis=1), recent_grid.sum(axis=1)),
        (old_grid.sum(axis=0), recent_grid.sum(axis=0)),
    ):
        table = np.vstack([old_digit, recent_digit])
        keep = table.sum(axis=0) > 0
        statistic, p_value, _, _ = chi2_contingency(
            table[:, keep], correction=False, lambda_="log-likelihood"
        )
        effect = math.sqrt(float(statistic) / float(table.sum()))
        results.append((min(1.0, 2.0 * float(p_value)), effect))
    best_p, best_effect = min(results, key=lambda item: item[0])
    return best_p < alpha and best_effect >= min_effect, best_p, best_effect


def detect_digit_regime_start(
    source: pd.DataFrame,
    *,
    target_date: str | pd.Timestamp,
    window_days: int,
    alpha: float = 0.001,
    min_effect: float = 0.03,
    min_outcomes: int = 500,
) -> pd.Timestamp | None:
    """Return a causal recent-window start when a digit regime shift is detected.

    The split is fixed at half of ``window_days``.  Tens and units tests use a
    Bonferroni correction.  No target-date result enters either side.
    """
    if isinstance(window_days, bool) or not isinstance(window_days, int) or window_days < 2:
        raise ValueError("window_days must be an integer >= 2.")
    if not 0 < alpha < 1 or not 0 <= min_effect < 1 or min_outcomes < 1:
        raise ValueError("Invalid change-point test parameters.")
    frame = _canonical_source(source)
    target = pd.Timestamp(target_date)
    if target.tz is not None or target != target.normalize():
        raise ValueError("target_date must be a timezone-naive date.")
    midpoint = target - pd.Timedelta(days=window_days // 2)
    start = target - pd.Timedelta(days=window_days)
    old = frame.loc[frame["date"].ge(start) & frame["date"].lt(midpoint)]
    recent = frame.loc[frame["date"].ge(midpoint) & frame["date"].lt(target)]
    if old.empty or recent.empty:
        return None
    old_counts = regional_tier_count_rows(old).sum(axis=(0, 1), dtype=np.int64)
    recent_counts = regional_tier_count_rows(recent).sum(
        axis=(0, 1), dtype=np.int64
    )
    detected, _, _ = digit_shift_test(
        old_counts,
        recent_counts,
        alpha=alpha,
        min_effect=min_effect,
        min_outcomes=min_outcomes,
    )
    return midpoint if detected else None


def tier_digit_expected_counts(
    region_tier_counts: np.ndarray,
    station_tier_counts: np.ndarray,
    *,
    digit_prior_draws: float,
    interaction_prior_draws: float,
    station_prior_draws: float,
    lower_z: float = 1.96,
) -> tuple[np.ndarray, np.ndarray]:
    """Return posterior expected counts and conservative parameter LCBs."""
    region = np.asarray(region_tier_counts, dtype=float)
    station = np.asarray(station_tier_counts, dtype=float)
    expected_shape = (len(TIER_NAMES), MATRIX_WIDTH)
    if region.shape != expected_shape or station.shape != expected_shape:
        raise ValueError(f"Tier count tensors must have shape {expected_shape}.")
    if (
        not np.isfinite(region).all()
        or not np.isfinite(station).all()
        or (region < 0).any()
        or (station < 0).any()
    ):
        raise ValueError("Tier count tensors must be finite and nonnegative.")
    for name, value in (
        ("digit_prior_draws", digit_prior_draws),
        ("interaction_prior_draws", interaction_prior_draws),
        ("station_prior_draws", station_prior_draws),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if not math.isfinite(lower_z) or lower_z < 0:
        raise ValueError("lower_z must be finite and nonnegative.")

    expected = np.zeros(MATRIX_WIDTH, dtype=float)
    variance = np.zeros(MATRIX_WIDTH, dtype=float)
    for tier_index, slots in enumerate(TIER_SLOT_COUNTS):
        regional_pair = region[tier_index]
        regional_grid = regional_pair.reshape(10, 10)
        digit_prior_total = digit_prior_draws * slots
        tens = (regional_grid.sum(axis=1) + digit_prior_total / 10.0) / (
            regional_pair.sum() + digit_prior_total
        )
        units = (regional_grid.sum(axis=0) + digit_prior_total / 10.0) / (
            regional_pair.sum() + digit_prior_total
        )
        independent = np.outer(tens, units).ravel()
        interaction_total = interaction_prior_draws * slots
        regional_probability = (
            regional_pair + interaction_total * independent
        ) / (regional_pair.sum() + interaction_total)
        station_pair = station[tier_index]
        station_prior_total = station_prior_draws * slots
        probability = (
            station_pair + station_prior_total * regional_probability
        ) / (station_pair.sum() + station_prior_total)
        probability /= probability.sum()
        expected += slots * probability

        # Actual regional observations, rather than pseudo-counts, determine
        # confidence. This prevents a strong shrinkage prior from manufacturing
        # false certainty for the selective wagering gate.
        effective = max(1.0, regional_pair.sum())
        variance += slots**2 * probability * (1.0 - probability) / (effective + 1.0)
    lower = np.maximum(0.0, expected - lower_z * np.sqrt(variance))
    if not np.isfinite(expected).all() or not np.isfinite(lower).all():
        raise AssertionError("Tier-digit forecasts must be finite.")
    if not math.isclose(float(expected.sum()), REGIONAL_DRAW_COUNT, abs_tol=1e-10):
        raise AssertionError("Tier-digit expected counts must total 18.")
    return expected, lower


class RegionalTierDigitPredictor:
    """Causal region/tier/digit model with province shrinkage and EV gating."""

    def __init__(
        self,
        *,
        half_life_days: float | None = 180.0,
        digit_prior_draws: float = 1_000.0,
        interaction_prior_draws: float = 1_000.0,
        station_prior_draws: float = 10_000.0,
        change_window_days: int | None = None,
        change_alpha: float = 0.001,
        change_min_effect: float = 0.03,
        lower_z: float = 1.96,
    ) -> None:
        if half_life_days is not None and (
            not math.isfinite(half_life_days) or half_life_days <= 0
        ):
            raise ValueError("half_life_days must be None or finite and positive.")
        if change_window_days is not None and (
            isinstance(change_window_days, bool)
            or not isinstance(change_window_days, int)
            or change_window_days < 2
        ):
            raise ValueError("change_window_days must be None or an integer >= 2.")
        for name, value in (
            ("digit_prior_draws", digit_prior_draws),
            ("interaction_prior_draws", interaction_prior_draws),
            ("station_prior_draws", station_prior_draws),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not 0 < change_alpha < 1 or not 0 <= change_min_effect < 1:
            raise ValueError("Invalid change-point parameters.")
        if not math.isfinite(lower_z) or lower_z < 0:
            raise ValueError("lower_z must be finite and nonnegative.")
        self.half_life_days = half_life_days
        self.digit_prior_draws = float(digit_prior_draws)
        self.interaction_prior_draws = float(interaction_prior_draws)
        self.station_prior_draws = float(station_prior_draws)
        self.change_window_days = change_window_days
        self.change_alpha = float(change_alpha)
        self.change_min_effect = float(change_min_effect)
        self.lower_z = float(lower_z)
        self.target_date_: pd.Timestamp | None = None
        self.regime_start_: pd.Timestamp | None = None
        self.region_tier_counts_: np.ndarray | None = None
        self.station_tier_counts_: dict[str, np.ndarray] = {}
        self.available_stations_: set[str] = set()

    def fit(
        self,
        source: pd.DataFrame,
        *,
        target_date: str | pd.Timestamp,
    ) -> "RegionalTierDigitPredictor":
        frame = _canonical_source(source)
        target = pd.Timestamp(target_date)
        if target.tz is not None or target != target.normalize():
            raise ValueError("target_date must be a timezone-naive date.")
        self.available_stations_ = set(frame["province_slug"].astype(str))
        regime_start = None
        if self.change_window_days is not None:
            regime_start = detect_digit_regime_start(
                frame,
                target_date=target,
                window_days=self.change_window_days,
                alpha=self.change_alpha,
                min_effect=self.change_min_effect,
            )
        history = frame.loc[frame["date"].lt(target)].reset_index(drop=True)
        if regime_start is not None:
            history = history.loc[history["date"].ge(regime_start)].reset_index(drop=True)
        if history.empty:
            raise ValueError("No regional draw exists before target_date.")
        counts = regional_tier_count_rows(history).astype(float)
        if self.half_life_days is None:
            weights = np.ones(len(history), dtype=float)
        else:
            ages = (
                target.to_datetime64().astype("datetime64[D]")
                - history["date"].to_numpy(dtype="datetime64[D]")
            ).astype(float)
            weights = np.exp2(-ages / self.half_life_days)
        region_counts = np.einsum("n,ntk->tk", weights, counts, optimize=True)
        station_counts: dict[str, np.ndarray] = {}
        for slug, indices in history.groupby("province_slug", sort=True).indices.items():
            rows = np.sort(np.asarray(indices, dtype=np.int64))
            station_counts[str(slug)] = np.einsum(
                "n,ntk->tk", weights[rows], counts[rows], optimize=True
            )
        self.target_date_ = target
        self.regime_start_ = regime_start
        self.region_tier_counts_ = region_counts
        self.station_tier_counts_ = station_counts
        return self

    def predict_scores(self, province_slug: str) -> tuple[pd.Series, pd.Series]:
        """Return posterior expected counts and 95% lower confidence scores."""
        if self.target_date_ is None or self.region_tier_counts_ is None:
            raise NotFittedError("Fit before predicting.")
        if province_slug not in self.available_stations_:
            raise ValueError(f"Unknown province_slug: {province_slug}")
        station = self.station_tier_counts_.get(
            province_slug,
            np.zeros((len(TIER_NAMES), MATRIX_WIDTH), dtype=float),
        )
        expected, lower = tier_digit_expected_counts(
            self.region_tier_counts_,
            station,
            digit_prior_draws=self.digit_prior_draws,
            interaction_prior_draws=self.interaction_prior_draws,
            station_prior_draws=self.station_prior_draws,
            lower_z=self.lower_z,
        )
        return (
            pd.Series(expected, index=NUMBER_COLUMNS, name="expected_count"),
            pd.Series(lower, index=NUMBER_COLUMNS, name="lower_expected_count"),
        )

    def predict_bets(
        self,
        province_slug: str,
        *,
        stake_per_number: int = 18_000,
        payout_per_occurrence: int = 98_000,
        max_numbers: int = 3,
    ) -> list[tuple[str, float, float]]:
        """Select only numbers whose conservative expected value is positive."""
        if (
            isinstance(stake_per_number, bool)
            or not isinstance(stake_per_number, int)
            or stake_per_number <= 0
            or isinstance(payout_per_occurrence, bool)
            or not isinstance(payout_per_occurrence, int)
            or payout_per_occurrence <= 0
            or isinstance(max_numbers, bool)
            or not isinstance(max_numbers, int)
            or not 1 <= max_numbers <= MATRIX_WIDTH
        ):
            raise ValueError("Invalid wagering parameters.")
        expected, lower = self.predict_scores(province_slug)
        threshold = stake_per_number / payout_per_occurrence
        eligible = lower.loc[lower.gt(threshold)]
        ranked = expected.loc[eligible.index].sort_values(
            ascending=False, kind="stable"
        ).head(max_numbers)
        return [
            (str(number), float(score), float(lower.loc[number]))
            for number, score in ranked.items()
        ]
