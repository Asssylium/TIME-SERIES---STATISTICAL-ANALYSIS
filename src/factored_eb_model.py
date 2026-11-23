"""Causal Factored Empirical Bayes (Digit & Slot-Tier) Model for XSMB 2-Digit Endings.

Drop-in module intended for `src/factored_eb_model.py`.

Design principles:
- Strictly causal: for target draw date `d`, only completed draws with date <= d - 1 calendar day are used.
- Low-dimensional parameterization: models tens (0..9) and units (0..9) digit probabilities per prize
  digit-width tier (or pooled across all 27 slots) using symmetric Dirichlet shrinkage toward 0.10.
- Calibrated expected counts: outputs expected count lambda_n for all 100 endings summing to 27.0.
- Hyperparameters (alpha, window, grouping) are selected ONLY by minimizing causal all-100-ending
  Poisson deviance / multinomial log-loss on the development period -- never by tuning on ROI.
- Separates Track A (Forced Top-3 ranking) from Track B (Two-Stage Uniformity-Gated EV Abstention).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math
import numpy as np
import pandas as pd
from scipy.stats import chi2


NUM_ENDINGS = 100
SLOTS_PER_DRAW = 27
UNIFORM_ENDING_MEAN = SLOTS_PER_DRAW / NUM_ENDINGS  # 0.27


@dataclass(frozen=True)
class FactoredEBConfig:
    """Immutable, pre-registerable configuration for the Factored EB model and decision policy."""

    window_calendar_days: int = 365
    alpha: float = 500.0  # Symmetric Dirichlet concentration per digit (10*alpha total pseudo-count)
    grouping: str = "by_width"  # "by_width" or "pooled"
    uniformity_pvalue_threshold: float = 0.01  # Stage 1 omnibus uniformity gate
    ev_margin_delta: float = 0.003  # Stage 2 safety margin above break-even
    max_picks: int = 3
    stake_per_pick: int = 27_000  # Assumed, unverified until externally confirmed
    gross_payout_per_occurrence: int = 99_000  # Assumed, unverified until externally confirmed
    min_history_draws: int = 90

    @property
    def break_even_occurrences_per_pick(self) -> float:
        return self.stake_per_pick / self.gross_payout_per_occurrence

    @property
    def ev_threshold(self) -> float:
        return self.break_even_occurrences_per_pick + self.ev_margin_delta


@dataclass
class EBForecastResult:
    """Full pre-draw forecast artifact for a single target draw date."""

    target_date: str
    origin_date: str
    window_observed_draws: int
    expected_counts: np.ndarray  # shape (100,), sums to 27.0
    top3_indices: List[int]  # Track A: forced Top-3 (ascending tie-break)
    uniformity_chi2: float
    uniformity_df: int
    uniformity_pvalue: float
    uniformity_gate_passed: bool
    gated_indices: List[int]  # Track B: 0..3 picks passing uniformity gate + EV threshold
    tier_summary: Dict[str, Dict[str, float]]


def infer_prize_columns_and_tiers(
    df: pd.DataFrame,
    date_col: str = "date",
    prize_cols: Optional[Sequence[str]] = None,
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Identify the 27 ordered prize columns and partition them by prize digit width.

    Works directly with DataFrames already processed by `src.prize_features.normalize_prizes`,
    where leading zeros are preserved as fixed-width strings.
    """
    if prize_cols is None:
        cols = [c for c in df.columns if c != date_col]
    else:
        cols = list(prize_cols)

    if len(cols) != SLOTS_PER_DRAW:
        raise ValueError(
            f"Expected exactly {SLOTS_PER_DRAW} ordered prize columns, found {len(cols)}: {cols}"
        )

    tiers: Dict[str, List[str]] = {}
    sample = df[cols].dropna().head(50)
    if sample.empty:
        raise ValueError("Cannot infer prize digit widths from an empty DataFrame.")

    for col in cols:
        widths = sample[col].astype(str).str.strip().str.len().unique()
        if len(widths) != 1:
            raise ValueError(
                f"Prize column {col!r} has inconsistent string widths {widths}. "
                "Ensure leading zeros were restored via normalize_prizes()."
            )
        width = int(widths[0])
        if width < 2:
            raise ValueError(f"Prize column {col!r} has width {width} < 2.")
        tier_name = f"width_{width}"
        tiers.setdefault(tier_name, []).append(col)

    return cols, tiers


def extract_slot_digits_and_counts(
    df: pd.DataFrame,
    date_col: str = "date",
    prize_cols: Optional[Sequence[str]] = None,
) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, Dict[str, List[int]]]:
    """Convert a normalized 27-slot prize DataFrame into dense integer arrays.

    Returns:
        dates: sorted DatetimeIndex (no duplicates, no calendar gap filling)
        tens: shape (N_draws, 27), int8 in 0..9
        units: shape (N_draws, 27), int8 in 0..9
        counts: shape (N_draws, 100), int16 ending counts C[d, n] summing to 27 per row
        tier_slot_indices: mapping tier_name -> list of column positions in 0..26
    """
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col])
    if work[date_col].duplicated().any():
        raise ValueError("Duplicate draw dates found; clean input before modeling.")
    work = work.sort_values(date_col).reset_index(drop=True)

    cols, tiers_by_name = infer_prize_columns_and_tiers(work, date_col=date_col, prize_cols=prize_cols)
    col_to_idx = {c: i for i, c in enumerate(cols)}
    tier_slot_indices = {
        tier: [col_to_idx[c] for c in tier_cols]
        for tier, tier_cols in sorted(tiers_by_name.items())
    }

    n_draws = len(work)
    endings = np.empty((n_draws, SLOTS_PER_DRAW), dtype=np.int16)
    for j, col in enumerate(cols):
        tails = work[col].astype(str).str.strip().str[-2:]
        if not tails.str.fullmatch(r"\d{2}").all():
            raise ValueError(f"Non-digit two-digit tail encountered in column {col!r}.")
        endings[:, j] = tails.astype(np.int16).to_numpy()

    tens = (endings // 10).astype(np.int8)
    units = (endings % 10).astype(np.int8)

    counts = np.zeros((n_draws, NUM_ENDINGS), dtype=np.int16)
    row_idx = np.repeat(np.arange(n_draws), SLOTS_PER_DRAW)
    np.add.at(counts, (row_idx, endings.ravel()), 1)

    if not np.all(counts.sum(axis=1) == SLOTS_PER_DRAW):
        raise ValueError("Row sum check failed: every draw must sum to exactly 27 endings.")

    dates = pd.DatetimeIndex(work[date_col])
    return dates, tens, units, counts, tier_slot_indices


def rank_top_k_ascending_tiebreak(scores: np.ndarray, k: int = 3) -> List[int]:
    """Select Top-K indices by descending score, breaking ties by ascending ending 00..99."""
    if scores.shape != (NUM_ENDINGS,):
        raise ValueError(f"Expected 100 scores, got shape {scores.shape}.")
    if k <= 0:
        return []
    order = np.lexsort((np.arange(NUM_ENDINGS), -scores))
    return [int(i) for i in order[:k]]


def poisson_deviance_per_draw(y_true: np.ndarray, lam_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute all-100-ending Poisson deviance for each draw row.

    D(y, lam) = 2 * sum_n [ y_n * log(y_n / lam_n) - (y_n - lam_n) ].
    Lower is better. When sum_n(y_n) == sum_n(lam_n) == 27, the linear term vanishes and
    minimizing Poisson deviance is equivalent to minimizing multinomial cross-entropy / NLL.
    """
    lam = np.clip(lam_pred, eps, None)
    y = y_true.astype(np.float64)
    term = np.where(y > 0, y * np.log(np.clip(y, eps, None) / lam), 0.0) - (y - lam)
    return 2.0 * term.sum(axis=-1)


def multinomial_nll_per_draw(y_true: np.ndarray, lam_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Negative log-likelihood (up to multinomial factorial constant) across all 27 prizes per draw."""
    probs = np.clip(lam_pred / np.sum(lam_pred, axis=-1, keepdims=True), eps, None)
    return -(y_true.astype(np.float64) * np.log(probs)).sum(axis=-1)


class FactoredEBPredictor:
    """Causal Dirichlet-Multinomial Factored Digit & Slot-Tier Estimator."""

    def __init__(self, config: FactoredEBConfig):
        if config.grouping not in {"pooled", "by_width"}:
            raise ValueError("config.grouping must be 'pooled' or 'by_width'.")
        if config.alpha <= 0:
            raise ValueError("config.alpha must be strictly positive.")
        self.config = config

    def _active_tiers(self, tier_slot_indices: Dict[str, List[int]]) -> Dict[str, List[int]]:
        if self.config.grouping == "pooled":
            return {"pooled_27": list(range(SLOTS_PER_DRAW))}
        return tier_slot_indices

    def predict_for_origin(
        self,
        dates: pd.DatetimeIndex,
        tens: np.ndarray,
        units: np.ndarray,
        tier_slot_indices: Dict[str, List[int]],
        target_date: pd.Timestamp,
    ) -> EBForecastResult:
        """Produce a strictly causal pre-draw forecast for `target_date`.

        Only observations with date <= target_date - 1 calendar day and
        date > target_date - 1 - window_calendar_days are included.
        """
        target_ts = pd.Timestamp(target_date).normalize()
        origin_ts = target_ts - pd.Timedelta(days=1)
        window_start_ts = origin_ts - pd.Timedelta(days=self.config.window_calendar_days - 1)

        mask = (dates >= window_start_ts) & (dates <= origin_ts)
        n_obs = int(mask.sum())
        if n_obs < self.config.min_history_draws:
            raise ValueError(
                f"Insufficient history for target {target_ts.date()}: "
                f"found {n_obs} observed draws, minimum is {self.config.min_history_draws}."
            )

        sub_tens = tens[mask]
        sub_units = units[mask]
        tiers = self._active_tiers(tier_slot_indices)

        expected_counts = np.zeros(NUM_ENDINGS, dtype=np.float64)
        total_chi2 = 0.0
        total_df = 0
        tier_summary: Dict[str, Dict[str, float]] = {}

        alpha = float(self.config.alpha)

        for tier_name, slot_idx in tiers.items():
            m_g = len(slot_idx)
            t_counts = np.bincount(sub_tens[:, slot_idx].ravel(), minlength=10).astype(np.float64)
            u_counts = np.bincount(sub_units[:, slot_idx].ravel(), minlength=10).astype(np.float64)
            total_slots = float(n_obs * m_g)

            # Dirichlet-Multinomial posterior mean probabilities per digit
            p_t = (t_counts + alpha) / (total_slots + 10.0 * alpha)
            p_u = (u_counts + alpha) / (total_slots + 10.0 * alpha)

            # Multiplicative outer product: index n = 10*t + u
            expected_counts += m_g * np.outer(p_t, p_u).ravel()

            # Stage 1 causal omnibus Pearson chi-square uniformity test (9 df tens + 9 df units)
            expected_digit = total_slots / 10.0
            chi2_t = float(np.sum((t_counts - expected_digit) ** 2 / expected_digit))
            chi2_u = float(np.sum((u_counts - expected_digit) ** 2 / expected_digit))
            tier_chi2 = chi2_t + chi2_u
            total_chi2 += tier_chi2
            total_df += 18

            tier_summary[tier_name] = {
                "slots": float(m_g),
                "total_slot_draws": total_slots,
                "chi2_tens": chi2_t,
                "chi2_units": chi2_u,
                "tier_pvalue": float(chi2.sf(tier_chi2, df=18)),
            }

        # Guard against floating-point drift (should already equal 27.0 exactly)
        expected_counts = expected_counts * (SLOTS_PER_DRAW / expected_counts.sum())

        omnibus_pvalue = float(chi2.sf(total_chi2, df=total_df))
        gate_passed = omnibus_pvalue < self.config.uniformity_pvalue_threshold

        top3 = rank_top_k_ascending_tiebreak(expected_counts, k=self.config.max_picks)

        if gate_passed:
            ordered = rank_top_k_ascending_tiebreak(expected_counts, k=NUM_ENDINGS)
            gated = [
                idx for idx in ordered
                if expected_counts[idx] > self.config.ev_threshold
            ][: self.config.max_picks]
        else:
            gated = []

        return EBForecastResult(
            target_date=str(target_ts.date()),
            origin_date=str(origin_ts.date()),
            window_observed_draws=n_obs,
            expected_counts=expected_counts,
            top3_indices=top3,
            uniformity_chi2=total_chi2,
            uniformity_df=total_df,
            uniformity_pvalue=omnibus_pvalue,
            uniformity_gate_passed=gate_passed,
            gated_indices=gated,
            tier_summary=tier_summary,
        )


def eligible_target_indices(
    dates: pd.DatetimeIndex,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    min_history_draws: int = 90,
) -> np.ndarray:
    """Return row indices of target dates where both `d` and `d - 1 calendar day` exist."""
    date_set = set(dates.normalize())
    start_ts = pd.Timestamp(start_date).normalize() if start_date else dates.min()
    end_ts = pd.Timestamp(end_date).normalize() if end_date else dates.max()

    eligible: List[int] = []
    for i, d in enumerate(dates):
        dn = d.normalize()
        if dn < start_ts or dn > end_ts:
            continue
        if (dn - pd.Timedelta(days=1)) not in date_set:
            continue
        if i < min_history_draws:
            continue
        eligible.append(i)
    return np.array(eligible, dtype=np.int64)


def select_eb_hyperparameters_causal(
    dates: pd.DatetimeIndex,
    tens: np.ndarray,
    units: np.ndarray,
    counts: np.ndarray,
    tier_slot_indices: Dict[str, List[int]],
    dev_start: str = "2020-01-01",
    dev_end: str = "2023-12-31",
    window_grid: Sequence[int] = (365, 730),
    alpha_grid: Sequence[float] = (50.0, 200.0, 500.0, 1500.0, 5000.0, 25000.0),
    grouping_grid: Sequence[str] = ("pooled", "by_width"),
    base_config: Optional[FactoredEBConfig] = None,
) -> Tuple[FactoredEBConfig, pd.DataFrame]:
    """Select (grouping, window, alpha) strictly on development period by all-100-ending Poisson deviance.

    Never optimizes on Top-3 ROI. Includes uniform baseline deviance for reference.
    """
    base = base_config or FactoredEBConfig()
    eval_idx = eligible_target_indices(
        dates,
        start_date=dev_start,
        end_date=dev_end,
        min_history_draws=base.min_history_draws,
    )
    if len(eval_idx) == 0:
        raise ValueError(f"No eligible development dates in [{dev_start}, {dev_end}].")

    y_dev = counts[eval_idx]
    uniform_lam = np.full_like(y_dev, UNIFORM_ENDING_MEAN, dtype=np.float64)
    uniform_dev = float(poisson_deviance_per_draw(y_dev, uniform_lam).mean())

    rows = []
    best_cfg: Optional[FactoredEBConfig] = None
    best_deviance = math.inf

    for grouping in grouping_grid:
        for w in window_grid:
            for a in alpha_grid:
                cfg = FactoredEBConfig(
                    window_calendar_days=int(w),
                    alpha=float(a),
                    grouping=str(grouping),
                    uniformity_pvalue_threshold=base.uniformity_pvalue_threshold,
                    ev_margin_delta=base.ev_margin_delta,
                    max_picks=base.max_picks,
                    stake_per_pick=base.stake_per_pick,
                    gross_payout_per_occurrence=base.gross_payout_per_occurrence,
                    min_history_draws=base.min_history_draws,
                )
                model = FactoredEBPredictor(cfg)
                preds = np.empty((len(eval_idx), NUM_ENDINGS), dtype=np.float64)
                for k, idx in enumerate(eval_idx):
                    res = model.predict_for_origin(dates, tens, units, tier_slot_indices, dates[idx])
                    preds[k] = res.expected_counts

                mean_dev = float(poisson_deviance_per_draw(y_dev, preds).mean())
                mean_nll = float(multinomial_nll_per_draw(y_dev, preds).mean())
                delta_vs_uniform = mean_dev - uniform_dev

                rows.append({
                    "grouping": grouping,
                    "window_calendar_days": w,
                    "alpha": a,
                    "dev_draws": len(eval_idx),
                    "mean_poisson_deviance": mean_dev,
                    "uniform_poisson_deviance": uniform_dev,
                    "deviance_diff_vs_uniform": delta_vs_uniform,
                    "mean_multinomial_nll": mean_nll,
                })

                if mean_dev < best_deviance:
                    best_deviance = mean_dev
                    best_cfg = cfg

    summary_df = pd.DataFrame(rows).sort_values("mean_poisson_deviance").reset_index(drop=True)
    assert best_cfg is not None
    return best_cfg, summary_df
