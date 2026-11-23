"""Identical-Date Benchmark Runner for Factored Empirical Bayes vs. Existing Baselines.

Drop-in script intended for `scripts/research/test_factored_eb_benchmark.py`.

Compares on exact paired target dates (never merging snapshot and live-feed ranges):
  Track A (Forced Top-3):
    1. Analytic Uniform Random (0.81 occurrences/day, -1.00% ROI)
    2. Plain Frequency 90d
    3. Plain Frequency 365d
    4. Cached Poisson Prize 90d (daily refit)
    5. Cached Poisson Count (daily refit)
    6. Factored EB Digit/Slot Model (Top-3)
  Track B (Selective EV Policy, K in {0..3}):
    1. Always Abstain (K=0, 0.00% ROI)
    2. Uniformity-Gated Factored EB Policy

Reports:
  - Paid occurrences, total stake, gross receipts, net profit, and net ROI
  - 5,000 circular 7-observed-draw-block bootstrap 95% CIs for paired ROI differences
    AND all-100-ending Poisson deviance differences vs. Uniform and Poisson Prize 90d
  - Calibration checks on bet days
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Allow running directly from repository root or standalone
REPO_ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) >= 3 else Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from src.factored_eb_model import (
        FactoredEBConfig,
        FactoredEBPredictor,
        NUM_ENDINGS,
        SLOTS_PER_DRAW,
        UNIFORM_ENDING_MEAN,
        eligible_target_indices,
        extract_slot_digits_and_counts,
        poisson_deviance_per_draw,
        rank_top_k_ascending_tiebreak,
        select_eb_hyperparameters_causal,
    )
except ImportError:
    from factored_eb_model import (
        FactoredEBConfig,
        FactoredEBPredictor,
        NUM_ENDINGS,
        SLOTS_PER_DRAW,
        UNIFORM_ENDING_MEAN,
        eligible_target_indices,
        extract_slot_digits_and_counts,
        poisson_deviance_per_draw,
        rank_top_k_ascending_tiebreak,
        select_eb_hyperparameters_causal,
    )


def load_normalized_xsmb(csv_path: Path, date_col: str = "date") -> pd.DataFrame:
    """Load the validated 27 prizes with date restored as a column."""
    raw = pd.read_csv(csv_path, dtype=str)
    from src.prize_features import normalize_prizes

    return normalize_prizes(raw).reset_index()


def circular_block_bootstrap_ci(
    diff_series: np.ndarray,
    block_size: int = 7,
    n_resamples: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Circular block bootstrap mean and descriptive 95% interval (2.5th, 97.5th pct)."""
    x = np.asarray(diff_series, dtype=np.float64)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, size=(n_resamples, n_blocks))
    offsets = np.arange(block_size)
    # Build indices modulo n, truncate to length n
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_resamples, -1)[:, :n] % n
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def compute_roi_metrics(
    selected_occurrences: np.ndarray,
    picks_per_day: np.ndarray,
    stake_per_pick: int = 27_000,
    gross_payout: int = 99_000,
) -> Dict[str, float]:
    total_picks = int(np.sum(picks_per_day))
    total_occ = int(np.sum(selected_occurrences))
    total_cost = total_picks * stake_per_pick
    gross_receipts = total_occ * gross_payout
    net_profit = gross_receipts - total_cost
    roi = (net_profit / total_cost) if total_cost > 0 else 0.0
    active_days = int(np.sum(picks_per_day > 0))
    return {
        "evaluated_draws": int(len(picks_per_day)),
        "active_days": active_days,
        "total_picks": total_picks,
        "paid_occurrences": total_occ,
        "occurrences_per_pick": (total_occ / total_picks) if total_picks > 0 else 0.0,
        "total_cost_vnd": float(total_cost),
        "gross_receipts_vnd": float(gross_receipts),
        "net_profit_vnd": float(net_profit),
        "roi_pct": 100.0 * roi,
    }


def plain_frequency_scores(
    dates: pd.DatetimeIndex,
    counts: np.ndarray,
    target_date: pd.Timestamp,
    window_calendar_days: int,
) -> np.ndarray:
    """Causal plain ending-count sum over [target-window, target-1], rescaled to sum to 27."""
    origin_ts = pd.Timestamp(target_date).normalize() - pd.Timedelta(days=1)
    start_ts = origin_ts - pd.Timedelta(days=window_calendar_days - 1)
    mask = (dates >= start_ts) & (dates <= origin_ts)
    raw = counts[mask].sum(axis=0).astype(np.float64)
    total = raw.sum()
    if total <= 0:
        return np.full(NUM_ENDINGS, UNIFORM_ENDING_MEAN, dtype=np.float64)
    return raw * (SLOTS_PER_DRAW / total)


def load_cached_poisson_scores(cache_dir: Optional[Path], target_date_str: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Read `prize` and `count` 100-score arrays from `cache/YYYY-MM-DD.npz`."""
    if cache_dir is None:
        return None, None
    npz_path = cache_dir / f"{target_date_str}.npz"
    if not npz_path.exists():
        return None, None
    with np.load(npz_path) as data:
        prize = np.asarray(data["prize"], dtype=np.float64) if "prize" in data else None
        count = np.asarray(data["count"], dtype=np.float64) if "count" in data else None
    return prize, count


def run_period_benchmark(
    period_label: str,
    dates: pd.DatetimeIndex,
    tens: np.ndarray,
    units: np.ndarray,
    counts: np.ndarray,
    tier_slot_indices: Dict[str, List[int]],
    eb_config: FactoredEBConfig,
    start_date: str,
    end_date: str,
    poisson_cache_dir: Optional[Path],
    require_poisson_cache: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Run paired identical-date evaluation over [start_date, end_date]."""
    eval_idx = eligible_target_indices(
        dates,
        start_date=start_date,
        end_date=end_date,
        min_history_draws=eb_config.min_history_draws,
    )
    predictor = FactoredEBPredictor(eb_config)
    records = []

    for idx in eval_idx:
        d_ts = dates[idx]
        d_str = str(d_ts.date())
        y = counts[idx]

        prize_scores, count_scores = load_cached_poisson_scores(poisson_cache_dir, d_str)
        if require_poisson_cache and prize_scores is None:
            continue

        eb_res = predictor.predict_for_origin(dates, tens, units, tier_slot_indices, d_ts)
        freq90 = plain_frequency_scores(dates, counts, d_ts, 90)
        freq365 = plain_frequency_scores(dates, counts, d_ts, 365)

        eb_top3 = eb_res.top3_indices
        f90_top3 = rank_top_k_ascending_tiebreak(freq90, k=3)
        f365_top3 = rank_top_k_ascending_tiebreak(freq365, k=3)

        row: Dict[str, object] = {
            "date": d_str,
            "eb_top3_occ": int(y[eb_top3].sum()),
            "eb_top3_pred_sum": float(eb_res.expected_counts[eb_top3].sum()),
            "eb_gated_k": len(eb_res.gated_indices),
            "eb_gated_occ": int(y[eb_res.gated_indices].sum()) if eb_res.gated_indices else 0,
            "eb_gated_pred_sum": float(eb_res.expected_counts[eb_res.gated_indices].sum()) if eb_res.gated_indices else 0.0,
            "eb_uniformity_pvalue": eb_res.uniformity_pvalue,
            "eb_gate_passed": int(eb_res.uniformity_gate_passed),
            "freq90_top3_occ": int(y[f90_top3].sum()),
            "freq365_top3_occ": int(y[f365_top3].sum()),
            "dev_uniform": float(poisson_deviance_per_draw(y, np.full(NUM_ENDINGS, UNIFORM_ENDING_MEAN))),
            "dev_eb": float(poisson_deviance_per_draw(y, eb_res.expected_counts)),
            "dev_freq90": float(poisson_deviance_per_draw(y, np.clip(freq90, 1e-6, None))),
            "dev_freq365": float(poisson_deviance_per_draw(y, np.clip(freq365, 1e-6, None))),
        }

        if prize_scores is not None:
            p_top3 = rank_top_k_ascending_tiebreak(prize_scores, k=3)
            p_norm = prize_scores * (SLOTS_PER_DRAW / prize_scores.sum())
            row["poisson_prize_top3_occ"] = int(y[p_top3].sum())
            row["dev_poisson_prize"] = float(poisson_deviance_per_draw(y, p_norm))
        else:
            row["poisson_prize_top3_occ"] = np.nan
            row["dev_poisson_prize"] = np.nan

        if count_scores is not None:
            c_top3 = rank_top_k_ascending_tiebreak(count_scores, k=3)
            c_norm = count_scores * (SLOTS_PER_DRAW / count_scores.sum())
            row["poisson_count_top3_occ"] = int(y[c_top3].sum())
            row["dev_poisson_count"] = float(poisson_deviance_per_draw(y, c_norm))
        else:
            row["poisson_count_top3_occ"] = np.nan
            row["dev_poisson_count"] = np.nan

        records.append(row)

    day_df = pd.DataFrame(records)
    if day_df.empty:
        raise ValueError(f"No paired dates evaluated for period {period_label}.")

    n_days = len(day_df)
    k3 = np.full(n_days, 3, dtype=np.int64)
    stake = eb_config.stake_per_pick
    payout = eb_config.gross_payout_per_occurrence
    roi_scale = 100.0 * payout / (3.0 * stake)  # pct-point ROI per daily occurrence diff

    summary: Dict[str, object] = {
        "period": period_label,
        "start_date": str(day_df["date"].iloc[0]),
        "end_date": str(day_df["date"].iloc[-1]),
        "n_draws": n_days,
        "analytic_uniform_top3": {
            "expected_occurrences_per_day": 0.81,
            "expected_roi_pct": 100.0 * ((0.81 * payout - 3 * stake) / (3 * stake)),
        },
        "models": {
            "eb_forced_top3": compute_roi_metrics(day_df["eb_top3_occ"].to_numpy(), k3, stake, payout),
            "eb_gated_policy": compute_roi_metrics(
                day_df["eb_gated_occ"].to_numpy(), day_df["eb_gated_k"].to_numpy(), stake, payout
            ),
            "freq90_top3": compute_roi_metrics(day_df["freq90_top3_occ"].to_numpy(), k3, stake, payout),
            "freq365_top3": compute_roi_metrics(day_df["freq365_top3_occ"].to_numpy(), k3, stake, payout),
        },
        "calibration_eb_forced_top3": {
            "mean_predicted_occurrences": float(day_df["eb_top3_pred_sum"].mean()),
            "mean_realized_occurrences": float(day_df["eb_top3_occ"].mean()),
        },
        "paired_bootstrap_7d_5000": {},
    }

    # Deviance improvement vs uniform (negative = EB has lower/better deviance than uniform)
    dev_diff_unif = day_df["dev_eb"].to_numpy() - day_df["dev_uniform"].to_numpy()
    m_du, lo_du, hi_du = circular_block_bootstrap_ci(dev_diff_unif)
    summary["paired_bootstrap_7d_5000"]["eb_minus_uniform_deviance"] = {
        "mean": m_du,
        "ci95_low": lo_du,
        "ci95_high": hi_du,
    }

    # EB Top-3 ROI vs analytic uniform (-1.00% baseline: occ_d - 0.81)
    m_ru, lo_ru, hi_ru = circular_block_bootstrap_ci((day_df["eb_top3_occ"].to_numpy() - 0.81) * roi_scale)
    summary["paired_bootstrap_7d_5000"]["eb_top3_minus_uniform_roi_pp"] = {
        "mean": m_ru,
        "ci95_low": lo_ru,
        "ci95_high": hi_ru,
    }

    if day_df["poisson_prize_top3_occ"].notna().all():
        summary["models"]["poisson_prize_90d_top3"] = compute_roi_metrics(
            day_df["poisson_prize_top3_occ"].to_numpy(), k3, stake, payout
        )
        delta_occ = day_df["eb_top3_occ"].to_numpy() - day_df["poisson_prize_top3_occ"].to_numpy()
        m_rp, lo_rp, hi_rp = circular_block_bootstrap_ci(delta_occ * roi_scale)
        summary["paired_bootstrap_7d_5000"]["eb_top3_minus_poisson_prize_roi_pp"] = {
            "mean": m_rp,
            "ci95_low": lo_rp,
            "ci95_high": hi_rp,
        }
        dev_diff_pp = day_df["dev_eb"].to_numpy() - day_df["dev_poisson_prize"].to_numpy()
        m_dp, lo_dp, hi_dp = circular_block_bootstrap_ci(dev_diff_pp)
        summary["paired_bootstrap_7d_5000"]["eb_minus_poisson_prize_deviance"] = {
            "mean": m_dp,
            "ci95_low": lo_dp,
            "ci95_high": hi_dp,
        }

    if day_df["poisson_count_top3_occ"].notna().all():
        summary["models"]["poisson_count_top3"] = compute_roi_metrics(
            day_df["poisson_count_top3_occ"].to_numpy(), k3, stake, payout
        )

    return day_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired benchmark for Factored EB vs. XSMB baselines.")
    parser.add_argument("--data-csv", type=Path, default=Path("data/processed/xsmb_prizes_2026-11-06.csv"))
    parser.add_argument(
        "--poisson-cache-dir",
        type=Path,
        default=Path("work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("work/reports/factored_eb_benchmark"))
    parser.add_argument("--dev-start", default="2020-01-01")
    parser.add_argument("--dev-end", default="2023-12-31")
    parser.add_argument("--check-start", default="2024-01-01")
    parser.add_argument("--check-end", default="2026-11-05")
    parser.add_argument("--require-poisson-cache", action="store_true")
    args = parser.parse_args()

    df = load_normalized_xsmb(args.data_csv)
    dates, tens, units, counts, tier_slot_indices = extract_slot_digits_and_counts(df)

    # Step 1: Strictly causal hyperparameter selection on development period (2020-2023) by Poisson deviance
    best_cfg, grid_df = select_eb_hyperparameters_causal(
        dates, tens, units, counts, tier_slot_indices, dev_start=args.dev_start, dev_end=args.dev_end
    )

    cache_dir = args.poisson_cache_dir if args.poisson_cache_dir.exists() else None
    dev_days, dev_summary = run_period_benchmark(
        "dev_2020_2023",
        dates, tens, units, counts, tier_slot_indices, best_cfg,
        args.dev_start, args.dev_end, cache_dir, require_poisson_cache=args.require_poisson_cache,
    )
    check_days, check_summary = run_period_benchmark(
        "contaminated_sanity_check_2024_2026-11-05",
        dates, tens, units, counts, tier_slot_indices, best_cfg,
        args.check_start, args.check_end, cache_dir, require_poisson_cache=args.require_poisson_cache,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(args.output_dir / "dev_hyperparameter_deviance_grid.csv", index=False)
    dev_days.to_csv(args.output_dir / "dev_daily.csv", index=False)
    check_days.to_csv(args.output_dir / "sanity_check_daily.csv", index=False)

    report = {
        "selected_frozen_config": best_cfg.__dict__,
        "dev_summary": dev_summary,
        "contaminated_sanity_check_summary": check_summary,
        "validation_warning": (
            "2024-2026-11-05 has already been inspected in earlier repository research. "
            "Do not treat results on this period as prospective confirmation."
        ),
    }
    (args.output_dir / "benchmark_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
