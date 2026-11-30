"""5-Year Walk-Forward Comparison: Poisson Prize 90d vs Plain Frequency 90d vs Factored EB.

Period: 2021-11-05 to 2026-11-05 (5 years up to latest available data).
All three models evaluated on identical paired target dates.
Strictly causal: each model only sees data before the target draw date.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
from src.prize_features import normalize_prizes

TOP_K = 3
STAKE_PER_PICK = 27_000
GROSS_PAYOUT = 99_000

START_5YR = "2021-11-05"
END_5YR = "2026-11-05"
DEV_START = "2020-01-01"
DEV_END = "2023-12-31"

DATA_CSV = REPO_ROOT / "data" / "processed" / "xsmb_prizes_2026-11-06.csv"
CACHE_DIR = REPO_ROOT / "work" / "reports" / "poisson_model_comparison_2020_2026_daily_refit" / "cache"
OUTPUT_DIR = REPO_ROOT / "work" / "reports" / "three_model_5yr_comparison"


def circular_block_bootstrap_ci(
    diff_series: np.ndarray,
    block_size: int = 7,
    n_resamples: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    x = np.asarray(diff_series, dtype=np.float64)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, size=(n_resamples, n_blocks))
    offsets = np.arange(block_size)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_resamples, -1)[:, :n] % n
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def compute_roi_metrics(occurrences: np.ndarray, n_days: int) -> Dict:
    total_occ = int(occurrences.sum())
    total_cost = n_days * TOP_K * STAKE_PER_PICK
    gross_receipts = total_occ * GROSS_PAYOUT
    net_profit = gross_receipts - total_cost
    roi = net_profit / total_cost
    hit_days = int(np.sum(occurrences > 0))
    max_miss_streak = 0
    cur_miss = 0
    for occ in occurrences:
        if occ == 0:
            cur_miss += 1
            max_miss_streak = max(max_miss_streak, cur_miss)
        else:
            cur_miss = 0
    return {
        "n_days": n_days,
        "hit_days": hit_days,
        "hit_rate": hit_days / n_days if n_days > 0 else 0.0,
        "total_occurrences": total_occ,
        "occ_per_day": total_occ / n_days if n_days > 0 else 0.0,
        "total_cost_vnd": total_cost,
        "gross_receipts_vnd": gross_receipts,
        "net_profit_vnd": net_profit,
        "roi_pct": 100.0 * roi,
        "max_miss_streak": max_miss_streak,
    }


def plain_frequency_scores(
    dates: pd.DatetimeIndex,
    counts: np.ndarray,
    target_date: pd.Timestamp,
    window_days: int,
) -> np.ndarray:
    origin_ts = pd.Timestamp(target_date).normalize() - pd.Timedelta(days=1)
    start_ts = origin_ts - pd.Timedelta(days=window_days - 1)
    mask = (dates >= start_ts) & (dates <= origin_ts)
    raw = counts[mask].sum(axis=0).astype(np.float64)
    total = raw.sum()
    if total <= 0:
        return np.full(NUM_ENDINGS, UNIFORM_ENDING_MEAN, dtype=np.float64)
    return raw * (SLOTS_PER_DRAW / total)


def load_cached_poisson_prize(cache_dir: Path, date_str: str) -> Optional[np.ndarray]:
    npz_path = cache_dir / f"{date_str}.npz"
    if not npz_path.exists():
        return None
    with np.load(npz_path) as data:
        return np.asarray(data["prize"], dtype=np.float64) if "prize" in data else None


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {DATA_CSV}")
    raw = pd.read_csv(DATA_CSV, dtype=str)
    df = normalize_prizes(raw).reset_index()
    dates, tens, units, counts, tier_slot_indices = extract_slot_digits_and_counts(df)
    print(f"Dataset: {len(dates)} draws from {dates.min().date()} to {dates.max().date()}")

    # -- Step 1: Select Factored EB hyperparameters on dev period 2020-2023 --
    print(f"\nSelecting Factored EB hyperparameters on dev period {DEV_START} → {DEV_END}...")
    best_cfg, grid_df = select_eb_hyperparameters_causal(
        dates, tens, units, counts, tier_slot_indices,
        dev_start=DEV_START, dev_end=DEV_END,
    )
    print(f"Best config: window={best_cfg.window_calendar_days}d, alpha={best_cfg.alpha}, grouping={best_cfg.grouping}")
    grid_df.to_csv(OUTPUT_DIR / "hyperparameter_grid.csv", index=False)

    # -- Step 2: Run walk-forward evaluation on 5-year window --
    print(f"\nEvaluating on 5-year window {START_5YR} → {END_5YR}...")
    eval_idx = eligible_target_indices(dates, start_date=START_5YR, end_date=END_5YR,
                                        min_history_draws=best_cfg.min_history_draws)
    print(f"Eligible target dates: {len(eval_idx)}")

    predictor = FactoredEBPredictor(best_cfg)
    records = []
    n_missing_cache = 0

    for step, idx in enumerate(eval_idx):
        d_ts = dates[idx]
        d_str = str(d_ts.date())
        y = counts[idx]  # actual outcomes for this draw

        # Factored EB
        eb_res = predictor.predict_for_origin(dates, tens, units, tier_slot_indices, d_ts)
        eb_top3 = eb_res.top3_indices
        eb_occ = int(y[eb_top3].sum())

        # Plain Frequency 90d
        f90 = plain_frequency_scores(dates, counts, d_ts, 90)
        f90_top3 = rank_top_k_ascending_tiebreak(f90, k=3)
        f90_occ = int(y[f90_top3].sum())

        # Poisson Prize 90d (from cache)
        prize_scores = load_cached_poisson_prize(CACHE_DIR, d_str)
        if prize_scores is not None:
            p_top3 = rank_top_k_ascending_tiebreak(prize_scores, k=3)
            p_occ = int(y[p_top3].sum())
        else:
            p_top3 = None
            p_occ = np.nan
            n_missing_cache += 1

        # Top-3 string representations
        eb_picks_str = " ".join(f"{n:02d}" for n in sorted(eb_top3))
        f90_picks_str = " ".join(f"{n:02d}" for n in sorted(f90_top3))
        p_picks_str = " ".join(f"{n:02d}" for n in sorted(p_top3)) if p_top3 else ""

        records.append({
            "date": d_str,
            "eb_occ": eb_occ,
            "freq90_occ": f90_occ,
            "poisson_prize_occ": p_occ,
            "eb_picks": eb_picks_str,
            "freq90_picks": f90_picks_str,
            "poisson_prize_picks": p_picks_str,
            "eb_uniformity_pvalue": eb_res.uniformity_pvalue,
            "eb_gate_passed": int(eb_res.uniformity_gate_passed),
        })

        if (step + 1) % 200 == 0:
            print(f"  Processed {step + 1}/{len(eval_idx)} dates...")

    print(f"Cache misses for Poisson Prize: {n_missing_cache}")
    day_df = pd.DataFrame(records)
    day_df.to_csv(OUTPUT_DIR / "daily.csv", index=False)

    # -- Step 3: Filter to days where all 3 models have data --
    full_mask = day_df["poisson_prize_occ"].notna()
    paired = day_df[full_mask].copy()
    n_paired = len(paired)
    print(f"\nPaired days (all 3 models): {n_paired}")

    eb_occ = paired["eb_occ"].to_numpy(dtype=float)
    f90_occ = paired["freq90_occ"].to_numpy(dtype=float)
    p_occ = paired["poisson_prize_occ"].to_numpy(dtype=float)

    # -- Step 4: Overall summary --
    models = [
        ("Poisson Prize 90d", p_occ),
        ("Frequency 90d", f90_occ),
        ("Factored EB", eb_occ),
    ]

    print("\n" + "=" * 70)
    print(f"{'5-YEAR COMPARISON':^70}")
    print(f"{'Period: ' + START_5YR + ' to ' + END_5YR + ' (' + str(n_paired) + ' paired draws)':^70}")
    print("=" * 70)
    print(f"\n{'Model':<20} {'Days':>6} {'Hits':>6} {'Hit%':>7} {'Occ':>6} {'Occ/d':>7} {'P&L (VND)':>14} {'ROI%':>8} {'MaxMiss':>8}")
    print("-" * 90)

    summary_rows = []
    for name, occ in models:
        m = compute_roi_metrics(occ, n_paired)
        print(f"{name:<20} {m['n_days']:>6} {m['hit_days']:>6} {m['hit_rate']:>7.2%} "
              f"{m['total_occurrences']:>6} {m['occ_per_day']:>7.4f} "
              f"{m['net_profit_vnd']:>+14,} {m['roi_pct']:>+8.2f}% {m['max_miss_streak']:>8}")
        summary_rows.append({"model": name, **m})

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "summary.csv", index=False)

    # -- Step 5: Paired bootstrap confidence intervals --
    print("\n--- Paired Bootstrap CIs (7-day block, 5000 resamples) ---")
    roi_scale = 100.0 * GROSS_PAYOUT / (TOP_K * STAKE_PER_PICK)

    pairs = [
        ("EB − Freq90", eb_occ - f90_occ),
        ("EB − PoissonPrize90d", eb_occ - p_occ),
        ("Freq90 − PoissonPrize90d", f90_occ - p_occ),
    ]
    ci_rows = []
    for label, delta in pairs:
        m_occ, lo_occ, hi_occ = circular_block_bootstrap_ci(delta, seed=7001)
        m_roi, lo_roi, hi_roi = circular_block_bootstrap_ci(delta * roi_scale, seed=7002)
        total_occ_delta = int(delta.sum())
        print(f"\n  {label}:")
        print(f"    Occ/day delta: {m_occ:+.4f}  95% CI [{lo_occ:+.4f}, {hi_occ:+.4f}]")
        print(f"    ROI pp delta:  {m_roi:+.3f}  95% CI [{lo_roi:+.3f}, {hi_roi:+.3f}]")
        print(f"    Total occ delta: {total_occ_delta:+d}")
        ci_rows.append({
            "comparison": label,
            "total_occ_delta": total_occ_delta,
            "occ_per_day_delta_mean": m_occ,
            "occ_per_day_ci95_low": lo_occ,
            "occ_per_day_ci95_high": hi_occ,
            "roi_pp_delta_mean": m_roi,
            "roi_pp_ci95_low": lo_roi,
            "roi_pp_ci95_high": hi_roi,
        })
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(OUTPUT_DIR / "paired_bootstrap.csv", index=False)

    # -- Step 6: Year-by-year breakdown --
    print("\n--- Year-by-Year Breakdown ---")
    paired["year"] = pd.to_datetime(paired["date"]).dt.year
    yearly_rows = []
    print(f"\n{'Year':<6} {'Model':<22} {'Days':>5} {'Hits':>5} {'Hit%':>7} {'Occ':>5} {'Occ/d':>7} {'P&L (VND)':>13} {'ROI%':>8}")
    print("-" * 80)
    for year, grp in paired.groupby("year", sort=True):
        n = len(grp)
        for name, col in [("Poisson Prize 90d", "poisson_prize_occ"),
                           ("Frequency 90d", "freq90_occ"),
                           ("Factored EB", "eb_occ")]:
            occ = grp[col].to_numpy(dtype=float)
            m = compute_roi_metrics(occ, n)
            print(f"{year:<6} {name:<22} {m['n_days']:>5} {m['hit_days']:>5} {m['hit_rate']:>7.2%} "
                  f"{m['total_occurrences']:>5} {m['occ_per_day']:>7.4f} "
                  f"{m['net_profit_vnd']:>+13,} {m['roi_pct']:>+8.2f}%")
            yearly_rows.append({"year": year, "model": name, **m})
        print()
    yearly_df = pd.DataFrame(yearly_rows)
    yearly_df.to_csv(OUTPUT_DIR / "yearly.csv", index=False)

    # -- Step 7: Sub-period breakdown --
    print("\n--- Sub-period Breakdown (2yr bands) ---")
    periods = [("2021-11-05", "2022-12-31"), ("2023-01-01", "2024-12-31"), ("2025-01-01", "2026-11-05")]
    period_rows = []
    for ps, pe in periods:
        grp = paired[(paired["date"] >= ps) & (paired["date"] <= pe)]
        if grp.empty:
            continue
        n = len(grp)
        print(f"\n  Period {ps} → {pe} ({n} days):")
        for name, col in [("Poisson Prize 90d", "poisson_prize_occ"),
                           ("Frequency 90d", "freq90_occ"),
                           ("Factored EB", "eb_occ")]:
            occ = grp[col].to_numpy(dtype=float)
            m = compute_roi_metrics(occ, n)
            print(f"    {name:<22}  hit={m['hit_rate']:.2%}  occ/d={m['occ_per_day']:.4f}  ROI={m['roi_pct']:+.2f}%  P&L={m['net_profit_vnd']:+,}")
            period_rows.append({"period": f"{ps}_{pe}", "model": name, **m})
    period_df = pd.DataFrame(period_rows)
    period_df.to_csv(OUTPUT_DIR / "periods.csv", index=False)

    # -- Save JSON summary --
    report = {
        "period": f"{START_5YR} to {END_5YR}",
        "paired_days": n_paired,
        "eb_config": best_cfg.__dict__,
        "models_overall": {r["model"]: {k: v for k, v in r.items() if k != "model"} for r in summary_rows},
        "paired_bootstrap": ci_rows,
    }
    (OUTPUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n\nAll outputs saved to: {OUTPUT_DIR}")
    print("Files: daily.csv, summary.csv, yearly.csv, periods.csv, paired_bootstrap.csv, report.json")


if __name__ == "__main__":
    main()
