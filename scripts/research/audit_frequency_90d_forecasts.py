"""Audit archived Frequency 90d picks against the 27 actual prize endings.

This is exploratory research, not a prospective forecast validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.factored_eb_model import extract_slot_digits_and_counts
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"
ARCHIVE = ROOT / "work/reports/three_model_5yr_comparison/daily.csv"
OUT = ROOT / "work/reports/frequency_90d_forecast_audit"
WINDOWS = (7, 30, 60, 90, 120, 180, 365)


def block_interval(x: np.ndarray, seed: int = 423, resamples: int = 4000) -> list[float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(x)
    starts = rng.integers(n, size=(resamples, int(np.ceil(n / 7))))
    indices = (starts[:, :, None] + np.arange(7)).reshape(resamples, -1)[:, :n] % n
    return np.quantile(x[indices].mean(axis=1), [0.025, 0.975]).tolist()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prizes = normalize_prizes(pd.read_csv(SOURCE, dtype=str)).reset_index()
    dates, _, _, counts, _ = extract_slot_digits_and_counts(prizes)
    archive = pd.read_csv(ARCHIVE, dtype={"date": str})
    idx = dates.get_indexer(pd.to_datetime(archive.date))
    assert (idx >= 0).all() and len(idx) == len(set(idx))
    assert np.all(counts.sum(axis=1) == 27)
    n = len(idx)
    ranks = np.zeros((n, 100), dtype=np.int16)
    lag_counts = np.zeros((n, 100), dtype=np.int16)
    rolling = {w: np.zeros((n, 100), dtype=np.int16) for w in WINDOWS}
    picks = np.zeros((n, 3), dtype=np.int16)
    actual = counts[idx]
    for i, row in enumerate(idx):
        target = dates[row]
        for w in WINDOWS:
            start = target - pd.Timedelta(days=w)
            rolling[w][i] = counts[(dates >= start) & (dates < target)].sum(axis=0)
        score = rolling[90][i]
        order = np.lexsort((np.arange(100), -score))
        ranks[i, order] = np.arange(1, 101)
        picks[i] = order[:3]
        lag_counts[i] = counts[row - 1] if row > 0 and dates[row - 1] == target - pd.Timedelta(days=1) else 0
    archived_picks = np.array([[int(v) for v in s.split()] for s in archive.freq90_picks])
    assert np.all(np.sort(picks, axis=1) == archived_picks), "Forecast reconstruction differs from archive"
    occ = np.take_along_axis(actual, picks, axis=1)
    assert np.array_equal(occ.sum(axis=1), archive.freq90_occ.to_numpy()), "Outcome differs from archive"

    result = archive[["date", "freq90_picks", "freq90_occ"]].copy()
    result["actual_endings_27"] = [" ".join(f"{int(x):02d}" for x in row) for row in
                                    (prizes.loc[idx, prizes.columns.drop("date")].astype(str).apply(
                                        lambda col: col.str[-2:].astype(int)).to_numpy())]
    result["pick_occurrences"] = [" ".join(f"{x:02d}:{int(y)}" for x, y in zip(p, o)) for p, o in zip(picks, occ)]
    result["missed_winning_endings"] = [" ".join(f"{j:02d}:{int(y)}" for j, y in enumerate(row)
                                          if y and j not in p) for row, p in zip(actual, picks)]
    result["best_winning_rank"] = [int(r[a > 0].min()) for r, a in zip(ranks, actual)]
    result["top3_prior_90d_counts"] = [" ".join(str(int(v)) for v in rolling[90][i, p])
                                       for i, p in enumerate(picks)]
    result.to_csv(OUT / "daily_prize_comparison.csv", index=False)

    years = pd.to_datetime(archive.date).dt.year.to_numpy()
    groups = {"all": np.ones(n, dtype=bool),
              "development_2021_2023": years <= 2023,
              "later_2024_2026": years >= 2024,
              "2025_2026": years >= 2025}
    groups.update({str(year): years == year for year in sorted(set(years))})
    strategy = {}
    for w in WINDOWS:
        orders = np.argsort(-rolling[w], axis=1, kind="stable")[:, :3]
        strategy[f"frequency_{w}d"] = np.take_along_axis(actual, orders, axis=1).sum(axis=1)
    strategy["frequency_90d_excluding_latest_7d"] = np.take_along_axis(
        actual, np.argsort(-(rolling[90] - rolling[7]), axis=1, kind="stable")[:, :3], axis=1).sum(axis=1)
    strategy["fixed_00_01_02"] = actual[:, :3].sum(axis=1)
    summary = []
    base = strategy["frequency_90d"]
    for group, mask in groups.items():
        for name, vals in strategy.items():
            v = vals[mask]
            summary.append({"period": group, "rule": name, "days": int(mask.sum()),
                            "occurrences": int(v.sum()), "hit_days": int((v > 0).sum()),
                            "roi_pct_at_assumed_terms": round(100 * (99 * v.sum() / (81 * len(v)) - 1), 3),
                            "occ_per_day_delta_vs_90d": round(float((v - base[mask]).mean()), 5)})
    pd.DataFrame(summary).to_csv(OUT / "window_comparison.csv", index=False)

    selected = np.zeros(100, dtype=int)
    won = np.zeros(100, dtype=int)
    for p, a in zip(picks, actual):
        selected[p] += 1
        won[p] += a[p]
    ending = pd.DataFrame({"ending": [f"{j:02d}" for j in range(100)], "selected_days": selected,
                           "selected_occurrences": won, "all_draw_occurrences": actual.sum(axis=0)})
    ending["selected_roi_pct"] = np.where(selected, 100 * (99 * won / (27 * np.maximum(selected, 1)) - 1), np.nan)
    ending.to_csv(OUT / "ending_contributions.csv", index=False)

    rank_groups = [(1, 3), (4, 6), (7, 10), (11, 20), (21, 50), (51, 100)]
    rank_rows = []
    for group, mask in groups.items():
        for low, high in rank_groups:
            slot = (ranks[mask] >= low) & (ranks[mask] <= high)
            rank_rows.append({"period": group, "ranks": f"{low}-{high}", "days": int(mask.sum()),
                              "occurrences": int(actual[mask][slot].sum()),
                              "occurrences_per_ending_day": float(actual[mask][slot].mean())})
    pd.DataFrame(rank_rows).to_csv(OUT / "rank_yields.csv", index=False)

    # Shuffle whole draws within each year AND rebuild the 90-day forecasts after
    # every shuffle. Freezing the original picks would leak the shuffled draw into
    # its own forecast because those picks were fitted on earlier observed draws.
    rng = np.random.default_rng(20261123)
    null = np.zeros(1000)
    null_later = np.zeros(1000)
    source_years = dates.year.to_numpy()
    year_rows = [np.flatnonzero(source_years == y) for y in sorted(set(source_years))]
    starts = dates.searchsorted(dates[idx] - pd.Timedelta(days=90))
    for b in range(len(null)):
        shuffled = counts.copy()
        for loc in year_rows:
            shuffled[loc] = counts[loc[rng.permutation(len(loc))]]
        prefix = np.vstack((np.zeros((1, 100), dtype=np.int32),
                            np.cumsum(shuffled, axis=0, dtype=np.int32)))
        simulated_score = prefix[idx] - prefix[starts]
        simulated_pick = np.argsort(-simulated_score, axis=1, kind="stable")[:, :3]
        simulated_occ = np.take_along_axis(shuffled[idx], simulated_pick, axis=1).sum(axis=1)
        null[b] = simulated_occ.mean()
        null_later[b] = simulated_occ[years >= 2024].mean()
    tail = (1 + int(np.sum(null >= base.mean()))) / (len(null) + 1)

    # Simple diagnostics, intended to suggest hypotheses rather than prove any pattern.
    previous_miss = np.r_[False, base[:-1] == 0]
    top3_overlap_previous = np.take_along_axis(lag_counts, picks, axis=1).sum(axis=1)
    diagnostics = {
        "archive_reconstruction": "all picks and occurrence counts match the raw 27-prize draws",
        "days": n, "observed_occ_per_day": float(base.mean()),
        "observed_occ_per_day_block95": block_interval(base),
        "uniform_three_endings_expected_occ_per_day": 0.81,
        "recomputed_within_year_shuffle_mean_occ_per_day": float(null.mean()),
        "recomputed_within_year_shuffle_95_range": np.quantile(null, [0.025, 0.975]).tolist(),
        "recomputed_within_year_shuffle_tail_fraction_ge_observed": tail,
        "later_2024_2026_observed_occ_per_day": float(base[years >= 2024].mean()),
        "later_2024_2026_shuffle_mean_occ_per_day": float(null_later.mean()),
        "later_2024_2026_shuffle_95_range": np.quantile(null_later, [0.025, 0.975]).tolist(),
        "later_2024_2026_shuffle_tail_fraction_ge_observed":
            (1 + int(np.sum(null_later >= base[years >= 2024].mean()))) / (len(null_later) + 1),
        "observed_after_previous_miss": float(base[previous_miss].mean()),
        "observed_after_previous_hit": float(base[~previous_miss].mean()),
        "observed_when_pick_was_in_yesterdays_draw": float(base[top3_overlap_previous > 0].mean()),
        "observed_when_no_pick_was_in_yesterdays_draw": float(base[top3_overlap_previous == 0].mean()),
        "top3_vs_ranks4_6_occ_per_day_delta_block95": block_interval(
            base - np.sum(actual * ((ranks >= 4) & (ranks <= 6)), axis=1)),
        "top3_vs_30d_occ_per_day_delta_later_block95": block_interval(
            (base - strategy["frequency_30d"])[years >= 2024]),
    }
    (OUT / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(json.dumps(diagnostics, indent=2))
    print(pd.DataFrame(summary).query("period in ['all', 'later_2024_2026', '2025_2026']").to_string(index=False))


if __name__ == "__main__":
    main()
