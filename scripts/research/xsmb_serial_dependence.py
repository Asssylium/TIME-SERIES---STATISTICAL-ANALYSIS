"""Frozen split-period XSMB ending-count autocorrelation shuffle test."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.frequency90_topk_walkforward import rank_before_target
from scripts.research.online_xsmb_top3_ensemble import add_payouts, metrics
from scripts.research.xsmb_nonmonotone_scores import paired_dates
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import normalize_prizes

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("xsmb_serial_dependence_config.json")
OUTPUT = ROOT / "reports/research/xsmb_serial_dependence_2022_2026"
LAGS = (1, 7, 14, 30, 60, 90)


def average_autocorrelations(counts: np.ndarray, years: np.ndarray,
                             lags: tuple[int, ...] = LAGS) -> np.ndarray:
    """Mean of 100 within-year-centered Pearson serial correlations at each lag."""
    if counts.ndim != 2 or counts.shape[1] != 100 or len(years) != len(counts):
        raise ValueError("Expected aligned observed-draw counts for 100 endings.")
    numer = np.zeros((len(lags), 100), dtype=float)
    left_sq = np.zeros_like(numer)
    right_sq = np.zeros_like(numer)
    left_sum = np.zeros_like(numer)
    right_sum = np.zeros_like(numer)
    pair_count = np.zeros(len(lags), dtype=int)
    for year in np.unique(years):
        segment = counts[years == year].astype(float)
        centered = segment - segment.mean(axis=0, keepdims=True)
        for i, lag in enumerate(lags):
            if len(segment) <= lag:
                continue
            left, right = centered[:-lag], centered[lag:]
            numer[i] += np.einsum("ij,ij->j", left, right)
            left_sq[i] += np.einsum("ij,ij->j", left, left)
            right_sq[i] += np.einsum("ij,ij->j", right, right)
            left_sum[i] += left.sum(axis=0)
            right_sum[i] += right.sum(axis=0)
            pair_count[i] += len(left)
    if (pair_count == 0).any():
        raise ValueError("No same-year lag pairs for at least one lag.")
    numer -= left_sum * right_sum / pair_count[:, None]
    left_sq -= left_sum**2 / pair_count[:, None]
    right_sq -= right_sum**2 / pair_count[:, None]
    denominator = np.sqrt(left_sq * right_sq)
    if (denominator == 0).any():
        raise ValueError("An ending has no variation in a lag's paired draws.")
    return (numer / denominator).mean(axis=1)


def shuffle_statistics(counts: np.ndarray, years: np.ndarray, n: int,
                       seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Recreate the prior whole-draw year permutations, with split statistics."""
    positions_by_year = [np.flatnonzero(years == year) for year in np.unique(years)]
    earlier = years < 2022
    later = years >= 2022
    rng = np.random.default_rng(seed)
    pre, post = np.empty((n, len(LAGS))), np.empty((n, len(LAGS)))
    for i in range(n):
        shuffled = counts.copy()
        for positions in positions_by_year:
            shuffled[positions] = counts[rng.permutation(positions)]
        if not np.all(shuffled.sum(axis=1) == 27):
            raise AssertionError("Whole-draw counts changed under date shuffle.")
        pre[i] = average_autocorrelations(shuffled[earlier], years[earlier])
        post[i] = average_autocorrelations(shuffled[later], years[later])
        if (i + 1) % 100 == 0:
            print(f"Completed {i + 1}/{n} whole-draw shuffles", flush=True)
    return pre, post


def tail_table(observed: np.ndarray, shuffled: np.ndarray,
               period: str) -> pd.DataFrame:
    if observed.shape != (len(LAGS),) or shuffled.shape[1] != len(LAGS):
        raise ValueError("Lag statistics must match the frozen six lags.")
    observed_all = np.r_[observed, observed.sum()]
    null_all = np.column_stack((shuffled, shuffled.sum(axis=1)))
    mean = null_all.mean(axis=0)
    extreme = (np.abs(null_all - mean) >= np.abs(observed_all - mean)).sum(axis=0)
    return pd.DataFrame({"period": period, "lag_observed_draws": list(LAGS) + ["sum"],
                         "observed_average_autocorrelation": observed_all,
                         "null_mean": mean, "null_standard_deviation": null_all.std(axis=0),
                         "null_at_least_as_extreme": extreme,
                         "permutations": len(shuffled),
                         "add_one_two_sided_tail_probability": (1 + extreme) / (len(shuffled) + 1)})


def conditional_payout(frequency: pd.DataFrame, reference: pd.DataFrame,
                       pre_pattern: np.ndarray, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    weights = pre_pattern / np.abs(pre_pattern).sum()
    if not np.isfinite(weights).all():
        raise ValueError("Pre-2022 lag pattern cannot define weights.")
    targets = paired_dates(frequency, reference, config)
    expected = reference.loc[reference.strategy.eq("frequency_90d")].sort_values("date").reset_index(drop=True)
    dates = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    rows = []
    for i, target in enumerate(targets):
        pos = dates.get_loc(target)
        if pos < max(LAGS):
            raise ValueError("Insufficient prior draws for the frozen lag score.")
        baseline = rank_before_target(dates, counts, target, 90)[:3]
        if (" ".join(f"{n:02d}" for n in baseline) != expected.loc[i, "picks"]
                or int(counts[pos, baseline].sum()) != int(expected.loc[i, "paid_occurrences"])):
            raise ValueError("Fixed 90-day benchmark does not match retained daily results.")
        scores = np.einsum("i,ij->j", weights, counts[pos - np.asarray(LAGS)])
        alternative = np.argsort(-scores, kind="stable")[:3]
        for name, picks in (("frequency_90d", baseline), ("pre2022_lag_weighted", alternative)):
            rows.append({"date": target.strftime("%Y-%m-%d"), "year": target.year,
                         "strategy": name, "picks": " ".join(f"{n:02d}" for n in picks),
                         "paid_occurrences": int(counts[pos, picks].sum()),
                         "changed_top3_set": set(picks) != set(baseline)})
    payout_config = {"top_k": 3, "stake_per_number_vnd": config["stake_per_ending_vnd"],
                     "gross_payout_per_occurrence_vnd": config["gross_per_occurrence_vnd"]}
    daily = add_payouts(pd.DataFrame(rows), frequency, payout_config)
    yearly = pd.DataFrame([{"year": int(year), "strategy": name, **metrics(group),
                            "changed_top3_sets": int(group.changed_top3_set.sum())}
                           for (year, name), group in daily.groupby(["year", "strategy"])])
    overall = pd.DataFrame([{"strategy": name, **metrics(group),
                             "changed_top3_sets": int(group.changed_top3_set.sum())}
                            for name, group in daily.groupby("strategy")])
    return daily, yearly, overall, weights


def report(config: dict, statistics: pd.DataFrame, pre_pattern: np.ndarray,
           later_passed: bool, yearly: pd.DataFrame | None,
           overall: pd.DataFrame | None, weights: np.ndarray | None,
           provenance: dict) -> str:
    later = statistics.loc[statistics.period.eq("2022-2026")]
    earlier = statistics.loc[statistics.period.eq("pre-2022")]
    lines = ["# XSMB ending-count serial-dependence test", "", "## Frozen protocol", "",
             "The lag unit is an observed draw. Each ending's count is centered by its calendar-year mean; lag pairs stay within that year. For each lag, the statistic is the average of 100 Pearson correlations. The six-lag sum is the only prespecified continuation gate. The split was frozen before calculation: pre-2022 draws estimate the lag pattern; 2022–2026 draws are tested against 500 whole-draw within-year shuffles. The shuffles use the same seed and draw-preserving permutation sequence as the earlier window diagnostic. Two-sided add-one tails use absolute deviation from each shuffle distribution's mean. Individual lag tails are descriptive, and no score is added unless the later sum tail is at most 0.05.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. Pre-2022 observed draws: {provenance['pre2022_draws']}; later observed draws: {provenance['later_draws']}. The payout comparator, if needed, uses the existing 1,745 eligible dates and the unchanged 27,000 VND stake per ending / 99,000 VND gross per paid occurrence.", "",
             "## Pre-2022 lag pattern", "", "| Lag (observed draws) | Observed mean correlation | Shuffle mean | Two-sided add-one tail |",
             "|---:|---:|---:|---:|"]
    for row in earlier.itertuples():
        lines.append(f"| {row.lag_observed_draws} | {row.observed_average_autocorrelation:+.6f} | {row.null_mean:+.6f} | {row.add_one_two_sided_tail_probability:.4f} |")
    lines += ["", "## Later-period test: 2022–2026", "", "| Lag (observed draws) | Observed mean correlation | Shuffle mean | Two-sided add-one tail |",
              "|---:|---:|---:|---:|"]
    for row in later.itertuples():
        lines.append(f"| {row.lag_observed_draws} | {row.observed_average_autocorrelation:+.6f} | {row.null_mean:+.6f} | {row.add_one_two_sided_tail_probability:.4f} |")
    gate = later.loc[later.lag_observed_draws.eq("sum")].iloc[0]
    lines += ["", "## Decision", "",
              f"The prespecified six-lag sum has a later-period add-one tail probability of {gate.add_one_two_sided_tail_probability:.4f}. " +
              ("It clears the 0.05 gate, so the pre-2022 lag pattern defines one frozen lag-weighted Top-3 comparison below." if later_passed else
               "It does not clear the 0.05 gate. Stop pooled-count work; no lag-weighted Top-3 score or payout comparison was run."), ""]
    if later_passed:
        assert yearly is not None and overall is not None and weights is not None
        lines += ["## Conditional Top-3 payout", "", "Weights derive only from the pre-2022 observed lag correlations minus their pre-2022 shuffle means, normalized to absolute weights summing to one. They were applied without refitting on later results. Both arms use identical eligible dates and the repository per-occurrence payout.", "",
                  "| Lag | Weight |", "|---:|---:|"]
        for lag, weight in zip(LAGS, weights):
            lines.append(f"| {lag} | {weight:+.6f} |")
        lines += ["", "| Year | Rule | Paid occurrences | Net VND | ROI | Max drawdown VND | Changed Top-3 sets |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in yearly.itertuples():
            lines.append(f"| {row.year} | {row.strategy} | {row.paid_occurrences} | {row.net_profit_vnd:+,} | {100*row.roi:+.2f}% | {row.max_drawdown_vnd:,} | {row.changed_top3_sets}/{row.eligible_draws} |")
        lines += ["", "| Overall rule | Paid occurrences | Net VND | ROI | Max drawdown VND | Changed Top-3 sets |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in overall.itertuples():
            lines.append(f"| {row.strategy} | {row.paid_occurrences} | {row.net_profit_vnd:+,} | {100*row.roi:+.2f}% | {row.max_drawdown_vnd:,} | {row.changed_top3_sets}/{row.eligible_draws} |")
        lines.append("")
    lines += ["## Reproduce", "", "From the repository root in PowerShell:", "", "```powershell",
              ".venv/Scripts/python.exe -m unittest tests.test_xsmb_serial_dependence -v",
              ".venv/Scripts/python.exe -m scripts.research.xsmb_serial_dependence", "```", "",
              "The per-permutation lag statistics and summary are retained beside this report. Production behavior is unchanged.", ""]
    return "\n".join(lines)


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if tuple(config["lags"]) != LAGS or config["permutations"] != 500 or config["seed"] != 10637:
        raise ValueError("Frozen lag and permutation settings changed.")
    source = ROOT / config["source"]
    raw = XSMBDataLoader(url=source.resolve().as_uri()).load_data()
    prizes = normalize_prizes(raw)
    frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(prizes.reset_index())
    dates = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int16)
    years = dates.year.to_numpy()
    if not np.all(counts.sum(axis=1) == 27) or dates.max() != pd.Timestamp("2026-11-05"):
        raise ValueError("The source must have 27 prizes through 5 November 2026.")
    early, later = years < 2022, years >= 2022
    pre_observed = average_autocorrelations(counts[early], years[early])
    later_observed = average_autocorrelations(counts[later], years[later])
    pre_null, later_null = shuffle_statistics(counts, years, config["permutations"], config["seed"])
    statistics = pd.concat([tail_table(pre_observed, pre_null, "pre-2022"),
                            tail_table(later_observed, later_null, "2022-2026")], ignore_index=True)
    gate = statistics.loc[statistics.period.eq("2022-2026") & statistics.lag_observed_draws.eq("sum")].iloc[0]
    passed = bool(gate.add_one_two_sided_tail_probability <= .05)
    daily = yearly = overall = weights = None
    if passed:
        reference = pd.read_csv(ROOT / config["reference_daily"])
        daily, yearly, overall, weights = conditional_payout(
            frequency, reference, pre_observed - pre_null.mean(axis=0), config)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    statistics.to_csv(OUTPUT / "lag_statistics.csv", index=False)
    pd.DataFrame({"permutation": np.repeat(np.arange(1, 501), len(LAGS)),
                  "lag_observed_draws": list(LAGS) * 500,
                  "pre2022_mean_autocorrelation": pre_null.ravel(),
                  "later_mean_autocorrelation": later_null.ravel()}).to_csv(OUTPUT / "null_lags.csv", index=False)
    if passed:
        daily.to_csv(OUTPUT / "daily.csv", index=False)
        yearly.to_csv(OUTPUT / "yearly.csv", index=False)
        overall.to_csv(OUTPUT / "overall.csv", index=False)
    provenance = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                  "pre2022_draws": int(early.sum()), "later_draws": int(later.sum()),
                  "later_sum_tail_probability": float(gate.add_one_two_sided_tail_probability),
                  "gate_passed": passed}
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "report.md").write_text(report(config, statistics, pre_observed, passed,
                                                yearly, overall, weights, provenance), encoding="utf-8")
    print(statistics.to_string(index=False), flush=True)
    print(json.dumps(provenance, indent=2), flush=True)
    if passed:
        print(overall.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
