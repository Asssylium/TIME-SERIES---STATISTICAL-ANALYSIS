"""Research-only change-point gate on top of the fixed XSMB 90-day ranking."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from scripts.research.frequency90_topk_walkforward import rank_before_target
from scripts.research.online_xsmb_top3_ensemble import add_payouts, metrics
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import block_bootstrap_mean_interval
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("frequency90_change_point_config.json")
OUTPUT = ROOT / "reports/research/frequency90_change_point_2022_2026"
BASELINE = "frequency_90d"
CANDIDATE = "frequency_90d_change_point"


def conditional_rate_pvalues(recent_counts: np.ndarray, older_counts: np.ndarray,
                             n_recent: int, n_older: int) -> np.ndarray:
    """Conservative doubled-tail test for two Poisson rates after conditioning on total."""
    recent = np.asarray(recent_counts)
    older = np.asarray(older_counts)
    if (recent.shape != (100,) or older.shape != (100,) or n_recent < 1 or n_older < 1
            or np.any(recent < 0) or np.any(older < 0)
            or not np.issubdtype(recent.dtype, np.integer)
            or not np.issubdtype(older.dtype, np.integer)):
        raise ValueError("Expected nonnegative integer counts for 100 endings and positive exposure.")
    total = recent + older
    exposure = n_recent / (n_recent + n_older)
    lower = binom.cdf(recent, total, exposure)
    upper = binom.sf(recent - 1, total, exposure)
    return np.minimum(1.0, 2 * np.minimum(lower, upper))


def bh_detect(pvalues: np.ndarray, q: float) -> np.ndarray:
    """Fixed Benjamini-Hochberg screening across the 100 endings of one draw."""
    values = np.asarray(pvalues, dtype=float)
    if values.shape != (100,) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any() or not 0 < q < 1:
        raise ValueError("Expected 100 valid p-values and q in (0, 1).")
    ordered = np.argsort(values, kind="stable")
    passes = values[ordered] <= q * np.arange(1, 101) / 100
    selected = np.zeros(100, dtype=bool)
    if passes.any():
        selected[ordered[:np.flatnonzero(passes)[-1] + 1]] = True
    return selected


def score_before_target(dates: pd.DatetimeIndex, counts: np.ndarray,
                        target: pd.Timestamp, config: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Adapt a candidate only when its 30d versus earlier 60d rate shift passes BH."""
    if counts.shape != (len(dates), 100):
        raise ValueError("Expected one complete 100-ending count row per draw.")
    stop = dates.searchsorted(target, side="left")
    recent_start = dates.searchsorted(target - pd.Timedelta(days=config["recent_window_calendar_days"]), side="left")
    old_start = dates.searchsorted(target - pd.Timedelta(days=config["primary_window_calendar_days"]), side="left")
    if config["recent_window_calendar_days"] + config["older_window_calendar_days"] != config["primary_window_calendar_days"]:
        raise ValueError("Recent and older calendar windows must partition the baseline window.")
    if not (old_start < recent_start < stop):
        raise ValueError("Both prior history blocks must contain observed draws.")
    n_recent, n_older = stop - recent_start, recent_start - old_start
    recent = counts[recent_start:stop].sum(axis=0, dtype=np.int64)
    older = counts[old_start:recent_start].sum(axis=0, dtype=np.int64)
    if recent.sum() != 27 * n_recent or older.sum() != 27 * n_older:
        raise ValueError("Prior history lacks repeated paid occurrences.")
    baseline = (recent + older) / (n_recent + n_older)
    recent_rate = recent / n_recent
    eligible = (n_recent >= config["minimum_recent_observed_draws"]
                and n_older >= config["minimum_older_observed_draws"])
    detected = (bh_detect(conditional_rate_pvalues(recent, older, n_recent, n_older),
                          config["detection"]["bh_q"]) if eligible else np.zeros(100, dtype=bool))
    weight = config["adaptation_fraction_of_recent_minus_baseline"]
    if not 0 < weight <= 1:
        raise ValueError("Adaptation fraction must be in (0, 1].")
    scores = baseline.copy()
    scores[detected] += weight * (recent_rate[detected] - baseline[detected])
    if not np.isfinite(scores).all():
        raise ValueError("Invalid change-point scores.")
    diagnostics = {"recent_observed_draws": n_recent, "older_observed_draws": n_older,
                   "detection_eligible": eligible,
                   "detected_endings": int(detected.sum()),
                   "detected_rising_endings": int(np.count_nonzero(detected & (recent_rate > older / n_older))),
                   "detected_falling_endings": int(np.count_nonzero(detected & (recent_rate < older / n_older)))}
    return scores, detected, diagnostics


def replay(frequency: pd.DataFrame, reference: pd.DataFrame, config: dict) -> pd.DataFrame:
    dates = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    if not np.all(counts.sum(axis=1) == 27):
        raise ValueError("Every validated draw must have 27 paid occurrences.")
    expected = reference.loc[reference.strategy.eq(BASELINE)].sort_values("date").reset_index(drop=True)
    targets = pd.DatetimeIndex(pd.to_datetime(expected.date))
    if (len(targets) != 1745 or targets.min() != pd.Timestamp("2022-01-01")
            or targets.max() != pd.Timestamp("2026-11-05") or not targets.is_unique):
        raise ValueError("The frozen benchmark date manifest differs.")
    rows = []
    for i, target in enumerate(targets):
        location = dates.get_indexer([target])[0]
        if (location < 1 or dates[location - 1] != target - pd.Timedelta(days=1)
                or target - dates[0] < pd.Timedelta(days=config["primary_window_calendar_days"])):
            raise ValueError(f"Ineligible target date: {target:%Y-%m-%d}.")
        baseline = rank_before_target(dates, counts, target, config["primary_window_calendar_days"])
        scores, detected, details = score_before_target(dates, counts, target, config)
        proposed = np.argsort(-scores, kind="stable")
        baseline_picks = baseline[:config["top_k"]]
        proposed_picks = proposed[:config["top_k"]]
        actual = counts[location]
        baseline_text = " ".join(f"{n:02d}" for n in baseline_picks)
        if (baseline_text != expected.loc[i, "picks"]
                or int(actual[baseline_picks].sum()) != int(expected.loc[i, "paid_occurrences"])):
            raise ValueError(f"Frequency benchmark mismatch on {target:%Y-%m-%d}.")
        details["changed_pick_set"] = set(baseline_picks) != set(proposed_picks)
        details["detected_in_proposed_top3"] = int(detected[proposed_picks].sum())
        for name, picks in ((BASELINE, baseline_picks), (CANDIDATE, proposed_picks)):
            rows.append({"date": target.strftime("%Y-%m-%d"), "year": target.year,
                         "strategy": name, "picks": " ".join(f"{n:02d}" for n in picks),
                         "paid_occurrences": int(actual[picks].sum()), **details})
    return pd.DataFrame(rows)


def summarize(daily: pd.DataFrame, config: dict):
    expected = set(daily.loc[daily.strategy.eq(BASELINE), "date"])
    if set(daily.strategy) != {BASELINE, CANDIDATE}:
        raise ValueError("Missing change-point arm.")
    for name, group in daily.groupby("strategy"):
        if len(group) != len(expected) or set(group.date) != expected:
            raise ValueError(f"Unequal target dates for {name}.")
    yearly = pd.DataFrame([{"year": int(year), "strategy": name, **metrics(group)}
                           for (year, name), group in daily.groupby(["year", "strategy"], sort=True)])
    overall = pd.DataFrame([{"strategy": name, **metrics(group)} for name, group in daily.groupby("strategy")])
    pivot = daily.pivot(index="date", columns="strategy", values="paid_occurrences")
    delta = (pivot[CANDIDATE] - pivot[BASELINE]).to_numpy(dtype=float)
    spec = config["paired_uncertainty"]
    low, high = block_bootstrap_mean_interval(delta,
        block_length=spec["block_length_observed_draws"], n_resamples=spec["resamples"],
        confidence=spec["confidence"], seed=spec["seed"])
    candidate = daily.loc[daily.strategy.eq(CANDIDATE)]
    paired = pd.DataFrame([{"test_draws": len(delta), "paid_occurrence_delta": int(delta.sum()),
                            "mean_occurrence_delta_per_draw": float(delta.mean()),
                            "block95_low": low, "block95_high": high,
                            "net_profit_delta_vnd": int(delta.sum() * config["gross_payout_per_occurrence_vnd"]),
                            "dates_with_detections": int(candidate.detected_endings.gt(0).sum()),
                            "detected_candidate_dates": int(candidate.detected_endings.sum()),
                            "changed_pick_set_dates": int(candidate.changed_pick_set.sum()),
                            "better_dates": int((delta > 0).sum()), "worse_dates": int((delta < 0).sum()),
                            "gross_gain_occurrences": int(delta[delta > 0].sum()),
                            "gross_loss_occurrences": int(delta[delta < 0].sum())}])
    diagnostics = candidate.groupby("year", sort=True).agg(
        eligible_draws=("date", "size"), detection_eligible_draws=("detection_eligible", "sum"),
        dates_with_detections=("detected_endings", lambda values: int(values.gt(0).sum())),
        detected_candidate_dates=("detected_endings", "sum"),
        changed_pick_set_dates=("changed_pick_set", "sum"),
        detected_in_proposed_top3=("detected_in_proposed_top3", "sum")).reset_index()
    return yearly, overall, paired, diagnostics


def write_report(output: Path, config: dict, yearly: pd.DataFrame, overall: pd.DataFrame,
                 paired: pd.DataFrame, diagnostics: pd.DataFrame, provenance: dict):
    lines = ["# Change-point-aware 90-day XSMB frequency experiment", "", "## Frozen protocol", "",
             "The primary score is each ending's exact repeated paid-occurrence count per observed draw in the preceding 90 calendar days. The fixed detector compares the latest 30 days with the preceding 60 for each ending. Conditional on total occurrences under equal Poisson rates, its 30-day count follows a binomial law with probability proportional to the observed draw exposures. A conservative doubled-tail p-value is screened across the 100 endings using Benjamini-Hochberg q=0.10 separately for each target date. At least 20 recent and 40 older observed draws are required; otherwise no ending is adapted. This is a fixed screening heuristic, not a guaranteed false-discovery-rate bound for dependent endings.", "",
             "Only detected endings change score: baseline rate plus half the difference between recent 30-day rate and baseline rate. Every undetected ending keeps its exact baseline rate. Scores rank descending with ascending-ending ties. Thus the detector gates faster adaptation instead of continuously blending windows. All histories stop before the target draw and preserve repeated occurrences. Settings and the success rule were saved before replay; no test results tuned them.", "",
             "Both strategies make three picks on the same 1,745 dates. Stake is 27,000 VND per ending and gross payout is 99,000 VND per paid occurrence, with no separate stake refund. Both streams reconcile with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository payout assumptions, not externally verified betting terms. Success means strictly more overall paid occurrences, equivalent to higher profit and ROI at equal stake.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Reference daily SHA-256: `{provenance['reference_daily_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. The recomputed frequency benchmark matches the earlier picks and paid counts exactly.", "",
             "## Yearly Top-3 payout", "",
             "| Year | Rule | Paid occurrences | Net VND | ROI | Max drawdown VND |",
             "|---|---|---:|---:|---:|---:|"]
    for year in sorted(yearly.year.unique()):
        for name in (BASELINE, CANDIDATE):
            row = yearly.loc[yearly.year.eq(year) & yearly.strategy.eq(name)].iloc[0]
            lines.append(f"| {year} | {name} | {int(row.paid_occurrences)} | {int(row.net_profit_vnd):+,} | {100*row.roi:+.2f}% | {int(row.max_drawdown_vnd):,} |")
    lines += ["", "## Overall", "",
              "| Rule | Coverage | Paid occurrences | Stake VND | Receipts VND | Net VND | ROI | Max drawdown VND |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in (BASELINE, CANDIDATE):
        row = overall.loc[overall.strategy.eq(name)].iloc[0]
        lines.append(f"| {name} | {int(row.forecast_draws)}/{int(row.eligible_draws)} | {int(row.paid_occurrences)} | {int(row.stake_vnd):,} | {int(row.receipts_vnd):,} | {int(row.net_profit_vnd):+,} | {100*row.roi:+.2f}% | {int(row.max_drawdown_vnd):,} |")
    lines += ["", "## Detection and changed picks", "",
              "| Year | Eligible draws | Draws with enough history | Draws with a detected ending | Detected ending-dates | Changed Top-3 sets | Detected endings in proposed Top-3 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in diagnostics.itertuples():
        lines.append(f"| {row.year} | {row.eligible_draws} | {row.detection_eligible_draws} | {row.dates_with_detections} | {row.detected_candidate_dates} | {row.changed_pick_set_dates} | {row.detected_in_proposed_top3} |")
    comparison = paired.iloc[0]
    lines += ["", "## Paired difference and decision", "",
              f"Candidate minus baseline: {int(comparison.paid_occurrence_delta):+} paid occurrences and {int(comparison.net_profit_delta_vnd):+,} VND, or {comparison.mean_occurrence_delta_per_draw:+.4f} occurrences per draw. The rule found shifts on {int(comparison.dates_with_detections)} dates, changed the Top-3 set on {int(comparison.changed_pick_set_dates)}, gained {int(comparison.gross_gain_occurrences):+} occurrences on {int(comparison.better_dates)} dates and lost {int(comparison.gross_loss_occurrences):+} on {int(comparison.worse_dates)} dates. A descriptive 95% circular 14-observed-draw block interval for the paired difference is [{comparison.block95_low:+.4f}, {comparison.block95_high:+.4f}] occurrences per draw. It does not correct for earlier searches on these same years.", ""]
    improved = overall.set_index("strategy").loc[CANDIDATE, "paid_occurrences"] > overall.set_index("strategy").loc[BASELINE, "paid_occurrences"]
    lines += [("The candidate improved under the frozen criterion; a fresh holdout would be needed before changing the benchmark."
               if improved else "The candidate did not improve under the frozen criterion. Keep plain 90-day frequency as the benchmark."), "",
              "## Reproduce", "", "From the repository root in PowerShell:", "", "```powershell",
              ".venv/Scripts/python.exe -m unittest tests.test_frequency90_change_point -v",
              ".venv/Scripts/python.exe -m scripts.research.frequency90_change_point", "```", "",
              "Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `detection_diagnostics.csv`, and `provenance.json`. Production behavior is unchanged.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    source, reference_path = ROOT / config["source"], ROOT / config["reference_daily"]
    raw = XSMBDataLoader(url=source.resolve().as_uri()).load_data()
    frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    reference = pd.read_csv(reference_path)
    raw_daily = replay(frequency, reference, config)
    daily = add_payouts(raw_daily, frequency, config)
    yearly, overall, paired, diagnostics = summarize(daily, config)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("daily", daily), ("yearly", yearly), ("overall", overall),
                        ("paired", paired), ("detection_diagnostics", diagnostics)):
        frame.to_csv(args.output / f"{name}.csv", index=False)
    provenance = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "reference_daily_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                  "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  "eligible_dates": daily.date.nunique(),
                  "payout_reconciled_with": "src.diagnostics.evaluate_payouts: per_occurrence"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, config, yearly, overall, paired, diagnostics, provenance)
    print(overall.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)
    print(diagnostics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
