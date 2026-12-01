"""Fixed 90-day XSMB Top-3 ranking with one shrunk 365-day tie-break ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.frequency90_topk_walkforward import rank_before_target
from scripts.research.online_xsmb_top3_ensemble import add_payouts, metrics
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import block_bootstrap_mean_interval
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("frequency90_shrunk_tiebreak_config.json")
OUTPUT = ROOT / "reports/research/frequency90_shrunk_tiebreak_2022_2026"
BASELINE = "frequency_90d"
CANDIDATE = "frequency_90d_shrunk_365d_tiebreak"


def rank_with_tiebreak(dates: pd.DatetimeIndex, counts: np.ndarray,
                       target: pd.Timestamp, config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preserve 90-day count order; use 365-day posterior only inside exact ties."""
    if counts.shape != (len(dates), 100) or not np.all(counts.sum(axis=1) == 27):
        raise ValueError("Expected complete 27-occurrence draws over 100 endings.")
    stop = dates.searchsorted(target, side="left")
    short_start = dates.searchsorted(target - pd.Timedelta(days=config["primary_window_calendar_days"]), side="left")
    long_start = dates.searchsorted(target - pd.Timedelta(days=config["tiebreak_window_calendar_days"]), side="left")
    if not (long_start <= short_start < stop):
        raise ValueError("Insufficient earlier draw history.")
    short_counts = counts[short_start:stop].sum(axis=0, dtype=np.int64)
    long_counts = counts[long_start:stop].sum(axis=0, dtype=np.int64)
    n_long = stop - long_start
    alpha = config["tiebreak_uniform_prior_draw_equivalents"]
    posterior = (long_counts + alpha * (27 / 100)) / (n_long + alpha)
    gap = config["tiebreak_min_posterior_gap_occurrences_per_draw"]
    if alpha <= 0 or gap <= 0 or config["tiebreak_window_calendar_days"] <= config["primary_window_calendar_days"]:
        raise ValueError("Invalid frozen tie-break settings.")
    order = []
    for count in np.unique(short_counts)[::-1]:
        remaining = list(np.flatnonzero(short_counts == count))
        while remaining:
            default = remaining[0]  # ascending ending from flatnonzero
            best = min(remaining, key=lambda number: (-posterior[number], number))
            chosen = best if posterior[best] - posterior[default] >= gap else default
            order.append(chosen)
            remaining.remove(chosen)
    ranked = np.asarray(order, dtype=int)
    if (ranked.shape != (100,) or len(np.unique(ranked)) != 100
            or np.any(np.diff(short_counts[ranked]) > 0)):
        raise AssertionError("Tie-break changed the primary 90-day count order.")
    return ranked, short_counts, posterior


def eligible_dates(frequency: pd.DataFrame, config: dict) -> pd.DatetimeIndex:
    dates = frequency.index
    return pd.DatetimeIndex([date for i, date in enumerate(dates)
                             if config["test_start_year"] <= date.year <= config["test_end_year"]
                             and i > 0 and dates[i - 1] == date - pd.Timedelta(days=1)
                             and date - dates[0] >= pd.Timedelta(days=config["tiebreak_window_calendar_days"])])


def replay(frequency: pd.DataFrame, reference: pd.DataFrame, config: dict) -> pd.DataFrame:
    dates = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    eligible = eligible_dates(frequency, config)
    expected = reference.loc[reference.strategy.eq(BASELINE)].sort_values("date").reset_index(drop=True)
    if (len(expected) != len(eligible) or len(eligible) != 1745
            or not pd.DatetimeIndex(pd.to_datetime(expected.date)).equals(eligible)):
        raise ValueError("Eligible dates differ from the existing frequency benchmark.")
    rows = []
    for index, target in enumerate(eligible):
        baseline = rank_before_target(dates, counts, target, config["primary_window_calendar_days"])
        candidate, short_counts, _ = rank_with_tiebreak(dates, counts, target, config)
        baseline_picks = baseline[:config["top_k"]]
        candidate_picks = candidate[:config["top_k"]]
        actual = frequency.loc[target, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
        baseline_text = " ".join(f"{n:02d}" for n in baseline_picks)
        if (baseline_text != expected.loc[index, "picks"]
                or int(actual[baseline_picks].sum()) != expected.loc[index, "paid_occurrences"]):
            raise ValueError(f"Recomputed benchmark differs on {target:%Y-%m-%d}.")
        boundary_tie = bool(short_counts[baseline[config["top_k"] - 1]] == short_counts[baseline[config["top_k"]]])
        changed_set = set(baseline_picks) != set(candidate_picks)
        changed_order = not np.array_equal(baseline_picks, candidate_picks)
        for name, picks in ((BASELINE, baseline_picks), (CANDIDATE, candidate_picks)):
            rows.append({"date": target.strftime("%Y-%m-%d"), "year": target.year,
                         "strategy": name, "picks": " ".join(f"{n:02d}" for n in picks),
                         "paid_occurrences": int(actual[picks].sum()),
                         "top3_boundary_tie": boundary_tie,
                         "changed_pick_set": changed_set,
                         "changed_order": changed_order})
    return pd.DataFrame(rows)


def summarize(daily: pd.DataFrame, config: dict):
    expected = set(daily.loc[daily.strategy.eq(BASELINE), "date"])
    if set(daily.strategy) != {BASELINE, CANDIDATE}:
        raise ValueError("Missing tie-break arm.")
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
    candidate_daily = daily.loc[daily.strategy.eq(CANDIDATE)]
    paired = pd.DataFrame([{"test_draws": len(delta), "paid_occurrence_delta": int(delta.sum()),
                            "mean_occurrence_delta_per_draw": float(delta.mean()),
                            "block95_low": low, "block95_high": high,
                            "boundary_tie_dates": int(candidate_daily.top3_boundary_tie.sum()),
                            "changed_pick_set_dates": int(candidate_daily.changed_pick_set.sum()),
                            "better_dates": int((delta > 0).sum()), "worse_dates": int((delta < 0).sum()),
                            "gross_gain_occurrences": int(delta[delta > 0].sum()),
                            "gross_loss_occurrences": int(delta[delta < 0].sum()),
                            "net_profit_delta_vnd": int(delta.sum() * config["gross_payout_per_occurrence_vnd"])}])
    diagnostics = daily.loc[daily.strategy.eq(CANDIDATE)].groupby("year", sort=True).agg(
        eligible_draws=("date", "size"), boundary_tie_dates=("top3_boundary_tie", "sum"),
        changed_pick_set_dates=("changed_pick_set", "sum"),
        changed_order_dates=("changed_order", "sum")).reset_index()
    return yearly, overall, paired, diagnostics


def write_report(output: Path, config: dict, yearly: pd.DataFrame, overall: pd.DataFrame,
                 paired: pd.DataFrame, diagnostics: pd.DataFrame, provenance: dict):
    lines = ["# XSMB 90-day frequency tie-break experiment", "", "## Frozen rule", "",
             "The 90-calendar-day paid occurrence count remains the primary ranking. The existing benchmark breaks exact 90-day count ties by ascending ending number. The candidate uses each tied ending's earlier 365-calendar-day occurrence count with a uniform prior equal to 365 draws (0.27 occurrence per ending per draw). Within a tied group, it starts with the lowest remaining ending and promotes the highest posterior-rate ending only when its posterior exceeds that default by at least 0.02 occurrences per draw. It repeats until the tie group is ordered. The evidence gap was fixed before replay. Shrinkage toward the same uniform rate by itself cannot change the ordering of candidates observed for identical durations; the fixed gap is what makes the stronger shrinkage affect decisions. No target-day count enters either ranking.", "",
             "Both rules forecast three endings on the same 1,745 dates through November 5, 2026. Stake is 27,000 VND per ending and gross payout is 99,000 VND per paid occurrence, preserving repeated endings without a separate stake refund. Both payout streams reconcile with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository assumptions, not externally verified betting terms. Success was fixed as strictly more overall paid occurrences, equivalent to higher profit and ROI at equal stake.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Existing benchmark daily SHA-256: `{provenance['reference_daily_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. The recomputed benchmark matches the existing benchmark picks and paid occurrences exactly.", "",
             "## Yearly results", "",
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
    lines += ["", "## Tie opportunities and decisions", "",
              "A boundary tie means the baseline's third and fourth ranked endings have the same 90-day count. A changed pick set is the relevant opportunity for a payout difference; changes only to order preserve the Top-3 stake and paid occurrences.", "",
              "| Year | Eligible dates | Top-3 boundary ties | Changed Top-3 sets | Changed Top-3 order |",
              "|---|---:|---:|---:|---:|"]
    for row in diagnostics.itertuples():
        lines.append(f"| {row.year} | {row.eligible_draws} | {row.boundary_tie_dates} | {row.changed_pick_set_dates} | {row.changed_order_dates} |")
    lines += ["", "## Paired uncertainty and decision", ""]
    contrast = paired.iloc[0]
    lines += [f"Candidate minus baseline: {int(contrast.paid_occurrence_delta):+} paid occurrences and {int(contrast.net_profit_delta_vnd):+,} VND, or {contrast.mean_occurrence_delta_per_draw:+.4f} occurrences per draw. Across {int(contrast.boundary_tie_dates)} boundary-tie dates, the rule changed the Top-3 set on {int(contrast.changed_pick_set_dates)} dates. It gained paid occurrences on {int(contrast.better_dates)} dates ({int(contrast.gross_gain_occurrences):+} occurrences) and lost them on {int(contrast.worse_dates)} dates ({int(contrast.gross_loss_occurrences):+} occurrences). The descriptive 95% circular 14-observed-draw block interval is [{contrast.block95_low:+.4f}, {contrast.block95_high:+.4f}] occurrences per draw. It does not correct for the earlier model searches on these years.", ""]
    success = overall.set_index("strategy").loc[CANDIDATE, "paid_occurrences"] > overall.set_index("strategy").loc[BASELINE, "paid_occurrences"]
    lines += [("The candidate improved under the frozen criterion; a fresh holdout would be needed before changing the benchmark."
               if success else "The candidate did not improve under the frozen criterion. Keep the existing lower-number tie-break and close this model-search line."), "",
              "## Reproduce", "", "From the repository root in PowerShell:", "", "```powershell",
              ".venv/Scripts/python.exe -m unittest tests.test_frequency90_shrunk_tiebreak -v",
              ".venv/Scripts/python.exe -m scripts.research.frequency90_shrunk_tiebreak", "```", "",
              "Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `tie_diagnostics.csv`, and `provenance.json`. Production behavior is unchanged.", ""]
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
                        ("paired", paired), ("tie_diagnostics", diagnostics)):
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
