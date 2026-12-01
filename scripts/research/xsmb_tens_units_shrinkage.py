"""Exploratory additive tens/units Top-3 score with explicit empirical shrinkage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.online_xsmb_top3_ensemble import add_payouts, metrics
from scripts.research.xsmb_ranker_identity_ablation import pick_concentration
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import block_bootstrap_mean_interval
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("xsmb_tens_units_shrinkage_config.json")
OUTPUT = ROOT / "reports/research/xsmb_tens_units_shrinkage_2022_2026"
STRUCTURED = "tens_units_shrunk"


def score_before_target(dates: pd.DatetimeIndex, counts: np.ndarray,
                        target: pd.Timestamp, config: dict) -> np.ndarray:
    """Hierarchical additive expected occurrences; every input date precedes target."""
    if counts.shape != (len(dates), 100) or not np.all(counts.sum(axis=1) == 27):
        raise ValueError("Expected validated 27-occurrence draw histories.")
    stop = dates.searchsorted(target, side="left")
    group_start = dates.searchsorted(target - pd.Timedelta(days=config["group_history_calendar_days"]), side="left")
    own_start = dates.searchsorted(target - pd.Timedelta(days=config["candidate_history_calendar_days"]), side="left")
    if not (0 <= group_start < stop and 0 <= own_start < stop):
        raise ValueError("Insufficient strictly earlier draw history.")
    group_counts = counts[group_start:stop].sum(axis=0, dtype=np.float64)
    own_counts = counts[own_start:stop].sum(axis=0, dtype=np.float64)
    n_group, n_own = stop - group_start, stop - own_start
    uniform_per_number = 27 / 100
    uniform_per_group = 27 / 10
    alpha_group = config["group_uniform_prior_draw_equivalents"]
    tens = group_counts.reshape(10, 10).sum(axis=1)
    units = group_counts.reshape(10, 10).sum(axis=0)
    tens_per_number = (tens + alpha_group * uniform_per_group) / (n_group + alpha_group) / 10
    units_per_number = (units + alpha_group * uniform_per_group) / (n_group + alpha_group) / 10
    additive_prior = (tens_per_number[:, None] + units_per_number[None, :] - uniform_per_number).ravel()
    if not np.isclose(additive_prior.sum(), 27) or (additive_prior <= 0).any():
        raise ValueError("Invalid additive tens/units prior.")
    alpha_candidate = config["candidate_additive_prior_draw_equivalents"]
    scores = (own_counts + alpha_candidate * additive_prior) / (n_own + alpha_candidate)
    if not np.isclose(scores.sum(), 27):
        raise ValueError("Predicted 100-number counts must sum to 27.")
    return scores


def replay(frequency: pd.DataFrame, reference: pd.DataFrame, config: dict) -> pd.DataFrame:
    dates = pd.DatetimeIndex(pd.to_datetime(reference.date.drop_duplicates().sort_values()))
    observed = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    if (len(dates) != 1745 or dates.min() != pd.Timestamp("2022-01-01")
            or dates.max() != pd.Timestamp("2026-11-05")
            or not dates.isin(observed).all()):
        raise ValueError("Reference date manifest does not match frozen ablation.")
    rows = []
    for target in dates:
        scores = score_before_target(observed, counts, target, config)
        chosen = np.argsort(-scores, kind="stable")[:config["top_k"]]
        actual = frequency.loc[target, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
        rows.append({"date": target.strftime("%Y-%m-%d"), "year": target.year,
                     "strategy": STRUCTURED, "picks": " ".join(f"{n:02d}" for n in chosen),
                     "paid_occurrences": int(actual[chosen].sum())})
    return pd.concat([reference.loc[:, ["date", "year", "strategy", "picks", "paid_occurrences"]],
                      pd.DataFrame(rows)], ignore_index=True)


def summarize(daily: pd.DataFrame, config: dict):
    expected = set(daily.loc[daily.strategy.eq("frequency_90d"), "date"])
    names = {"frequency_90d", "ranker_with_id", "ranker_without_id", STRUCTURED}
    if set(daily.strategy) != names:
        raise ValueError("Missing reference or structured rule.")
    for name, group in daily.groupby("strategy"):
        if len(group) != len(expected) or set(group.date) != expected:
            raise ValueError(f"Unequal eligible dates for {name}.")
    yearly = pd.DataFrame([{"year": int(year), "strategy": name, **metrics(group)}
                           for (year, name), group in daily.groupby(["year", "strategy"], sort=True)])
    overall = pd.DataFrame([{"strategy": name, **metrics(group)} for name, group in daily.groupby("strategy")])
    pivot = daily.pivot(index="date", columns="strategy", values="paid_occurrences")
    spec = config["paired_uncertainty"]
    pairs = []
    for baseline in ("frequency_90d", "ranker_without_id", "ranker_with_id"):
        delta = (pivot[STRUCTURED] - pivot[baseline]).to_numpy(dtype=float)
        low, high = block_bootstrap_mean_interval(delta,
            block_length=spec["block_length_observed_draws"], n_resamples=spec["resamples"],
            confidence=spec["confidence"], seed=spec["seed"])
        pairs.append({"contrast": f"{STRUCTURED}_minus_{baseline}",
                      "paid_occurrence_delta": int(delta.sum()), "mean_occurrence_delta_per_draw": float(delta.mean()),
                      "block95_low": low, "block95_high": high,
                      "net_profit_delta_vnd": int(delta.sum() * config["gross_payout_per_occurrence_vnd"])})
    return yearly, overall, pd.DataFrame(pairs)


def write_report(output: Path, config: dict, yearly: pd.DataFrame, overall: pd.DataFrame,
                 paired: pd.DataFrame, concentration: pd.DataFrame, provenance: dict):
    names = ("frequency_90d", "ranker_with_id", "ranker_without_id", STRUCTURED)
    lines = ["# Exploratory shrunk tens/units XSMB Top-3 model", "",
             "This follow-on was triggered because the frozen explicit-ID ablation improved the direct ranker overall. Its rule and shrinkage strengths were written to the configuration before this replay. It is a separate structured model, with no LightGBM training or custom ranker objective.", "",
             "## Fixed rule", "",
             "For each target, use only earlier draws. Aggregate paid occurrences by tens and units group over the preceding 365 calendar days. Shrink each ten-ending group toward 2.7 occurrences per draw with 365 uniform prior-draw equivalents. A candidate's additive prior is its shrunken tens rate per ending plus its shrunken units rate per ending minus the uniform 0.27 occurrence rate. Shrink its own preceding 90-day occurrence rate toward that prior using 90 prior-draw equivalents. Rank the resulting expected occurrences with ascending-ending ties and select three. All 27 repeated paid occurrences are preserved. Strengths were not tuned to these test dates.", "",
             "All rules use the same 1,745 dates and assumed payout: 27,000 VND stake per selected ending, 99,000 VND gross per paid occurrence, no separate stake refund. Results reconcile with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository assumptions, not externally verified betting terms.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Reference daily SHA-256: `{provenance['reference_daily_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`.", "",
             "## Yearly Top-3 payout", "",
             "| Year | Rule | Paid occurrences | Net VND | ROI | Max drawdown VND | Unique Top-3 sets | Modal set share |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for year in sorted(yearly.year.unique()):
        for name in names:
            row = yearly.loc[yearly.year.eq(year) & yearly.strategy.eq(name)].iloc[0]
            c = concentration.loc[concentration.year.astype(str).eq(str(year)) & concentration.strategy.eq(name)].iloc[0]
            lines.append(f"| {year} | {name} | {int(row.paid_occurrences)} | {int(row.net_profit_vnd):+,} | {100*row.roi:+.2f}% | {int(row.max_drawdown_vnd):,} | {int(c.unique_top3_sets)} | {100*c.modal_share:.1f}% |")
    lines += ["", "## Overall", "",
              "| Rule | Coverage | Paid occurrences | Net VND | ROI | Max drawdown VND | Unique Top-3 sets | Modal set share |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        row = overall.loc[overall.strategy.eq(name)].iloc[0]
        c = concentration.loc[concentration.year.astype(str).eq("overall") & concentration.strategy.eq(name)].iloc[0]
        lines.append(f"| {name} | {int(row.forecast_draws)}/{int(row.eligible_draws)} | {int(row.paid_occurrences):,} | {int(row.net_profit_vnd):+,} | {100*row.roi:+.2f}% | {int(row.max_drawdown_vnd):,} | {int(c.unique_top3_sets)} | {100*c.modal_share:.1f}% |")
    lines += ["", "## Paired contrasts", "",
              "Descriptive 95% circular 14-observed-draw block intervals use same-date paid-occurrence differences; they do not correct for the conditional follow-on or previous research on these dates.", "",
              "| Contrast | Paid occurrence difference | Mean difference/draw | 95% block interval | Net VND difference |",
              "|---|---:|---:|---:|---:|"]
    for row in paired.itertuples():
        lines.append(f"| {row.contrast} | {row.paid_occurrence_delta:+} | {row.mean_occurrence_delta_per_draw:+.4f} | [{row.block95_low:+.4f}, {row.block95_high:+.4f}] | {row.net_profit_delta_vnd:+,} |")
    structured = overall.set_index("strategy").loc[STRUCTURED]
    baseline = overall.set_index("strategy").loc["frequency_90d"]
    decision = ("The structured rule exceeded the frequency benchmark on realized Top-3 payout, but this conditional result needs a fresh holdout before any model change."
                if structured.paid_occurrences > baseline.paid_occurrences else
                "The structured rule did not exceed daily 90-day frequency on realized Top-3 payout. Keep frequency as the benchmark; do not promote this exploratory rule.")
    lines += ["", "## Decision", "", decision, "", "## Reproduce", "",
              "Run the ID-ablation replay first, then from the repository root in PowerShell:", "", "```powershell",
              ".venv/Scripts/python.exe -m unittest tests.test_xsmb_tens_units_shrinkage -v",
              ".venv/Scripts/python.exe -m scripts.research.xsmb_tens_units_shrinkage", "```", "",
              "Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `concentration.csv`, `provenance.json`. Production behavior is unchanged.", ""]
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
    yearly, overall, paired = summarize(daily, config)
    concentration = pick_concentration(daily)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("daily", daily), ("yearly", yearly), ("overall", overall),
                        ("paired", paired), ("concentration", concentration)):
        frame.to_csv(args.output / f"{name}.csv", index=False)
    provenance = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "reference_daily_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                  "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  "eligible_dates": reference.date.nunique()}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, config, yearly, overall, paired, concentration, provenance)
    print(overall.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
