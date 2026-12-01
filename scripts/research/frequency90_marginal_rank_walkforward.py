"""Causal yearly marginal-rank purchase rule for fixed frequency 90d."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.frequency90_topk_walkforward import build_daily as build_topk_daily
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import evaluate_payouts
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("frequency90_marginal_rank_config.json")
OUTPUT = ROOT / "reports/research/frequency90_marginal_rank_walkforward_2022_2026"


def rank_outcomes(topk: pd.DataFrame) -> pd.DataFrame:
    """Convert nested Top-K replay into one realized count per rank and date."""
    data = topk.sort_values(["date", "k"]).copy()
    data["rank"] = data.k
    data["number"] = data.picks.str.split().str[-1]
    data["rank_occurrences"] = data.groupby("date").paid_occurrences.diff().fillna(data.paid_occurrences).astype(int)
    if (data.rank_occurrences < 0).any() or data.groupby("date").size().nunique() != 1:
        raise ValueError("Top-K results are not complete nested prefixes.")
    for date, group in data.groupby("date"):
        if len(set(group.number)) != len(group) or group.picks.iloc[-1].split() != group.number.tolist():
            raise ValueError(f"Non-nested or repeated picks on {date}.")
    return data[["date", "year", "rank", "number", "rank_occurrences"]].reset_index(drop=True)


def block_lower_bounds(prior: pd.DataFrame, config: dict) -> dict[int, float]:
    spec = config["uncertainty"]
    ranks = config["candidate_ranks"]
    matrix = prior.pivot(index="date", columns="rank", values="rank_occurrences")[ranks]
    values = matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Missing prior rank outcome.")
    n = len(values)
    block = min(n, spec["block_length_draws"])
    rng = np.random.default_rng(spec["seed"])
    starts = rng.integers(0, n, size=(spec["resamples"], (n + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)) % n
    indices = indices.reshape(spec["resamples"], -1)[:, :n]
    means = values[indices].mean(axis=1)
    lower = np.quantile(means, spec["one_sided_familywise_alpha"] / len(ranks), axis=0)
    return dict(zip(ranks, lower.tolist()))


def choose_ranks(outcomes: pd.DataFrame, year: int, config: dict) -> tuple[dict, list[dict]]:
    prior = outcomes.loc[outcomes.year.between(year - config["lookback_years"], year - 1)]
    n = prior.date.nunique()
    if not prior.empty and prior.date.max() >= f"{year}-01-01":
        raise ValueError("Target-year outcome entered annual selection.")
    threshold = config["stake_per_number_vnd"] / config["gross_payout_per_occurrence_vnd"]
    if n < config["minimum_prior_draws"] or prior.groupby("date").size().ne(len(config["candidate_ranks"])).any():
        return ({"year": year, "selected_ranks": "", "pick_count": 0,
                 "prior_draws": n, "reason": "insufficient_prior_draws"}, [])
    bounds = block_lower_bounds(prior, config)
    prior_means = prior.groupby("rank").rank_occurrences.mean()
    chosen = [rank for rank in config["candidate_ranks"] if bounds[rank] > threshold]
    decision = {"year": year, "selected_ranks": " ".join(map(str, chosen)),
                "pick_count": len(chosen), "prior_draws": n,
                "prior_start": prior.date.min(), "prior_end": prior.date.max(),
                "reason": "lower_bound_above_break_even" if chosen else "no_rank_lower_bound_above_break_even"}
    detail = [{"year": year, "rank": rank, "prior_draws": n,
               "prior_mean_occurrences_per_draw": prior_means.loc[rank],
               "adjusted_lower_bound": bounds[rank], "break_even": threshold,
               "selected": rank in chosen} for rank in config["candidate_ranks"]]
    return decision, detail


def daily_rule(outcomes: pd.DataFrame, choices: pd.DataFrame, config: dict) -> pd.DataFrame:
    rows = []
    for year in range(config["test_start_year"], config["test_end_year"] + 1):
        chosen_text = choices.loc[choices.year.eq(year), "selected_ranks"].iloc[0]
        chosen = {int(rank) for rank in chosen_text.split()} if chosen_text else set()
        for date, group in outcomes.loc[outcomes.year.eq(year)].groupby("date", sort=True):
            picked = group.loc[group["rank"].isin(chosen)]
            paid = int(picked.rank_occurrences.sum())
            stake = len(picked) * config["stake_per_number_vnd"]
            receipts = paid * config["gross_payout_per_occurrence_vnd"]
            rows.append({"date": date, "year": year, "rule": "marginal_rank_gate",
                         "ranks": chosen_text, "picks": " ".join(picked.number),
                         "pick_count": len(picked), "paid_occurrences": paid,
                         "stake_vnd": stake, "receipts_vnd": receipts,
                         "net_profit_vnd": receipts - stake})
    return pd.DataFrame(rows)


def top3_rule(topk: pd.DataFrame, config: dict) -> pd.DataFrame:
    subset = topk.loc[topk.k.eq(3) & topk.year.between(config["test_start_year"], config["test_end_year"])].copy()
    subset["rule"] = "fixed_top3"
    subset["ranks"] = "1 2 3"
    subset["pick_count"] = 3
    return subset[["date", "year", "rule", "ranks", "picks", "pick_count",
                   "paid_occurrences", "stake_vnd", "receipts_vnd", "net_profit_vnd"]]


def verify_payouts(daily: pd.DataFrame, frequency: pd.DataFrame, config: dict) -> None:
    for rule, group in daily.groupby("rule"):
        group = group.sort_values("date")
        actual = frequency.loc[pd.to_datetime(group.date), NUMBER_COLUMNS].to_numpy(dtype=np.int64)
        selected = np.zeros(actual.shape, dtype=bool)
        for i, picks in enumerate(group.picks):
            if picks:
                selected[i, [int(number) for number in picks.split()]] = True
        payout = evaluate_payouts(actual, selected, payout_mode="per_occurrence",
                                 stake=config["stake_per_number_vnd"],
                                 gross_payout=config["gross_payout_per_occurrence_vnd"]).per_day
        if (not np.array_equal(payout.selections, group.pick_count)
                or not np.array_equal(payout.paid_occurrences, group.paid_occurrences)
                or not np.array_equal(payout.profit, group.net_profit_vnd)):
            raise ValueError(f"Payout mismatch: {rule}.")


def metrics(daily: pd.DataFrame) -> dict:
    frame = daily.sort_values("date")
    profits = frame.net_profit_vnd.to_numpy(dtype=np.int64)
    cumulative = np.r_[0, np.cumsum(profits)]
    stake = int(frame.stake_vnd.sum())
    return {"eligible_draws": len(frame), "forecast_draws": int(frame.pick_count.gt(0).sum()),
            "coverage": float(frame.pick_count.gt(0).mean()),
            "total_picks": int(frame.pick_count.sum()),
            "paid_occurrences": int(frame.paid_occurrences.sum()),
            "stake_vnd": stake, "receipts_vnd": int(frame.receipts_vnd.sum()),
            "net_profit_vnd": int(profits.sum()),
            "roi": float(profits.sum() / stake) if stake else float("nan"),
            "max_drawdown_vnd": int((np.maximum.accumulate(cumulative) - cumulative).max())}


def summarize(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    yearly = pd.DataFrame([{"year": int(year), "rule": rule, **metrics(group)}
                           for (year, rule), group in daily.groupby(["year", "rule"], sort=True)])
    overall = pd.DataFrame([{"rule": rule, **metrics(group)}
                            for rule, group in daily.groupby("rule", sort=True)])
    return yearly, overall


def write_report(output: Path, config: dict, choices: pd.DataFrame,
                 bounds: pd.DataFrame, yearly: pd.DataFrame, overall: pd.DataFrame,
                 provenance: dict) -> None:
    def pct(value: float) -> str:
        return "undefined (no stake)" if pd.isna(value) else f"{100 * value:+.2f}%"

    lines = ["# Fixed frequency 90d: marginal-rank gate", "",
             "## Frozen decision rule", "",
             "The 90-calendar-day occurrence-frequency ranking is fixed. For each target, use only earlier draws and break score ties by ascending ending. At each January 1, the preceding two calendar years of out-of-sample daily rank outcomes determine which ranks 1–10 to buy. Rank sets may have gaps: rank 7 can be bought while rank 4 is skipped. Each annual set stays fixed through that entire test year; no target-year outcome enters its choice. At least 500 prior common dates are required, otherwise the rule buys no picks.", "",
             "For each rank, circular moving blocks of 14 observed draw dates are resampled 4,000 times, preserving all ten rank outcomes together. The one-sided lower quantile is 0.05/10 per rank (Bonferroni across ten decisions). Buy a rank only if its lower bound strictly exceeds 27,000/99,000 = 0.272727 paid occurrences per draw. If none qualify, the rule makes no forecast. These settings were frozen in `scripts/research/frequency90_marginal_rank_config.json` before evaluation.", "",
             "The assumed stake is 27,000 VND per chosen ending per draw; every matching prize occurrence pays 99,000 VND gross, including repeats, with no separate stake refund. These are repository assumptions, not externally verified payout terms. Every cash flow is reconciled with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. Common test dates: {provenance['test_dates']:,}, 2022–November 5, 2026. Fixed Top-3 and the rank gate have identical eligible dates.", "",
             "## Annual rank decisions", "",
             "| Year | Prior draws | Ranks bought | Gate coverage | Gate paid occurrences | Gate net VND | Gate ROI | Gate drawdown VND | Top-3 net VND | Top-3 ROI | Top-3 drawdown VND |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for choice in choices.itertuples():
        group = yearly.loc[yearly.year.eq(choice.year)].set_index("rule")
        gate, fixed = group.loc["marginal_rank_gate"], group.loc["fixed_top3"]
        ranks = choice.selected_ranks or "none"
        lines.append(f"| {choice.year} | {choice.prior_draws} | {ranks} | {int(gate.forecast_draws)}/{int(gate.eligible_draws)} | {int(gate.paid_occurrences)} | {int(gate.net_profit_vnd):+,} | {pct(gate.roi)} | {int(gate.max_drawdown_vnd):,} | {int(fixed.net_profit_vnd):+,} | {pct(fixed.roi)} | {int(fixed.max_drawdown_vnd):,} |")
    lines += ["", "## Overall", "",
              "| Rule | Coverage | Picks | Paid occurrences | Net VND | ROI | Max drawdown VND |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in overall.itertuples():
        lines.append(f"| {row.rule} | {row.forecast_draws}/{row.eligible_draws} | {row.total_picks:,} | {row.paid_occurrences:,} | {row.net_profit_vnd:+,} | {pct(row.roi)} | {row.max_drawdown_vnd:,} |")
    lines += ["", "## Prior-data evidence by rank", "",
              "Each row below describes the estimate available at the *start* of the named test year. The threshold is 0.272727 paid occurrences per draw. The lower bound, rather than the mean, controls purchase.", "",
              "| Test year | Rank | Prior mean | Adjusted lower bound | Bought? |",
              "|---|---:|---:|---:|---|"]
    for row in bounds.itertuples():
        lines.append(f"| {row.year} | {row.rank} | {row.prior_mean_occurrences_per_draw:.3f} | {row.adjusted_lower_bound:.3f} | {'yes' if row.selected else 'no'} |")
    gate = overall.loc[overall.rule.eq("marginal_rank_gate")].iloc[0]
    fixed = overall.loc[overall.rule.eq("fixed_top3")].iloc[0]
    max_prior_bound = bounds.adjusted_lower_bound.max()
    late = bounds.loc[bounds["rank"].ge(7)]
    late_means_above = int(late.prior_mean_occurrences_per_draw.gt(late.break_even).sum())
    lines += ["", f"The rank gate changes historical net profit by {int(gate.net_profit_vnd - fixed.net_profit_vnd):+,} VND versus fixed Top-3; its ROI is {pct(gate.roi)} versus {pct(fixed.roi)}. The largest adjusted prior lower bound across all years and ranks was {max_prior_bound:.3f}, below 0.273. For ranks 7–10, {late_means_above} of {len(late)} prior means exceeded break-even, but none of their adjusted lower bounds did. Thus the late-rank pattern did not pass this predeclared decision rule. Failure to clear a lower bound is not proof that a rank has negative expected value. Overlapping years have been examined in prior research, so this remains retrospective and needs prospective paper testing before any real-world claim.", "",
              "## Reproduce", "", "From the repository root in PowerShell:", "",
              "```powershell", ".venv/Scripts/python.exe -m unittest tests.test_frequency90_marginal_rank_walkforward -v", ".venv/Scripts/python.exe -m scripts.research.frequency90_marginal_rank_walkforward", "```", "",
              "Outputs: `daily_rank_outcomes.csv`, `annual_selection.csv`, `annual_rank_bounds.csv`, `daily_comparison.csv`, `yearly.csv`, `overall.csv`, and `provenance.json`. No production behavior was changed.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    source = ROOT / config["source"]
    raw = XSMBDataLoader(url=source.resolve().as_uri()).load_data()
    frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    topk_config = {**config, "candidate_k": config["candidate_ranks"]}
    topk = build_topk_daily(frequency, topk_config)
    outcomes = rank_outcomes(topk)
    outcome_date_indices = frequency.index.get_indexer(pd.to_datetime(outcomes.date))
    actual_counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    if (outcome_date_indices < 0).any() or not np.array_equal(
            actual_counts[outcome_date_indices, outcomes.number.astype(int).to_numpy()],
            outcomes.rank_occurrences.to_numpy()):
        raise ValueError("Marginal rank occurrences do not match validated prize counts.")
    decisions, detail = zip(*(choose_ranks(outcomes, year, config)
                              for year in range(config["test_start_year"], config["test_end_year"] + 1)))
    choices, bounds = pd.DataFrame(decisions), pd.DataFrame([row for year_rows in detail for row in year_rows])
    gate, fixed = daily_rule(outcomes, choices, config), top3_rule(topk, config)
    daily = pd.concat([gate, fixed], ignore_index=True).sort_values(["date", "rule"])
    if gate.date.tolist() != fixed.date.tolist():
        raise ValueError("Gate and Top-3 test dates differ.")
    verify_payouts(daily, frequency, config)
    yearly, overall = summarize(daily)
    args.output.mkdir(parents=True, exist_ok=True)
    outcomes.to_csv(args.output / "daily_rank_outcomes.csv", index=False)
    choices.to_csv(args.output / "annual_selection.csv", index=False)
    bounds.to_csv(args.output / "annual_rank_bounds.csv", index=False)
    daily.to_csv(args.output / "daily_comparison.csv", index=False)
    yearly.to_csv(args.output / "yearly.csv", index=False)
    overall.to_csv(args.output / "overall.csv", index=False)
    provenance = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  "history_dates": outcomes.date.nunique(), "test_dates": gate.date.nunique(),
                  "payout_reconciled_with": "src.diagnostics.evaluate_payouts: per_occurrence"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, config, choices, bounds, yearly, overall, provenance)
    print(choices[["year", "selected_ranks", "pick_count", "prior_draws"]].to_string(index=False))
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
