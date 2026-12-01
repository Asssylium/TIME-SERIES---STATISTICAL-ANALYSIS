"""Yearly walk-forward choice of K=1..10 for a fixed XSMB frequency ranking."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import evaluate_payouts
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("frequency90_topk_config.json")
OUTPUT = ROOT / "reports/research/frequency90_topk_walkforward_2022_2026"


def rank_before_target(dates: pd.DatetimeIndex, counts: np.ndarray,
                       target: pd.Timestamp, window_days: int) -> np.ndarray:
    """Rank 00..99 by earlier calendar-window occurrence counts; stable ties."""
    stop = dates.searchsorted(target, side="left")
    start = dates.searchsorted(target - pd.Timedelta(days=window_days), side="left")
    if stop == start:
        raise ValueError("No earlier draws inside ranking window.")
    return np.argsort(-counts[start:stop].sum(axis=0, dtype=np.int64), kind="stable")


def build_daily(frequency: pd.DataFrame, config: dict) -> pd.DataFrame:
    dates = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    ks = config["candidate_k"]
    if ks != list(range(1, 11)) or not np.all(counts.sum(axis=1) == 27):
        raise ValueError("Expected K=1..10 and exactly 27 prizes per draw.")
    rows = []
    for i, target in enumerate(dates):
        if (target.year < config["decision_history_start_year"]
                or target.year > config["test_end_year"]
                or target - dates[0] < pd.Timedelta(days=config["ranking_window_calendar_days"])
                or i == 0 or dates[i - 1] != target - pd.Timedelta(days=1)):
            continue
        order = rank_before_target(dates, counts, target, config["ranking_window_calendar_days"])
        picked_counts = counts[i, order[:max(ks)]]
        cumulative_paid = np.cumsum(picked_counts)
        cumulative_repeats = np.cumsum(np.maximum(picked_counts - 1, 0))
        for k in ks:
            paid = int(cumulative_paid[k - 1])
            cost = k * config["stake_per_number_vnd"]
            receipts = paid * config["gross_payout_per_occurrence_vnd"]
            rows.append({"date": target.strftime("%Y-%m-%d"), "year": target.year, "k": k,
                         "picks": " ".join(f"{number:02d}" for number in order[:k]),
                         "paid_occurrences": paid, "repeat_occurrences": int(cumulative_repeats[k - 1]),
                         "hit": int(paid > 0), "stake_vnd": cost,
                         "receipts_vnd": receipts, "net_profit_vnd": receipts - cost})
    daily = pd.DataFrame(rows).sort_values(["date", "k"]).reset_index(drop=True)
    if daily.empty or daily.groupby("date").k.nunique().ne(len(ks)).any():
        raise ValueError("Candidate K values do not share eligible dates.")
    return daily


def choose_k(daily: pd.DataFrame, year: int, config: dict) -> dict:
    prior = daily.loc[daily.year.between(year - config["lookback_years"], year - 1)]
    n = prior.date.nunique()
    if not prior.empty and prior.date.max() >= f"{year}-01-01":
        raise ValueError("Target-year outcomes entered annual selection.")
    if n < config["minimum_prior_draws"] or prior.k.nunique() != len(config["candidate_k"]):
        return {"year": year, "chosen_k": config["fallback_k_if_history_insufficient"],
                "prior_draws": n, "reason": "insufficient_prior_draws"}
    mean_profit = prior.groupby("k").net_profit_vnd.mean()
    best = min(config["candidate_k"], key=lambda k: (-mean_profit.loc[k], k))
    return {"year": year, "chosen_k": best, "prior_draws": n,
            "prior_start": prior.date.min(), "prior_end": prior.date.max(),
            "prior_mean_profit_per_draw_vnd": float(mean_profit.loc[best]),
            "reason": "highest_prior_net_profit_per_draw"}


def metrics(frame: pd.DataFrame, label: str, eligible_draws: int) -> dict:
    frame = frame.sort_values("date")
    profits = frame.net_profit_vnd.to_numpy(dtype=np.int64)
    cumulative = np.r_[0, np.cumsum(profits)]
    drawdown = np.maximum.accumulate(cumulative) - cumulative
    run = longest = 0
    for is_loss in profits < 0:
        run = run + 1 if is_loss else 0
        longest = max(longest, run)
    stake = int(frame.stake_vnd.sum())
    return {"rule": label, "eligible_draws": eligible_draws, "forecast_draws": len(frame),
            "coverage": len(frame) / eligible_draws if eligible_draws else 0,
            "total_picks": int(frame.k.sum()), "paid_occurrences": int(frame.paid_occurrences.sum()),
            "repeat_occurrences": int(frame.repeat_occurrences.sum()), "hit_days": int(frame.hit.sum()),
            "stake_vnd": stake, "receipts_vnd": int(frame.receipts_vnd.sum()),
            "net_profit_vnd": int(profits.sum()),
            "roi": float(profits.sum() / stake) if stake else None,
            "longest_losing_streak_draws": longest, "max_drawdown_vnd": int(drawdown.max())}


def evaluate(daily: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    years = range(config["test_start_year"], config["test_end_year"] + 1)
    choices = pd.DataFrame([choose_k(daily, year, config) for year in years])
    test = daily.loc[daily.year.isin(years)].copy()
    yearly, selected = [], []
    for year in years:
        group = test.loc[test.year.eq(year)]
        eligible = group.date.nunique()
        for k in config["candidate_k"]:
            yearly.append({"year": year, **metrics(group.loc[group.k.eq(k)], f"fixed_k{k}", eligible)})
        chosen_k = int(choices.loc[choices.year.eq(year), "chosen_k"].iloc[0])
        chosen = group.loc[group.k.eq(chosen_k)]
        selected.append(chosen)
        yearly.append({"year": year, **metrics(chosen, "annual_choice", eligible)})
    selected_daily = pd.concat(selected, ignore_index=True)
    eligible = test.date.nunique()
    overall = [metrics(test.loc[test.k.eq(k)], f"fixed_k{k}", eligible)
               for k in config["candidate_k"]]
    overall.append(metrics(selected_daily, "annual_choice", eligible))
    return choices, pd.DataFrame(yearly), pd.DataFrame(overall), selected_daily


def marginal_ranks(daily: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Describe each added rank's realized payout on the same test draws."""
    test = daily.loc[daily.year.between(config["test_start_year"], config["test_end_year"])]
    paid = test.pivot(index="date", columns="k", values="paid_occurrences")
    increments = paid.diff(axis=1)
    increments[1] = paid[1]
    rows = []
    for k in config["candidate_k"]:
        occurrences = int(increments[k].sum())
        stake = len(paid) * config["stake_per_number_vnd"]
        profit = occurrences * config["gross_payout_per_occurrence_vnd"] - stake
        rows.append({"rank_added": k, "draws": len(paid), "paid_occurrences": occurrences,
                     "occurrences_per_draw": occurrences / len(paid),
                     "break_even_occurrences_per_draw": config["stake_per_number_vnd"] / config["gross_payout_per_occurrence_vnd"],
                     "marginal_net_profit_vnd": profit, "marginal_roi": profit / stake})
    return pd.DataFrame(rows)


def verify_payouts(daily: pd.DataFrame, frequency: pd.DataFrame, config: dict) -> None:
    dates = pd.to_datetime(daily.date.drop_duplicates())
    actual = frequency.loc[dates, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    for k in config["candidate_k"]:
        group = daily.loc[daily.k.eq(k)]
        if not np.array_equal(group.date.to_numpy(), dates.dt.strftime("%Y-%m-%d").to_numpy()):
            raise ValueError("Candidate date mismatch.")
        selected = np.zeros(actual.shape, dtype=bool)
        for i, picks in enumerate(group.picks):
            selected[i, [int(number) for number in picks.split()]] = True
        payout = evaluate_payouts(actual, selected, payout_mode="per_occurrence",
                                 stake=config["stake_per_number_vnd"],
                                 gross_payout=config["gross_payout_per_occurrence_vnd"]).per_day
        if (not np.array_equal(payout.paid_occurrences, group.paid_occurrences)
                or not np.array_equal(payout.profit, group.net_profit_vnd)):
            raise ValueError(f"Payout mismatch for K={k}.")


def write_report(output: Path, config: dict, choices: pd.DataFrame,
                 yearly: pd.DataFrame, overall: pd.DataFrame,
                 marginal: pd.DataFrame, provenance: dict) -> None:
    def pct(value: float) -> str:
        return f"{100 * value:+.2f}%"

    lines = ["# Fixed frequency 90d: payout-aware Top-K walk-forward", "",
             "## Protocol", "",
             "The K candidates and annual decision rule were frozen in `scripts/research/frequency90_topk_config.json` before the replay. The only ranking is 90-calendar-day occurrence frequency of endings 00–99. Target-date counts are excluded; score ties favor lower-numbered endings. Every K uses a prefix of the same daily ranking and the same eligible target dates. A target requires an observed previous calendar-day draw and at least 90 calendar days since source start.", "",
             "On January 1 of each test year, choose K=1…10 with the highest mean net profit per common eligible draw in the previous two calendar years of out-of-sample rankings. Exact ties favor smaller K. At least 500 prior draws are required; otherwise fall back to K=3. Freeze K through the test year. No current-year result affects its choice. Fixed K=3 is the paired benchmark. The test period is 2022–November 5, 2026, with 2020–2021 available for initial selection.", "",
             "The repository's assumed stake is 27,000 VND per selected ending per draw; each matching prize occurrence, including a repeated ending, pays 99,000 VND gross, with no separate stake refund. For K picks, break-even is more than `K × 27,000 / 99,000` paid occurrences per draw (equality yields zero profit). These terms are not externally verified. Every daily result is reconciled with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. Eligible decision-history dates: {provenance['all_eligible_draws']:,}; test dates: {provenance['test_eligible_draws']:,}.", "",
             "## Annual choices", "",
             "| Test year | Prior draws | Chosen K | Prior profit VND/draw | Annual profit VND | Annual ROI | Annual drawdown VND | Top-3 profit VND | Top-3 ROI | Top-3 drawdown VND |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for choice in choices.itertuples():
        rows = yearly.loc[yearly.year.eq(choice.year)].set_index("rule")
        dynamic, fixed = rows.loc["annual_choice"], rows.loc["fixed_k3"]
        lines.append(f"| {choice.year} | {choice.prior_draws} | {choice.chosen_k} | {choice.prior_mean_profit_per_draw_vnd:+,.0f} | {dynamic.net_profit_vnd:+,} | {pct(dynamic.roi)} | {dynamic.max_drawdown_vnd:,} | {fixed.net_profit_vnd:+,} | {pct(fixed.roi)} | {fixed.max_drawdown_vnd:,} |")
    lines += ["", "## Overall K sweep and risk", "",
              "All rules cover every eligible test draw. Losing streak counts consecutive forecast draws with negative daily profit; drawdown starts from zero capital and follows cumulative net profit.", "",
              "| Rule | Picks | Paid occurrences | Net profit VND | ROI | Coverage | Longest losing streak | Max drawdown VND |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in overall.itertuples():
        lines.append(f"| {row.rule} | {row.total_picks:,} | {row.paid_occurrences:,} | {row.net_profit_vnd:+,} | {pct(row.roi)} | {row.forecast_draws:,}/{row.eligible_draws:,} | {row.longest_losing_streak_draws} | {row.max_drawdown_vnd:,} |")
    lines += ["", "## Marginal payoff of each added pick", "",
              "This descriptive decomposition holds the rank order fixed. A rank adds 27,000 VND stake per draw and needs more than 0.272727 occurrences per draw to add positive profit.", "",
              "| Rank added | Occurrences per draw | Marginal net VND | Marginal ROI |",
              "|---:|---:|---:|---:|"]
    for row in marginal.itertuples():
        lines.append(f"| {row.rank_added} | {row.occurrences_per_draw:.3f} | {row.marginal_net_profit_vnd:+,} | {pct(row.marginal_roi)} |")
    dynamic = overall.loc[overall.rule.eq("annual_choice")].iloc[0]
    fixed = overall.loc[overall.rule.eq("fixed_k3")].iloc[0]
    hindsight = overall.loc[overall.net_profit_vnd.idxmax()]
    lines += ["", f"The annual K choice changes total profit by {dynamic.net_profit_vnd - fixed.net_profit_vnd:+,} VND versus fixed Top-3 on identical dates; its ROI is {pct(dynamic.roi)} versus {pct(fixed.roi)}. Fixed {hindsight.rule} had the largest realized net profit ({hindsight.net_profit_vnd:+,} VND) across this historical sweep, but its ROI was {pct(hindsight.roi)} and its maximum drawdown was {hindsight.max_drawdown_vnd:,} VND. It was identified using the test years and is not a valid prospective choice. Marginal ranks 4–6 lost money in aggregate while ranks 7–10 gained; this nonmonotonic pattern cautions against treating the apparent K=10 edge as a stable rank-quality curve. Selecting among ten cutoffs from prior years does not remove historical selection bias, and these years have been inspected in earlier research. A prospective paper trial would be needed to establish a repeatable advantage.", "",
              "## Reproduce", "", "From the repository root in PowerShell:", "",
              "```powershell", ".venv/Scripts/python.exe -m unittest tests.test_frequency90_topk_walkforward -v", ".venv/Scripts/python.exe -m scripts.research.frequency90_topk_walkforward", "```", "",
              "The script writes `daily_candidates.csv`, `annual_selection.csv`, `yearly.csv`, `overall.csv`, `marginal_ranks.csv`, and `provenance.json`. `yearly.csv` includes profit, ROI, coverage, paid occurrences, losing streak, and drawdown for each K and the annual rule. No production behavior was changed.", ""]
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
    daily = build_daily(frequency, config)
    verify_payouts(daily, frequency, config)
    choices, yearly, overall, _ = evaluate(daily, config)
    marginal = marginal_ranks(daily, config)
    args.output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output / "daily_candidates.csv", index=False)
    choices.to_csv(args.output / "annual_selection.csv", index=False)
    yearly.to_csv(args.output / "yearly.csv", index=False)
    overall.to_csv(args.output / "overall.csv", index=False)
    marginal.to_csv(args.output / "marginal_ranks.csv", index=False)
    provenance = {"config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "all_eligible_draws": daily.date.nunique(),
                  "test_eligible_draws": daily.loc[daily.year.ge(config["test_start_year"])].date.nunique(),
                  "first_date": daily.date.min(), "last_date": daily.date.max(),
                  "payout_reconciled_with": "src.diagnostics.evaluate_payouts: per_occurrence"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, config, choices, yearly, overall, marginal, provenance)
    print(choices[["year", "chosen_k", "prior_draws", "prior_mean_profit_per_draw_vnd"]].to_string(index=False))
    print(overall[["rule", "net_profit_vnd", "roi", "max_drawdown_vnd"]].to_string(index=False))


if __name__ == "__main__":
    main()
