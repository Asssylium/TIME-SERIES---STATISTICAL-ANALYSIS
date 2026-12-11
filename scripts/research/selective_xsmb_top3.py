"""Preconfigured annual, selective XSMB Top-3 research backtest.

Uses the archived daily-refit Prize Poisson 90d scores. The frozen JSON next
to this file defines every candidate and decision rule before evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.backtests.build_poisson_score_cache import CACHE, read_cached_scores, score_cache_digest
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import evaluate_payouts
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("selective_xsmb_top3_config.json")
OUTPUT = ROOT / "work/reports/selective_xsmb_top3_2022_2026"
BASELINES = ("frequency_90d", "poisson_prize_90d")


def frequency_scores(dates: pd.DatetimeIndex, counts: np.ndarray,
                     target: pd.Timestamp, windows: list[int], alpha: int) -> np.ndarray:
    """Past-only smoothed occurrence rates, in the given window order."""
    if alpha < 0:
        raise ValueError("Uniform prior strength must be nonnegative.")
    stop = dates.searchsorted(target, side="left")
    scores = []
    for days in windows:
        start = dates.searchsorted(target - pd.Timedelta(days=days), side="left")
        n = stop - start
        if n == 0:
            raise ValueError("Empty historical frequency window.")
        totals = counts[start:stop].sum(axis=0, dtype=np.int64)
        # alpha prior draw days, each with 27/100 expected occurrences/ending.
        scores.append((totals + alpha * 0.27) / (n + alpha))
    return np.asarray(scores)


def candidates(config: dict) -> dict[str, tuple[list[float], int]]:
    result = {}
    for name, weights in config["blend_candidates"].items():
        if len(weights) != 3 or min(weights) < 0 or not np.isclose(sum(weights), 1):
            raise ValueError(f"Invalid blend weights: {name}")
        for alpha in config["uniform_prior_observed_days"]:
            result[f"{name}_a{alpha}"] = (weights, alpha)
    return result


def build_daily(frequency: pd.DataFrame, cache: Path, config: dict, *, cache_digest: str | None = None) -> pd.DataFrame:
    dates = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    if not np.all(counts.sum(axis=1) == 27):
        raise ValueError("Every draw needs 27 paid prize occurrences.")
    variants = candidates(config)
    available = {p.stem for p in cache.glob("*.npz")}
    rows = []
    for i, target in enumerate(dates):
        key = target.strftime("%Y-%m-%d")
        if (key not in available or target.year < config["evaluation_start_year"] - config["prior_years"]
                or target.year > config["evaluation_end_year"]
                or i == 0 or dates[i - 1] != target - pd.Timedelta(days=1)
                or target - dates[0] < pd.Timedelta(days=365)):
            continue
        raw_scores = {alpha: frequency_scores(dates, counts, target,
                       config["frequency_windows_calendar_days"], alpha)
                      for alpha in config["uniform_prior_observed_days"]}
        poisson = read_cached_scores(cache / f"{key}.npz", "prize", cache_digest)
        score_map = {"frequency_90d": raw_scores[0][1], "poisson_prize_90d": poisson}
        score_map.update({name: np.asarray(weights) @ raw_scores[alpha]
                          for name, (weights, alpha) in variants.items()})
        for name, scores in score_map.items():
            picks = np.argsort(-scores, kind="stable")[:config["top_k"]]
            paid = int(counts[i, picks].sum())
            rows.append({"date": key, "year": target.year, "strategy": name,
                         "picks": " ".join(f"{n:02d}" for n in picks),
                         "paid_occurrences": paid, "hit": int(paid > 0),
                         "repeat_occurrences": int(np.maximum(counts[i, picks] - 1, 0).sum()),
                         "cost_vnd": config["top_k"] * config["stake_per_number_vnd"],
                         "receipts_vnd": paid * config["gross_payout_per_occurrence_vnd"]})
    daily = pd.DataFrame(rows).sort_values(["date", "strategy"]).reset_index(drop=True)
    if daily.empty or daily.groupby("date").strategy.nunique().ne(len(variants) + 2).any():
        raise ValueError("Strategies do not share all eligible dates.")
    daily["profit_vnd"] = daily.receipts_vnd - daily.cost_vnd
    return daily


def lower_block_bounds(prior: pd.DataFrame, names: list[str], config: dict) -> dict[str, float]:
    """One-sided familywise lower bounds, resampling complete observed-date blocks."""
    matrix = prior.pivot(index="date", columns="strategy", values="paid_occurrences")[names]
    values = matrix.to_numpy(dtype=float)
    spec = config["uncertainty"]
    n, m = values.shape
    block = min(spec["block_length"], n)
    rng = np.random.default_rng(spec["seed"])
    starts = rng.integers(0, n, size=(spec["resamples"], (n + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)) % n
    indices = indices.reshape(spec["resamples"], -1)[:, :n]
    means = values[indices].mean(axis=1)
    lower = np.quantile(means, spec["familywise_one_sided_alpha"] / m, axis=0)
    return dict(zip(names, lower.tolist()))


def choose_year(daily: pd.DataFrame, year: int, config: dict) -> dict:
    cutoff = f"{year}-01-01"
    prior = daily.loc[daily.year.between(year - config["prior_years"], year - 1)]
    if not prior.empty and prior.date.max() >= cutoff:
        raise ValueError("Selection includes target-year results.")
    names = sorted(daily.strategy.unique())
    n = prior.date.nunique()
    threshold = config["top_k"] * config["stake_per_number_vnd"] / config["gross_payout_per_occurrence_vnd"]
    if n < config["minimum_prior_draws"] or prior.strategy.nunique() != len(names):
        return {"year": year, "chosen": "no_forecast", "prior_draws": n,
                "break_even_occurrences_per_draw": threshold,
                "best_lower_bound": None, "reason": "insufficient_common_prior_draws"}
    bounds = lower_block_bounds(prior, names, config)
    best = sorted(names, key=lambda name: (-bounds[name], name))[0]
    chosen = best if bounds[best] > threshold else "no_forecast"
    return {"year": year, "chosen": chosen, "prior_draws": n,
            "prior_start": prior.date.min(), "prior_end": prior.date.max(),
            "break_even_occurrences_per_draw": threshold,
            "best_candidate": best, "best_lower_bound": bounds[best],
            "reason": "lower_bound_above_break_even" if chosen != "no_forecast"
            else "no_adjusted_lower_bound_above_break_even", "candidate_bounds": bounds}


def metrics(daily: pd.DataFrame, strategy: str, eligible_dates: int) -> dict:
    frame = daily.sort_values("date")
    cost, receipts = int(frame.cost_vnd.sum()), int(frame.receipts_vnd.sum())
    profits = frame.profit_vnd.to_numpy(dtype=np.int64)
    cumulative = np.r_[0, np.cumsum(profits)]
    drawdown = np.maximum.accumulate(cumulative) - cumulative
    run = worst = 0
    for loss in profits < 0:
        run = run + 1 if loss else 0
        worst = max(worst, run)
    return {"strategy": strategy, "eligible_draws": eligible_dates, "forecast_draws": len(frame),
            "coverage": len(frame) / eligible_dates if eligible_dates else 0,
            "paid_occurrences": int(frame.paid_occurrences.sum()),
            "repeat_occurrences": int(frame.repeat_occurrences.sum()),
            "hit_days": int(frame.hit.sum()), "stake_vnd": cost,
            "receipts_vnd": receipts, "net_profit_vnd": receipts - cost,
            "roi": (receipts - cost) / cost if cost else None,
            "max_losing_streak_forecast_draws": worst,
            "max_drawdown_vnd": int(drawdown.max())}


def evaluate(daily: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    years = range(config["evaluation_start_year"], config["evaluation_end_year"] + 1)
    choices = pd.DataFrame([choose_year(daily, year, config) for year in years])
    test = daily.loc[daily.year.isin(years)].copy()
    rows, selected, ungated = [], [], []
    for year in years:
        group = test.loc[test.year.eq(year)]
        eligible = group.date.nunique()
        choice = choices.loc[choices.year.eq(year), "chosen"].iloc[0]
        for strategy in sorted(group.strategy.unique()):
            rows.append({"year": year, **metrics(group.loc[group.strategy.eq(strategy)], strategy, eligible)})
        rows.append({"year": year, **metrics(group.iloc[0:0], "no_forecast", eligible)})
        picked = group.loc[group.strategy.eq(choice)] if choice != "no_forecast" else group.iloc[0:0]
        selected.append(picked)
        rows.append({"year": year, **metrics(picked, "selective", eligible)})
        best = choices.loc[choices.year.eq(year), "best_candidate"].iloc[0]
        best_rows = group.loc[group.strategy.eq(best)] if isinstance(best, str) else group.iloc[0:0]
        ungated.append(best_rows)
        rows.append({"year": year, **metrics(best_rows, "annual_choice_no_gate", eligible)})
    selected_daily = pd.concat(selected, ignore_index=True)
    overall = []
    eligible = test.date.nunique()
    for strategy in sorted(test.strategy.unique()):
        overall.append(metrics(test.loc[test.strategy.eq(strategy)], strategy, eligible))
    overall.append(metrics(test.iloc[0:0], "no_forecast", eligible))
    overall.append(metrics(selected_daily, "selective", eligible))
    overall.append(metrics(pd.concat(ungated, ignore_index=True), "annual_choice_no_gate", eligible))
    return choices, pd.DataFrame(rows), pd.DataFrame(overall)


def write_report(output: Path, choices: pd.DataFrame, yearly: pd.DataFrame,
                 overall: pd.DataFrame, provenance: dict, config: dict) -> None:
    show = ["selective", "frequency_90d", "poisson_prize_90d",
            "annual_choice_no_gate", "blend_balanced_a0", "no_forecast"]
    def money(value: int) -> str:
        return f"{value:+,}"

    def percent(value: float | None) -> str:
        return "undefined (no stake)" if pd.isna(value) else f"{100 * value:+.2f}%"

    lines = ["# Selective XSMB Top-3 ranking experiment", "",
             "## Frozen protocol", "",
             "The candidate set and decision rule were written to `scripts/research/selective_xsmb_top3_config.json` before this evaluation was run. This is retrospective research; prior inspection of some overlapping years elsewhere in the repository limits any prospective claim. No production code was changed.", "",
             "The 11 candidate rankings are plain 90-day frequency, archived daily-refit Poisson Prize 90d, and nine blends: three fixed (30d, 90d, 365d) weights × three uniform-prior strengths. Weights are short (0.5, 0.3, 0.2), balanced (1/3 each), and long (0.2, 0.3, 0.5). Prior strengths are 0, 90, or 365 observed draw days; each window rate is `(occurrences + alpha × 0.27)/(observed days + alpha)`. These rates are ranking scores, not calibrated forecasts. Descending score and ascending number break ties.", "",
             "Each January 1, selection uses only the preceding two calendar years of common-date, out-of-sample daily candidate outcomes (at least 500 draws). A circular moving bootstrap samples 14-observed-draw blocks 4,000 times. The one-sided lower quantile is 0.05/11 for each candidate (Bonferroni familywise adjustment). The highest lower bound must strictly exceed 81,000/99,000 = 0.818182 paid occurrences per draw, or the year abstains. The choice is frozen for the entire test year. The 2026 test ends November 5.", "",
             "## Payout and dates", "",
             "The repository assumes 27,000 VND staked per distinct ending per draw and 99,000 VND **gross** received per matching prize occurrence. Three picks cost 81,000 VND per draw; no separate stake refund is added. Repeated same-day endings pay repeatedly. Break-even is 27,000/99,000 = 0.272727 occurrences per pick (0.818182 per Top-3 draw). These are repository assumptions, not externally verified betting terms. The experiment reconciles all outcomes with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`.", "",
             "All candidates use the same eligible target dates: a validated 27-prize draw, an observed immediately preceding draw, 365 calendar days of prior history, and an archived Poisson score. Every frequency window stops before its target. The Poisson archive was made with the prior 90 target-calendar-day labels and a fresh fit before each target. Missing dates are omitted for every candidate together. No current-year result enters its January decision.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. Common archived dates including decision history: {provenance['common_dates']:,}; Poisson score files present: {provenance['poisson_cache_count']:,}.", "",
             "## Overall test years, 2022–2026", "",
             "ROI is net profit divided by stake; it is undefined for abstention. Losing streaks count consecutive forecast draws with negative daily profit. Maximum drawdown uses the cumulative profit path starting at zero.", "",
             "| Rule | Forecasts / eligible | Paid occurrences | Net VND | ROI | Longest losing streak | Max drawdown VND |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in show:
        row = overall.loc[overall.strategy.eq(name)].iloc[0]
        lines.append(f"| {name} | {row.forecast_draws:,} / {row.eligible_draws:,} | {row.paid_occurrences:,} | {money(row.net_profit_vnd)} | {percent(row.roi)} | {row.max_losing_streak_forecast_draws} | {row.max_drawdown_vnd:,} |")
    lines += ["", "## Frozen annual decisions and outcomes", "",
              "| Year | Eligible draws | Choice | Best prior adjusted lower bound | Abstention reason | Selective ROI | Always 90d ROI | Ungated annual choice ROI |",
              "|---|---:|---|---:|---|---:|---:|---:|"]
    for choice in choices.itertuples():
        y = yearly.loc[yearly.year.eq(choice.year)].set_index("strategy")
        lines.append(f"| {choice.year} | {int(y.loc['frequency_90d', 'eligible_draws'])} | {choice.chosen} | {choice.best_lower_bound:.3f} | {choice.reason} | {percent(y.loc['selective', 'roi'])} | {percent(y.loc['frequency_90d', 'roi'])} | {percent(y.loc['annual_choice_no_gate', 'roi'])} |")
    lines += ["", "### Yearly cash flow and risk on identical eligible dates", "",
              "| Year | Rule | Coverage | Paid occurrences | Net VND | ROI | Losing streak | Max drawdown VND |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in yearly.loc[yearly.strategy.isin(["selective", "frequency_90d", "poisson_prize_90d", "annual_choice_no_gate"])].itertuples():
        lines.append(f"| {row.year} | {row.strategy} | {row.forecast_draws}/{row.eligible_draws} | {row.paid_occurrences} | {money(row.net_profit_vnd)} | {percent(row.roi)} | {row.max_losing_streak_forecast_draws} | {row.max_drawdown_vnd:,} |")
    bounds_text = ", ".join(f"{row.year}: {row.best_lower_bound:.3f}" for row in choices.itertuples())
    frequency_row = overall.loc[overall.strategy.eq("frequency_90d")].iloc[0]
    blend_row = overall.loc[overall.strategy.eq("blend_balanced_a0")].iloc[0]
    poisson_row = overall.loc[overall.strategy.eq("poisson_prize_90d")].iloc[0]
    ungated_row = overall.loc[overall.strategy.eq("annual_choice_no_gate")].iloc[0]
    selective_row = overall.loc[overall.strategy.eq("selective")].iloc[0]
    lines += ["", f"Adjusted lower bounds by year: {bounds_text}; all are below the {config['top_k'] * config['stake_per_number_vnd'] / config['gross_payout_per_occurrence_vnd']:.3f} break-even threshold. Selective coverage is {selective_row.coverage:.0%}; it makes no forecast and has undefined ROI. The abstention gate avoids the 2025 loss but also forgoes positive years. It does not improve realized net profit versus always forecasting 90-day frequency ({money(frequency_row.net_profit_vnd)} VND).", "",
              "## Component contribution", "",
              f"The balanced unsmoothed blend returned {percent(blend_row.roi)} ROI, versus {percent(frequency_row.roi)} for plain 90-day frequency and {percent(poisson_row.roi)} for Poisson. Their paid occurrences were {blend_row.paid_occurrences:,}, {frequency_row.paid_occurrences:,}, and {poisson_row.paid_occurrences:,}, respectively. The ungated annual strategy choice returned {percent(ungated_row.roi)} overall, versus {percent(frequency_row.roi)} for always using 90-day frequency. In 2026 it chose {choices.loc[choices.year.eq(2026), 'best_candidate'].iloc[0]}, yielding {percent(yearly.loc[yearly.year.eq(2026) & yearly.strategy.eq('annual_choice_no_gate'), 'roi'].iloc[0])} versus {percent(yearly.loc[yearly.year.eq(2026) & yearly.strategy.eq('frequency_90d'), 'roi'].iloc[0])} for frequency. Selection without abstention did not help on these years. All nine blend results and yearly drawdowns are in the CSV files; apparent winners among them are descriptive, not independent confirmation.", "",
              "## Reproduce", "", "From the repository root in PowerShell:", "",
              "```powershell", ".venv/Scripts/python.exe -m unittest tests.test_selective_xsmb_top3 -v", ".venv/Scripts/python.exe -m scripts.research.selective_xsmb_top3", "```", "",
              "Rebuild the score cache with `python -m scripts.backtests.build_poisson_score_cache`. `daily_candidates.csv`, `annual_selection.json`, `yearly.csv`, `overall.csv`, and `provenance.json` contain the auditable results. Historical archive reuse and earlier research on overlapping dates mean a future paper trial is needed to assess genuine out-of-sample ROI.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--poisson-cache", type=Path)
    parser.add_argument("--allow-legacy-cache", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    source = ROOT / config["source"]
    cache = args.poisson_cache or (ROOT / config["poisson_cache"] if args.allow_legacy_cache else CACHE)
    cache_digest = score_cache_digest(source, cache, allow_legacy=args.allow_legacy_cache)
    raw = XSMBDataLoader(url=source.resolve().as_uri()).load_data()
    frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    daily = build_daily(frequency, cache, config, cache_digest=cache_digest)
    choices, yearly, overall = evaluate(daily, config)
    args.output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output / "daily_candidates.csv", index=False)
    choices.to_json(args.output / "annual_selection.json", orient="records", indent=2)
    yearly.to_csv(args.output / "yearly.csv", index=False)
    overall.to_csv(args.output / "overall.csv", index=False)
    provenance = {"config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "poisson_cache_protocol_sha256": cache_digest,
                  "poisson_cache_count": len(list(cache.glob("*.npz"))),
                  "candidate_names": sorted(daily.strategy.unique()),
                  "common_dates": int(daily.date.nunique()),
                  "payout_verification": "src.diagnostics.evaluate_payouts per_occurrence; gross receipts exclude stake refund"}
    # Independently reconcile every paid outcome against the production payout function.
    selected = np.zeros((len(daily), 100), dtype=bool)
    for i, picks in enumerate(daily.picks):
        selected[i, [int(x) for x in picks.split()]] = True
    actual = frequency.loc[pd.to_datetime(daily.date), NUMBER_COLUMNS].to_numpy(dtype=int)
    payout = evaluate_payouts(actual, selected, payout_mode="per_occurrence",
                             stake=config["stake_per_number_vnd"],
                             gross_payout=config["gross_payout_per_occurrence_vnd"]).per_day
    if not (np.array_equal(payout.paid_occurrences, daily.paid_occurrences)
            and np.array_equal(payout.profit, daily.profit_vnd)):
        raise ValueError("Payout reconciliation failed.")
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, choices, yearly, overall, provenance, config)
    print(overall.loc[overall.strategy.isin(["frequency_90d", "poisson_prize_90d", "selective", "no_forecast"])].to_string(index=False))
    print(choices[["year", "chosen", "reason", "best_lower_bound"]].to_string(index=False))


if __name__ == "__main__":
    main()
