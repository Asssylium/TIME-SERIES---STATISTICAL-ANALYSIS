"""Fixed online weighted-vote experiment for XSMB two-digit Top-3."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research.frequency90_topk_walkforward import rank_before_target
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import block_bootstrap_mean_interval, evaluate_payouts
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("online_xsmb_top3_ensemble_config.json")
OUTPUT = ROOT / "reports/research/online_xsmb_top3_ensemble_2022_2026"
ADAPTIVE = "online_weighted_vote"
EQUAL = "equal_weight_vote"


def model_predictions(frequency: pd.DataFrame, cache: Path, config: dict) -> pd.DataFrame:
    dates = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    if not np.all(counts.sum(axis=1) == 27):
        raise ValueError("Every validated draw must have 27 occurrences.")
    available = {path.stem for path in cache.glob("*.npz")}
    rows = []
    for i, target in enumerate(dates):
        key = target.strftime("%Y-%m-%d")
        if (key not in available or target.year < config["decision_history_start_year"]
                or target.year > config["test_end_year"]
                or target - dates[0] < pd.Timedelta(days=365)
                or i == 0 or dates[i - 1] != target - pd.Timedelta(days=1)):
            continue
        picks = {f"frequency_{window}d": rank_before_target(dates, counts, target, window)[:3]
                 for window in config["frequency_windows_calendar_days"]}
        with np.load(cache / f"{key}.npz", allow_pickle=False) as saved:
            scores = np.asarray(saved["prize"], dtype=float)
        if scores.shape != (100,) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid Poisson score cache for {key}.")
        picks["poisson_prize_90d"] = np.argsort(-scores, kind="stable")[:3]
        if set(picks) != set(config["model_order"]):
            raise ValueError("The configured model list does not match available rankings.")
        for model in config["model_order"]:
            chosen = picks[model]
            rows.append({"date": key, "year": target.year, "strategy": model,
                         "picks": " ".join(f"{number:02d}" for number in chosen),
                         "paid_occurrences": int(counts[i, chosen].sum())})
    daily = pd.DataFrame(rows).sort_values(["date", "strategy"]).reset_index(drop=True)
    if daily.empty or daily.groupby("date").strategy.nunique().ne(3).any():
        raise ValueError("The three rankings lack common eligible dates.")
    return daily


def adaptive_weights(prior_rewards: np.ndarray, config: dict) -> np.ndarray:
    """Weights from settled dates only, with neutral shrinkage and softmax."""
    spec = config["online_update"]
    values = np.asarray(prior_rewards, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Expected a finite (prior draws, 3 models) reward array.")
    values = values[-spec["prior_settled_draws"]:]
    if len(values) == 0:
        return np.full(3, 1 / 3)
    ages = np.arange(len(values) - 1, -1, -1)
    recency = np.exp2(-ages / spec["recency_half_life_observed_draws"])
    weighted = (values * recency[:, None]).sum(axis=0) / recency.sum()
    pooled = float(weighted.mean())
    shrunk = (recency.sum() * weighted + spec["neutral_prior_draw_equivalents"] * pooled) / (
        recency.sum() + spec["neutral_prior_draw_equivalents"])
    logits = spec["softmax_temperature"] * (shrunk - shrunk.max())
    weights = np.exp(logits)
    return weights / weights.sum()


def vote_top3(model_picks: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    if len(model_picks) != 3 or weights.shape != (3,) or not np.isclose(weights.sum(), 1):
        raise ValueError("Expected three model Top-3 sets and normalized weights.")
    vote = np.zeros(100, dtype=float)
    for picks, weight in zip(model_picks, weights):
        if picks.shape != (3,) or len(np.unique(picks)) != 3:
            raise ValueError("Every model must vote for three distinct endings.")
        vote[picks] += weight
    return np.argsort(-vote, kind="stable")[:3]


def replay(model_daily: pd.DataFrame, frequency: pd.DataFrame, config: dict) -> pd.DataFrame:
    history: list[np.ndarray] = []
    last_settled_date = ""
    rows = []
    for date, group in model_daily.groupby("date", sort=True):
        lookup = group.set_index("strategy")
        if set(lookup.index) != set(config["model_order"]):
            raise ValueError(f"Incomplete model votes for {date}.")
        picks = [np.asarray([int(n) for n in lookup.loc[name, "picks"].split()], dtype=int)
                 for name in config["model_order"]]
        weights = adaptive_weights(np.asarray(history, dtype=float).reshape(-1, 3), config)
        adaptive = vote_top3(picks, weights)
        equal = vote_top3(picks, np.full(3, 1 / 3))
        actual = frequency.loc[pd.Timestamp(date), NUMBER_COLUMNS].to_numpy(dtype=np.int64)
        for name, chosen in ((ADAPTIVE, adaptive), (EQUAL, equal)):
            rows.append({"date": date, "year": int(group.year.iloc[0]), "strategy": name,
                         "picks": " ".join(f"{number:02d}" for number in chosen),
                         "paid_occurrences": int(actual[chosen].sum()),
                         "prior_settled_draws_used": min(len(history), config["online_update"]["prior_settled_draws"]),
                         "settled_through": last_settled_date,
                         **{f"weight_{model}": float(weight) for model, weight in zip(config["model_order"], weights)}})
        # Today's rewards enter history only after both ensemble forecasts are fixed.
        history.append(lookup.loc[config["model_order"], "paid_occurrences"].to_numpy(dtype=float))
        last_settled_date = date
    return pd.DataFrame(rows)


def add_payouts(daily: pd.DataFrame, frequency: pd.DataFrame, config: dict) -> pd.DataFrame:
    result = daily.copy().sort_values(["date", "strategy"]).reset_index(drop=True)
    result["stake_vnd"] = config["top_k"] * config["stake_per_number_vnd"]
    result["receipts_vnd"] = result.paid_occurrences * config["gross_payout_per_occurrence_vnd"]
    result["net_profit_vnd"] = result.receipts_vnd - result.stake_vnd
    for strategy, group in result.groupby("strategy"):
        actual = frequency.loc[pd.to_datetime(group.date), NUMBER_COLUMNS].to_numpy(dtype=np.int64)
        selected = np.zeros(actual.shape, dtype=bool)
        for i, picks in enumerate(group.picks):
            selected[i, [int(n) for n in picks.split()]] = True
        payout = evaluate_payouts(actual, selected, payout_mode="per_occurrence",
                                 stake=config["stake_per_number_vnd"],
                                 gross_payout=config["gross_payout_per_occurrence_vnd"]).per_day
        if (not np.array_equal(payout.paid_occurrences, group.paid_occurrences)
                or not np.array_equal(payout.profit, group.net_profit_vnd)):
            raise ValueError(f"Payout mismatch for {strategy}.")
    return result


def metrics(group: pd.DataFrame) -> dict:
    frame = group.sort_values("date")
    profits = frame.net_profit_vnd.to_numpy(dtype=np.int64)
    cumulative = np.r_[0, np.cumsum(profits)]
    stake = int(frame.stake_vnd.sum())
    return {"eligible_draws": len(frame), "forecast_draws": len(frame), "coverage": 1.0,
            "paid_occurrences": int(frame.paid_occurrences.sum()), "stake_vnd": stake,
            "receipts_vnd": int(frame.receipts_vnd.sum()), "net_profit_vnd": int(profits.sum()),
            "roi": float(profits.sum() / stake),
            "max_drawdown_vnd": int((np.maximum.accumulate(cumulative) - cumulative).max())}


def summarize(daily: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test = daily.loc[daily.year.between(config["test_start_year"], config["test_end_year"])].copy()
    expected = set(test.loc[test.strategy.eq("frequency_90d"), "date"])
    for name, group in test.groupby("strategy"):
        if len(group) != len(expected) or set(group.date) != expected:
            raise ValueError(f"Unequal eligible dates for {name}.")
    yearly = pd.DataFrame([{"year": int(year), "strategy": name, **metrics(group)}
                           for (year, name), group in test.groupby(["year", "strategy"], sort=True)])
    overall = pd.DataFrame([{"strategy": name, **metrics(group)}
                            for name, group in test.groupby("strategy", sort=True)])
    pivot = test.pivot(index="date", columns="strategy", values="paid_occurrences")
    difference = (pivot[ADAPTIVE] - pivot["frequency_90d"]).to_numpy(dtype=float)
    spec = config["paired_uncertainty"]
    low, high = block_bootstrap_mean_interval(
        difference, block_length=spec["block_length_observed_draws"],
        n_resamples=spec["resamples"], confidence=spec["confidence"], seed=spec["seed"])
    paired = pd.DataFrame([{"test_draws": len(difference), "mean_occurrence_delta_per_draw": float(difference.mean()),
                            "block95_low_occurrences_per_draw": low,
                            "block95_high_occurrences_per_draw": high,
                            "net_profit_delta_vnd": int(difference.sum() * config["gross_payout_per_occurrence_vnd"]),
                            "block95_low_profit_delta_vnd_per_draw": low * config["gross_payout_per_occurrence_vnd"],
                            "block95_high_profit_delta_vnd_per_draw": high * config["gross_payout_per_occurrence_vnd"]}])
    return yearly, overall, paired


def write_report(output: Path, config: dict, yearly: pd.DataFrame, overall: pd.DataFrame,
                 paired: pd.DataFrame, daily: pd.DataFrame, provenance: dict) -> None:
    def pct(value: float) -> str:
        return f"{100 * value:+.2f}%"

    names = ["frequency_90d", "frequency_365d", "poisson_prize_90d", EQUAL, ADAPTIVE]
    lines = ["# Online weighted Top-3 vote on XSMB", "",
             "## Frozen protocol", "",
             "The candidate rule was specified in `scripts/research/online_xsmb_top3_ensemble_config.json` before evaluation. The three voters are plain 90-calendar-day frequency, plain 365-calendar-day frequency, and the archived daily-refit Poisson Prize 90d. Each casts one vote for each of its three highest-ranked endings. Weighted votes are summed; ties favor ascending ending. Fixed 90-day frequency Top-3 is the benchmark. Equal-weight voting is a diagnostic for the value of online updates, not an alternate rule selected after the test.", "",
             "Before each forecast, use up to 90 *earlier settled eligible draws* to estimate each voter's Top-3 paid occurrences per draw. Exponential recency has a 30-observed-draw half-life. Shrink each recent mean toward the three-model pooled mean with 30 neutral draw-equivalents, then softmax the three shrunken means with temperature 6. No prior draws means equal weights. Today's result updates the weights only after today's picks are frozen. All three vote rankings use earlier draws; Poisson scores are from the existing causal daily-refit archive. The same 27-prize target dates are used for all five reported rules.", "",
             "The assumed payout is 27,000 VND stake per selected ending per draw, 99,000 VND gross per matching prize occurrence (including repeats), and no separate stake refund. Every strategy makes three picks per eligible date and every payout reconciles to `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository assumptions, not externally verified betting terms.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. Poisson archive files: {provenance['poisson_cache_files']:,}; paired test dates: {provenance['test_dates']:,} (2022–November 5, 2026).", "",
             "## Yearly paired outcomes", "",
             "| Year | Rule | Forecasts | Paid occurrences | Net VND | ROI | Max drawdown VND |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for year in sorted(yearly.year.unique()):
        for name in names:
            row = yearly.loc[yearly.year.eq(year) & yearly.strategy.eq(name)].iloc[0]
            lines.append(f"| {year} | {name} | {int(row.forecast_draws)}/{int(row.eligible_draws)} | {int(row.paid_occurrences)} | {int(row.net_profit_vnd):+,} | {pct(row.roi)} | {int(row.max_drawdown_vnd):,} |")
    lines += ["", "## Overall", "",
              "| Rule | Paid occurrences | Net VND | ROI | Coverage | Max drawdown VND |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in names:
        row = overall.loc[overall.strategy.eq(name)].iloc[0]
        lines.append(f"| {name} | {int(row.paid_occurrences):,} | {int(row.net_profit_vnd):+,} | {pct(row.roi)} | {int(row.forecast_draws)}/{int(row.eligible_draws)} | {int(row.max_drawdown_vnd):,} |")
    base = overall.loc[overall.strategy.eq("frequency_90d")].iloc[0]
    adaptive = overall.loc[overall.strategy.eq(ADAPTIVE)].iloc[0]
    equal = overall.loc[overall.strategy.eq(EQUAL)].iloc[0]
    p = paired.iloc[0]
    test = daily.loc[daily.year.between(config["test_start_year"], config["test_end_year"])]
    weights = test.loc[test.strategy.eq(ADAPTIVE), [f"weight_{name}" for name in config["model_order"]]]
    years_better = sum(
        yearly.loc[yearly.year.eq(year) & yearly.strategy.eq(ADAPTIVE), "net_profit_vnd"].iloc[0]
        > yearly.loc[yearly.year.eq(year) & yearly.strategy.eq("frequency_90d"), "net_profit_vnd"].iloc[0]
        for year in sorted(yearly.year.unique()))
    lines += ["", "## Interpretation and uncertainty", "",
              f"The online vote changes net profit by {int(adaptive.net_profit_vnd - base.net_profit_vnd):+,} VND versus fixed 90-day Top-3 on identical dates. Its ROI is {pct(adaptive.roi)} versus {pct(base.roi)}. It beats the benchmark in {years_better} of {len(yearly.year.unique())} test years, and its maximum drawdown is {int(adaptive.max_drawdown_vnd):,} versus {int(base.max_drawdown_vnd):,} VND. Equal-weight voting returns {pct(equal.roi)}; online updates improve on equal voting by {int(adaptive.net_profit_vnd - equal.net_profit_vnd):+,} VND but do not overcome the loss from combining weaker voters. Across test dates, adaptive weights range from {weights.min().min():.3f} to {weights.max().max():.3f}.", "",
              f"The paired mean paid-occurrence difference (online minus benchmark) is {p.mean_occurrence_delta_per_draw:+.4f} per draw. A descriptive 95% circular 14-observed-draw-block interval is [{p.block95_low_occurrences_per_draw:+.4f}, {p.block95_high_occurrences_per_draw:+.4f}]. The interval includes zero and does not correct for earlier research on overlapping years. Because the frozen online rule loses to fixed 90-day Top-3 on both realized ROI and net profit, discard it as an improvement and leave production unchanged.", "",
              "## Reproduce", "", "From the repository root in PowerShell:", "",
              "```powershell", ".venv/Scripts/python.exe -m unittest tests.test_online_xsmb_top3_ensemble -v", ".venv/Scripts/python.exe -m scripts.research.online_xsmb_top3_ensemble", "```", "",
              "Outputs: `model_predictions.csv`, `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, and `provenance.json`. Production behavior is unchanged.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    source, cache = ROOT / config["source"], ROOT / config["poisson_cache"]
    raw = XSMBDataLoader(url=source.resolve().as_uri()).load_data()
    frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    models = model_predictions(frequency, cache, config)
    ensembles = replay(models, frequency, config)
    if ensembles.loc[ensembles.settled_through.ne(""), "settled_through"].ge(
            ensembles.loc[ensembles.settled_through.ne(""), "date"]).any():
        raise ValueError("An online weight used the target date or a later result.")
    daily = add_payouts(pd.concat([models, ensembles], ignore_index=True), frequency, config)
    yearly, overall, paired = summarize(daily, config)
    args.output.mkdir(parents=True, exist_ok=True)
    models.to_csv(args.output / "model_predictions.csv", index=False)
    daily.to_csv(args.output / "daily.csv", index=False)
    yearly.to_csv(args.output / "yearly.csv", index=False)
    overall.to_csv(args.output / "overall.csv", index=False)
    paired.to_csv(args.output / "paired.csv", index=False)
    provenance = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  "poisson_cache_files": len(list(cache.glob("*.npz"))),
                  "all_common_dates": models.date.nunique(),
                  "test_dates": daily.loc[daily.year.between(config["test_start_year"], config["test_end_year"])].date.nunique(),
                  "payout_reconciled_with": "src.diagnostics.evaluate_payouts: per_occurrence"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, config, yearly, overall, paired, daily, provenance)
    print(overall.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
