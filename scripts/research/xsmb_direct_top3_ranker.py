"""Annual grouped ranker trained for paid Top-3 XSMB occurrences."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from scipy.special import expit

from scripts.research.online_xsmb_top3_ensemble import add_payouts, model_predictions
from src.count_features import COUNT_TARGET
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import block_bootstrap_mean_interval
from src.prize_features import build_prize_feature_dataset, normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("xsmb_direct_top3_ranker_config.json")
OUTPUT = ROOT / "reports/research/xsmb_direct_top3_ranker_2022_2026"
RANKER = "direct_top3_ranker"
BENCHMARKS = ("frequency_90d", "poisson_prize_90d")


def soft_topk_probabilities(scores: np.ndarray, *, k: int, temperature: float) -> np.ndarray:
    """Smooth K-of-100 selection with each group summing to exactly K."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 2 or values.shape[1] != 100 or not np.isfinite(values).all():
        raise ValueError("Expected finite grouped 100-number scores.")
    if not 1 <= k < 100 or temperature <= 0:
        raise ValueError("Invalid smooth Top-K settings.")
    low = values.min(axis=1) - 40 * temperature
    high = values.max(axis=1) + 40 * temperature
    for _ in range(60):
        middle = (low + high) / 2
        above = expit((values - middle[:, None]) / temperature).sum(axis=1) > k
        low = np.where(above, middle, low)
        high = np.where(above, high, middle)
    return expit((values - ((low + high) / 2)[:, None]) / temperature)


def soft_topk_objective(labels: np.ndarray, scores: np.ndarray, *, k: int,
                        temperature: float, hessian_floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Gradient of negative soft selected count; positive diagonal curvature proxy."""
    y = np.asarray(labels, dtype=float)
    predictions = np.asarray(scores, dtype=float)
    if y.shape != predictions.shape or y.ndim != 1 or len(y) % 100:
        raise ValueError("Whole 100-number draw groups are required.")
    relevance = y.reshape(-1, 100)
    if (relevance < 0).any() or not np.all(relevance.sum(axis=1) == 27):
        raise ValueError("Relevance must preserve all 27 paid occurrences per draw.")
    probabilities = soft_topk_probabilities(predictions.reshape(-1, 100), k=k, temperature=temperature)
    q = probabilities * (1 - probabilities)
    q_weighted_relevance = (q * relevance).sum(axis=1) / q.sum(axis=1)
    gradient = -q * (relevance - q_weighted_relevance[:, None]) / temperature
    # The true Hessian can be indefinite. Positive diagonal Fisher-like curvature
    # lets LightGBM take stable steps while the exact groupwise gradient drives fit.
    hessian = np.maximum(q / temperature**2, hessian_floor)
    return gradient.ravel(), hessian.ravel()


def training_groups(dataset: pd.DataFrame, year: int, config: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    boundary = pd.Timestamp(year=year, month=1, day=1)
    origin = pd.DatetimeIndex(dataset.index.get_level_values(0))
    target = origin + pd.Timedelta(days=1)
    start = boundary - pd.Timedelta(days=config["training_target_window_calendar_days"])
    mask = (target >= start) & (target < boundary) & dataset[COUNT_TARGET].notna().to_numpy()
    training = dataset.loc[mask].sort_index()
    origins = pd.DatetimeIndex(training.index.get_level_values(0).unique())
    if (len(origins) < config["minimum_training_draws"] or len(training) != 100 * len(origins)
            or not np.all(training[COUNT_TARGET].to_numpy(dtype=np.int64).reshape(-1, 100).sum(axis=1) == 27)):
        raise ValueError(f"Incomplete prior draw groups for {year}.")
    if not np.all(origins + pd.Timedelta(days=1) < boundary):
        raise ValueError("Training contains a test-year target.")
    x = training.drop(columns=COUNT_TARGET).astype(float)
    labels = training[COUNT_TARGET].to_numpy(dtype=np.int64)
    return x, labels, np.full(len(origins), 100, dtype=int), origins


def fit_annual_ranker(x: pd.DataFrame, labels: np.ndarray, groups: np.ndarray, config: dict) -> LGBMRanker:
    objective_config = config["objective"]
    def objective(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return soft_topk_objective(y_true, y_pred, k=config["top_k"],
                                   temperature=objective_config["soft_selection_temperature"],
                                   hessian_floor=objective_config["hessian_floor"])
    model = LGBMRanker(objective=objective, **config["model_parameters"])
    model.fit(x, labels, group=groups, categorical_feature=["number_id"])
    return model


def annual_predictions(dataset: pd.DataFrame, frequency: pd.DataFrame,
                       eligible: pd.DatetimeIndex, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, fits = [], []
    origin_index = pd.DatetimeIndex(dataset.index.get_level_values(0))
    features = [column for column in dataset if column != COUNT_TARGET]
    for year in range(config["test_start_year"], config["test_end_year"] + 1):
        x, labels, groups, origins = training_groups(dataset, year, config)
        print(f"Fitting direct ranker for {year}: {len(groups)} prior 100-number groups", flush=True)
        model = fit_annual_ranker(x, labels, groups, config)
        targets = eligible[eligible.year == year]
        prediction_origins = targets - pd.Timedelta(days=1)
        inference = dataset.loc[origin_index.isin(prediction_origins), features].sort_index()
        inference_days = pd.DatetimeIndex(inference.index.get_level_values(0).unique())
        if (len(inference) != 100 * len(targets)
                or not inference_days.equals(prediction_origins)
                or inference.columns.tolist() != x.columns.tolist()):
            raise ValueError(f"Incomplete annual inference groups for {year}.")
        scores = model.predict(inference.astype(float)).reshape(-1, 100)
        if not np.isfinite(scores).all():
            raise ValueError(f"Invalid ranker scores for {year}.")
        order = np.argsort(-scores, axis=1, kind="stable")[:, :config["top_k"]]
        actual = frequency.loc[targets, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
        for date, picks, counts in zip(targets, order, actual):
            rows.append({"date": date.strftime("%Y-%m-%d"), "year": year,
                         "strategy": RANKER, "picks": " ".join(f"{n:02d}" for n in picks),
                         "paid_occurrences": int(counts[picks].sum()),
                         "training_label_end": (origins.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")})
        fits.append({"test_year": year, "training_draw_groups": len(groups),
                     "training_rows": len(labels),
                     "training_label_start": (origins.min() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                     "training_label_end": (origins.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                     "test_draws": len(targets)})
    return pd.DataFrame(rows), pd.DataFrame(fits)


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
    expected = set(daily.loc[daily.strategy.eq("frequency_90d"), "date"])
    for name, group in daily.groupby("strategy"):
        if len(group) != len(expected) or set(group.date) != expected:
            raise ValueError(f"Unequal eligible dates for {name}.")
    yearly = pd.DataFrame([{"year": int(year), "strategy": name, **metrics(group)}
                           for (year, name), group in daily.groupby(["year", "strategy"], sort=True)])
    overall = pd.DataFrame([{"strategy": name, **metrics(group)}
                            for name, group in daily.groupby("strategy", sort=True)])
    pivot = daily.pivot(index="date", columns="strategy", values="paid_occurrences")
    spec = config["paired_uncertainty"]
    pairs = []
    for benchmark in BENCHMARKS:
        delta = (pivot[RANKER] - pivot[benchmark]).to_numpy(dtype=float)
        low, high = block_bootstrap_mean_interval(
            delta, block_length=spec["block_length_observed_draws"],
            n_resamples=spec["resamples"], confidence=spec["confidence"], seed=spec["seed"])
        pairs.append({"benchmark": benchmark, "test_draws": len(delta),
                      "mean_paid_occurrence_delta_per_draw": float(delta.mean()),
                      "block95_low_occurrences_per_draw": low,
                      "block95_high_occurrences_per_draw": high,
                      "net_profit_delta_vnd": int(delta.sum() * config["gross_payout_per_occurrence_vnd"])})
    return yearly, overall, pd.DataFrame(pairs)


def ranker_pick_diagnostics(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in daily.loc[daily.strategy.eq(RANKER)].groupby("year"):
        counts = group.picks.value_counts()
        rows.append({"year": int(year), "unique_top3_sets": int(group.picks.nunique()),
                     "most_common_top3": str(counts.index[0]),
                     "most_common_days": int(counts.iloc[0]),
                     "most_common_share": float(counts.iloc[0] / len(group))})
    return pd.DataFrame(rows)


def write_report(output: Path, config: dict, fits: pd.DataFrame,
                 yearly: pd.DataFrame, overall: pd.DataFrame, paired: pd.DataFrame,
                 diagnostics: pd.DataFrame,
                 provenance: dict) -> None:
    def pct(value: float) -> str:
        return f"{100 * value:+.2f}%"

    names = ["frequency_90d", "poisson_prize_90d", RANKER]
    lines = ["# Direct Top-3 learning-to-rank experiment for XSMB", "",
             "## Frozen protocol", "",
             "The model and evaluation settings were written to `scripts/research/xsmb_direct_top3_ranker_config.json` before running test-year fits. Each group is one draw with exactly 100 ending candidates. Relevance is the actual next-draw occurrence count, including repeated paid endings, and group relevance sums to 27. Inputs are the repository's causal count-history and ordered-prize features, the same feature family as Prize Poisson. The ranker is LightGBM with a custom smooth Top-3 occurrence-sum loss: a groupwise sigmoid threshold gives soft selection probabilities summing to three; training minimizes the negative paid count under those selections. Its gradient is exact for that smooth surrogate, while LightGBM uses a positive diagonal curvature proxy. Final evaluation uses hard Top-3 picks and real paid counts, since the smooth training loss is not itself payout.", "",
             "Before each January 1, fit on the preceding 365 calendar days of complete target-date groups, requiring at least 300 draws. Freeze the model through that test year while updating causal feature inputs each day. Labels must end before the test year. No test-year result tunes the configuration. The paired baselines are plain 90-day frequency and the repository's daily-refit Poisson Prize 90d archive; the ranker's annual fit cadence differs from Poisson's daily cadence and is a limitation of causal model-objective comparison.", "",
             "All three use identical eligible target dates, stable ascending-ending score ties, three distinct picks, and the same repository payout assumption: 27,000 VND stake per pick per draw and 99,000 VND gross per matching occurrence, with no separate stake refund. The payout terms are not externally verified. All paid counts and profits reconcile with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. Poisson archive files: {provenance['poisson_cache_files']:,}; paired test dates: {provenance['test_draws']:,} (2022–November 5, 2026).", "",
             "## Annual fit cutoffs", "",
             "| Test year | Training draw groups | Training labels through | Test draws |",
             "|---|---:|---|---:|"]
    for row in fits.itertuples():
        lines.append(f"| {row.test_year} | {row.training_draw_groups} | {row.training_label_end} | {row.test_draws} |")
    lines += ["", "## Yearly Top-3 payout", "",
              "| Year | Rule | Paid occurrences | Stake VND | Gross receipts VND | Net VND | ROI | Max drawdown VND |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for year in sorted(yearly.year.unique()):
        for name in names:
            row = yearly.loc[yearly.year.eq(year) & yearly.strategy.eq(name)].iloc[0]
            lines.append(f"| {year} | {name} | {int(row.paid_occurrences)} | {int(row.stake_vnd):,} | {int(row.receipts_vnd):,} | {int(row.net_profit_vnd):+,} | {pct(row.roi)} | {int(row.max_drawdown_vnd):,} |")
    lines += ["", "## Overall paired outcome", "",
              "| Rule | Forecasts / eligible | Paid occurrences | Net VND | ROI | Max drawdown VND |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in names:
        row = overall.loc[overall.strategy.eq(name)].iloc[0]
        lines.append(f"| {name} | {int(row.forecast_draws)}/{int(row.eligible_draws)} | {int(row.paid_occurrences):,} | {int(row.net_profit_vnd):+,} | {pct(row.roi)} | {int(row.max_drawdown_vnd):,} |")
    lines += ["", "## Paired uncertainty", "",
              "| Benchmark | Ranker minus benchmark occurrences/draw | 95% block interval | Net profit difference VND |",
              "|---|---:|---:|---:|"]
    for row in paired.itertuples():
        lines.append(f"| {row.benchmark} | {row.mean_paid_occurrence_delta_per_draw:+.4f} | [{row.block95_low_occurrences_per_draw:+.4f}, {row.block95_high_occurrences_per_draw:+.4f}] | {row.net_profit_delta_vnd:+,} |")
    lines += ["", "## Pick concentration", "",
              "The annual ranker sometimes repeated one Top-3 set across many test dates. This is a descriptive symptom of limited adaptation within the year; it does not identify a unique cause of poor payout.", "",
              "| Year | Unique Top-3 sets | Most common set | Days using that set |",
              "|---|---:|---|---:|"]
    for row in diagnostics.itertuples():
        lines.append(f"| {row.year} | {row.unique_top3_sets} | {row.most_common_top3} | {row.most_common_days} |")
    base = overall.loc[overall.strategy.eq("frequency_90d")].iloc[0]
    ranker = overall.loc[overall.strategy.eq(RANKER)].iloc[0]
    decision = "retains an observed profit advantage" if ranker.net_profit_vnd > base.net_profit_vnd else "does not improve on fixed 90-day frequency"
    lines += ["", f"The direct ranker {decision}: {int(ranker.net_profit_vnd):+,} VND versus {int(base.net_profit_vnd):+,} VND. This is retrospective, and overlapping years have been inspected in earlier research. The block intervals describe paired day variation; they do not adjust for broader historical model search. No production choice follows from this result.", "",
              "## Reproduce", "", "From the repository root in PowerShell:", "",
              "```powershell", ".venv/Scripts/python.exe -m unittest tests.test_xsmb_direct_top3_ranker -v", ".venv/Scripts/python.exe -m scripts.research.xsmb_direct_top3_ranker", "```", "",
              "Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `annual_fits.csv`, `pick_diagnostics.csv`, and `provenance.json`. The script trains five annual rankers; it does not change production behavior.", ""]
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
    base_config = {"decision_history_start_year": config["test_start_year"],
                   "test_end_year": config["test_end_year"],
                   "frequency_windows_calendar_days": [90, 365],
                   "model_order": ["frequency_90d", "frequency_365d", "poisson_prize_90d"]}
    baseline = model_predictions(frequency, cache, base_config)
    baseline = baseline.loc[baseline.strategy.isin(BENCHMARKS)].copy()
    eligible = pd.DatetimeIndex(pd.to_datetime(baseline.date.drop_duplicates().sort_values()))
    print(f"Building causal prize features for {len(eligible)} paired targets", flush=True)
    dataset = build_prize_feature_dataset(raw, include_unlabeled=True,
                                          start=pd.Timestamp(config["test_start_year"] - 1, 1, 1) - pd.Timedelta(days=365))
    ranked, fits = annual_predictions(dataset, frequency, eligible, config)
    daily = add_payouts(pd.concat([baseline, ranked], ignore_index=True), frequency, config)
    yearly, overall, paired = summarize(daily, config)
    diagnostics = ranker_pick_diagnostics(daily)
    args.output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output / "daily.csv", index=False)
    yearly.to_csv(args.output / "yearly.csv", index=False)
    overall.to_csv(args.output / "overall.csv", index=False)
    paired.to_csv(args.output / "paired.csv", index=False)
    fits.to_csv(args.output / "annual_fits.csv", index=False)
    diagnostics.to_csv(args.output / "pick_diagnostics.csv", index=False)
    provenance = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  "poisson_cache_files": len(list(cache.glob("*.npz"))),
                  "test_draws": len(eligible),
                  "objective": "negative soft Top-3 occurrence sum",
                  "payout_reconciled_with": "src.diagnostics.evaluate_payouts: per_occurrence"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, config, fits, yearly, overall, paired, diagnostics, provenance)
    print(overall.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
