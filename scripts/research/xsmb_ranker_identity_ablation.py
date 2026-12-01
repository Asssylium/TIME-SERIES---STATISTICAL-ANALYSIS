"""Annual direct-ranker ablation of candidate number_id, with paired Top-3 payout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker

from scripts.research.frequency90_topk_walkforward import rank_before_target
from scripts.research.online_xsmb_top3_ensemble import add_payouts, metrics
from scripts.research.xsmb_direct_top3_ranker import soft_topk_objective, soft_topk_probabilities
from scripts.research.xsmb_objective_refit import eligible_dates, training_at_boundary
from src.count_features import COUNT_TARGET
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import block_bootstrap_mean_interval
from src.prize_features import build_prize_feature_dataset, normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("xsmb_ranker_identity_ablation_config.json")
OUTPUT = ROOT / "reports/research/xsmb_ranker_identity_ablation_2022_2026"
WITH_ID = "ranker_with_id"
WITHOUT_ID = "ranker_without_id"
FREQUENCY = "frequency_90d"


def ranker_features(x: pd.DataFrame, *, with_id: bool) -> pd.DataFrame:
    if "number_id" not in x or "candidate_tens" not in x or "candidate_units" not in x:
        raise ValueError("Required identity and digit features are missing.")
    result = x if with_id else x.drop(columns="number_id")
    if ("number_id" in result) != with_id:
        raise AssertionError("Identity ablation failed.")
    return result


def fit_ranker(x: pd.DataFrame, labels: np.ndarray, groups: np.ndarray,
               config: dict, *, with_id: bool) -> LGBMRanker:
    spec = config["objective"]

    def objective(y_true, y_pred):
        return soft_topk_objective(y_true, y_pred, k=config["top_k"],
                                   temperature=spec["soft_selection_temperature"],
                                   hessian_floor=spec["hessian_floor"])

    model = LGBMRanker(objective=objective, **config["model_parameters"])
    model.fit(ranker_features(x, with_id=with_id), labels, group=groups,
              categorical_feature=["number_id"] if with_id else [])
    return model


def fit_diagnostics(model: LGBMRanker, x: pd.DataFrame, labels: np.ndarray,
                    config: dict) -> dict:
    values = labels.reshape(-1, 100)
    scores = model.predict(x).reshape(-1, 100)
    spec = config["objective"]

    def soft_mean(s):
        probabilities = soft_topk_probabilities(s, k=config["top_k"],
                                                temperature=spec["soft_selection_temperature"])
        return float((probabilities * values).sum(axis=1).mean())

    order = np.argsort(-scores, axis=1, kind="stable")[:, :config["top_k"]]
    return {"initial_train_soft_occurrences_per_draw": soft_mean(np.zeros_like(scores)),
            "final_train_soft_occurrences_per_draw": soft_mean(scores),
            "final_train_hard_occurrences_per_draw": float(np.take_along_axis(values, order, axis=1).sum(axis=1).mean()),
            "train_score_sd": float(scores.std()),
            "trees": int(model.booster_.num_trees())}


def replay(dataset: pd.DataFrame, frequency: pd.DataFrame,
           eligible: pd.DatetimeIndex, config: dict):
    rows, fits = [], []
    dates = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    origin = pd.DatetimeIndex(dataset.index.get_level_values(0))
    feature_columns = dataset.columns.drop(COUNT_TARGET)
    for target in eligible:
        picks = rank_before_target(dates, counts, target, 90)[:config["top_k"]]
        actual = frequency.loc[target, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
        rows.append({"date": target.strftime("%Y-%m-%d"), "year": target.year,
                     "strategy": FREQUENCY, "picks": " ".join(f"{n:02d}" for n in picks),
                     "paid_occurrences": int(actual[picks].sum())})
    for year in range(config["test_start_year"], config["test_end_year"] + 1):
        boundary = pd.Timestamp(year, 1, 1)
        x, labels, groups, train_origins = training_at_boundary(dataset, boundary, config)
        targets = eligible[eligible.year == year]
        inference = dataset.loc[origin.isin(targets - pd.Timedelta(days=1)), feature_columns].sort_index().astype(float)
        inference_origins = pd.DatetimeIndex(inference.index.get_level_values(0).unique())
        if (len(inference) != 100 * len(targets)
                or not inference_origins.equals(targets - pd.Timedelta(days=1))
                or inference.columns.tolist() != x.columns.tolist()):
            raise ValueError(f"Inference date or feature mismatch in {year}.")
        actual = frequency.loc[targets, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
        for name, with_id in ((WITH_ID, True), (WITHOUT_ID, False)):
            print(f"Fitting {name} for {year}: {len(groups)} prior draws", flush=True)
            features = ranker_features(x, with_id=with_id)
            model = fit_ranker(x, labels, groups, config, with_id=with_id)
            diagnostics = fit_diagnostics(model, features, labels, config)
            scores = model.predict(ranker_features(inference, with_id=with_id)).reshape(-1, 100)
            if not np.isfinite(scores).all():
                raise ValueError(f"Invalid {name} scores for {year}.")
            picks = np.argsort(-scores, axis=1, kind="stable")[:, :config["top_k"]]
            for target, chosen, observed in zip(targets, picks, actual):
                rows.append({"date": target.strftime("%Y-%m-%d"), "year": year,
                             "strategy": name, "picks": " ".join(f"{n:02d}" for n in chosen),
                             "paid_occurrences": int(observed[chosen].sum())})
            fits.append({"test_year": year, "strategy": name, "training_groups": len(groups),
                         "feature_columns": len(features.columns),
                         "training_label_start": (train_origins.min() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                         "training_label_end": (train_origins.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                         "test_draws": len(targets), **diagnostics})
    return pd.DataFrame(rows), pd.DataFrame(fits)


def pick_concentration(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (year, strategy), group in daily.groupby(["year", "strategy"]):
        frequencies = group.picks.value_counts()
        rows.append({"year": int(year), "strategy": strategy,
                     "unique_top3_sets": int(group.picks.nunique()),
                     "modal_top3": str(frequencies.index[0]),
                     "modal_days": int(frequencies.iloc[0]),
                     "modal_share": float(frequencies.iloc[0] / len(group))})
    for strategy, group in daily.groupby("strategy"):
        frequencies = group.picks.value_counts()
        rows.append({"year": "overall", "strategy": strategy,
                     "unique_top3_sets": int(group.picks.nunique()),
                     "modal_top3": str(frequencies.index[0]),
                     "modal_days": int(frequencies.iloc[0]),
                     "modal_share": float(frequencies.iloc[0] / len(group))})
    return pd.DataFrame(rows)


def summarize(daily: pd.DataFrame, config: dict):
    expected = set(daily.loc[daily.strategy.eq(FREQUENCY), "date"])
    if set(daily.strategy) != set(config["arms"]):
        raise ValueError("Missing ablation arm.")
    for name, group in daily.groupby("strategy"):
        if len(group) != len(expected) or set(group.date) != expected:
            raise ValueError(f"Unequal eligible dates for {name}.")
    yearly = pd.DataFrame([{"year": int(year), "strategy": name, **metrics(group)}
                           for (year, name), group in daily.groupby(["year", "strategy"], sort=True)])
    overall = pd.DataFrame([{"strategy": name, **metrics(group)} for name, group in daily.groupby("strategy")])
    pivot = daily.pivot(index="date", columns="strategy", values="paid_occurrences")
    paired = []
    spec = config["paired_uncertainty"]
    for left, right in ((WITHOUT_ID, WITH_ID), (WITHOUT_ID, FREQUENCY), (WITH_ID, FREQUENCY)):
        delta = (pivot[left] - pivot[right]).to_numpy(dtype=float)
        low, high = block_bootstrap_mean_interval(delta,
            block_length=spec["block_length_observed_draws"], n_resamples=spec["resamples"],
            confidence=spec["confidence"], seed=spec["seed"])
        paired.append({"contrast": f"{left}_minus_{right}",
                       "mean_occurrence_delta_per_draw": float(delta.mean()),
                       "block95_low": low, "block95_high": high,
                       "paid_occurrence_delta": int(delta.sum()),
                       "net_profit_delta_vnd": int(delta.sum() * config["gross_payout_per_occurrence_vnd"])})
    return yearly, overall, pd.DataFrame(paired)


def write_report(output: Path, config: dict, yearly: pd.DataFrame, overall: pd.DataFrame,
                 paired: pd.DataFrame, concentration: pd.DataFrame, fits: pd.DataFrame,
                 provenance: dict) -> None:
    names = config["arms"]
    lines = ["# XSMB direct-ranker candidate-identity ablation", "", "## Frozen protocol", "",
             "The configuration was written before replay. The two rankers share the original smooth Top-3 occurrence objective, LightGBM parameters, 365-calendar-day target-label windows, complete 100-number draw groups, annual January 1 refits, causal inputs, 1,745 target dates, and stable score ties. The sole ablation removes `number_id`; candidate tens/units and all other historical count and ordered-prize features remain. Both rankers are fitted afresh in this run. Daily 90-day frequency Top-3 is the external benchmark.", "",
             "The repository payout assumption is 27,000 VND stake per selected ending per draw and 99,000 VND gross per paid occurrence, including repeated endings. No stake refund is added. All three arms use the same per-occurrence payout reconciliation through `src.diagnostics.evaluate_payouts`. These are repository assumptions, not externally verified betting terms.", "",
             "The predeclared improvement criterion is strictly more overall paid occurrences, which equals higher net profit and ROI under equal stake. If the no-ID ranker improves, the next step is a separate exploratory tens/units shrinkage model. Otherwise, ranker work stops and frequency remains the benchmark. Yearly variation and concentration are diagnostics.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. Eligible dates: {provenance['eligible_dates']:,}; last date: {provenance['last_test_date']}.", "",
             "## Yearly Top-3 payout", "",
             "| Year | Rule | Paid occurrences | Net VND | ROI | Max drawdown VND | Unique Top-3 sets | Modal set share |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for year in sorted(yearly.year.unique()):
        for name in names:
            row = yearly.loc[yearly.year.eq(year) & yearly.strategy.eq(name)].iloc[0]
            c = concentration.loc[concentration.year.astype(str).eq(str(year)) & concentration.strategy.eq(name)].iloc[0]
            lines.append(f"| {year} | {name} | {int(row.paid_occurrences)} | {int(row.net_profit_vnd):+,} | {100*row.roi:+.2f}% | {int(row.max_drawdown_vnd):,} | {int(c.unique_top3_sets)} | {100*c.modal_share:.1f}% |")
    lines += ["", "## Overall", "",
              "| Rule | Coverage | Paid occurrences | Stake VND | Receipts VND | Net VND | ROI | Max drawdown VND | Unique Top-3 sets | Modal set share |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        row = overall.loc[overall.strategy.eq(name)].iloc[0]
        c = concentration.loc[concentration.year.astype(str).eq("overall") & concentration.strategy.eq(name)].iloc[0]
        lines.append(f"| {name} | {int(row.forecast_draws)}/{int(row.eligible_draws)} | {int(row.paid_occurrences):,} | {int(row.stake_vnd):,} | {int(row.receipts_vnd):,} | {int(row.net_profit_vnd):+,} | {100*row.roi:+.2f}% | {int(row.max_drawdown_vnd):,} | {int(c.unique_top3_sets)} | {100*c.modal_share:.1f}% |")
    lines += ["", "## Paired contrasts", "",
              "Descriptive 95% circular bootstrap intervals use 14-observed-draw blocks of same-date paid-occurrence differences. They do not account for previous research choices on overlapping dates.", "",
              "| Contrast | Paid occurrence difference | Mean difference/draw | 95% block interval | Net VND difference |",
              "|---|---:|---:|---:|---:|"]
    for row in paired.itertuples():
        lines.append(f"| {row.contrast} | {row.paid_occurrence_delta:+} | {row.mean_occurrence_delta_per_draw:+.4f} | [{row.block95_low:+.4f}, {row.block95_high:+.4f}] | {row.net_profit_delta_vnd:+,} |")
    lines += ["", "## Fit and pick diagnostics", "",
              "| Ranker | Mean initial soft paid/draw | Mean final soft paid/draw | Mean final hard paid/draw | Features |",
              "|---|---:|---:|---:|---:|"]
    for name in (WITH_ID, WITHOUT_ID):
        group = fits.loc[fits.strategy.eq(name)]
        lines.append(f"| {name} | {group.initial_train_soft_occurrences_per_draw.mean():.3f} | {group.final_train_soft_occurrences_per_draw.mean():.3f} | {group.final_train_hard_occurrences_per_draw.mean():.3f} | {int(group.feature_columns.iloc[0])} |")
    lines += ["", "The per-year and overall pick-concentration tables are also saved as `concentration.csv`. Digit features can still encode a candidate's identity indirectly; this ablation removes the explicit categorical ID column only.", ""]
    outcomes = overall.set_index("strategy")
    improved = outcomes.loc[WITHOUT_ID, "paid_occurrences"] > outcomes.loc[WITH_ID, "paid_occurrences"]
    verdict = ("The no-ID ranker improved under the frozen criterion. Build a separately identified exploratory model using shrunk tens/units effects."
               if improved else
               "The no-ID ranker did not improve under the frozen criterion. Drop the ranker objective and retain daily 90-day frequency as the benchmark; do not tune this failed objective further.")
    lines += ["## Decision", "", verdict, ""]
    follow_on = output.parent / "xsmb_tens_units_shrinkage_2022_2026" / "report.md"
    if improved and follow_on.exists():
        lines += ["The conditional follow-on is complete: [shrunk tens/units results](../xsmb_tens_units_shrinkage_2022_2026/report.md). The structured rule trailed frequency, so frequency remains the benchmark.", ""]
    lines += [
              "## Reproduce", "", "From the repository root in PowerShell:", "", "```powershell",
              ".venv/Scripts/python.exe -m unittest tests.test_xsmb_ranker_identity_ablation -v",
              ".venv/Scripts/python.exe -m scripts.research.xsmb_ranker_identity_ablation", "```", "",
              "Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `concentration.csv`, `annual_fits.csv`, `provenance.json`. Production behavior is unchanged.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["refit_cadence"] != "annual_january_1" or config["arms"] != [FREQUENCY, WITH_ID, WITHOUT_ID]:
        raise ValueError("Unexpected ablation protocol.")
    source = ROOT / config["source"]
    raw = XSMBDataLoader(url=source.resolve().as_uri()).load_data()
    frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    start = pd.Timestamp(config["test_start_year"] - 1, 1, 1) - pd.Timedelta(days=365)
    print("Building causal prize features", flush=True)
    dataset = build_prize_feature_dataset(raw, include_unlabeled=True, start=start)
    eligible = eligible_dates(frequency, dataset, config)
    raw_daily, fits = replay(dataset, frequency, eligible, config)
    daily = add_payouts(raw_daily, frequency, config)
    yearly, overall, paired = summarize(daily, config)
    concentration = pick_concentration(daily)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("daily", daily), ("yearly", yearly), ("overall", overall),
                        ("paired", paired), ("concentration", concentration), ("annual_fits", fits)):
        frame.to_csv(args.output / f"{name}.csv", index=False)
    provenance = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  "eligible_dates": len(eligible), "last_test_date": eligible.max().strftime("%Y-%m-%d"),
                  "with_id_features": int(fits.loc[fits.strategy.eq(WITH_ID), "feature_columns"].iloc[0]),
                  "without_id_features": int(fits.loc[fits.strategy.eq(WITHOUT_ID), "feature_columns"].iloc[0]),
                  "payout_reconciled_with": "src.diagnostics.evaluate_payouts: per_occurrence"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, config, yearly, overall, paired, concentration, fits, provenance)
    print(overall.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
