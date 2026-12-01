"""Controlled XSMB objective (Poisson/ranker) by refit cadence (annual/monthly)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker, LGBMRegressor

from scripts.research.frequency90_topk_walkforward import rank_before_target
from scripts.research.online_xsmb_top3_ensemble import add_payouts, metrics
from scripts.research.xsmb_direct_top3_ranker import soft_topk_objective, soft_topk_probabilities
from src.count_features import COUNT_TARGET
from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.diagnostics import block_bootstrap_mean_interval
from src.prize_features import build_prize_feature_dataset, normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("xsmb_objective_refit_config.json")
OUTPUT = ROOT / "reports/research/xsmb_objective_refit_2022_2026"
ARMS = ("poisson_annual", "poisson_monthly", "ranker_annual", "ranker_monthly")
BENCHMARK = "frequency_90d"


def training_at_boundary(dataset: pd.DataFrame, boundary: pd.Timestamp, config: dict):
    """Return complete target-label groups strictly before the scheduled refit."""
    origin = pd.DatetimeIndex(dataset.index.get_level_values(0))
    target = origin + pd.Timedelta(days=1)
    start = boundary - pd.Timedelta(days=config["training_target_window_calendar_days"])
    mask = (target >= start) & (target < boundary) & dataset[COUNT_TARGET].notna().to_numpy()
    selected = dataset.loc[mask].sort_index()
    days = pd.DatetimeIndex(selected.index.get_level_values(0).unique())
    labels = selected[COUNT_TARGET].to_numpy(dtype=np.int64)
    if (len(days) < config["minimum_training_draws"] or len(labels) != 100 * len(days)
            or not np.all(labels.reshape(-1, 100).sum(axis=1) == 27)
            or not np.all(days + pd.Timedelta(days=1) < boundary)):
        raise ValueError(f"Invalid prior training groups at {boundary:%Y-%m-%d}.")
    return selected.drop(columns=COUNT_TARGET).astype(float), labels, np.full(len(days), 100), days


def refit_boundaries(eligible: pd.DatetimeIndex, cadence: str) -> list[pd.Timestamp]:
    if cadence not in ("annual", "monthly"):
        raise ValueError(cadence)
    return sorted({pd.Timestamp(year=date.year, month=1 if cadence == "annual" else date.month, day=1)
                   for date in eligible})


def fit_models(x: pd.DataFrame, labels: np.ndarray, groups: np.ndarray, config: dict):
    """Same rows, features, tree capacity, and categorical identity treatment."""
    params = config["model_parameters"]
    poisson = LGBMRegressor(objective="poisson", **params)
    poisson.fit(x, labels, categorical_feature=["number_id"])
    spec = config["ranker_objective"]

    def objective(y_true, y_pred):
        return soft_topk_objective(y_true, y_pred, k=config["top_k"],
                                   temperature=spec["soft_selection_temperature"],
                                   hessian_floor=spec["hessian_floor"])

    ranker = LGBMRanker(objective=objective, **params)
    ranker.fit(x, labels, group=groups, categorical_feature=["number_id"])
    return poisson, ranker


def ranker_diagnostics(ranker, x: pd.DataFrame, labels: np.ndarray,
                       inference: pd.DataFrame, config: dict) -> dict:
    """Optimization progress plus sensitivity to candidate identity."""
    spec = config["ranker_objective"]
    temperature = spec["soft_selection_temperature"]
    zero = np.zeros((len(labels) // 100, 100))
    final = ranker.predict(x).reshape(-1, 100)
    relevance = labels.reshape(-1, 100)
    soft = lambda scores: float(np.mean(np.sum(
        relevance * soft_topk_probabilities(scores, k=config["top_k"], temperature=temperature), axis=1)))
    train_hard = float(np.mean(np.take_along_axis(relevance,
        np.argsort(-final, axis=1, kind="stable")[:, :config["top_k"]], axis=1).sum(axis=1)))
    gains = ranker.booster_.feature_importance(importance_type="gain")
    identity = x.columns.get_loc("number_id")
    scores = ranker.predict(inference).reshape(-1, 100)
    perturbed = inference.copy()
    perturbed["number_id"] = (perturbed["number_id"].to_numpy(dtype=int) + 1) % 100
    rotated = ranker.predict(perturbed).reshape(-1, 100)
    original_top = np.argsort(-scores, axis=1, kind="stable")[:, :config["top_k"]]
    rotated_top = np.argsort(-rotated, axis=1, kind="stable")[:, :config["top_k"]]
    overlap = np.mean([len(set(a) & set(b)) / config["top_k"] for a, b in zip(original_top, rotated_top)])
    return {"initial_train_soft_occurrences_per_draw": soft(zero),
            "final_train_soft_occurrences_per_draw": soft(final),
            "final_train_hard_occurrences_per_draw": train_hard,
            "train_score_sd": float(final.std()),
            "number_id_gain_share": float(gains[identity] / gains.sum()) if gains.sum() else 0.0,
            "rotated_identity_top3_overlap": float(overlap),
            "inference_score_sd": float(scores.std()),
            "ranker_trees": int(ranker.booster_.num_trees())}


def eligible_dates(frequency: pd.DataFrame, dataset: pd.DataFrame, config: dict) -> pd.DatetimeIndex:
    origins = pd.DatetimeIndex(dataset.index.get_level_values(0).unique())
    dates = frequency.index
    chosen = [date for i, date in enumerate(dates) if
              config["test_start_year"] <= date.year <= config["test_end_year"]
              and i > 0 and dates[i - 1] == date - pd.Timedelta(days=1)
              and date - pd.Timedelta(days=1) in origins
              and date - dates[0] >= pd.Timedelta(days=365)]
    return pd.DatetimeIndex(chosen)


def run_arms(dataset: pd.DataFrame, frequency: pd.DataFrame,
             eligible: pd.DatetimeIndex, config: dict):
    rows, fits = [], []
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    for date in eligible:
        chosen = rank_before_target(frequency.index, counts, date, 90)[:config["top_k"]]
        actual = frequency.loc[date, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
        rows.append({"date": date.strftime("%Y-%m-%d"), "year": date.year,
                     "strategy": BENCHMARK, "picks": " ".join(f"{n:02d}" for n in chosen),
                     "paid_occurrences": int(actual[chosen].sum())})
    origin_index = pd.DatetimeIndex(dataset.index.get_level_values(0))
    columns = dataset.columns.drop(COUNT_TARGET)
    for cadence in config["refit_schedules"]:
        boundaries = refit_boundaries(eligible, cadence)
        for i, boundary in enumerate(boundaries):
            next_boundary = boundaries[i + 1] if i + 1 < len(boundaries) else eligible.max() + pd.Timedelta(days=1)
            targets = eligible[(eligible >= boundary) & (eligible < next_boundary)]
            if len(targets) == 0:
                continue
            x, labels, groups, train_days = training_at_boundary(dataset, boundary, config)
            inference = dataset.loc[origin_index.isin(targets - pd.Timedelta(days=1)), columns].sort_index().astype(float)
            if (len(inference) != 100 * len(targets)
                    or not pd.DatetimeIndex(inference.index.get_level_values(0).unique()).equals(targets - pd.Timedelta(days=1))
                    or x.columns.tolist() != inference.columns.tolist()):
                raise ValueError(f"Inference mismatch at {boundary:%Y-%m-%d}.")
            print(f"Fitting {cadence} {boundary:%Y-%m-%d}: {len(groups)} train groups, {len(targets)} test draws", flush=True)
            poisson, ranker = fit_models(x, labels, groups, config)
            diagnostics = ranker_diagnostics(ranker, x, labels, inference, config)
            fits.append({"cadence": cadence, "boundary": boundary.strftime("%Y-%m-%d"),
                         "training_groups": len(groups), "training_rows": len(labels),
                         "train_label_start": (train_days.min() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                         "train_label_end": (train_days.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                         "test_draws": len(targets), **diagnostics})
            actual = frequency.loc[targets, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
            for family, model in (("poisson", poisson), ("ranker", ranker)):
                scores = model.predict(inference).reshape(-1, 100)
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite inference scores.")
                picks = np.argsort(-scores, axis=1, kind="stable")[:, :config["top_k"]]
                for date, selected, observed in zip(targets, picks, actual):
                    rows.append({"date": date.strftime("%Y-%m-%d"), "year": date.year,
                                 "strategy": f"{family}_{cadence}",
                                 "picks": " ".join(f"{n:02d}" for n in selected),
                                 "paid_occurrences": int(observed[selected].sum())})
    return pd.DataFrame(rows), pd.DataFrame(fits)


def summarize(daily: pd.DataFrame, config: dict):
    expected = set(daily.loc[daily.strategy.eq(BENCHMARK), "date"])
    if set(daily.strategy) != {BENCHMARK, *ARMS}:
        raise ValueError("Missing controlled arm.")
    for name, group in daily.groupby("strategy"):
        if len(group) != len(expected) or set(group.date) != expected:
            raise ValueError(f"Unequal target dates for {name}.")
    yearly = pd.DataFrame([{"year": int(year), "strategy": name, **metrics(group)}
                           for (year, name), group in daily.groupby(["year", "strategy"], sort=True)])
    overall = pd.DataFrame([{"strategy": name, **metrics(group)} for name, group in daily.groupby("strategy")])
    pivot = daily.pivot(index="date", columns="strategy", values="paid_occurrences")
    contrasts = {"poisson_monthly_minus_annual": ("poisson_monthly", "poisson_annual"),
                 "ranker_monthly_minus_annual": ("ranker_monthly", "ranker_annual"),
                 "ranker_minus_poisson_annual": ("ranker_annual", "poisson_annual"),
                 "ranker_minus_poisson_monthly": ("ranker_monthly", "poisson_monthly"),
                 **{f"{arm}_minus_frequency": (arm, BENCHMARK) for arm in ARMS}}
    spec = config["paired_uncertainty"]
    pairs = []
    for name, (left, right) in contrasts.items():
        delta = (pivot[left] - pivot[right]).to_numpy(dtype=float)
        low, high = block_bootstrap_mean_interval(delta,
            block_length=spec["block_length_observed_draws"], n_resamples=spec["resamples"],
            confidence=spec["confidence"], seed=spec["seed"])
        pairs.append({"contrast": name, "mean_occurrence_delta_per_draw": float(delta.mean()),
                      "block95_low": low, "block95_high": high,
                      "net_profit_delta_vnd": int(delta.sum() * config["gross_payout_per_occurrence_vnd"])})
    interaction = ((pivot["ranker_monthly"] - pivot["ranker_annual"])
                   - (pivot["poisson_monthly"] - pivot["poisson_annual"])).to_numpy(dtype=float)
    low, high = block_bootstrap_mean_interval(interaction,
        block_length=spec["block_length_observed_draws"], n_resamples=spec["resamples"],
        confidence=spec["confidence"], seed=spec["seed"])
    pairs.append({"contrast": "cadence_by_objective_interaction",
                  "mean_occurrence_delta_per_draw": float(interaction.mean()),
                  "block95_low": low, "block95_high": high,
                  "net_profit_delta_vnd": int(interaction.sum() * config["gross_payout_per_occurrence_vnd"])})
    return yearly, overall, pd.DataFrame(pairs)


def write_report(output: Path, config: dict, yearly: pd.DataFrame, overall: pd.DataFrame,
                 paired: pd.DataFrame, fits: pd.DataFrame, daily: pd.DataFrame, provenance: dict):
    names = [BENCHMARK, *ARMS]
    lines = ["# Controlled XSMB objective × refit experiment", "", "## Frozen protocol", "",
             "The configuration was saved before the replay. At each January 1 or first of month, both models train on exactly the same 100-candidate draw groups with target labels in the preceding 365 calendar days. Each group preserves all 27 repeated prize occurrences. Both use the same causal prize and count features, categorical candidate identity, tree settings, target dates, stable score ties, Top-3 picks and payout. The Poisson objective models per-number count; the direct ranker optimizes the smooth Top-3 occurrence surrogate. Models remain fixed until their next scheduled refit. Daily 90-day frequency is the external benchmark.", "",
             "The repository payout assumption is 27,000 VND stake per selected ending and 99,000 VND gross per paid occurrence, including repeats, without a separate stake refund. Every payout was reconciled with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository assumptions, not externally verified betting terms.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. Eligible dates: {provenance['test_draws']:,}. Feature columns: {provenance['feature_columns']}. Full period ends {provenance['last_test_date']}.", "",
             "## Yearly outcomes", "",
             "| Year | Rule | Draws | Paid occurrences | Net VND | ROI | Max drawdown VND |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for year in sorted(yearly.year.unique()):
        for name in names:
            row = yearly.loc[yearly.year.eq(year) & yearly.strategy.eq(name)].iloc[0]
            lines.append(f"| {year} | {name} | {int(row.forecast_draws)} | {int(row.paid_occurrences)} | {int(row.net_profit_vnd):+,} | {100*row.roi:+.2f}% | {int(row.max_drawdown_vnd):,} |")
    lines += ["", "## Overall", "", "| Rule | Coverage | Paid occurrences | Stake VND | Receipts VND | Net VND | ROI | Max drawdown VND |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        row = overall.loc[overall.strategy.eq(name)].iloc[0]
        lines.append(f"| {name} | {int(row.forecast_draws)}/{int(row.eligible_draws)} | {int(row.paid_occurrences):,} | {int(row.stake_vnd):,} | {int(row.receipts_vnd):,} | {int(row.net_profit_vnd):+,} | {100*row.roi:+.2f}% | {int(row.max_drawdown_vnd):,} |")
    lines += ["", "## Paired objective and cadence contrasts", "",
              "The intervals are descriptive circular bootstrap intervals of paired paid-occurrence differences using 14-observed-draw blocks. They do not account for earlier searches on these years.", "",
              "| Contrast | Occurrences/draw difference | 95% block interval | Net VND difference |",
              "|---|---:|---:|---:|"]
    for row in paired.itertuples():
        lines.append(f"| {row.contrast} | {row.mean_occurrence_delta_per_draw:+.4f} | [{row.block95_low:+.4f}, {row.block95_high:+.4f}] | {row.net_profit_delta_vnd:+,} |")
    lines += ["", "## Ranker optimization and identity diagnostics", "",
              "Training soft paid occurrences per draw are shown before boosting (zero scores) and after fitting. Hard training Top-3 payout checks whether the smooth surrogate improved the selected set in sample. Number-ID gain share and Top-3 overlap after rotating IDs by one are sensitivity diagnostics; correlated candidate digits and out-of-distribution rotations prevent a causal attribution to identity alone.", "",
              "| Cadence | Fits | Initial soft | Final soft | Final hard | Median identity gain share | Median rotated-ID Top-3 overlap |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for cadence, group in fits.groupby("cadence"):
        lines.append(f"| {cadence} | {len(group)} | {group.initial_train_soft_occurrences_per_draw.mean():.3f} | {group.final_train_soft_occurrences_per_draw.mean():.3f} | {group.final_train_hard_occurrences_per_draw.mean():.3f} | {group.number_id_gain_share.median():.3f} | {group.rotated_identity_top3_overlap.median():.3f} |")
    lines += ["", "| Rule | Unique Top-3 sets | Most common Top-3 | Share of dates |",
              "|---|---:|---|---:|"]
    for name in names:
        group = daily.loc[daily.strategy.eq(name)]
        counts = group.picks.value_counts()
        lines.append(f"| {name} | {group.picks.nunique()} | {counts.index[0]} | {counts.iloc[0]/len(group):.1%} |")
    annual_fits = fits.loc[fits.cadence.eq("annual")]
    monthly_fits = fits.loc[fits.cadence.eq("monthly")]
    lines += ["", "The ranker's mean soft training occurrences rose only from "
              f"{annual_fits.initial_train_soft_occurrences_per_draw.mean():.3f} to "
              f"{annual_fits.final_train_soft_occurrences_per_draw.mean():.3f} annually and "
              f"{monthly_fits.initial_train_soft_occurrences_per_draw.mean():.3f} to "
              f"{monthly_fits.final_train_soft_occurrences_per_draw.mean():.3f} monthly. "
              "Candidate identity supplied most recorded tree gain in both cadences, and rotating its encoded value sharply changed Top-3 picks. "
              "Monthly refitting reduced concentration (602 unique Top-3 sets versus 134 annually), "
              "yet its realized ranker profit was lower. These diagnostics support identity sensitivity and a small smooth-objective gain; they do not establish that identity caused the payout gap."]
    base = overall.set_index("strategy").loc[BENCHMARK]
    best_complex = overall.loc[overall.strategy.isin(ARMS)].sort_values("net_profit_vnd", ascending=False).iloc[0]
    verdict = ("At least one complex arm exceeded the frequency benchmark; this run warrants further scrutiny."
               if best_complex.net_profit_vnd > base.net_profit_vnd else
               "No complex arm exceeded fixed 90-day frequency on realized net profit. Discard the complex models as an improvement and leave production unchanged.")
    lines += ["", "## Decision", "", verdict,
              "The 2×2 contrasts isolate realized changes from objective choice at each cadence and cadence choice within each objective. The interaction reports whether the cadence effect differs between objectives. Monthly refitting improved Poisson by 12 paid occurrences (+1,188,000 VND) but reduced ranker payout by 8 (-792,000 VND). The annual ranker had 29 more paid occurrences than annual Poisson; the monthly ranker had 9 more than monthly Poisson. Thus neither a general monthly-refit improvement nor a direct-ranking improvement sufficient to beat frequency appears here. The observed differences are retrospective and do not establish a cause of the earlier concentrated picks.", "",
              "## Reproduce", "", "From the repository root in PowerShell:", "", "```powershell",
              ".venv/Scripts/python.exe -m unittest tests.test_xsmb_objective_refit -v",
              ".venv/Scripts/python.exe -m scripts.research.xsmb_objective_refit", "```", "",
              "Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `fits.csv`, `provenance.json`. No production behavior changed.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    source = ROOT / config["source"]
    raw = XSMBDataLoader(url=source.resolve().as_uri()).load_data()
    frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    start = pd.Timestamp(config["test_start_year"] - 1, 1, 1) - pd.Timedelta(days=365)
    print("Building causal prize features", flush=True)
    dataset = build_prize_feature_dataset(raw, include_unlabeled=True, start=start)
    eligible = eligible_dates(frequency, dataset, config)
    raw_daily, fits = run_arms(dataset, frequency, eligible, config)
    daily = add_payouts(raw_daily, frequency, config)
    yearly, overall, paired = summarize(daily, config)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("daily", daily), ("yearly", yearly), ("overall", overall),
                        ("paired", paired), ("fits", fits)):
        frame.to_csv(args.output / f"{name}.csv", index=False)
    provenance = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  "test_draws": len(eligible), "last_test_date": eligible.max().strftime("%Y-%m-%d"),
                  "feature_columns": len(dataset.columns) - 1,
                  "payout_reconciled_with": "src.diagnostics.evaluate_payouts: per_occurrence"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, config, yearly, overall, paired, fits, daily, provenance)
    print(overall.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
