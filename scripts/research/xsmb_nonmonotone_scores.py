"""Research-only lag-1, prize-tier digit transitions, and window-search shuffle null."""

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
from src.prize_features import PRIZE_COLUMNS, normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("xsmb_nonmonotone_scores_config.json")
OUTPUT = ROOT / "reports/research/xsmb_nonmonotone_scores_2022_2026"
BASELINE, LAG1, TRANSITION = "frequency_90d", "lag1_count", "tier_digit_transition"
TIERS = ("special", "prize1", "prize2", "prize3", "prize4", "prize5", "prize6", "prize7")
ARMS = (BASELINE, LAG1, TRANSITION)


def tier_positions() -> dict[str, np.ndarray]:
    groups = {}
    for tier in TIERS:
        slots = [i for i, column in enumerate(PRIZE_COLUMNS)
                 if column == tier or column.startswith(tier + "_")]
        if not slots:
            raise ValueError(f"Missing prize tier {tier}.")
        groups[tier] = np.asarray(slots, dtype=int)
    if sorted(np.concatenate(list(groups.values())).tolist()) != list(range(27)):
        raise ValueError("Prize tiers do not partition the 27 paid slots.")
    return groups


def prize_tails(prizes: pd.DataFrame) -> np.ndarray:
    tails = prizes.loc[:, list(PRIZE_COLUMNS)].apply(lambda col: col.str[-2:].astype(int)).to_numpy(dtype=np.int16)
    if tails.shape != (len(prizes), 27) or ((tails < 0) | (tails > 99)).any():
        raise ValueError("Expected all 27 two-digit prize endings.")
    return tails


def transition_cumulative(dates: pd.DatetimeIndex, tails: np.ndarray,
                          groups: dict[str, np.ndarray]) -> np.ndarray:
    """Cumulative same-slot, consecutive-calendar-draw digit transitions by tier."""
    if tails.shape != (len(dates), 27):
        raise ValueError("Prize tails must align with observed dates.")
    increments = np.zeros((len(dates), len(TIERS), 2, 10, 10), dtype=np.int16)
    digits = (tails // 10, tails % 10)
    for i in range(1, len(dates)):
        if dates[i] - dates[i - 1] != pd.Timedelta(days=1):
            continue
        for t, tier in enumerate(TIERS):
            slots = groups[tier]
            for axis, digit in enumerate(digits):
                np.add.at(increments[i, t, axis], (digit[i - 1, slots], digit[i, slots]), 1)
    cumulative = np.empty((len(dates) + 1, len(TIERS), 2, 10, 10), dtype=np.int32)
    cumulative[0] = 0
    np.cumsum(increments, axis=0, dtype=np.int32, out=cumulative[1:])
    return cumulative


def transition_score_before_target(dates: pd.DatetimeIndex, tails: np.ndarray,
                                   cumulative: np.ndarray, target: pd.Timestamp,
                                   config: dict, groups: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """Expected paid slot counts from prior tier-specific digit transitions only."""
    stop = dates.searchsorted(target, side="left")
    start = dates.searchsorted(target - pd.Timedelta(days=config["digit_transition"]["training_window_calendar_days"]), side="left")
    if stop == 0 or dates[stop - 1] != target - pd.Timedelta(days=1):
        raise ValueError("Transition forecast requires the immediately previous draw.")
    transitions = cumulative[stop] - cumulative[start]
    prior = config["digit_transition"]["uniform_prior_transitions_per_conditioning_digit"]
    minimum = config["digit_transition"]["minimum_training_transitions_per_tier"]
    if prior <= 0 or minimum < 1:
        raise ValueError("Invalid frozen digit-transition settings.")
    scores = np.zeros((10, 10), dtype=float)
    training_by_tier = {}
    for t, tier in enumerate(TIERS):
        tens_counts, units_counts = transitions[t]
        n_transitions = int(tens_counts.sum())
        if n_transitions < minimum or int(units_counts.sum()) != n_transitions:
            raise ValueError(f"Insufficient prior transition history for {tier} at {target:%Y-%m-%d}.")
        training_by_tier[tier] = n_transitions
        tens_probs = (tens_counts + prior / 10) / (tens_counts.sum(axis=1, keepdims=True) + prior)
        units_probs = (units_counts + prior / 10) / (units_counts.sum(axis=1, keepdims=True) + prior)
        for slot in groups[tier]:
            previous = int(tails[stop - 1, slot])
            scores += np.outer(tens_probs[previous // 10], units_probs[previous % 10])
    result = scores.ravel()
    if not np.isfinite(result).all() or not np.isclose(result.sum(), 27):
        raise ValueError("Digit-transition expected slot counts must sum to 27.")
    return result, training_by_tier


def paired_dates(frequency: pd.DataFrame, reference: pd.DataFrame, config: dict) -> pd.DatetimeIndex:
    expected = reference.loc[reference.strategy.eq(BASELINE)].sort_values("date").reset_index(drop=True)
    targets = pd.DatetimeIndex(pd.to_datetime(expected.date))
    dates = frequency.index
    positions = dates.get_indexer(targets)
    if (len(targets) != 1745 or targets.min() != pd.Timestamp("2022-01-01")
            or targets.max() != pd.Timestamp("2026-11-05") or not targets.is_unique
            or (positions <= 0).any()
            or not np.all(dates[positions - 1] == targets - pd.Timedelta(days=1))
            or targets[0] - dates[0] < pd.Timedelta(days=365)):
        raise ValueError("Reference benchmark does not match the frozen eligible date set.")
    return targets


def replay(prizes: pd.DataFrame, frequency: pd.DataFrame, reference: pd.DataFrame,
           config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = frequency.index
    counts = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int64)
    if not np.all(counts.sum(axis=1) == 27) or not prizes.index.equals(dates):
        raise ValueError("Prize source and frequency counts must align and preserve 27 slots.")
    targets = paired_dates(frequency, reference, config)
    expected = reference.loc[reference.strategy.eq(BASELINE)].sort_values("date").reset_index(drop=True)
    groups = tier_positions()
    tails = prize_tails(prizes)
    cumulative = transition_cumulative(dates, tails, groups)
    rows, tier_rows = [], []
    for i, target in enumerate(targets):
        pos = dates.get_loc(target)
        baseline = rank_before_target(dates, counts, target, 90)[:config["top_k"]]
        lag1 = np.argsort(-counts[pos - 1], kind="stable")[:config["top_k"]]
        transition_scores, training = transition_score_before_target(dates, tails, cumulative, target, config, groups)
        digit = np.argsort(-transition_scores, kind="stable")[:config["top_k"]]
        selected = {BASELINE: baseline, LAG1: lag1, TRANSITION: digit}
        actual = counts[pos]
        if (" ".join(f"{n:02d}" for n in baseline) != expected.loc[i, "picks"]
                or int(actual[baseline].sum()) != int(expected.loc[i, "paid_occurrences"])):
            raise ValueError(f"Recomputed 90-day baseline mismatch on {target:%Y-%m-%d}.")
        for name, picks in selected.items():
            paid = int(actual[picks].sum())
            tier_paid = {tier: int(np.isin(tails[pos, slots], picks).sum()) for tier, slots in groups.items()}
            if sum(tier_paid.values()) != paid:
                raise ValueError("Tier paid counts do not reconcile with total payout.")
            rows.append({"date": target.strftime("%Y-%m-%d"), "year": target.year,
                         "strategy": name, "picks": " ".join(f"{n:02d}" for n in picks),
                         "paid_occurrences": paid,
                         "changed_top3_set": set(picks) != set(baseline),
                         "minimum_tier_training_transitions": min(training.values())})
            for tier, tier_count in tier_paid.items():
                tier_rows.append({"date": target.strftime("%Y-%m-%d"), "year": target.year,
                                  "strategy": name, "tier": tier,
                                  "paid_occurrences": tier_count, "slots_per_draw": len(groups[tier])})
    return pd.DataFrame(rows), pd.DataFrame(tier_rows)


def window_occurrences(dates: pd.DatetimeIndex, counts: np.ndarray,
                       targets: pd.DatetimeIndex, windows: list[int], k: int) -> dict[int, int]:
    """Evaluate every window on one whole-draw timeline, with stable lower-ID ties."""
    positions = dates.get_indexer(targets)
    if (positions < 0).any() or counts.shape != (len(dates), 100):
        raise ValueError("Invalid date-shuffle timeline.")
    cumulative = np.empty((len(dates) + 1, 100), dtype=np.int32)
    cumulative[0] = 0
    np.cumsum(counts, axis=0, dtype=np.int32, out=cumulative[1:])
    observed = counts[positions]
    result = {}
    for window in windows:
        start = dates.searchsorted(targets - pd.Timedelta(days=window), side="left")
        if (positions <= start).any():
            raise ValueError(f"Empty prior history for window {window}.")
        rates = cumulative[positions] - cumulative[start]
        picks = np.argsort(-rates, axis=1, kind="stable")[:, :k]
        result[window] = int(np.take_along_axis(observed, picks, axis=1).sum())
    return result


def summarize_shuffle_null(frame: pd.DataFrame, observed: dict[int, int],
                           windows: list[int]) -> dict:
    """Summarize the fixed 90-day comparison separately from window selection."""
    fixed = frame["paid_90d"]
    best = frame["best_paid_occurrences"]
    best_observed = max(windows, key=lambda window: (observed[window], -window))
    n = len(frame)
    if n == 0:
        raise ValueError("The shuffle distribution is empty.")
    return {"observed_paid_by_window": {str(window): observed[window] for window in windows},
            "observed_fixed_90d_paid_occurrences": observed[90],
            "null_fixed_90d_mean_paid_occurrences": float(fixed.mean()),
            "null_fixed_90d_p95_paid_occurrences": float(fixed.quantile(.95)),
            "null_fixed_90d_at_least_observed": int(fixed.ge(observed[90]).sum()),
            "empirical_fixed_90d_tail_probability": float((1 + fixed.ge(observed[90]).sum()) / (n + 1)),
            "observed_best_window_days": best_observed,
            "observed_best_paid_occurrences": observed[best_observed],
            "null_best_mean_paid_occurrences": float(best.mean()),
            "null_best_median_paid_occurrences": float(best.median()),
            "null_best_p95_paid_occurrences": float(best.quantile(.95)),
            "null_best_max_paid_occurrences": int(best.max()),
            "null_best_at_least_observed": int(best.ge(observed[best_observed]).sum()),
            "empirical_best_window_tail_probability": float((1 + best.ge(observed[best_observed]).sum()) / (n + 1)),
            "permutations": n}


def date_shuffle_null(frequency: pd.DataFrame, targets: pd.DatetimeIndex,
                      config: dict) -> tuple[pd.DataFrame, dict]:
    """Shuffle intact 27-slot draw histograms; tiers move with their source draw."""
    spec = config["date_shuffle_null"]
    windows = spec["windows_calendar_days"]
    if windows != [7, 14, 30, 60, 90, 180, 365] or spec["permutations"] < 1:
        raise ValueError("Unexpected frozen null settings.")
    dates = frequency.index
    original = frequency.loc[:, NUMBER_COLUMNS].to_numpy(dtype=np.int16)
    observed = window_occurrences(dates, original, targets, windows, config["top_k"])
    year_positions = [np.flatnonzero(dates.year == year) for year in np.unique(dates.year)]
    rng = np.random.default_rng(spec["seed"])
    rows = []
    for iteration in range(spec["permutations"]):
        shuffled = original.copy()
        for positions in year_positions:
            shuffled[positions] = original[rng.permutation(positions)]
        if not np.all(shuffled.sum(axis=1) == 27):
            raise AssertionError("Whole-draw shuffle did not preserve 27 paid slots.")
        values = window_occurrences(dates, shuffled, targets, windows, config["top_k"])
        best = max(windows, key=lambda window: (values[window], -window))
        rows.append({"permutation": iteration + 1, "best_window_days": best,
                     "best_paid_occurrences": values[best],
                     **{f"paid_{window}d": values[window] for window in windows}})
        if (iteration + 1) % 100 == 0:
            print(f"Completed {iteration + 1}/{spec['permutations']} whole-draw shuffles", flush=True)
    frame = pd.DataFrame(rows)
    return frame, summarize_shuffle_null(frame, observed, windows)


def summarize(daily: pd.DataFrame, tier_daily: pd.DataFrame,
              config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    expected = set(daily.loc[daily.strategy.eq(BASELINE), "date"])
    if set(daily.strategy) != set(ARMS):
        raise ValueError("Missing nonmonotone score or benchmark.")
    for name, group in daily.groupby("strategy"):
        if len(group) != len(expected) or set(group.date) != expected:
            raise ValueError(f"Unequal target dates for {name}.")
    yearly = pd.DataFrame([{"year": int(year), "strategy": name, **metrics(group)}
                           for (year, name), group in daily.groupby(["year", "strategy"], sort=True)])
    overall = pd.DataFrame([{"strategy": name, **metrics(group)} for name, group in daily.groupby("strategy")])
    pivot = daily.pivot(index="date", columns="strategy", values="paid_occurrences")
    spec = config["paired_uncertainty"]
    paired = []
    for name in (LAG1, TRANSITION):
        difference = (pivot[name] - pivot[BASELINE]).to_numpy(dtype=float)
        low, high = block_bootstrap_mean_interval(difference,
            block_length=spec["block_length_observed_draws"], n_resamples=spec["resamples"],
            confidence=spec["confidence"], seed=spec["seed"])
        paired.append({"strategy": name, "benchmark": BASELINE,
                       "paid_occurrence_delta": int(difference.sum()),
                       "mean_occurrence_delta_per_draw": float(difference.mean()),
                       "block95_low": low, "block95_high": high,
                       "net_profit_delta_vnd": int(difference.sum() * config["gross_payout_per_occurrence_vnd"])})
    changed = daily.groupby(["year", "strategy"]).agg(
        eligible_draws=("date", "size"), changed_top3_sets=("changed_top3_set", "sum"),
        minimum_tier_training_transitions=("minimum_tier_training_transitions", "min")).reset_index()
    tier_yearly = tier_daily.groupby(["year", "strategy", "tier"], as_index=False).agg(
        paid_occurrences=("paid_occurrences", "sum"), draws=("date", "size"),
        slots_per_draw=("slots_per_draw", "first"))
    tier_overall = tier_daily.groupby(["strategy", "tier"], as_index=False).agg(
        paid_occurrences=("paid_occurrences", "sum"), draws=("date", "size"),
        slots_per_draw=("slots_per_draw", "first"))
    tier_overall.insert(0, "year", "overall")
    tier_summary = pd.concat([tier_yearly, tier_overall], ignore_index=True)
    for name, group in tier_summary.groupby(["year", "strategy"]):
        target = overall.loc[overall.strategy.eq(name[1]), "paid_occurrences"].iloc[0] if name[0] == "overall" else yearly.loc[yearly.year.eq(name[0]) & yearly.strategy.eq(name[1]), "paid_occurrences"].iloc[0]
        if int(group.paid_occurrences.sum()) != int(target):
            raise ValueError(f"Prize-tier payout mismatch for {name}.")
    return yearly, overall, pd.DataFrame(paired), changed, tier_summary


def write_report(output: Path, config: dict, yearly: pd.DataFrame, overall: pd.DataFrame,
                 paired: pd.DataFrame, changed: pd.DataFrame, tier_summary: pd.DataFrame,
                 null: dict, provenance: dict) -> None:
    lines = ["# XSMB nonmonotone score comparison and date-shuffle null", "", "## Frozen protocol", "",
             "All three forecasts use identical eligible target dates from 2022-01-01 through 2026-11-05, three distinct endings, repeated paid occurrence counts, ascending-ending score ties, and the same payout calculation. The fixed external benchmark is the preceding 90-calendar-day pooled ending count. Lag-1 ranks exact counts from the immediately previous observed draw. The digit-wheel score uses only same-slot tens and units transitions within each of the eight prize tiers: transition target dates in the preceding 365 calendar days, 200 uniform pseudo-transitions per conditioning digit and axis, separate tens and units conditional distributions, and a product score for each of the 27 previous-draw slots. Their expected counts sum to 27. It does not use pooled ending counts. All transition labels precede each forecast target.", "",
             "The separate null permutes whole 27-prize draws among observed date slots within each calendar year. The implementation shuffles each draw's intact 100-ending count histogram, which is sufficient for these frequency rankings and occurrence payouts and is equivalent to moving all 27 original prize values together. Thus no prizes are reassigned between draws or tiers; annual marginals, multiplicities, and the missing-date pattern remain fixed. Each of 500 shuffled timelines chooses its own best window from 7, 14, 30, 60, 90, 180, and 365 calendar days using Top-3 paid occurrences on the same target dates. This randomization diagnostic accounts for choosing the best of these seven windows; it does not account for the larger history of model search. No null ranking is deployed.", "",
             "Payout assumption: 27,000 VND stake per ending and 99,000 VND gross per paid occurrence, including repeats, with no separate stake refund. Every arm reconciles with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository assumptions, not externally verified betting terms. All settings were written before replay; K, coverage, and production behavior are unchanged.", "",
             f"Source SHA-256: `{provenance['source_sha256']}`. Reference daily SHA-256: `{provenance['reference_daily_sha256']}`. Config SHA-256: `{provenance['config_sha256']}`. The recomputed 90-day benchmark matches the reference picks and paid occurrences exactly.", "",
             "## Yearly Top-3 payout", "", "| Year | Rule | Paid occurrences | Net VND | ROI | Max drawdown VND | Changed Top-3 sets |",
             "|---|---|---:|---:|---:|---:|"]
    for year in sorted(yearly.year.unique()):
        for name in ARMS:
            row = yearly.loc[yearly.year.eq(year) & yearly.strategy.eq(name)].iloc[0]
            changed_row = changed.loc[changed.year.eq(year) & changed.strategy.eq(name)].iloc[0]
            lines.append(f"| {year} | {name} | {int(row.paid_occurrences)} | {int(row.net_profit_vnd):+,} | {100*row.roi:+.2f}% | {int(row.max_drawdown_vnd):,} | {int(changed_row.changed_top3_sets)}/{int(changed_row.eligible_draws)} |")
    lines += ["", "## Overall", "", "| Rule | Coverage | Paid occurrences | Net VND | ROI | Max drawdown VND | Changed Top-3 sets |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ARMS:
        row = overall.loc[overall.strategy.eq(name)].iloc[0]
        changes = int(changed.loc[changed.strategy.eq(name), "changed_top3_sets"].sum())
        lines.append(f"| {name} | {int(row.forecast_draws)}/{int(row.eligible_draws)} | {int(row.paid_occurrences)} | {int(row.net_profit_vnd):+,} | {100*row.roi:+.2f}% | {int(row.max_drawdown_vnd):,} | {changes}/{int(row.eligible_draws)} |")
    lines += ["", "## Paired differences from 90-day frequency", "",
              "Descriptive 95% circular 14-observed-draw block intervals use same-date paid-occurrence differences. They do not correct for earlier model searches.", "",
              "| Rule | Paid occurrence delta | Net VND delta | Mean delta/draw | 95% block interval |",
              "|---|---:|---:|---:|---:|"]
    for row in paired.itertuples():
        lines.append(f"| {row.strategy} | {row.paid_occurrence_delta:+} | {row.net_profit_delta_vnd:+,} | {row.mean_occurrence_delta_per_draw:+.4f} | [{row.block95_low:+.4f}, {row.block95_high:+.4f}] |")
    lines += ["", "## Prize-tier paid occurrences", "",
              "The tier counts preserve repeated paid slots. The complete year-by-tier table for all arms is in `paid_by_tier.csv`; the transition score totals are:", "",
              "| Tier | Slots/draw | Transition paid occurrences | 90-day frequency paid occurrences |",
              "|---|---:|---:|---:|"]
    for tier in TIERS:
        sub = tier_summary.loc[tier_summary.year.eq("overall") & tier_summary.tier.eq(tier)]
        trans = sub.loc[sub.strategy.eq(TRANSITION)].iloc[0]
        base = sub.loc[sub.strategy.eq(BASELINE)].iloc[0]
        lines.append(f"| {tier} | {int(trans.slots_per_draw)} | {int(trans.paid_occurrences)} | {int(base.paid_occurrences)} |")
    lines += ["", "Transition-score paid occurrences by year and tier:", "",
              "| Year | special | prize1 | prize2 | prize3 | prize4 | prize5 | prize6 | prize7 | Total |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for year in sorted(yearly.year.unique()):
        sub = tier_summary.loc[tier_summary.year.eq(year) & tier_summary.strategy.eq(TRANSITION)]
        counts = [int(sub.loc[sub.tier.eq(tier), "paid_occurrences"].iloc[0]) for tier in TIERS]
        lines.append(f"| {year} | " + " | ".join(str(value) for value in counts) + f" | {sum(counts)} |")
    observed = null["observed_paid_by_window"]
    lines += ["", "## Fixed 90-day within-year draw-shuffle null", "",
              f"The observed fixed 90-day Top-3 paid {null['observed_fixed_90d_paid_occurrences']} occurrences. Its 500 shuffled paid-occurrence totals have mean {null['null_fixed_90d_mean_paid_occurrences']:.1f} and 95th percentile {null['null_fixed_90d_p95_paid_occurrences']:.1f}. {null['null_fixed_90d_at_least_observed']} of {null['permutations']} shuffles paid at least the observed total, so the add-one tail probability is ({null['null_fixed_90d_at_least_observed']} + 1) / ({null['permutations']} + 1) = {null['empirical_fixed_90d_tail_probability']:.5f}. This comparison holds the 90-day window fixed within the null and does not correct for having selected that window during earlier research.", "",
              "## Separate best-of-seven window-selection diagnostic", "",
              "| Window days | Observed paid occurrences |", "|---:|---:|"]
    for window in config["date_shuffle_null"]["windows_calendar_days"]:
        lines.append(f"| {window} | {observed[str(window)]} |")
    lines += ["", f"The observed best of these windows was {null['observed_best_window_days']} days with {null['observed_best_paid_occurrences']} paid occurrences. Across {null['permutations']} within-year whole-draw shuffles, the best-window null mean was {null['null_best_mean_paid_occurrences']:.1f}, median {null['null_best_median_paid_occurrences']:.1f}, 95th percentile {null['null_best_p95_paid_occurrences']:.1f}, and maximum {null['null_best_max_paid_occurrences']}. {null['null_best_at_least_observed']} shuffles reached or exceeded the observed best, giving an add-one tail probability of {null['empirical_best_window_tail_probability']:.4f}. This selection diagnostic is conditional on exchangeability of draw order within years; it does not account for the larger history of model search or establish future profit.", ""]
    best_rule = overall.loc[overall.strategy.isin((LAG1, TRANSITION))].sort_values("paid_occurrences", ascending=False).iloc[0]
    base = overall.loc[overall.strategy.eq(BASELINE)].iloc[0]
    decision = ("At least one alternative score exceeded the 90-day benchmark on realized Top-3 payout. A fresh holdout is needed before any model change."
                if best_rule.paid_occurrences > base.paid_occurrences else
                "Neither alternative score exceeded fixed 90-day frequency on realized Top-3 payout. Keep the current 90-day Top-3 rule and lower-number tie-break.")
    lines += ["## Decision", "", decision, "",
              f"The fixed-window shuffle tail probability is {null['empirical_fixed_90d_tail_probability']:.5f}, while the best-of-seven selection diagnostic is {null['empirical_best_window_tail_probability']:.5f}. The fixed-window result is unusual under the within-year shuffle, but the window-selection comparison is less distinctive and neither diagnostic validates a prospective edge. No additional pooled-count estimator is proposed.", "",
              "## Reproduce", "", "From the repository root in PowerShell:", "", "```powershell",
              ".venv/Scripts/python.exe -m unittest tests.test_xsmb_nonmonotone_scores -v",
              ".venv/Scripts/python.exe -m scripts.research.xsmb_nonmonotone_scores", "```", "",
              "Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `changed_top3.csv`, `paid_by_tier.csv`, `null_permutations.csv`, `null_summary.json`, and `provenance.json`. No production behavior changed.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    source, reference_path = ROOT / config["source"], ROOT / config["reference_daily"]
    raw = XSMBDataLoader(url=source.resolve().as_uri()).load_data()
    prizes = normalize_prizes(raw)
    frequency, _ = XSMBDataLoader().preprocess_and_build_matrices(prizes.reset_index())
    reference = pd.read_csv(reference_path)
    raw_daily, tier_daily = replay(prizes, frequency, reference, config)
    daily = add_payouts(raw_daily, frequency, config)
    yearly, overall, paired, changed, tier_summary = summarize(daily, tier_daily, config)
    targets = paired_dates(frequency, reference, config)
    null_permutations, null = date_shuffle_null(frequency, targets, config)
    if null["observed_paid_by_window"]["90"] != int(overall.loc[overall.strategy.eq(BASELINE), "paid_occurrences"].iloc[0]):
        raise ValueError("Observed 90-day null comparator differs from fixed benchmark.")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("daily", daily), ("yearly", yearly), ("overall", overall),
                        ("paired", paired), ("changed_top3", changed),
                        ("paid_by_tier", tier_summary), ("null_permutations", null_permutations)):
        frame.to_csv(args.output / f"{name}.csv", index=False)
    (args.output / "null_summary.json").write_text(json.dumps(null, indent=2) + "\n", encoding="utf-8")
    provenance = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "reference_daily_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                  "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  "eligible_dates": len(targets),
                  "payout_reconciled_with": "src.diagnostics.evaluate_payouts: per_occurrence"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_report(args.output, config, yearly, overall, paired, changed, tier_summary, null, provenance)
    print(overall.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)
    print(json.dumps(null, indent=2), flush=True)


if __name__ == "__main__":
    main()
