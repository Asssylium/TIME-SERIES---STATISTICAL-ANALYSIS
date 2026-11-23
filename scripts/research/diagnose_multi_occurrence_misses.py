"""Audit whether Prize Poisson Top-3 misses next-draw duplicate endings."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import RAW_PRIZE_URL, normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
OLD_CACHE = ROOT / "reports/research/all_models_2026_90d_daily_refit_to_2026-11-05/cache"
NEW_CACHE = ROOT / "work/reports/diagnosis_nov06_21_all_90d/cache"
DEFAULT_OUTPUT = ROOT / "work/reports/multi_occurrence_miss_diagnosis_2026-11-21"
MODELS = (
    "poisson", "binary", "regularized", "lightgbm",
    "frequency_90d", "repeat_frequency_90d",
)


def _tail_probability_heterogeneous(successes: list[float], observed: int) -> float:
    pmf = np.array([1.0])
    for success in successes:
        pmf = np.convolve(pmf, np.array([1.0 - success, success]))
    return float(pmf[observed:].sum())


def _repeat_capture_tail(repeat_counts: list[int], observed: int) -> float:
    pmf = np.array([1.0])
    for repeated in repeat_counts:
        daily = hypergeom.pmf(np.arange(4), 100, repeated, 3)
        pmf = np.convolve(pmf, daily)
    return float(pmf[observed:].sum())


def _block_interval(values: np.ndarray, *, seed: int = 42, resamples: int = 5000) -> tuple[float, float]:
    """7-observation circular block interval for a paired daily difference."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    length = len(values)
    starts = rng.integers(0, length, size=(resamples, (length + 6) // 7))
    indexes = (starts[:, :, None] + np.arange(7)) % length
    means = values[indexes.reshape(resamples, -1)[:, :length]].mean(axis=1)
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def _scores_by_day() -> dict[pd.Timestamp, dict[str, np.ndarray]]:
    result = {}
    for folder in (OLD_CACHE, NEW_CACHE):
        for path in sorted(folder.glob("2026-*.npz")):
            with np.load(path, allow_pickle=False) as saved:
                date = pd.Timestamp(str(saved["target_date"].item()))
                if date in result:
                    raise ValueError(f"Duplicate cached forecast for {date:%Y-%m-%d}")
                result[date] = {
                    name: np.asarray(saved[name], dtype=float).copy()
                    for name in MODELS if name not in {"frequency_90d", "repeat_frequency_90d"}
                }
    return result


def _frequency_scores(matrix: pd.DataFrame, date: pd.Timestamp) -> np.ndarray:
    prior = matrix.loc[
        (matrix.index >= date - pd.Timedelta(days=90)) & (matrix.index < date),
        list(NUMBER_COLUMNS),
    ]
    return prior.sum(axis=0).to_numpy(dtype=float)


def _repeat_frequency_scores(matrix: pd.DataFrame, date: pd.Timestamp) -> np.ndarray:
    prior = matrix.loc[
        (matrix.index >= date - pd.Timedelta(days=90)) & (matrix.index < date),
        list(NUMBER_COLUMNS),
    ]
    return prior.ge(2).sum(axis=0).to_numpy(dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=RAW_PRIZE_URL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = XSMBDataLoader(url=args.url).load_data()
    prizes = normalize_prizes(source)
    matrix, _ = XSMBDataLoader().preprocess_and_build_matrices(prizes.reset_index())
    scores_by_date = _scores_by_day()
    dates = sorted(date for date in scores_by_date if date <= pd.Timestamp("2026-11-21"))
    if len(dates) != 320:
        raise ValueError(f"Expected 320 archived daily forecasts, found {len(dates)}")
    if any(date not in matrix.index or date - pd.Timedelta(days=1) not in matrix.index for date in dates):
        raise ValueError("A forecast date lacks its actual draw or preceding draw")

    daily_rows = []
    winner_rows = []
    model_rows = []
    candidate_rows = []
    repeated_counts_by_day = []
    random_any_repeat = []

    for date in dates:
        actual = matrix.loc[date, list(NUMBER_COLUMNS)].to_numpy(dtype=int)
        repeats = np.flatnonzero(actual >= 2)
        repeated_counts_by_day.append(len(repeats))
        random_any_repeat.append(1 - comb(100 - len(repeats), 3) / comb(100, 3))
        scores = scores_by_date[date]
        scores["frequency_90d"] = _frequency_scores(matrix, date)
        scores["repeat_frequency_90d"] = _repeat_frequency_scores(matrix, date)
        ranked = {}
        ranks = {}
        for model in MODELS:
            values = scores[model]
            if values.shape != (100,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {model} scores for {date:%Y-%m-%d}")
            order = np.argsort(-values, kind="stable")
            rank = np.empty(100, dtype=int)
            rank[order] = np.arange(1, 101)
            ranked[model] = order
            ranks[model] = rank
            picks = order[:3]
            model_rows.append({
                "date": date.strftime("%Y-%m-%d"),
                "model": model,
                "top3": " ".join(f"{n:02d}" for n in picks),
                "hit": int(np.any(actual[picks] > 0)),
                "occurrences": int(actual[picks].sum()),
                "repeat_numbers_captured": int(np.count_nonzero(actual[picks] >= 2)),
                "repeat_occurrences_captured": int(actual[picks][actual[picks] >= 2].sum()),
                "extra_repeat_occurrences_captured": int(np.maximum(actual[picks] - 1, 0).sum()),
            })

        poisson_picks = ranked["poisson"][:3]
        winner_ranks = ranks["poisson"][repeats]
        daily_rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "poisson_top3": " ".join(f"{n:02d}" for n in poisson_picks),
            "poisson_actual_counts": " ".join(f"{n:02d}x{actual[n]}" for n in poisson_picks),
            "hit": int(np.any(actual[poisson_picks] > 0)),
            "poisson_occurrences": int(actual[poisson_picks].sum()),
            "all_real_winners": " ".join(f"{n:02d}x{actual[n]}" for n in np.flatnonzero(actual)),
            "repeated_winners_with_poisson_rank": " ".join(
                f"{n:02d}x{actual[n]}(rank {ranks['poisson'][n]})" for n in repeats
            ),
            "repeat_winner_count": len(repeats),
            "repeat_occurrences_available": int(actual[repeats].sum()),
            "repeat_numbers_captured_top3": int(np.count_nonzero(actual[poisson_picks] >= 2)),
            "best_repeat_rank": int(winner_ranks.min()) if len(repeats) else None,
            "repeat_in_top5": int(np.any(winner_ranks <= 5)),
            "repeat_in_top10": int(np.any(winner_ranks <= 10)),
        })

        # Pre-draw features: all trailing windows stop at the previous draw.
        prior = matrix.loc[matrix.index < date, list(NUMBER_COLUMNS)]
        historical = {}
        for window in (1, 7, 30, 90):
            historical[window] = prior.loc[
                prior.index >= date - pd.Timedelta(days=window)
            ].sum(axis=0).to_numpy(dtype=int)
        for number in range(100):
            candidate_rows.append({
                "date": date.strftime("%Y-%m-%d"),
                "number": f"{number:02d}",
                "actual_count": int(actual[number]),
                "repeat_winner": int(actual[number] >= 2),
                "poisson_rank": int(ranks["poisson"][number]),
                "poisson_score": float(scores["poisson"][number]),
                "frequency_90d_rank": int(ranks["frequency_90d"][number]),
                "prior_90d_repeat_days": int(scores["repeat_frequency_90d"][number]),
                **{f"prior_{window}d_count": int(historical[window][number]) for window in historical},
            })
        for number in np.flatnonzero(actual):
            winner_rows.append({
                "date": date.strftime("%Y-%m-%d"),
                "number": f"{number:02d}",
                "actual_count": int(actual[number]),
                "poisson_rank": int(ranks["poisson"][number]),
                "poisson_score": float(scores["poisson"][number]),
                "frequency_90d_rank": int(ranks["frequency_90d"][number]),
                "prior_90d_repeat_days": int(scores["repeat_frequency_90d"][number]),
                **{f"prior_{window}d_count": int(historical[window][number]) for window in historical},
            })

    daily = pd.DataFrame(daily_rows)
    winners = pd.DataFrame(winner_rows)
    model_daily = pd.DataFrame(model_rows)
    candidates = pd.DataFrame(candidate_rows)
    model_summary = model_daily.groupby("model", as_index=False).agg(
        hit_days=("hit", "sum"),
        occurrences=("occurrences", "sum"),
        repeat_numbers_captured=("repeat_numbers_captured", "sum"),
        repeat_occurrences_captured=("repeat_occurrences_captured", "sum"),
        extra_repeat_occurrences_captured=("extra_repeat_occurrences_captured", "sum"),
    )
    model_summary["repeat_capture_rate"] = (
        model_summary.repeat_numbers_captured / daily.repeat_winner_count.sum()
    )
    poisson_daily = model_daily[model_daily.model.eq("poisson")].set_index("date")
    paired_rows = []
    for model in MODELS:
        if model == "poisson":
            continue
        rival = model_daily[model_daily.model.eq(model)].set_index("date").loc[poisson_daily.index]
        difference = (
            poisson_daily.repeat_numbers_captured - rival.repeat_numbers_captured
        ).to_numpy(dtype=float)
        low, high = _block_interval(difference, seed=41)
        paired_rows.append({
            "comparison": f"poisson_minus_{model}",
            "repeat_captures_delta": int(difference.sum()),
            "mean_daily_delta": float(difference.mean()),
            "mean_daily_delta_block95_low": low,
            "mean_daily_delta_block95_high": high,
        })
    paired = pd.DataFrame(paired_rows)

    rank_bins = pd.cut(
        winners.poisson_rank, [0, 3, 5, 10, 20, 50, 100],
        labels=["1-3", "4-5", "6-10", "11-20", "21-50", "51-100"],
    )
    rank_distribution = (
        winners.assign(rank_bin=rank_bins, repeated=winners.actual_count.ge(2))
        .groupby(["repeated", "rank_bin"], observed=False)
        .agg(numbers=("number", "size"), occurrences=("actual_count", "sum"))
        .reset_index()
    )

    repeat_winners = winners[winners.actual_count.ge(2)]
    singleton_winners = winners[winners.actual_count.eq(1)]
    miss_days = daily[daily.hit.eq(0)]
    hit_days = daily[daily.hit.eq(1)]
    repeat_capture_observed = int(daily.repeat_numbers_captured_top3.sum())
    any_repeat_capture_observed = int(daily.repeat_numbers_captured_top3.gt(0).sum())
    expected_repeat_capture = float(3 * daily.repeat_winner_count.sum() / 100)
    expected_any_repeat_capture = float(sum(random_any_repeat))
    total_repeat_winners = int(daily.repeat_winner_count.sum())
    repeat_extra_pool = int((repeat_winners.actual_count - 1).sum())
    repeat_extras_captured = int(poisson_daily.extra_repeat_occurrences_captured.sum())
    repeat_delta_by_day = (
        daily.repeat_numbers_captured_top3.to_numpy(dtype=float)
        - 0.03 * daily.repeat_winner_count.to_numpy(dtype=float)
    )
    repeat_delta_low, repeat_delta_high = _block_interval(repeat_delta_by_day, seed=64)
    rank_delta_by_day = (
        repeat_winners.groupby("date").poisson_rank.mean() - 50.5
    ).to_numpy(dtype=float)
    rank_delta_low, rank_delta_high = _block_interval(rank_delta_by_day, seed=65)
    repeated_score_auc = roc_auc_score(candidates.repeat_winner, candidates.poisson_score)
    repeated_frequency_auc = roc_auc_score(candidates.repeat_winner, candidates.prior_90d_count)
    repeated_repeat_frequency_auc = roc_auc_score(
        candidates.repeat_winner, candidates.prior_90d_repeat_days
    )
    within_day_auc = []
    for _, group in candidates.groupby("date", sort=True):
        if group.repeat_winner.any():
            within_day_auc.append({
                "date": group.date.iloc[0],
                "poisson_auc": roc_auc_score(group.repeat_winner, group.poisson_score),
                "frequency_90d_auc": roc_auc_score(group.repeat_winner, group.prior_90d_count),
                "repeat_frequency_90d_auc": roc_auc_score(
                    group.repeat_winner, group.prior_90d_repeat_days
                ),
            })
    within_day_auc = pd.DataFrame(within_day_auc)
    auc_low, auc_high = _block_interval(
        within_day_auc.poisson_auc.to_numpy() - 0.5, seed=66
    )
    auc_difference_low, auc_difference_high = _block_interval(
        (within_day_auc.poisson_auc - within_day_auc.frequency_90d_auc).to_numpy(), seed=67
    )
    score_deciles = pd.qcut(
        candidates.poisson_rank,
        [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1],
        labels=False,
    )
    repeat_by_rank_decile = (
        candidates.assign(rank_decile=score_deciles + 1)
        .groupby("rank_decile", as_index=False)
        .agg(candidate_days=("repeat_winner", "size"), repeated_winners=("repeat_winner", "sum"))
    )
    repeat_by_rank_decile["repeat_rate"] = (
        repeat_by_rank_decile.repeated_winners / repeat_by_rank_decile.candidate_days
    )
    count_deciles = pd.qcut(
        candidates.prior_90d_count.rank(method="first"), 10, labels=False
    )
    repeat_by_frequency_decile = (
        candidates.assign(frequency_decile=count_deciles + 1)
        .groupby("frequency_decile", as_index=False)
        .agg(candidate_days=("repeat_winner", "size"), repeated_winners=("repeat_winner", "sum"),
             mean_prior_90d_count=("prior_90d_count", "mean"))
    )
    repeat_by_frequency_decile["repeat_rate"] = (
        repeat_by_frequency_decile.repeated_winners / repeat_by_frequency_decile.candidate_days
    )

    archived_comparison = []
    for path in (
        ROOT / "reports/research/all_models_2026_90d_daily_refit_to_2026-11-05/daily.csv",
        ROOT / "work/reports/diagnosis_nov06_21_all_90d/daily.csv",
    ):
        archived = pd.read_csv(path, dtype={"date": str, "model": str, "prediction": str})
        archived = archived.loc[archived.model.eq("poisson")]
        for row in archived.itertuples(index=False):
            computed = model_daily.loc[
                model_daily.date.eq(row.date) & model_daily.model.eq("poisson")
            ].iloc[0]
            archived_comparison.append(
                row.prediction == computed.top3 and row.occurrences == computed.occurrences
            )
    if len(archived_comparison) != len(daily) or not all(archived_comparison):
        raise ValueError("Current feed outcomes do not match archived Poisson run")

    # Conditional random benchmark is exact for each day's known count of
    # repeated endings. It tests a precommitted ranking, not model selection.
    summary = {
        "source_url": args.url,
        "source_sha256": hashlib.sha256(
            prizes.reset_index().to_csv(index=False, lineterminator="\n").encode()
        ).hexdigest(),
        "period": [daily.date.min(), daily.date.max()],
        "days": len(daily),
        "days_with_any_repeat_winner": int(daily.repeat_winner_count.gt(0).sum()),
        "days_with_no_repeat_winner": int(daily.repeat_winner_count.eq(0).sum()),
        "repeat_winner_number_days": total_repeat_winners,
        "repeat_winner_occurrences": int(repeat_winners.actual_count.sum()),
        "repeat_extra_occurrences": repeat_extra_pool,
        "poisson_hit_days": len(hit_days),
        "poisson_miss_days": len(miss_days),
        "miss_days_with_repeat_winner": int(miss_days.repeat_winner_count.gt(0).sum()),
        "hit_days_with_repeat_winner": int(hit_days.repeat_winner_count.gt(0).sum()),
        "repeat_winners_available_on_miss_days": int(miss_days.repeat_winner_count.sum()),
        "repeat_winners_available_on_hit_days": int(hit_days.repeat_winner_count.sum()),
        "poisson_repeat_numbers_captured": repeat_capture_observed,
        "poisson_repeat_capture_rate": repeat_capture_observed / total_repeat_winners,
        "uniform_expected_repeat_numbers_captured": expected_repeat_capture,
        "repeat_capture_delta_over_uniform_per_day": float(repeat_delta_by_day.mean()),
        "repeat_capture_delta_block95_low": repeat_delta_low,
        "repeat_capture_delta_block95_high": repeat_delta_high,
        "uniform_expected_repeat_capture_rate": 0.03,
        "uniform_one_sided_p_repeat_numbers": _repeat_capture_tail(
            repeated_counts_by_day, repeat_capture_observed
        ),
        "poisson_days_with_repeat_capture": any_repeat_capture_observed,
        "uniform_expected_days_with_repeat_capture": expected_any_repeat_capture,
        "uniform_one_sided_p_days_with_repeat_capture": _tail_probability_heterogeneous(
            random_any_repeat, any_repeat_capture_observed
        ),
        "poisson_repeat_extra_occurrences_captured": repeat_extras_captured,
        "uniform_expected_repeat_extra_occurrences_captured": 0.03 * repeat_extra_pool,
        "poisson_singleton_occurrences_captured": int(
            poisson_daily.occurrences.sum() - poisson_daily.repeat_occurrences_captured.sum()
        ),
        "uniform_expected_singleton_occurrences_captured": 0.03 * int(
            singleton_winners.actual_count.sum()
        ),
        "poisson_repeat_winners_in_ranks_4_to_5": int(
            repeat_winners.poisson_rank.between(4, 5).sum()
        ),
        "poisson_repeat_winners_in_ranks_4_to_10": int(
            repeat_winners.poisson_rank.between(4, 10).sum()
        ),
        "poisson_repeat_winners_below_rank_10": int(
            repeat_winners.poisson_rank.gt(10).sum()
        ),
        "mean_poisson_rank_repeat_winner": float(repeat_winners.poisson_rank.mean()),
        "mean_daily_repeat_rank_minus_uniform": float(rank_delta_by_day.mean()),
        "mean_daily_repeat_rank_delta_block95_low": rank_delta_low,
        "mean_daily_repeat_rank_delta_block95_high": rank_delta_high,
        "mean_poisson_rank_singleton_winner": float(singleton_winners.poisson_rank.mean()),
        "mean_poisson_rank_no_win": float(candidates.loc[candidates.actual_count.eq(0), "poisson_rank"].mean()),
        "mean_prior_90d_count_repeat_winner": float(repeat_winners.prior_90d_count.mean()),
        "mean_prior_90d_count_singleton_winner": float(singleton_winners.prior_90d_count.mean()),
        "mean_prior_90d_count_all_candidates": float(candidates.prior_90d_count.mean()),
        "pooled_auc_poisson_for_repeat": float(repeated_score_auc),
        "pooled_auc_prior_90d_frequency_for_repeat": float(repeated_frequency_auc),
        "pooled_auc_prior_90d_repeat_frequency_for_repeat": float(repeated_repeat_frequency_auc),
        "mean_within_day_auc_poisson_for_repeat": float(within_day_auc.poisson_auc.mean()),
        "mean_within_day_auc_frequency_for_repeat": float(within_day_auc.frequency_90d_auc.mean()),
        "mean_within_day_auc_repeat_frequency_for_repeat": float(
            within_day_auc.repeat_frequency_90d_auc.mean()
        ),
        "poisson_within_day_auc_minus_chance_block95_low": auc_low,
        "poisson_within_day_auc_minus_chance_block95_high": auc_high,
        "poisson_minus_frequency_auc_block95_low": auc_difference_low,
        "poisson_minus_frequency_auc_block95_high": auc_difference_high,
        "archived_predictions_and_outcomes_verified": len(archived_comparison),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output / "daily_forecasts_and_repeats.csv", index=False)
    winners.to_csv(args.output / "actual_winner_ranks.csv", index=False)
    candidates.to_csv(args.output / "all_candidate_outcomes.csv", index=False)
    model_daily.to_csv(args.output / "model_daily_repeat_captures.csv", index=False)
    model_summary.to_csv(args.output / "model_comparison.csv", index=False)
    paired.to_csv(args.output / "paired_differences.csv", index=False)
    rank_distribution.to_csv(args.output / "rank_distribution.csv", index=False)
    repeat_by_rank_decile.to_csv(args.output / "repeat_by_poisson_rank_decile.csv", index=False)
    repeat_by_frequency_decile.to_csv(args.output / "repeat_by_prior_frequency_decile.csv", index=False)
    within_day_auc.to_csv(args.output / "within_day_repeat_auc.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(model_summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(daily.tail(8).to_string(index=False))


if __name__ == "__main__":
    main()
