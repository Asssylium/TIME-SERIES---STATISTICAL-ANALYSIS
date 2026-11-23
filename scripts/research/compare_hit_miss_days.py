"""Compare pre-draw confidence and post-draw structure on Poisson hit/miss days."""

from __future__ import annotations

from math import comb
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import RAW_PRIZE_URL, normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
LATE = ROOT / "work/reports/diagnosis_nov06_21_all_90d/cache"
OUT = ROOT / "work/reports/hit_miss_comparison_2026-11-22"


def block_ci(values: np.ndarray, hit: np.ndarray, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    length = len(hit)
    starts = rng.integers(0, length, size=(5000, (length + 6) // 7))
    indexes = ((starts[:, :, None] + np.arange(7)) % length).reshape(5000, -1)[:, :length]
    observed = values[indexes]
    labels = hit[indexes]
    mean_hit = np.sum(observed * labels, axis=1) / np.sum(labels, axis=1)
    mean_miss = np.sum(observed * (1 - labels), axis=1) / np.sum(1 - labels, axis=1)
    return tuple(float(v) for v in np.quantile(mean_hit - mean_miss, [0.025, 0.975]))


def main() -> None:
    raw = XSMBDataLoader(url=RAW_PRIZE_URL).load_data()
    matrix, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    scores = {}
    for path in sorted(ARCHIVE.glob("20??-??-??.npz")):
        day = pd.Timestamp(path.stem)
        if day.year in (2024, 2025, 2026) and day <= pd.Timestamp("2026-11-05"):
            with np.load(path, allow_pickle=False) as saved:
                scores[day] = saved["prize"].copy()
    for path in sorted(LATE.glob("2026-??-??.npz")):
        day = pd.Timestamp(path.stem)
        if pd.Timestamp("2026-11-06") <= day <= pd.Timestamp("2026-11-21"):
            with np.load(path, allow_pickle=False) as saved:
                scores[day] = saved["poisson"].copy()
    rows = []
    for day, score in sorted(scores.items()):
        if day not in matrix.index or score.shape != (100,) or not np.isclose(score.sum(), 27):
            raise ValueError(f"Missing actual or invalid score: {day}")
        actual = matrix.loc[day, list(NUMBER_COLUMNS)].to_numpy(int)
        order = np.argsort(-score, kind="stable")
        top = order[:3]
        candidate_rank = np.empty(100, dtype=int)
        candidate_rank[order] = np.arange(1, 101)
        realized = actual[top]
        sum_score = float(score[top].sum())
        rows.append({
            "date": str(day.date()), "year": day.year,
            "top3": " ".join(f"{n:02d}" for n in top),
            "actual_top3": " ".join(f"{n:02d}x{actual[n]}" for n in top),
            "hit": int(realized.sum() > 0),
            "occurrences": int(realized.sum()),
            "repeat_captured": int(np.count_nonzero(realized >= 2)),
            "draw_distinct_endings": int(np.count_nonzero(actual)),
            "draw_repeat_endings": int(np.count_nonzero(actual >= 2)),
            "random_hit_chance_given_draw": float(
                1 - comb(100 - int(np.count_nonzero(actual)), 3) / comb(100, 3)
            ),
            "best_actual_rank": int(candidate_rank[actual > 0].min()),
            "top4_to10_occurrences": int(actual[order[3:10]].sum()),
            "top4_to10_repeat_endings": int(np.count_nonzero(actual[order[3:10]] >= 2)),
            "top3_score_sum": sum_score,
            "poisson_implied_hit_chance": float(1 - np.exp(-sum_score)),
            "top_score": float(score[order[0]]),
            "third_score": float(score[order[2]]),
            "third_fourth_gap": float(score[order[2]] - score[order[3]]),
            "score_spread": float(score.max() - score.min()),
        })
    daily = pd.DataFrame(rows)
    features = ("poisson_implied_hit_chance", "top3_score_sum", "top_score",
                "third_fourth_gap", "score_spread", "draw_distinct_endings",
                "draw_repeat_endings", "random_hit_chance_given_draw",
                "best_actual_rank", "top4_to10_occurrences",
                "top4_to10_repeat_endings")
    summary = []
    calibration = []
    bins = []
    for period, subset in (("2024", daily[daily.year.eq(2024)]),
                           ("2025", daily[daily.year.eq(2025)]),
                           ("2026_to_Nov21", daily[daily.year.eq(2026)]),
                           ("all", daily)):
        hits = subset.hit.to_numpy(int)
        for feature in features:
            values = subset[feature].to_numpy(float)
            summary.append({
                "period": period, "feature": feature,
                "hit_days": int(hits.sum()), "miss_days": int(len(hits) - hits.sum()),
                "hit_mean": float(values[hits == 1].mean()),
                "miss_mean": float(values[hits == 0].mean()),
                "hit_minus_miss": float(values[hits == 1].mean() - values[hits == 0].mean()),
                "block95_low": block_ci(values, hits)[0],
                "block95_high": block_ci(values, hits)[1],
                "hit_discrimination_auc": float(roc_auc_score(hits, values)) if feature in features[:5] else None,
            })
        calibration.append({
            "period": period, "days": len(subset), "hit_rate": float(hits.mean()),
            "mean_model_implied_chance": float(subset.poisson_implied_hit_chance.mean()),
            "hit_auc_from_implied_chance": float(roc_auc_score(hits, subset.poisson_implied_hit_chance)),
            "model_brier": float(brier_score_loss(hits, subset.poisson_implied_hit_chance)),
            "constant_base_rate_brier": float(brier_score_loss(hits, np.full(len(hits), hits.mean()))),
        })
        grouped = subset.assign(
            chance_quintile=pd.qcut(subset.poisson_implied_hit_chance, 5, labels=False, duplicates="drop") + 1
        ).groupby("chance_quintile", as_index=False).agg(
            draws=("hit", "size"), observed_hit_rate=("hit", "mean"),
            mean_implied_chance=("poisson_implied_hit_chance", "mean"),
            occurrences=("occurrences", "sum"),
        )
        for row in grouped.to_dict("records"):
            bins.append({"period": period, **row})
    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT / "daily.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "group_comparison.csv", index=False)
    pd.DataFrame(calibration).to_csv(OUT / "calibration.csv", index=False)
    pd.DataFrame(bins).to_csv(OUT / "chance_quintiles.csv", index=False)
    advance_features = ["top3_score_sum", "top_score", "third_fourth_gap", "score_spread"]
    development = daily[daily.year.isin([2024, 2025])]
    audit = daily[daily.year.eq(2026)]
    predictor = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    predictor.fit(development[advance_features], development.hit)
    estimated = predictor.predict_proba(audit[advance_features])[:, 1]
    constant = float(development.hit.mean())
    held_out = {
        "train_dates": [development.date.min(), development.date.max()],
        "test_dates": [audit.date.min(), audit.date.max()],
        "train_hit_rate": constant,
        "test_hit_rate": float(audit.hit.mean()),
        "features": advance_features,
        "score_model_auc": float(roc_auc_score(audit.hit, estimated)),
        "poisson_implied_auc": float(roc_auc_score(audit.hit, audit.poisson_implied_hit_chance)),
        "score_model_brier": float(brier_score_loss(audit.hit, estimated)),
        "poisson_implied_brier": float(brier_score_loss(audit.hit, audit.poisson_implied_hit_chance)),
        "train_constant_brier": float(brier_score_loss(audit.hit, np.full(len(audit), constant))),
        "score_model_log_loss": float(log_loss(audit.hit, estimated)),
        "train_constant_log_loss": float(log_loss(audit.hit, np.full(len(audit), constant))),
    }
    (OUT / "held_out_confidence.json").write_text(json.dumps(held_out, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(calibration).to_string(index=False))
    print(pd.DataFrame(summary)[pd.DataFrame(summary).period.isin(["2026_to_Nov21", "all"])].to_string(index=False))
    print(json.dumps(held_out, indent=2))


if __name__ == "__main__":
    main()
