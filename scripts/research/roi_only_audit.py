"""Re-evaluate exploratory Top-3 candidates solely by ROI on common dates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "work/reports"
OUT = REPORTS / "roi_only_2026-11-22"
STAKE = 27_000
PAYOUT = 99_000
END = "2026-11-05"
SOURCES = {
    "rerank": REPORTS / "repeat_reranking_test_2026-11-22/daily.csv",
    "ablation": REPORTS / "poisson_ablation_2026-11-22/blend_daily.csv",
    "repeat_no_id": REPORTS / "repeat_classifier_2026-11-22/daily.csv",
    "repeat_with_id": REPORTS / "repeat_classifier_2026-11-22/daily_with_id.csv",
    "coverage": REPORTS / "coverage_top3_2026-11-22/daily.csv",
}


def main() -> None:
    frames = []
    baseline = None
    for family, path in SOURCES.items():
        data = pd.read_csv(path)
        data = data[data.date.le(END)].copy()
        if family == "rerank":
            baseline = data[data.model.eq("poisson")].set_index("date").occurrences.sort_index()
        else:
            other = data[data.model.eq("poisson")].set_index("date").occurrences.sort_index()
            if not other.index.equals(baseline.index) or not other.equals(baseline):
                raise ValueError(f"Baseline mismatch in {family}")
            data = data[~data.model.eq("poisson")]
        data["strategy"] = np.where(data.model.eq("poisson"), "poisson", family + ":" + data.model)
        frames.append(data[["date", "year", "strategy", "occurrences"]])
    daily = pd.concat(frames, ignore_index=True)
    expected_days = baseline.groupby(baseline.index.str[:4]).size().to_dict()
    if expected_days != {"2024": 361, "2025": 360, "2026": 304}:
        raise ValueError(f"Unexpected common date coverage: {expected_days}")
    summary = daily.groupby(["strategy", "year"], as_index=False).agg(
        days=("date", "size"), occurrences=("occurrences", "sum"),
    )
    if summary.groupby("strategy").days.sum().ne(1025).any():
        raise ValueError("Incomplete candidate coverage")
    summary["selections"] = summary.days * 3
    summary["cost"] = summary.selections * STAKE
    summary["receipts"] = summary.occurrences * PAYOUT
    summary["profit"] = summary.receipts - summary.cost
    summary["roi"] = summary.profit / summary.cost
    development = summary[summary.year.eq(2024)].sort_values(
        ["roi", "strategy"], ascending=[False, True]
    )
    winner = development.iloc[0].strategy
    later = summary[summary.year.ge(2025)].groupby("strategy", as_index=False).agg(
        days=("days", "sum"), occurrences=("occurrences", "sum"),
        selections=("selections", "sum"), cost=("cost", "sum"),
        receipts=("receipts", "sum"), profit=("profit", "sum"),
    )
    later["roi"] = later.profit / later.cost
    paired = daily[daily.strategy.eq(winner)].set_index("date").sort_index()
    paired = paired[paired.year.ge(2025)]
    base = daily[daily.strategy.eq("poisson")].set_index("date").loc[paired.index]
    differences = paired.occurrences.to_numpy() - base.occurrences.to_numpy()
    rng = np.random.default_rng(42)
    n = len(differences)
    starts = rng.integers(0, n, size=(5000, (n + 6) // 7))
    indexes = ((starts[:, :, None] + np.arange(7)) % n).reshape(5000, -1)[:, :n]
    delta_roi = differences.mean() * PAYOUT / (3 * STAKE)
    interval = np.quantile(differences[indexes].mean(axis=1) * PAYOUT / (3 * STAKE), [0.025, 0.975])
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "annual_roi.csv", index=False)
    later.to_csv(OUT / "later_roi.csv", index=False)
    print(f"Strategies: {summary.strategy.nunique()}; 2024-selected winner: {winner}")
    print(summary[summary.strategy.isin(["poisson", winner])].to_string(index=False))
    print(later[later.strategy.isin(["poisson", winner])].to_string(index=False))
    print(f"2025–26 selected-minus-Poisson ROI: {delta_roi:.4%}; paired block 95% {interval[0]:.4%} to {interval[1]:.4%}")
    print("Top 2025–26 ROI (post-hoc only):")
    print(later.sort_values("roi", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
