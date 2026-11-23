"""Evaluate completed daily Poisson ablation scores against archived baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import NUMBER_COLUMNS, XSMBDataLoader
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/reports/poisson_ablation_2026-11-22"
ABLATION_CACHE = OUT / "cache"
BASELINE_CACHE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"
MODELS = ("poisson", "no_number_id", "no_slot_tails")


def block_interval(values: np.ndarray, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    starts = rng.integers(0, n, size=(5000, (n + 6) // 7))
    indexes = (starts[:, :, None] + np.arange(7)) % n
    totals = values[indexes.reshape(5000, -1)[:, :n]].sum(axis=1)
    return tuple(np.quantile(totals, [0.025, 0.975]).tolist())


def main() -> None:
    raw = XSMBDataLoader(url=SOURCE.resolve().as_uri()).load_data()
    matrix, _ = XSMBDataLoader().preprocess_and_build_matrices(normalize_prizes(raw).reset_index())
    rows = []
    for path in sorted(ABLATION_CACHE.glob("20??-??-??.npz")):
        day = pd.Timestamp(path.stem)
        if day not in matrix.index:
            continue
        with np.load(path, allow_pickle=False) as alternative:
            with np.load(BASELINE_CACHE / path.name, allow_pickle=False) as baseline:
                scores = {"poisson": baseline["prize"].copy(), **{name: alternative[name].copy() for name in MODELS[1:]}}
        actual = matrix.loc[day, list(NUMBER_COLUMNS)].to_numpy(int)
        for name, score in scores.items():
            if score.shape != (100,) or not np.isfinite(score).all():
                raise ValueError(f"Invalid {name} on {day}")
            picks = np.argsort(-score, kind="stable")[:3]
            rows.append({
                "date": day.strftime("%Y-%m-%d"), "year": day.year, "model": name,
                "top3": " ".join(f"{i:02d}" for i in picks),
                "hit": int(np.any(actual[picks] > 0)),
                "occurrences": int(actual[picks].sum()),
                "repeat_captures": int(np.count_nonzero(actual[picks] >= 2)),
            })
    daily = pd.DataFrame(rows)
    if daily.empty:
        raise ValueError("No completed ablation scores")
    summary = daily.groupby(["year", "model"], as_index=False).agg(
        draws=("hit", "size"), hit_days=("hit", "sum"),
        occurrences=("occurrences", "sum"), repeat_captures=("repeat_captures", "sum"),
    )
    paired = []
    for year in sorted(daily.year.unique()):
        year_data = daily[daily.year.eq(year)]
        base = year_data[year_data.model.eq("poisson")].set_index("date")
        for name in MODELS[1:]:
            challenger = year_data[year_data.model.eq(name)].set_index("date").loc[base.index]
            for metric in ("hit", "occurrences", "repeat_captures"):
                differences = challenger[metric].to_numpy() - base[metric].to_numpy()
                low, high = block_interval(differences)
                paired.append({"year": year, "model": name, "metric": metric,
                               "total_delta": int(differences.sum()), "block95_low": low, "block95_high": high})
    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT / "daily.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "paired.csv", index=False)
    print(summary.to_string(index=False))
    print(pd.DataFrame(paired).to_string(index=False))


if __name__ == "__main__":
    main()
