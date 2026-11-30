"""Causal probes of XSMB prize-ending structure across chronological eras.

Every score for a target date uses only earlier prize draws. The tested history
has been inspected before, so these results are exploratory rather than a
prospective proof of an edge.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.factored_eb_model import extract_slot_digits_and_counts
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"
OUT = ROOT / "work/reports/prize_structure_probe"
START = pd.Timestamp("2008-01-01")
RULES = (
    "frequency_90d", "frequency_30d", "frequency_365d",
    "previous_exact", "previous_reversed", "previous_neighbor",
    "previous_digits", "previous_special", "previous_prize7",
    "same_weekday_730d", "exactly_7_days_ago", "frequency_digit_90d",
)


def interval(x: np.ndarray, seed: int, samples: int = 3000) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(samples, int(np.ceil(n / 7))))
    ix = (starts[:, :, None] + np.arange(7)).reshape(samples, -1)[:, :n] % n
    return tuple(np.quantile(x[ix].mean(axis=1), [0.025, 0.975]))


def top_three(primary: np.ndarray, tie: np.ndarray | None = None) -> np.ndarray:
    """Primary score desc, then tie score desc, then ending asc."""
    if tie is None:
        tie = np.zeros_like(primary)
    return np.array([np.lexsort((np.arange(100), -t, -s))[:3]
                     for s, t in zip(primary, tie)], dtype=np.int16)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = normalize_prizes(pd.read_csv(SOURCE, dtype=str)).reset_index()
    dates, _, _, counts, _ = extract_slot_digits_and_counts(raw)
    targets = np.flatnonzero(dates >= START)
    assert np.all(counts.sum(axis=1) == 27)
    y = counts[targets]
    date_to_row = {d: i for i, d in enumerate(dates)}
    csum = np.vstack([np.zeros((1, 100), dtype=np.int32), counts.cumsum(axis=0, dtype=np.int32)])

    def lookback(days: int) -> np.ndarray:
        starts = dates.searchsorted(dates[targets] - pd.Timedelta(days=days))
        return csum[targets] - csum[starts]

    freq90, freq30, freq365 = lookback(90), lookback(30), lookback(365)
    prev = np.zeros_like(y)
    week_ago = np.zeros_like(y)
    prev_special = np.zeros_like(y)
    prev_prize7 = np.zeros_like(y)
    prize7_cols = [f"prize7_{j}" for j in range(1, 5)]
    raw_special = raw.special.astype(str).str[-2:].astype(int).to_numpy()
    raw_prize7 = raw[prize7_cols].astype(str).apply(lambda col: col.str[-2:].astype(int)).to_numpy()
    for pos, row in enumerate(targets):
        yesterday = date_to_row.get(dates[row] - pd.Timedelta(days=1))
        if yesterday is not None:
            prev[pos] = counts[yesterday]
            prev_special[pos, raw_special[yesterday]] = 1
            np.add.at(prev_prize7[pos], raw_prize7[yesterday], 1)
        seven_days = date_to_row.get(dates[row] - pd.Timedelta(days=7))
        if seven_days is not None:
            week_ago[pos] = counts[seven_days]
    ending = np.arange(100)
    reversed_ending = ending % 10 * 10 + ending // 10
    weekday = dates.day_of_week.to_numpy()
    weekday_score = np.zeros_like(y, dtype=np.int32)
    weekday_starts = dates.searchsorted(dates[targets] - pd.Timedelta(days=730))
    for day in range(7):
        prefix = np.vstack([np.zeros((1, 100), dtype=np.int32),
                            (counts * (weekday == day)[:, None]).cumsum(axis=0, dtype=np.int32)])
        chosen = weekday[targets] == day
        weekday_score[chosen] = prefix[targets[chosen]] - prefix[weekday_starts[chosen]]
    tens = freq90.reshape(-1, 10, 10).sum(axis=2)
    units = freq90.reshape(-1, 10, 10).sum(axis=1)
    digit90 = tens[:, ending // 10] + units[:, ending % 10]
    prev_tens = prev.reshape(-1, 10, 10).sum(axis=2)
    prev_units = prev.reshape(-1, 10, 10).sum(axis=1)
    prev_digits = prev_tens[:, ending // 10] + prev_units[:, ending % 10]
    # Neighbors use numeric adjacency without wraparound from 99 to 00.
    neighbors = np.zeros_like(prev)
    neighbors[:, 1:] += prev[:, :-1]
    neighbors[:, :-1] += prev[:, 1:]

    scores = {
        "frequency_90d": freq90,
        "frequency_30d": freq30,
        "frequency_365d": freq365,
        "previous_exact": prev,
        "previous_reversed": prev[:, reversed_ending],
        "previous_neighbor": neighbors,
        "previous_digits": prev_digits,
        "previous_special": prev_special,
        "previous_prize7": prev_prize7,
        "same_weekday_730d": weekday_score,
        "exactly_7_days_ago": week_ago,
        "frequency_digit_90d": digit90,
    }
    assert tuple(scores) == RULES
    outcome = {}
    picks = {}
    for rule, score in scores.items():
        # Previous-draw features have many zeros. Break their ties with the
        # 90-day baseline, so a feature's lack of information does not choose 00.
        tie = None if rule.startswith("frequency_") else freq90
        picked = top_three(score, tie)
        picks[rule] = picked
        outcome[rule] = np.take_along_axis(y, picked, axis=1).sum(axis=1)

    # Check against the existing archived benchmark where both have dates.
    archive = pd.read_csv(ROOT / "work/reports/three_model_5yr_comparison/daily.csv", dtype={"date": str})
    archive_ix = dates[targets].get_indexer(pd.to_datetime(archive.date))
    assert (archive_ix >= 0).all()
    assert np.array_equal(outcome["frequency_90d"][archive_ix], archive.freq90_occ.to_numpy())
    assert np.all(np.sort(picks["frequency_90d"][archive_ix], axis=1) ==
                  np.array([[int(v) for v in s.split()] for s in archive.freq90_picks]))

    years = dates[targets].year.to_numpy()
    eras = {
        "discovery_2008_2015": (years >= 2008) & (years <= 2015),
        "validation_2016_2020": (years >= 2016) & (years <= 2020),
        "later_2021_2026": (years >= 2021) & (years <= 2026),
        "recent_2024_2026": years >= 2024,
    }
    for year in sorted(set(years)):
        eras[str(year)] = years == year
    rows = []
    baseline = outcome["frequency_90d"]
    for era, mask in eras.items():
        for rule in RULES:
            hits = outcome[rule][mask]
            delta = hits - baseline[mask]
            lo, hi = (interval(delta, seed=20261123 + len(rule))
                      if not era.isdigit() else (np.nan, np.nan))
            rows.append({
                "era": era, "rule": rule, "draws": int(mask.sum()),
                "occurrences": int(hits.sum()), "hit_days": int((hits > 0).sum()),
                "occ_per_day": float(hits.mean()),
                "roi_pct_at_assumed_terms": 100 * (99 * hits.mean() / 81 - 1),
                "delta_occ_per_day_vs_frequency_90d": float(delta.mean()),
                "delta_block95_low": lo, "delta_block95_high": hi,
            })
    pd.DataFrame(rows).to_csv(OUT / "rule_results.csv", index=False)

    daily = pd.DataFrame({"date": dates[targets].strftime("%Y-%m-%d")})
    for rule in RULES:
        daily[f"{rule}_picks"] = [" ".join(f"{v:02d}" for v in row) for row in picks[rule]]
        daily[f"{rule}_occ"] = outcome[rule]
    daily.to_csv(OUT / "daily.csv", index=False)

    # Compare descriptive within-draw structure to independent uniform endings.
    distinct = (counts > 0).sum(axis=1)
    repeats = 27 - distinct
    adjacent = np.array([a.dot(b) for a, b in zip(counts[:-1], counts[1:])])
    valid_adj = (dates[1:] - dates[:-1]) == pd.Timedelta(days=1)
    checks = {
        "source_draws": len(dates), "source_first": str(dates.min().date()),
        "source_last": str(dates.max().date()),
        "mean_distinct_endings": float(distinct.mean()),
        "mean_duplicate_occurrences": float(repeats.mean()),
        "independent_uniform_expected_duplicate_occurrences": 27 - 100 * (1 - (99 / 100) ** 27),
        "consecutive_draws": int(valid_adj.sum()),
        "mean_adjacent_occurrence_pairs": float(adjacent[valid_adj].mean()),
        "independent_uniform_expected_adjacent_occurrence_pairs": 27 * 27 / 100,
    }
    (OUT / "structure_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    print(pd.DataFrame(rows).query("era in ['validation_2016_2020', 'later_2021_2026', 'recent_2024_2026']")
          [["era", "rule", "draws", "occurrences", "delta_occ_per_day_vs_frequency_90d"]].to_string(index=False))


if __name__ == "__main__":
    main()
