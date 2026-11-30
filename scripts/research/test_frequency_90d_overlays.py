"""Test additive score and skip-day ideas against Frequency 90d Top-3.

Discover choices on 2008-2015, freeze them, and inspect 2016-2020 and
2021-2026 chronologically. Later data has been inspected in this project,
so this is not prospective proof of a betting edge.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.factored_eb_model import extract_slot_digits_and_counts
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/reports/frequency_90d_overlay_test"
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"
PAYOUT = 99  # thousand VND per paid occurrence
DAILY_COST = 81  # three picks at 27 thousand VND


def standardize(x: np.ndarray) -> np.ndarray:
    x = x.astype(float)
    sd = x.std(axis=1, keepdims=True)
    return np.divide(x - x.mean(axis=1, keepdims=True), sd,
                     out=np.zeros_like(x), where=sd > 0)


def top_three(score: np.ndarray) -> np.ndarray:
    return np.argsort(-score, axis=1, kind="stable")[:, :3]


def block_interval(x: np.ndarray, seed: int = 2718, reps: int = 3000) -> list[float]:
    n = len(x)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(reps, int(np.ceil(n / 7))))
    ix = (starts[:, :, None] + np.arange(7)).reshape(reps, -1)[:, :n] % n
    return np.quantile(x[ix].mean(axis=1), [0.025, 0.975]).tolist()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prizes = normalize_prizes(pd.read_csv(SOURCE, dtype=str)).reset_index()
    dates, _, _, counts, _ = extract_slot_digits_and_counts(prizes)
    targets = np.flatnonzero(dates >= pd.Timestamp("2008-01-01"))
    target_dates = dates[targets]
    actual = counts[targets]
    years = target_dates.year.to_numpy()
    eras = {
        "development_2008_2015": (years >= 2008) & (years <= 2015),
        "validation_2016_2020": (years >= 2016) & (years <= 2020),
        "audit_2021_2026": years >= 2021,
        "recent_2024_2026": years >= 2024,
    }
    for year in sorted(set(years)):
        eras[str(year)] = years == year
    prefix = np.vstack((np.zeros((1, 100), dtype=np.int32),
                        counts.cumsum(axis=0, dtype=np.int32)))

    def history(days: int) -> np.ndarray:
        starts = dates.searchsorted(target_dates - pd.Timedelta(days=days))
        return prefix[targets] - prefix[starts]

    f7, f30, f90, f365 = (history(w) for w in (7, 30, 90, 365))
    lookup = {date: row for row, date in enumerate(dates)}
    previous = np.zeros_like(actual)
    special = np.zeros_like(actual)
    special_endings = prizes.special.astype(str).str[-2:].astype(int).to_numpy()
    for i, date in enumerate(target_dates):
        prior = lookup.get(date - pd.Timedelta(days=1))
        if prior is not None:
            previous[i] = counts[prior]
            special[i, special_endings[prior]] = 1
    ending = np.arange(100)
    digit_recent = f30.reshape(-1, 10, 10).sum(axis=2)[:, ending // 10] + \
        f30.reshape(-1, 10, 10).sum(axis=1)[:, ending % 10]
    digit_previous = previous.reshape(-1, 10, 10).sum(axis=2)[:, ending // 10] + \
        previous.reshape(-1, 10, 10).sum(axis=1)[:, ending % 10]
    features = {
        "seven_day_frequency": f7,
        "thirty_day_frequency": f30,
        "year_frequency": f365,
        "previous_exact": previous,
        "previous_digits": digit_previous,
        "previous_special": special,
        "recent_digit_frequency": digit_recent,
    }

    baseline_picks = top_three(f90)
    base = np.take_along_axis(actual, baseline_picks, axis=1).sum(axis=1)
    archived = pd.read_csv(ROOT / "work/reports/three_model_5yr_comparison/daily.csv")
    a_ix = target_dates.get_indexer(pd.to_datetime(archived.date))
    assert (a_ix >= 0).all()
    assert np.array_equal(base[a_ix], archived.freq90_occ.to_numpy())

    z90 = standardize(f90)
    candidates: dict[str, np.ndarray] = {"baseline_frequency_90d": base}
    candidate_picks: dict[str, np.ndarray] = {"baseline_frequency_90d": baseline_picks}
    for name, feature in features.items():
        z = standardize(feature)
        for weight in (0.25, 0.5):
            rule = f"freq90_plus_{weight:g}_{name}"
            chosen = top_three(z90 + weight * z)
            candidates[rule] = np.take_along_axis(actual, chosen, axis=1).sum(axis=1)
            candidate_picks[rule] = chosen

    score_rows = []
    for era, mask in eras.items():
        for name, occ in candidates.items():
            diff = occ[mask] - base[mask]
            score_rows.append({"era": era, "rule": name, "draws": int(mask.sum()),
                               "occurrences": int(occ[mask].sum()),
                               "roi_pct": 100 * (PAYOUT * occ[mask].mean() / DAILY_COST - 1),
                               "delta_occ_vs_baseline": int(diff.sum()),
                               "delta_occ_per_day": float(diff.mean())})
    score_df = pd.DataFrame(score_rows)
    score_df.to_csv(OUT / "score_overlays.csv", index=False)
    dev = score_df.query("era == 'development_2008_2015' and rule != 'baseline_frequency_90d'")
    chosen_rule = dev.sort_values(["delta_occ_vs_baseline", "rule"], ascending=[False, True]).iloc[0]["rule"]
    chosen_occ = candidates[chosen_rule]

    # Simple skip-day signals known before the target draw. Thresholds are fixed
    # at each signal's development-era median. Both directions are considered.
    sorted_counts = np.sort(f90, axis=1)[:, ::-1]
    strength = {
        "top3_frequency_sum": np.take_along_axis(f90, baseline_picks, axis=1).sum(axis=1),
        "third_fourth_gap": sorted_counts[:, 2] - sorted_counts[:, 3],
        "frequency_spread": f90.std(axis=1),
        "recent_top3_count": np.take_along_axis(f30, baseline_picks, axis=1).sum(axis=1),
        "seven_day_top3_count": np.take_along_axis(f7, baseline_picks, axis=1).sum(axis=1),
        "yesterday_top3_count": np.take_along_axis(previous, baseline_picks, axis=1).sum(axis=1),
        "distinct_tens_in_top3": np.array([len(set(p // 10)) for p in baseline_picks]),
    }
    filter_rows = []
    filter_masks = {}
    for name, signal in strength.items():
        threshold = float(np.median(signal[eras["development_2008_2015"]]))
        for direction in ("high", "low"):
            # Strict inequality on low avoids retaining all days when median=0.
            keep = signal >= threshold if direction == "high" else signal < threshold
            rule = f"{name}_{direction}"
            filter_masks[rule] = keep
            for era, era_mask in eras.items():
                active = keep & era_mask
                coverage = float(active.sum() / era_mask.sum())
                active_occ = base[active]
                active_profit = int((PAYOUT * active_occ - DAILY_COST).sum())
                baseline_profit = int((PAYOUT * base[era_mask] - DAILY_COST).sum())
                filter_rows.append({"era": era, "rule": rule, "threshold_from_development": threshold,
                                    "days": int(era_mask.sum()), "staked_days": int(active.sum()),
                                    "coverage": coverage, "occurrences": int(active_occ.sum()),
                                    "roi_pct_on_staked_days":
                                        100 * active_profit / (DAILY_COST * active.sum()) if active.sum() else np.nan,
                                    "profit_thousand_vnd": active_profit,
                                    "profit_gain_vs_bet_every_day_thousand_vnd": active_profit - baseline_profit})
    filter_df = pd.DataFrame(filter_rows)
    filter_df.to_csv(OUT / "skip_day_overlays.csv", index=False)
    dev_filters = filter_df.query("era == 'development_2008_2015' and coverage >= 0.4 and coverage <= 0.85")
    best_skip = (dev_filters.sort_values(["profit_gain_vs_bet_every_day_thousand_vnd", "rule"],
                                         ascending=[False, True]).iloc[0]["rule"]
                 if len(dev_filters) else None)

    selected = {
        "chosen_score_overlay_on_development": chosen_rule,
        "chosen_skip_overlay_on_development": best_skip,
        "baseline_periods": {}, "score_overlay_periods": {}, "skip_overlay_periods": {},
    }
    for era in ("development_2008_2015", "validation_2016_2020", "audit_2021_2026", "recent_2024_2026"):
        mask = eras[era]
        base_roi_block = [100 * (PAYOUT * x / DAILY_COST - 1)
                          for x in block_interval(base[mask])]
        selected["baseline_periods"][era] = {
            "draws": int(mask.sum()),
            "occurrences": int(base[mask].sum()),
            "roi_pct": float(100 * (PAYOUT * base[mask].mean() / DAILY_COST - 1)),
            "roi_block95": base_roi_block,
        }
        difference = chosen_occ[mask] - base[mask]
        row = score_df[(score_df.era == era) & (score_df.rule == chosen_rule)].iloc[0]
        selected["score_overlay_periods"][era] = {
            "delta_occurrences": int(difference.sum()),
            "delta_per_day_block95": block_interval(difference),
            "overlay_roi_pct": float(row.roi_pct),
        }
        if best_skip:
            frow = filter_df[(filter_df.era == era) & (filter_df.rule == best_skip)].iloc[0]
            selected["skip_overlay_periods"][era] = {
                "staked_days": int(frow.staked_days),
                "coverage": float(frow.coverage),
                "roi_pct_on_staked_days": float(frow.roi_pct_on_staked_days),
                "profit_gain_vs_every_day_thousand_vnd": int(frow.profit_gain_vs_bet_every_day_thousand_vnd),
            }
    (OUT / "selected_rules.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    daily = pd.DataFrame({"date": target_dates.strftime("%Y-%m-%d"),
                          "baseline_picks": [" ".join(f"{x:02d}" for x in p) for p in baseline_picks],
                          "baseline_occurrences": base,
                          "chosen_overlay_picks": [" ".join(f"{x:02d}" for x in p)
                                                   for p in candidate_picks[chosen_rule]],
                          "chosen_overlay_occurrences": chosen_occ})
    if best_skip:
        daily["chosen_skip_stake"] = filter_masks[best_skip].astype(int)
    daily.to_csv(OUT / "daily_selected.csv", index=False)
    print(json.dumps(selected, indent=2))
    print("All overlays later 2021-2026:")
    print(score_df.query("era == 'audit_2021_2026'")
          [["rule", "occurrences", "delta_occ_vs_baseline"]].to_string(index=False))


if __name__ == "__main__":
    main()
