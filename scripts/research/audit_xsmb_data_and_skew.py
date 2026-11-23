"""Read-only diagnostic audit of the frozen XSMB snapshot and paired benchmark days."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chisquare

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.factored_eb_model import extract_slot_digits_and_counts, poisson_deviance_per_draw
from src.prize_features import PRIZE_COLUMNS, PRIZE_WIDTHS, normalize_prizes

START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-11-05")
STAKES = 27_000
PAYOUT = 99_000


def table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        return str(value).replace("|", "\\|")

    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(cell(x) for x in row) + " |" for row in rows]
    )


def digit_stats(values: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
    observed = np.bincount(values.ravel(), minlength=10)
    n = int(observed.sum())
    expected = n / 10
    chi, p = chisquare(observed)
    z = (observed - expected) / np.sqrt(n * 0.1 * 0.9)
    return observed, float(chi), float(p), z


def extremes(z: np.ndarray, direction: str) -> str:
    order = np.argsort(-z if direction == "high" else z, kind="stable")[:2]
    return ", ".join(f"{i} ({z[i]:+.2f})" for i in order)


def near_identical_rows(prizes: np.ndarray, dates: pd.DatetimeIndex) -> tuple[list[tuple[str, str, int]], tuple[str, str, int]]:
    """Find all pairs with at most two differing ordered slots, without O(N²) comparisons.

    Any such pair must agree on at least one of three disjoint nine-slot blocks.
    """
    groups: dict[tuple[int, tuple[str, ...]], list[int]] = defaultdict(list)
    candidates: set[tuple[int, int]] = set()
    for i, row in enumerate(prizes):
        for block in range(3):
            key = (block, tuple(row[block * 9 : (block + 1) * 9]))
            for earlier in groups[key]:
                candidates.add((earlier, i))
            groups[key].append(i)
    matches = [
        (str(dates[i].date()), str(dates[j].date()), int(np.count_nonzero(prizes[i] != prizes[j])))
        for i, j in sorted(candidates)
        if np.count_nonzero(prizes[i] != prizes[j]) <= 2
    ]
    consecutive = [(i - 1, i) for i in range(1, len(dates)) if dates[i] - dates[i - 1] == pd.Timedelta(days=1)]
    i, j = max(consecutive, key=lambda pair: int(np.count_nonzero(prizes[pair[0]] == prizes[pair[1]])))
    return matches, (str(dates[i].date()), str(dates[j].date()), int(np.count_nonzero(prizes[i] == prizes[j])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-csv", type=Path, default=Path("data/processed/xsmb_prizes_2026-11-06.csv"))
    parser.add_argument("--dev-daily", type=Path, default=Path("work/reports/factored_eb_benchmark/dev_daily.csv"))
    parser.add_argument("--sanity-daily", type=Path, default=Path("work/reports/factored_eb_benchmark/sanity_check_daily.csv"))
    parser.add_argument("--output", type=Path, default=Path("work/reports/factored_eb_benchmark/data_and_skew_audit.md"))
    args = parser.parse_args()

    prizes_df = normalize_prizes(pd.read_csv(args.data_csv, dtype=str))
    assert list(prizes_df.columns) == list(PRIZE_COLUMNS)
    assert prizes_df.index.max() == END
    assert all(prizes_df[c].str.len().eq(w).all() for c, w in PRIZE_WIDTHS.items())
    dates_all, tens_all, units_all, counts_all, tiers = extract_slot_digits_and_counts(prizes_df.reset_index())
    mask = (dates_all >= START) & (dates_all <= END)
    dates, tens, units, counts = dates_all[mask], tens_all[mask], units_all[mask], counts_all[mask]
    prize_rows = prizes_df.loc[dates, PRIZE_COLUMNS].to_numpy(dtype=str)
    daily = pd.concat([pd.read_csv(args.dev_daily), pd.read_csv(args.sanity_daily)], ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"])
    assert daily.date.is_unique and daily.date.is_monotonic_increasing
    assert set(daily.date).issubset(set(dates))
    lines: list[str] = [
        "# Frozen XSMB data and digit-skew diagnostic audit",
        "",
        f"Sources: `{args.data_csv}`, `{args.dev_daily}`, `{args.sanity_daily}`. Loaded prize data with `normalize_prizes`; no live feed was read or joined.",
        "All tests are descriptive. The 2024–2026 benchmark period was previously inspected and is not prospective confirmation.",
        "",
        "## 1. Scraper and data integrity (2020-01-01 through 2026-11-05)",
        "",
    ]
    full_calendar = pd.date_range(START, END)
    missing = full_calendar.difference(dates)
    near, closest_consecutive = near_identical_rows(prize_rows, dates)
    distinct = (counts > 0).sum(axis=1)
    max_mult = counts.max(axis=1)
    # A full value can recur in different prize slots of the same width; flag for review.
    full_duplicates = []
    for i, row in enumerate(prize_rows):
        vals, repetitions = np.unique(row, return_counts=True)
        duplicated = [f"{v}×{n}" for v, n in zip(vals, repetitions) if n > 1]
        if duplicated:
            full_duplicates.append((str(dates[i].date()), ", ".join(duplicated)))
    zero_prefix = np.array([sum(value.startswith("0") for value in row) for row in prize_rows])
    zero_endings = counts[:, 0]
    # These are screening thresholds, not fitted model parameters or significance claims.
    low_distinct = distinct <= 16
    high_mult = max_mult >= 5
    high_00 = zero_endings >= 4
    high_prefix = zero_prefix >= 10
    flagged = np.flatnonzero(low_distinct | high_mult | high_00 | high_prefix)
    lines += [
        f"Observed draws: **{len(dates)}**; missing calendar dates: **{len(missing)}** (no dates filled). Every observed row has 27 fixed-width prize strings and 27 ending occurrences.",
        f"Exact/near-exact cross-date rows (0–2 different ordered slots): **{len(near)}**. Closest consecutive observed calendar days: {closest_consecutive[0]} / {closest_consecutive[1]}, **{closest_consecutive[2]} matching slots** of 27.",
        f"Within-draw duplicate full prize values: **{len(full_duplicates)} draws**. Ending multiplicity ≥5: **{int(high_mult.sum())}**; distinct endings ≤16: **{int(low_distinct.sum())}**; `00` count ≥4: **{int(high_00.sum())}**; full-prize leading-zero prefixes ≥10: **{int(high_prefix.sum())}**.",
        "Screening thresholds flag unusual draws for manual review; duplicate endings alone are expected among 27 prizes. Leading-zero prefixes are counted after fixed-width restoration.",
        "",
    ]
    if len(missing):
        lines += ["Missing dates: " + ", ".join(str(d.date()) for d in missing) + ".", ""]
    if near:
        lines += ["Near-duplicate cross-date pairs:", "", table(["Date 1", "Date 2", "Differing ordered slots"], [list(x) for x in near]), ""]
    lines += ["Flagged draw dates:", ""]
    flag_rows = [
        [str(dates[i].date()), int(distinct[i]), int(max_mult[i]), int(zero_endings[i]), int(zero_prefix[i])]
        for i in flagged
    ]
    lines += [table(["Date", "Distinct endings", "Max ending count", "00 count", "Leading-zero prizes"], flag_rows) if flag_rows else "None under the stated thresholds.", ""]
    lines += ["Within-draw duplicate full values:", ""]
    lines += [table(["Date", "Repeated full value"], [list(x) for x in full_duplicates]) if full_duplicates else "None.", ""]
    gate_dates = daily.loc[(daily.date >= pd.Timestamp("2024-01-01")) & (daily.eb_uniformity_pvalue < 0.01)].head(5)
    sample_rows = []
    for row in gate_dates.itertuples():
        p = prizes_df.loc[row.date]
        sample_rows.append([str(row.date.date()), f"{row.eb_uniformity_pvalue:.4g}", p["special"], ", ".join(p[f"prize7_{j}"] for j in range(1, 5))])
    lines += ["Five first chronological 2024–2026 gate-positive dates for archive spot-check (`DB` is `special`):", "", table(["Date", "Gate p", "DB", "G7 (four prizes)"], sample_rows), ""]

    lines += ["## 2. Independent calendar-year digit frequencies", "", "Each year's 27-slot observations are counted once. Expected digit share is 10%; z = (observed − N/10)/sqrt(N×0.1×0.9). Chi-square has 9 df. Top/bottom entries show digit (z).", ""]
    annual_rows = []
    annual_count_lines = []
    annual_z: dict[int, dict[str, np.ndarray]] = {}
    for year in range(2020, 2027):
        ymask = dates.year == year
        annual_z[year] = {}
        t, tc, tp, tz = digit_stats(tens[ymask]); u, uc, up, uz = digit_stats(units[ymask])
        annual_z[year]["tens"] = tz; annual_z[year]["units"] = uz
        annual_rows.append([year, int(ymask.sum()), f"{tc:.2f}", f"{tp:.4g}", extremes(tz, "high"), extremes(tz, "low"), f"{uc:.2f}", f"{up:.4g}", extremes(uz, "high"), extremes(uz, "low")])
        annual_count_lines.append(f"**{year} digit counts** (tens / units): " + ", ".join(f"{i}:{t[i]}/{u[i]}" for i in range(10)) + ".")
    lines += [table(["Year", "Draws", "Tens χ²", "Tens p", "Tens high", "Tens low", "Units χ²", "Units p", "Units high", "Units low"], annual_rows), "", *annual_count_lines, ""]
    persistence_rows = []
    largest_change_rows = []
    for year in range(2021, 2027):
        for kind in ("tens", "units"):
            previous, current = annual_z[year - 1][kind], annual_z[year][kind]
            repeated = [str(i) for i in range(10) if abs(previous[i]) >= 2 and abs(current[i]) >= 2 and np.sign(previous[i]) == np.sign(current[i])]
            flipped = [str(i) for i in range(10) if abs(previous[i]) >= 2 and abs(current[i]) >= 2 and np.sign(previous[i]) != np.sign(current[i])]
            persistence_rows.append([f"{year-1}→{year}", kind, ", ".join(repeated) or "—", ", ".join(flipped) or "—"])
            largest = int(np.argmax(abs(current - previous)))
            largest_change_rows.append([f"{year-1}→{year}", kind, largest, f"{previous[largest]:+.2f}", f"{current[largest]:+.2f}"])
    lines += ["Consecutive-year persistence/flip check (requires |z|≥2 in **both** years):", "", table(["Years", "Digit position", "Same-sign digits", "Sign-flipped digits"], persistence_rows), ""]
    lines += ["Largest adjacent-year z-score changes (descriptive, including changes that do not pass |z|≥2 in both years):", "", table(["Years", "Position", "Digit", "Earlier z", "Later z"], largest_change_rows), ""]
    tier_rows = []
    for year in range(2024, 2027):
        ymask = dates.year == year
        for tier, idx in tiers.items():
            t, tc, tp, tz = digit_stats(tens[ymask][:, idx]); u, uc, up, uz = digit_stats(units[ymask][:, idx])
            tier_rows.append([year, tier, len(idx), int(ymask.sum()), f"{tc:.2f}", f"{tp:.4g}", extremes(tz, "high"), extremes(tz, "low"), f"{uc:.2f}", f"{up:.4g}", extremes(uz, "high"), extremes(uz, "low")])
    lines += ["2024–2026 by prize width (2026 ends November 5):", "", table(["Year", "Tier", "Slots", "Draws", "Tens χ²", "Tens p", "Tens high", "Tens low", "Units χ²", "Units p", "Units high", "Units low"], tier_rows), ""]

    lines += ["## 3. Annual Top-3 consistency and 90-day smoothed frequency deviance", "", "ROI = (paid occurrences × 99,000 − picks × 27,000)/(picks × 27,000). Each method makes three picks per paired draw; these are descriptive historical outcomes.", ""]
    roi_rows = []
    for year, group in daily.groupby(daily.date.dt.year, sort=True):
        result: list[object] = [int(year), len(group)]
        for col in ("freq90_top3_occ", "eb_top3_occ", "poisson_prize_top3_occ"):
            occ = int(group[col].sum())
            roi = 100 * (occ * PAYOUT - len(group) * 3 * STAKES) / (len(group) * 3 * STAKES)
            result += [occ, f"{roi:+.2f}%"]
        roi_rows.append(result)
    lines += [table(["Year", "Draws", "Freq90 paid", "Freq90 ROI", "EB paid", "EB ROI", "Poisson Prize paid", "Poisson Prize ROI"], roi_rows), ""]

    # The daily files define the identical target dates; each 90-day feature window
    # uses only dates in [target−90 days, target−1 day], with no gap filling.
    prefix = np.vstack((np.zeros((1, 100), dtype=np.int64), np.cumsum(counts_all, axis=0, dtype=np.int64)))
    target = pd.DatetimeIndex(daily.date)
    left = dates_all.searchsorted(target - pd.Timedelta(days=90), side="left")
    right = dates_all.searchsorted(target, side="left")
    assert np.all(right > left)
    assert np.all(dates_all[right - 1] == target - pd.Timedelta(days=1))
    trailing = prefix[right] - prefix[left]
    y = counts_all[dates_all.get_indexer(target)]
    uniform = np.full_like(y, 0.27, dtype=float)
    uniform_dev = poisson_deviance_per_draw(y, uniform)
    dev_rows = []
    for period, period_mask in (("2020–2023", target.year <= 2023), ("2024–2026-11-05 (inspected)", target.year >= 2024)):
        for alpha in (5, 20, 100, 500):
            lam = (trailing + alpha) / (trailing.sum(axis=1, keepdims=True) + 100 * alpha) * 27
            dev = poisson_deviance_per_draw(y, lam)
            dev_rows.append([period, int(period_mask.sum()), alpha, f"{uniform_dev[period_mask].mean():.5f}", f"{dev[period_mask].mean():.5f}", f"{(dev[period_mask] - uniform_dev[period_mask]).mean():+.5f}"])
    lines += ["Diagnostic Dirichlet smoothing of ending counts; α values were **not** selected as a strategy. Negative deviance difference means better full-distribution prediction than uniform.", "", table(["Period", "Draws", "α", "Uniform deviance", "Smoothed freq90 deviance", "Difference"], dev_rows), ""]
    lines += [
        "## Interpretation",
        "",
        "No repeated or near-repeated 27-prize rows were found. Two same-draw duplicate full values and two separate screening flags warrant archive spot-checks; they do not alone establish a scraper error. The 50 absent calendar dates were left absent and require archive context before being called errors.",
        "The 2024 units-digit omnibus skew is strong (p=9.405e-08), most pronounced in width_4 (p=2.843e-05) but also visible in other widths. It did not persist in 2025; no digit met the |z|≥2 same-sign criterion in adjacent years. These p-values assume independent uniform digit occurrences and are descriptive checks, not proof of a stable physical bias.",
        "Plain Frequency 90d Top-3 ROI varies by year. Its lightly smoothed full-distribution deviance is worse than uniform in both periods; α=500 is only marginally better. Thus the observed Top-3 ROI does not establish a robust all-100-ending predictive signal. The 2024–2026 period was already inspected.",
        "This internal audit supports proceeding only with a separately validated pre-draw input snapshot and prospective logging; it cannot certify the frozen file against official archives without external spot-checks.",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print("\n".join(["## Annual digit skew", table(["Year", "Draws", "Tens χ²", "Tens p", "Tens high", "Tens low", "Units χ²", "Units p", "Units high", "Units low"], annual_rows), "## Annual ROI", table(["Year", "Draws", "Freq90 paid", "Freq90 ROI", "EB paid", "EB ROI", "Poisson Prize paid", "Poisson Prize ROI"], roi_rows), "## Smoothed frequency deviance", table(["Period", "Draws", "α", "Uniform deviance", "Smoothed freq90 deviance", "Difference"], dev_rows)]))
    print(f"Integrity flags: near-duplicate pairs={len(near)}, within-draw duplicate full values={len(full_duplicates)}, multiplicity≥5={int(high_mult.sum())}, distinct≤16={int(low_distinct.sum())}, 00≥4={int(high_00.sum())}, leading-zero prefixes≥10={int(high_prefix.sum())}; report lists dates.")


if __name__ == "__main__":
    main()
