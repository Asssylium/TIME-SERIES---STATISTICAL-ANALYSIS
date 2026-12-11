"""Replay a fixed Poisson/Factored EB tie-break against Frequency 90d."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.backtests.build_poisson_score_cache import CACHE, read_cached_scores, score_cache_digest
from scripts.research.compare_three_models_5yr import plain_frequency_scores
from src.factored_eb_model import (
    FactoredEBConfig,
    FactoredEBPredictor,
    extract_slot_digits_and_counts,
    rank_top_k_ascending_tiebreak,
)
from src.prize_features import normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
FACTORED_EB_CONFIG = FactoredEBConfig(window_calendar_days=365, alpha=5000.0, grouping="pooled")
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"
POISSON_CACHE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit/cache"
REFERENCE_DAILY = ROOT / "work/reports/three_model_5yr_comparison/daily.csv"
OUTPUT = ROOT / "reports/research/frequency90_poisson_eb_tiebreak_2020_2026"
STAKE_PER_PICK = 27_000
GROSS_PER_OCCURRENCE = 99_000
PICK_COUNT = 3


def frequency90_tiebreak(
    frequency_scores: np.ndarray,
    poisson_scores: np.ndarray,
    factored_eb_scores: np.ndarray,
) -> dict:
    """Historical tie-break used only to reproduce the completed retrospective test."""
    scores = (frequency_scores, poisson_scores, factored_eb_scores)
    if any(score.shape != (100,) or not np.isfinite(score).all() for score in scores):
        raise ValueError("Expected three finite score vectors of length 100.")
    if any((score < 0).any() for score in scores):
        raise ValueError("Scores must be nonnegative.")

    baseline = rank_top_k_ascending_tiebreak(frequency_scores, k=3)
    replaced = baseline[2]
    tied = np.flatnonzero(frequency_scores == frequency_scores[replaced])
    candidates = [int(number) for number in tied if number not in baseline[:2] and number != replaced]
    poisson_order = rank_top_k_ascending_tiebreak(poisson_scores, k=100)
    eb_order = rank_top_k_ascending_tiebreak(factored_eb_scores, k=100)
    poisson_rank = np.empty(100, dtype=np.int64)
    eb_rank = np.empty(100, dtype=np.int64)
    poisson_rank[poisson_order] = np.arange(1, 101)
    eb_rank[eb_order] = np.arange(1, 101)
    eligible = [
        number for number in candidates
        if poisson_scores[number] > poisson_scores[replaced]
        and factored_eb_scores[number] > factored_eb_scores[replaced]
    ]
    selected = min(
        eligible,
        key=lambda number: (max(poisson_rank[number], eb_rank[number]),
                            poisson_rank[number] + eb_rank[number], number),
        default=replaced,
    )
    return {
        "baseline_top3": [f"{number:02d}" for number in baseline],
        "top3": [f"{number:02d}" for number in [*baseline[:2], selected]],
        "changed": selected != replaced,
        "replaced": f"{replaced:02d}" if selected != replaced else None,
        "replacement": f"{selected:02d}" if selected != replaced else None,
        "frequency_tied_candidates": [f"{number:02d}" for number in [replaced, *candidates]],
        "eligible_challengers": [f"{number:02d}" for number in eligible],
        "model_ranks": ({
            "replaced": {"poisson": int(poisson_rank[replaced]), "factored_eb": int(eb_rank[replaced])},
            "replacement": {"poisson": int(poisson_rank[selected]), "factored_eb": int(eb_rank[selected])},
        } if selected != replaced else None),
    }


def build_daily(source: Path, cache_dir: Path, *, cache_digest: str | None = None) -> pd.DataFrame:
    prizes = normalize_prizes(pd.read_csv(source, dtype=str)).reset_index()
    dates, tens, units, counts, tiers = extract_slot_digits_and_counts(prizes)
    date_to_row = {date: row for row, date in enumerate(dates)}
    predictor = FactoredEBPredictor(FACTORED_EB_CONFIG)
    records = []
    cache_paths = sorted(cache_dir.glob("*.npz"))

    for path in cache_paths:
        target = pd.Timestamp(path.stem)
        if target not in date_to_row or target - pd.Timedelta(days=1) not in date_to_row:
            continue
        actual = counts[date_to_row[target]]
        frequency = plain_frequency_scores(dates, counts, target, 90)
        poisson = read_cached_scores(path, "prize", cache_digest)
        eb = predictor.predict_for_origin(dates, tens, units, tiers, target).expected_counts
        decision = frequency90_tiebreak(frequency, poisson, eb)
        baseline = [int(number) for number in decision["baseline_top3"]]
        variant = [int(number) for number in decision["top3"]]
        changed = bool(decision["changed"])
        replaced = int(decision["replaced"]) if changed else None
        replacement = int(decision["replacement"]) if changed else None
        records.append({
            "date": target.strftime("%Y-%m-%d"),
            "baseline_picks": " ".join(f"{number:02d}" for number in baseline),
            "variant_picks": " ".join(f"{number:02d}" for number in variant),
            "changed": changed,
            "replaced_pick": f"{replaced:02d}" if replaced is not None else "",
            "replacement_pick": f"{replacement:02d}" if replacement is not None else "",
            "replaced_occurrences": int(actual[replaced]) if replaced is not None else 0,
            "replacement_occurrences": int(actual[replacement]) if replacement is not None else 0,
            "baseline_occurrences": int(actual[baseline].sum()),
            "variant_occurrences": int(actual[variant].sum()),
        })

    if not records:
        raise ValueError("No dates with actuals, previous-day history, and cached Poisson scores.")
    daily = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    if daily.date.duplicated().any():
        raise ValueError("Duplicate cached forecast dates.")

    if REFERENCE_DAILY.exists():
        reference = pd.read_csv(REFERENCE_DAILY, dtype={"date": str})
        paired = daily.merge(reference[["date", "freq90_occ"]], on="date", how="inner", validate="one_to_one")
        if len(paired) and not np.array_equal(
            paired.baseline_occurrences.to_numpy(dtype=np.int64),
            paired.freq90_occ.to_numpy(dtype=np.int64),
        ):
            raise ValueError("Frequency 90d baseline does not reconcile with the archived five-year comparison.")
    return daily


def summarize(frame: pd.DataFrame, label: str) -> dict:
    if frame.empty:
        return {"period": label, "draws": 0}
    changed = frame.loc[frame.changed]
    days = len(frame)
    cost = days * PICK_COUNT * STAKE_PER_PICK
    baseline_occ = int(frame.baseline_occurrences.sum())
    variant_occ = int(frame.variant_occurrences.sum())
    replaced_occ = int(changed.replaced_occurrences.sum())
    replacement_occ = int(changed.replacement_occurrences.sum())

    def roi(occurrences: int) -> float:
        return (occurrences * GROSS_PER_OCCURRENCE - cost) / cost if cost else 0.0

    return {
        "period": label,
        "draws": days,
        "changed_days": len(changed),
        "changed_rate": len(changed) / days,
        "replaced_pick_occurrences_on_changed_days": replaced_occ,
        "replacement_pick_occurrences_on_changed_days": replacement_occ,
        "changed_pick_occurrence_delta": replacement_occ - replaced_occ,
        "baseline_top3_occurrences": baseline_occ,
        "variant_top3_occurrences": variant_occ,
        "top3_occurrence_delta": variant_occ - baseline_occ,
        "stake_vnd_each_rule": cost,
        "baseline_receipts_vnd": baseline_occ * GROSS_PER_OCCURRENCE,
        "variant_receipts_vnd": variant_occ * GROSS_PER_OCCURRENCE,
        "baseline_net_vnd": baseline_occ * GROSS_PER_OCCURRENCE - cost,
        "variant_net_vnd": variant_occ * GROSS_PER_OCCURRENCE - cost,
        "baseline_roi": roi(baseline_occ),
        "variant_roi": roi(variant_occ),
    }


def write_report(daily: pd.DataFrame, source: Path, cache_dir: Path, output: Path,
                 *, cache_digest: str | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    daily = daily.copy()
    daily["year"] = pd.to_datetime(daily.date).dt.year
    periods = [
        summarize(daily, "all_cached_draws"),
        summarize(daily.loc[daily.year.between(2020, 2023)], "development_2020_2023"),
        summarize(daily.loc[daily.year.between(2024, 2026)], "reuse_check_2024_to_source_end"),
    ]
    annual = [summarize(group, str(year)) for year, group in daily.groupby("year", sort=True)]
    daily.to_csv(output / "daily.csv", index=False)
    pd.DataFrame(periods + annual).to_csv(output / "summary.csv", index=False)
    provenance = {
        "source": str(source.relative_to(ROOT) if source.is_relative_to(ROOT) else source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_last_draw": daily.date.max(),
        "poisson_cache": str(cache_dir.relative_to(ROOT) if cache_dir.is_relative_to(ROOT) else cache_dir),
        "poisson_cache_protocol_sha256": cache_digest,
        "poisson_cache_forecasts": len(daily),
        "factored_eb_config": FACTORED_EB_CONFIG.__dict__,
        "frequency_window_calendar_days": 90,
        "rule": (
            "Keep Frequency 90d's first two picks. Only consider numbers tied at the "
            "Frequency 90d third-place cutoff; switch from the lower-numbered baseline "
            "pick only when both cached Poisson 90d and Factored EB scores are strictly higher. "
            "Multiple qualifying replacements use best worst rank, then rank sum, then lower number."
        ),
        "validation_warning": (
            "Historical exploratory replay, not prospective confirmation. The 2024+ reuse-check "
            "dates have already been inspected in repository research; all figures are subject to "
            "backtest selection bias."
        ),
        "reference_frequency90_reconciliation": str(REFERENCE_DAILY.relative_to(ROOT)),
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (output / "report.md").write_text(render_report(periods, provenance), encoding="utf-8")
    return {"periods": periods, "annual": annual, "provenance": provenance}


def render_report(periods: list[dict], provenance: dict) -> str:
    all_days, dev, reuse = periods
    lines = [
        "# Frequency 90d Poisson/Factored EB tie-break: historical replay",
        "",
        f"Source draw range ends **{provenance['source_last_draw']}**. Cached Poisson forecasts: **{provenance['poisson_cache_forecasts']:,}**.",
        "",
        "This is an exploratory causal replay, not prospective evidence. The 2024+ period is a reuse check because these dates were already examined in repository research. Factored EB configuration and tie policy were held fixed throughout.",
        "",
        "## Main results",
        "",
        "| Period | Draws | Changed days | Replaced appearances (changed days) | Replacement appearances (changed days) | Changed-pick delta | Baseline Top-3 occurrences | Variant Top-3 occurrences | Top-3 delta | Baseline ROI | Variant ROI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in (all_days, dev, reuse):
        if row["draws"] == 0:
            continue
        lines.append(
            f"| {row['period']} | {row['draws']:,} | {row['changed_days']:,} "
            f"({row['changed_rate']:.2%}) | {row['replaced_pick_occurrences_on_changed_days']:,} "
            f"| {row['replacement_pick_occurrences_on_changed_days']:,} "
            f"| {row['changed_pick_occurrence_delta']:+,} | {row['baseline_top3_occurrences']:,} "
            f"| {row['variant_top3_occurrences']:,} | {row['top3_occurrence_delta']:+,} "
            f"| {row['baseline_roi']:+.2%} | {row['variant_roi']:+.2%} |"
        )
    lines += [
        "",
        "For both strategies, every forecast day stakes 27,000 VND on each of three distinct endings; each matching occurrence pays 99,000 VND gross. ROI uses net profit divided by stake. The revised strategy changes at most one pick, so its all-days occurrence delta equals the changed-pick delta.",
        "",
        "## Reproduction",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe -m scripts.research.frequency90_poisson_eb_tiebreak_backtest",
        "```",
        "",
        "Daily paired picks and actual counts are in `daily.csv`; period and annual summaries are in `summary.csv`; frozen inputs and caveats are in `provenance.json`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--poisson-cache", type=Path)
    parser.add_argument("--allow-legacy-cache", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    source = args.source.resolve()
    cache_dir = (args.poisson_cache or (POISSON_CACHE if args.allow_legacy_cache else CACHE)).resolve()
    cache_digest = score_cache_digest(source, cache_dir, allow_legacy=args.allow_legacy_cache)
    daily = build_daily(source, cache_dir, cache_digest=cache_digest)
    result = write_report(daily, source, cache_dir, args.output.resolve(), cache_digest=cache_digest)
    print(json.dumps({"output": str(args.output.resolve()), "periods": result["periods"]}, indent=2))


if __name__ == "__main__":
    main()
