"""Research the dynamic prize-tier digit model on XSMN and XSMT holdouts."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.data_loader import MATRIX_WIDTH, NUMBER_COLUMNS
from src.regional_hierarchical import estimate_station_prior_draws
from src.regional_prize_features import (
    REGIONAL_DRAW_COUNT,
    normalize_regional_prize_source,
)
from src.regional_tier_digit import (
    TIER_NAMES,
    digit_shift_test,
    regional_tier_count_rows,
    tier_digit_expected_counts,
)


DISCOVERY_END = pd.Timestamp("2019-12-31")
DEVELOPMENT_YEARS = (2020, 2021, 2022)
VALIDATION_YEARS = (2023, 2024)
AUDIT_YEARS = (2025, 2026)
HALF_LIVES: tuple[int | None, ...] = (90, 180, 365, None)
PRIOR_PAIRS = ((100.0, 100.0), (1_000.0, 1_000.0), (10_000.0, 10_000.0))
CHANGE_WINDOWS: tuple[int | None, ...] = (None, 180, 365)
CHANGE_ALPHA = 0.001
CHANGE_MIN_EFFECT = 0.03
CHANGE_MIN_OUTCOMES = 500
LOWER_Z = 1.96
STAKE_PER_NUMBER = 18_000
PAYOUT_PER_OCCURRENCE = 98_000
TOP_K = 3


def _load_source(region: str, source_dir: Path) -> pd.DataFrame:
    raw = pd.read_csv(
        source_dir / f"source_{region}.csv",
        dtype="string",
        keep_default_na=False,
    )
    return normalize_regional_prize_source(raw, region=region)


def causal_tier_history(
    source: pd.DataFrame,
    counts: np.ndarray,
    *,
    half_life_days: int | None,
    by_station: bool,
    max_age_days: int | None = None,
) -> np.ndarray:
    """Return decayed tier counts strictly before every target row.

    Parallel province draws on one date receive identical regional history.
    Optional ``max_age_days`` produces the recent-state counterpart used only
    when the causal change detector fires.
    """
    expected_shape = (len(source), len(TIER_NAMES), MATRIX_WIDTH)
    if counts.shape != expected_shape:
        raise ValueError(f"counts must have shape {expected_shape}.")
    if half_life_days is not None and half_life_days <= 0:
        raise ValueError("half_life_days must be None or positive.")
    if max_age_days is not None and max_age_days < 1:
        raise ValueError("max_age_days must be None or positive.")
    days = source["date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    stations = source["province_slug"].to_numpy(dtype=object)
    output = np.zeros(expected_shape, dtype=float)
    states: dict[str, np.ndarray] = {}
    last_days: dict[str, int] = {}
    queues: dict[str, deque[tuple[int, np.ndarray]]] = {}

    def advance(key: str, day: int) -> np.ndarray:
        state = states.setdefault(
            key, np.zeros((len(TIER_NAMES), MATRIX_WIDTH), dtype=float)
        )
        if key in last_days and half_life_days is not None:
            state *= math.exp2(-(day - last_days[key]) / half_life_days)
        last_days[key] = day
        if max_age_days is not None:
            queue = queues.setdefault(key, deque())
            while queue and queue[0][0] < day - max_age_days:
                old_day, old_counts = queue.popleft()
                factor = (
                    1.0
                    if half_life_days is None
                    else math.exp2(-(day - old_day) / half_life_days)
                )
                state -= factor * old_counts
            np.maximum(state, 0.0, out=state)
        return state

    for day in np.unique(days):
        rows = np.flatnonzero(days == day)
        keys = (
            stations[rows]
            if by_station
            else np.full(len(rows), "region", dtype=object)
        )
        for row, raw_key in zip(rows, keys):
            output[row] = advance(str(raw_key), int(day))
        if by_station:
            for row, raw_key in zip(rows, keys):
                key = str(raw_key)
                states[key] += counts[row]
                if max_age_days is not None:
                    queues[key].append((int(day), counts[row].copy()))
        else:
            addition = counts[rows].sum(axis=0)
            states["region"] += addition
            if max_age_days is not None:
                queues["region"].append((int(day), addition.copy()))
    return output


def causal_change_flags(
    source: pd.DataFrame,
    counts: np.ndarray,
    *,
    window_days: int,
) -> np.ndarray:
    """Evaluate the prespecified old/recent split before each distinct date."""
    if window_days < 2:
        raise ValueError("window_days must be >= 2.")
    days = source["date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    unique_days, inverse = np.unique(days, return_inverse=True)
    daily = np.zeros((len(unique_days), MATRIX_WIDTH), dtype=np.int64)
    pair_counts = counts.sum(axis=1, dtype=np.int64)
    np.add.at(daily, inverse, pair_counts)
    prefix = np.vstack(
        [np.zeros((1, MATRIX_WIDTH), dtype=np.int64), np.cumsum(daily, axis=0)]
    )
    day_flags = np.zeros(len(unique_days), dtype=bool)
    half = window_days // 2
    for index, day in enumerate(unique_days):
        old_start = int(np.searchsorted(unique_days, day - window_days, side="left"))
        midpoint = int(np.searchsorted(unique_days, day - half, side="left"))
        old_counts = prefix[midpoint] - prefix[old_start]
        recent_counts = prefix[index] - prefix[midpoint]
        day_flags[index] = digit_shift_test(
            old_counts,
            recent_counts,
            alpha=CHANGE_ALPHA,
            min_effect=CHANGE_MIN_EFFECT,
            min_outcomes=CHANGE_MIN_OUTCOMES,
        )[0]
    return day_flags[inverse]


def _period(years: pd.Series) -> pd.Series:
    values = years.to_numpy(dtype=int)
    result = np.full(len(years), "outside", dtype=object)
    result[np.isin(values, DEVELOPMENT_YEARS)] = "development_2020_2022"
    result[np.isin(values, VALIDATION_YEARS)] = "validation_2023_2024"
    result[np.isin(values, AUDIT_YEARS)] = "audit_2025_2026_partial"
    return pd.Series(result, index=years.index, dtype="string")


def _strategy_name(
    half_life: int | None,
    digit_prior: float,
    interaction_prior: float,
    change_window: int | None,
) -> str:
    half = "all" if half_life is None else f"{half_life}d"
    change = "none" if change_window is None else f"{change_window}d"
    return (
        f"half_{half}_digit_{digit_prior:g}_interaction_{interaction_prior:g}"
        f"_change_{change}"
    )


def prediction_frame(
    source: pd.DataFrame,
    actual: np.ndarray,
    expected: np.ndarray,
    lower: np.ndarray,
    change_flags: np.ndarray,
    *,
    strategy: str,
) -> pd.DataFrame:
    probability = expected / REGIONAL_DRAW_COUNT
    order = np.argsort(-expected, axis=1, kind="stable")[:, :TOP_K]
    top_occurrences = np.take_along_axis(actual, order, axis=1).sum(axis=1)
    threshold = STAKE_PER_NUMBER / PAYOUT_PER_OCCURRENCE
    selections = np.zeros(len(source), dtype=np.int64)
    paid = np.zeros(len(source), dtype=np.int64)
    selected_text: list[str] = []
    for row in range(len(source)):
        eligible = np.flatnonzero(lower[row] > threshold)
        eligible = eligible[
            np.argsort(-expected[row, eligible], kind="stable")[:TOP_K]
        ]
        selections[row] = len(eligible)
        paid[row] = int(actual[row, eligible].sum())
        selected_text.append(" ".join(NUMBER_COLUMNS[index] for index in eligible))
    return pd.DataFrame(
        {
            "region": source["region"].astype(str),
            "date": source["date"],
            "year": source["date"].dt.year,
            "period": _period(source["date"].dt.year),
            "province": source["province"].astype(str),
            "province_slug": source["province_slug"].astype(str),
            "strategy": strategy,
            "top3_numbers": [
                " ".join(NUMBER_COLUMNS[index] for index in row) for row in order
            ],
            "selected_numbers": selected_text,
            "log_loss_per_outcome": -(
                actual * np.log(probability)
            ).sum(axis=1)
            / REGIONAL_DRAW_COUNT,
            "top_probability_lift_pp": (
                probability.max(axis=1) - 1.0 / MATRIX_WIDTH
            )
            * 100.0,
            "top3_paid_occurrences": top_occurrences,
            "selective_selections": selections,
            "selective_paid_occurrences": paid,
            "change_detected": change_flags,
        }
    )


def _metric_row(group: pd.DataFrame) -> dict[str, object]:
    draws = len(group)
    top3_paid = int(group["top3_paid_occurrences"].sum())
    top3_cost = draws * TOP_K * STAKE_PER_NUMBER
    top3_profit = top3_paid * PAYOUT_PER_OCCURRENCE - top3_cost
    selections = int(group["selective_selections"].sum())
    selective_paid = int(group["selective_paid_occurrences"].sum())
    selective_cost = selections * STAKE_PER_NUMBER
    selective_profit = selective_paid * PAYOUT_PER_OCCURRENCE - selective_cost
    log_gain = math.log(MATRIX_WIDTH) - group["log_loss_per_outcome"]
    log_gain_se = float(log_gain.std(ddof=1) / math.sqrt(draws))
    return {
        "draws": draws,
        "mean_log_loss": float(group["log_loss_per_outcome"].mean()),
        "log_gain_vs_uniform": float(log_gain.mean()),
        "log_gain_ci_low": float(log_gain.mean() - 1.96 * log_gain_se),
        "log_gain_ci_high": float(log_gain.mean() + 1.96 * log_gain_se),
        "mean_top_probability_lift_pp": float(
            group["top_probability_lift_pp"].mean()
        ),
        "top3_occurrences_per_draw": top3_paid / draws,
        "top3_profit_vnd": top3_profit,
        "top3_roi": top3_profit / top3_cost,
        "change_rate": float(group["change_detected"].mean()),
        "selective_draw_coverage": float(
            group["selective_selections"].gt(0).mean()
        ),
        "selective_selections": selections,
        "selective_paid_occurrences": selective_paid,
        "selective_profit_vnd": selective_profit,
        "selective_roi": (
            selective_profit / selective_cost if selective_cost else math.nan
        ),
    }


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    included = predictions.loc[~predictions["period"].eq("outside")]
    rows: list[dict[str, object]] = []
    for (region, strategy, period), group in included.groupby(
        ["region", "strategy", "period"], sort=True
    ):
        rows.append(
            {
                "region": region,
                "strategy": strategy,
                "period": period,
                **_metric_row(group),
            }
        )
    for (region, strategy, year), group in included.groupby(
        ["region", "strategy", "year"], sort=True
    ):
        rows.append(
            {
                "region": region,
                "strategy": strategy,
                "period": str(year),
                **_metric_row(group),
            }
        )
    return pd.DataFrame(rows)


def _select(summary: pd.DataFrame, region: str) -> str:
    development = summary.loc[
        summary["region"].eq(region)
        & summary["period"].eq("development_2020_2022")
    ]
    return str(
        development.sort_values(
            ["mean_log_loss", "strategy"], kind="stable"
        ).iloc[0]["strategy"]
    )


def _markdown(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame.loc[:, columns].copy()
    for column in shown.select_dtypes(include="number"):
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.6f}"
            )
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in shown.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *body])


def run(args: argparse.Namespace) -> Path:
    args.output.mkdir(parents=True, exist_ok=True)
    all_predictions: list[pd.DataFrame] = []
    cache: dict[tuple[str, str], pd.DataFrame] = {}
    eb_priors: dict[str, float] = {}
    source_hashes: dict[str, str] = {}
    selected_parameters: dict[str, dict[str, object]] = {}
    for region in ("xsmn", "xsmt"):
        source = _load_source(region, args.source_dir)
        source_path = args.source_dir / f"source_{region}.csv"
        source_hashes[region] = hashlib.sha256(source_path.read_bytes()).hexdigest()
        tier_counts = regional_tier_count_rows(source).astype(float)
        actual = tier_counts.sum(axis=1)
        evaluation = source["date"].dt.year.ge(min(DEVELOPMENT_YEARS)).to_numpy()
        eb_priors[region] = estimate_station_prior_draws(
            source,
            through=DISCOVERY_END,
            uniform_prior_draws=50.0,
        )
        flags_by_window = {
            window: (
                np.zeros(len(source), dtype=bool)
                if window is None
                else causal_change_flags(source, tier_counts, window_days=window)
            )
            for window in CHANGE_WINDOWS
        }
        for half_life in HALF_LIVES:
            full_region = causal_tier_history(
                source,
                tier_counts,
                half_life_days=half_life,
                by_station=False,
            )
            full_station = causal_tier_history(
                source,
                tier_counts,
                half_life_days=half_life,
                by_station=True,
            )
            recent_histories: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for window in (value for value in CHANGE_WINDOWS if value is not None):
                recent_histories[window] = (
                    causal_tier_history(
                        source,
                        tier_counts,
                        half_life_days=half_life,
                        by_station=False,
                        max_age_days=window // 2,
                    ),
                    causal_tier_history(
                        source,
                        tier_counts,
                        half_life_days=half_life,
                        by_station=True,
                        max_age_days=window // 2,
                    ),
                )
            for digit_prior, interaction_prior in PRIOR_PAIRS:
                for change_window in CHANGE_WINDOWS:
                    flags = flags_by_window[change_window]
                    region_history = full_region
                    station_history = full_station
                    if change_window is not None:
                        recent_region, recent_station = recent_histories[change_window]
                        region_history = np.where(
                            flags[:, None, None], recent_region, full_region
                        )
                        station_history = np.where(
                            flags[:, None, None], recent_station, full_station
                        )
                    rows = np.flatnonzero(evaluation)
                    expected = np.empty((len(rows), MATRIX_WIDTH), dtype=float)
                    lower = np.empty_like(expected)
                    for output_row, source_row in enumerate(rows):
                        expected[output_row], lower[output_row] = (
                            tier_digit_expected_counts(
                                region_history[source_row],
                                station_history[source_row],
                                digit_prior_draws=digit_prior,
                                interaction_prior_draws=interaction_prior,
                                station_prior_draws=eb_priors[region],
                                lower_z=LOWER_Z,
                            )
                        )
                    strategy = _strategy_name(
                        half_life,
                        digit_prior,
                        interaction_prior,
                        change_window,
                    )
                    frame = prediction_frame(
                        source.loc[evaluation].reset_index(drop=True),
                        actual[evaluation],
                        expected,
                        lower,
                        flags[evaluation],
                        strategy=strategy,
                    )
                    all_predictions.append(frame)
                    cache[(region, strategy)] = frame
        print(
            f"{region.upper()}: {len(source)} draws; station prior "
            f"{eb_priors[region]:.2f}",
            flush=True,
        )

    predictions = pd.concat(all_predictions, ignore_index=True)
    candidate_summary = summarize(predictions)
    selected = {region: _select(candidate_summary, region) for region in ("xsmn", "xsmt")}
    selected_predictions = pd.concat(
        [cache[(region, selected[region])] for region in ("xsmn", "xsmt")],
        ignore_index=True,
    )
    selected_summary = summarize(selected_predictions)
    selected_summary = selected_summary.loc[
        selected_summary.apply(
            lambda row: row["strategy"] == selected[str(row["region"])], axis=1
        )
    ].reset_index(drop=True)
    candidate_summary.to_csv(args.output / "candidate_summary.csv", index=False)
    selected_predictions.to_csv(args.output / "selected_predictions.csv", index=False)
    selected_summary.to_csv(args.output / "selected_summary.csv", index=False)

    for region, strategy in selected.items():
        parts = strategy.split("_")
        half_text = parts[1]
        change_text = parts[-1]
        selected_parameters[region] = {
            "strategy": strategy,
            "half_life_days": None if half_text == "all" else int(half_text[:-1]),
            "digit_prior_draws": float(parts[3]),
            "interaction_prior_draws": float(parts[5]),
            "station_prior_draws": eb_priors[region],
            "change_window_days": (
                None if change_text == "none" else int(change_text[:-1])
            ),
            "change_alpha": CHANGE_ALPHA,
            "change_min_effect": CHANGE_MIN_EFFECT,
            "lower_z": LOWER_Z,
        }
    deployment = {
        "model": "RegionalTierDigitPredictor",
        "status": "experimental_paper_trading",
        "wagering_enabled": False,
        "recommendation": "NO_BET",
        "stake_per_number_vnd": STAKE_PER_NUMBER,
        "payout_per_occurrence_vnd": PAYOUT_PER_OCCURRENCE,
        "selected_on": list(DEVELOPMENT_YEARS),
        "regions": selected_parameters,
    }
    (args.output / "deployment_config.json").write_text(
        json.dumps(deployment, indent=2), encoding="utf-8"
    )
    protocol = {
        "discovery_end": DISCOVERY_END.strftime("%Y-%m-%d"),
        "development_years": list(DEVELOPMENT_YEARS),
        "validation_years": list(VALIDATION_YEARS),
        "audit_years": list(AUDIT_YEARS),
        "half_lives": list(HALF_LIVES),
        "prior_pairs": [list(pair) for pair in PRIOR_PAIRS],
        "change_windows": list(CHANGE_WINDOWS),
        "change_alpha": CHANGE_ALPHA,
        "change_min_effect": CHANGE_MIN_EFFECT,
        "change_min_outcomes": CHANGE_MIN_OUTCOMES,
        "selection_metric": "minimum mean per-outcome multinomial log loss",
        "source_sha256": source_hashes,
    }
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    chronological = selected_summary.loc[
        selected_summary["period"].isin(
            ("development_2020_2022", "validation_2023_2024", "audit_2025_2026_partial")
        )
    ]
    yearly = selected_summary.loc[
        selected_summary["period"].isin(
            tuple(str(year) for year in range(2020, 2027))
        )
    ]
    columns = [
        "region",
        "period",
        "draws",
        "mean_log_loss",
        "log_gain_vs_uniform",
        "log_gain_ci_low",
        "log_gain_ci_high",
        "mean_top_probability_lift_pp",
        "top3_occurrences_per_draw",
        "top3_profit_vnd",
        "top3_roi",
        "change_rate",
        "selective_draw_coverage",
        "selective_selections",
        "selective_profit_vnd",
        "selective_roi",
    ]
    report = f"""# Dynamic hierarchical prize-tier digit model cho XSMN/XSMT

## Thiết kế

- Tách 18 kết quả thành 9 tầng giải; mô hình riêng hàng chục, hàng đơn vị và
  tương tác 00-99 của từng tầng.
- Co posterior của đài về posterior chung của miền bằng Empirical-Bayes.
- Change-point dùng kiểm định G-test trên hai nửa cửa sổ hoàn toàn trước ngày
  dự báo, Bonferroni cho hàng chục/hàng đơn vị, alpha={CHANGE_ALPHA}, effect tối
  thiểu={CHANGE_MIN_EFFECT}.
- Cấu hình chỉ được chọn bằng log-loss 2020-2022. Giai đoạn 2023-2024 là
  validation; 2025-2026 chỉ audit hồi cứu.
- Cổng selective chỉ chọn số khi lower 95% expected occurrence vượt
  {STAKE_PER_NUMBER / PAYOUT_PER_OCCURRENCE:.6f}, là điểm hòa vốn 18/98.

## Cấu hình được chọn

| region | strategy | station_prior_draws |
| --- | --- | ---: |
| xsmn | {selected['xsmn']} | {eb_priors['xsmn']:.2f} |
| xsmt | {selected['xsmt']} | {eb_priors['xsmt']:.2f} |

## Kết quả theo giai đoạn

{_markdown(chronological, columns)}

## Kết quả từng năm

{_markdown(yearly, ["region", "period", "draws", "log_gain_vs_uniform", "top3_occurrences_per_draw", "top3_profit_vnd", "top3_roi", "selective_draw_coverage", "selective_selections", "selective_profit_vnd"])}

## Quyết định triển khai

Trạng thái: **experimental paper-trading; wagering disabled (`NO_BET`)**.

`top3_*` mô phỏng trường hợp vẫn ép model chọn ba số mỗi đài. `selective_*`
là chính sách thực sự của model: được phép không chọn số nào. Không bật cược
chỉ vì một giai đoạn hồi cứu có lãi; cần log-gain ngoài mẫu dương ổn định và
paper-trading prospective với cấu hình đã đóng băng.
"""
    (args.output / "report.md").write_text(report, encoding="utf-8")
    print(f"Wrote {args.output / 'report.md'}", flush=True)
    return args.output


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("work/reports/regional_prize_poisson_90d_top3_2025_all"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("work/reports/regional_tier_digit_dynamic_2020_2026"),
    )
    return parser.parse_args(argv)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
