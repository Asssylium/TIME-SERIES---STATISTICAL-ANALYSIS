"""Develop and audit a hierarchical empirical-Bayes XSMN/XSMT count model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.data_loader import MATRIX_WIDTH, NUMBER_COLUMNS
from src.regional_hierarchical import (
    estimate_station_prior_draws,
    hierarchical_expected_counts,
    regional_count_rows,
)
from src.regional_prize_features import (
    REGIONAL_DRAW_COUNT,
    normalize_regional_prize_source,
)


DISCOVERY_END = pd.Timestamp("2019-12-31")
DEVELOPMENT_YEARS = (2020, 2021, 2022)
VALIDATION_YEARS = (2023, 2024)
AUDIT_YEARS = (2025, 2026)
REGION_HALF_LIVES: tuple[int | None, ...] = (30, 60, 90, 180, 365, 730, None)
UNIFORM_PRIOR_DRAWS = (
    10.0,
    50.0,
    200.0,
    1_000.0,
    5_000.0,
    20_000.0,
    1_000_000.0,
)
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


def causal_history(
    source: pd.DataFrame,
    counts: np.ndarray,
    *,
    half_life_days: int | None,
    by_station: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return decayed counts/exposure strictly before each row's date.

    All parallel province draws on one date receive identical regional history;
    the date's outcomes are added only after every prediction for that date.
    """
    dates = source["date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    stations = source["province_slug"].to_numpy(dtype=object)
    output_counts = np.zeros((len(source), MATRIX_WIDTH), dtype=float)
    output_exposure = np.zeros(len(source), dtype=float)
    states: dict[str, np.ndarray] = {}
    exposures: dict[str, float] = {}
    last_days: dict[str, int] = {}
    unique_days = np.unique(dates)
    for day in unique_days:
        rows = np.flatnonzero(dates == day)
        keys = stations[rows] if by_station else np.full(len(rows), "region", dtype=object)
        for row, raw_key in zip(rows, keys):
            key = str(raw_key)
            state = states.setdefault(key, np.zeros(MATRIX_WIDTH, dtype=float))
            exposure = exposures.setdefault(key, 0.0)
            if key in last_days and half_life_days is not None:
                factor = math.exp2(-(int(day) - last_days[key]) / half_life_days)
                state *= factor
                exposure *= factor
                exposures[key] = exposure
            last_days[key] = int(day)
            output_counts[row] = state
            output_exposure[row] = exposure
        # Update only after every row on this date has received pre-date history.
        if by_station:
            for row, raw_key in zip(rows, keys):
                key = str(raw_key)
                states[key] += counts[row]
                exposures[key] += REGIONAL_DRAW_COUNT
        else:
            states["region"] += counts[rows].sum(axis=0)
            exposures["region"] += len(rows) * REGIONAL_DRAW_COUNT
    return output_counts, output_exposure


def _config_name(half_life: int | None, uniform_prior: float) -> str:
    half = "all" if half_life is None else f"{half_life}d"
    return f"region_{half}_uniform_{uniform_prior:g}draws"


def _period(years: pd.Series) -> pd.Series:
    values = years.to_numpy(dtype=int)
    result = np.full(len(years), "outside", dtype=object)
    result[np.isin(values, DEVELOPMENT_YEARS)] = "development_2020_2022"
    result[np.isin(values, VALIDATION_YEARS)] = "validation_2023_2024"
    result[np.isin(values, AUDIT_YEARS)] = "audit_2025_2026_partial"
    return pd.Series(result, index=years.index, dtype="string")


def _prediction_frame(
    source: pd.DataFrame,
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    strategy: str,
) -> pd.DataFrame:
    probability = expected / REGIONAL_DRAW_COUNT
    order = np.argsort(-expected, axis=1, kind="stable")[:, :TOP_K]
    occurrences = np.take_along_axis(actual, order, axis=1).sum(axis=1)
    distinct = (
        np.take_along_axis(actual, order, axis=1) > 0
    ).sum(axis=1)
    log_loss = -(actual * np.log(probability)).sum(axis=1) / REGIONAL_DRAW_COUNT
    top_probability_lift_pp = (
        probability.max(axis=1) - 1.0 / MATRIX_WIDTH
    ) * 100.0
    probability_range_pp = (
        probability.max(axis=1) - probability.min(axis=1)
    ) * 100.0
    return pd.DataFrame(
        {
            "region": source["region"].astype(str),
            "date": source["date"],
            "year": source["date"].dt.year,
            "period": _period(source["date"].dt.year),
            "province": source["province"].astype(str),
            "province_slug": source["province_slug"].astype(str),
            "strategy": strategy,
            "predicted_numbers": [
                " ".join(NUMBER_COLUMNS[index] for index in row) for row in order
            ],
            "log_loss_per_outcome": log_loss,
            "top_probability_lift_pp": top_probability_lift_pp,
            "probability_range_pp": probability_range_pp,
            "distinct_hits": distinct,
            "paid_occurrences": occurrences,
        }
    )


def _metric_row(group: pd.DataFrame) -> dict[str, float | int]:
    draws = len(group)
    occurrences = int(group["paid_occurrences"].sum())
    mean_occurrences = occurrences / draws
    occurrence_se = float(group["paid_occurrences"].std(ddof=1) / math.sqrt(draws))
    mean_log_loss = float(group["log_loss_per_outcome"].mean())
    log_gain = math.log(MATRIX_WIDTH) - group["log_loss_per_outcome"]
    log_gain_se = float(log_gain.std(ddof=1) / math.sqrt(draws))
    cost = draws * TOP_K * STAKE_PER_NUMBER
    receipts = occurrences * PAYOUT_PER_OCCURRENCE
    return {
        "draws": draws,
        "mean_log_loss": mean_log_loss,
        "log_gain_vs_uniform": float(log_gain.mean()),
        "log_gain_ci_low": float(log_gain.mean() - 1.96 * log_gain_se),
        "log_gain_ci_high": float(log_gain.mean() + 1.96 * log_gain_se),
        "mean_top_probability_lift_pp": float(
            group["top_probability_lift_pp"].mean()
        ),
        "mean_probability_range_pp": float(group["probability_range_pp"].mean()),
        "hit_rate": float(group["distinct_hits"].gt(0).mean()),
        "paid_occurrences": occurrences,
        "occurrences_per_draw": mean_occurrences,
        "occurrence_ci_low": mean_occurrences - 1.96 * occurrence_se,
        "occurrence_ci_high": mean_occurrences + 1.96 * occurrence_se,
        "profit_vnd": receipts - cost,
        "roi": (receipts - cost) / cost,
    }


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    included = predictions.loc[~predictions["period"].eq("outside")]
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
    candidates = summary.loc[
        summary["region"].eq(region)
        & summary["period"].eq("development_2020_2022")
    ]
    ranked = candidates.sort_values(
        ["mean_log_loss", "strategy"], ascending=[True, True], kind="stable"
    )
    return str(ranked.iloc[0]["strategy"])


def _markdown(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame.loc[:, columns].copy()
    for column in shown.select_dtypes(include="number"):
        if pd.api.types.is_float_dtype(shown[column]):
            shown[column] = shown[column].map(lambda value: f"{value:.5f}")
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in shown.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *body])


def _write_report(
    output: Path,
    *,
    selected_results: pd.DataFrame,
    eb: dict[str, float],
    selected: dict[str, str],
    baseline_2025: pd.DataFrame | None,
) -> None:
    chronological = selected_results.loc[
        selected_results["period"].isin(
            ("development_2020_2022", "validation_2023_2024", "audit_2025_2026_partial")
        )
    ].copy()
    yearly = selected_results.loc[
        selected_results["period"].isin(
            tuple(str(year) for year in range(2020, 2027))
        )
    ].copy()
    validation_ok = chronological.loc[
        chronological["period"].eq("validation_2023_2024"), "occurrences_per_draw"
    ].gt(TOP_K * STAKE_PER_NUMBER / PAYOUT_PER_OCCURRENCE).all()
    audit_ok = chronological.loc[
        chronological["period"].eq("audit_2025_2026_partial"), "occurrences_per_draw"
    ].gt(TOP_K * STAKE_PER_NUMBER / PAYOUT_PER_OCCURRENCE).all()
    deployment_status = (
        "validated for continued prospective paper trading"
        if validation_ok and audit_ok
        else "experimental only; not validated for real-stake use"
    )
    baseline_text = "Không tìm thấy baseline Poisson 2025."
    if baseline_2025 is not None:
        baseline_rows = []
        for row in baseline_2025.itertuples(index=False):
            cost = int(row.selections) * STAKE_PER_NUMBER
            receipts = int(row.paid_occurrences) * PAYOUT_PER_OCCURRENCE
            baseline_rows.append(
                {
                    "region": row.region,
                    "draws": int(row.draws),
                    "occurrences_per_draw": float(row.occurrences_per_draw),
                    "profit_vnd": receipts - cost,
                    "roi": (receipts - cost) / cost,
                }
            )
        baseline_text = _markdown(
            pd.DataFrame(baseline_rows),
            ["region", "draws", "occurrences_per_draw", "profit_vnd", "roi"],
        )
    report = f"""# Hierarchical Dirichlet-Multinomial / Empirical-Bayes cho XSMN và XSMT

## Giao thức

- Độ co theo đài được ước lượng chỉ từ dữ liệu đến **2019-12-31**.
- Chọn half-life và prior đều bằng log-loss trên **2020-2022**.
- Kiểm tra thời gian trên **2023-2024**; audit hồi cứu trên **2025-2026**.
- Mỗi dự báo chỉ dùng lượt quay có ngày nhỏ hơn ngày đích; các đài quay song
  song cùng ngày không nhìn thấy kết quả của nhau.
- Mục tiêu là vector 100 count có tổng đúng 18; xếp hạng Top-3 theo expected count.

## Empirical-Bayes station prior

| region | equivalent_prior_draws |
| --- | --- |
| xsmn | {eb['xsmn']:.2f} |
| xsmt | {eb['xsmt']:.2f} |

Prior rất lớn nghĩa là dữ liệu không phát hiện phân phối 00-99 riêng theo tỉnh
ổn định; posterior của tỉnh phải co mạnh về phân phối chung của miền.

## Cấu hình được chọn trên 2020-2022

| region | strategy |
| --- | --- |
| xsmn | {selected['xsmn']} |
| xsmt | {selected['xsmt']} |

## Kết quả theo giai đoạn

{_markdown(chronological, ["region", "strategy", "period", "draws", "mean_log_loss", "log_gain_vs_uniform", "log_gain_ci_low", "log_gain_ci_high", "mean_top_probability_lift_pp", "mean_probability_range_pp", "hit_rate", "occurrences_per_draw", "occurrence_ci_low", "occurrence_ci_high", "profit_vnd", "roi"])}

`log_gain_vs_uniform > 0` là tốt hơn phân phối đều theo proper scoring rule.
Ngưỡng hòa vốn Top-3 tại giá 18/98 là **0.55102 occurrence/lượt**.

Cả hai miền đều chọn `uniform_prior_draws=1,000,000`, đúng biên trên của lưới
nghiên cứu. Trên development, log-gain của XSMN vẫn âm; log-gain dương của XSMT
chỉ ở cấp 1e-9, về thực tế bằng 0. Vì vậy không nên diễn giải half-life được chọn
như một quy luật ổn định: posterior gần như phân phối đều và thứ hạng Top-3 chỉ
dựa trên chênh lệch xác suất rất nhỏ. Hai cột `mean_top_probability_lift_pp` và
`mean_probability_range_pp` định lượng trực tiếp mức chênh lệch đó theo điểm phần
trăm.

## Độ ổn định từng năm

{_markdown(yearly, ["region", "period", "draws", "mean_log_loss", "occurrences_per_draw", "profit_vnd", "roi"])}

## Baseline LightGBM Poisson 90 ngày năm 2025

{baseline_text}

## Quyết định triển khai

Trạng thái: **{deployment_status}**. Chế độ đặt cược được khóa ở **NO_BET**;
CLI chỉ xuất dự báo để paper-trading và giám sát prospective.

Model production dùng đúng cấu hình đã chọn sớm, không chỉnh lại bằng kết quả
2025-2026. Cấu hình được lưu trong `deployment_config.json`; CLI dự báo nằm ở
`scripts/operations/forecast_regional_hierarchical.py`.

Model này thích ứng đúng cấu trúc panel XSMN/XSMT và giảm variance so với việc
fit LightGBM riêng trên khoảng 12-25 lượt/tỉnh. Nó không mặc nhiên tạo lợi thế
đánh cược; quyết định sử dụng tiền thật phải dựa trên nhiều kỳ paper-trading
prospective với cấu hình bị đóng băng.
"""
    (output / "report.md").write_text(report, encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    all_predictions: list[pd.DataFrame] = []
    eb: dict[str, float] = {}
    source_hashes: dict[str, str] = {}
    selected_prediction_cache: dict[tuple[str, str], pd.DataFrame] = {}
    for region in ("xsmn", "xsmt"):
        source = _load_source(region, args.source_dir)
        source_path = args.source_dir / f"source_{region}.csv"
        source_hashes[region] = hashlib.sha256(source_path.read_bytes()).hexdigest()
        actual = regional_count_rows(source)
        eb[region] = estimate_station_prior_draws(
            source,
            through=DISCOVERY_END,
            uniform_prior_draws=50.0,
        )
        station_counts, station_exposure = causal_history(
            source, actual, half_life_days=None, by_station=True
        )
        evaluation = source["date"].dt.year.ge(min(DEVELOPMENT_YEARS))
        for half_life in REGION_HALF_LIVES:
            region_counts, region_exposure = causal_history(
                source, actual, half_life_days=half_life, by_station=False
            )
            for uniform_prior in UNIFORM_PRIOR_DRAWS:
                expected = np.vstack(
                    [
                        hierarchical_expected_counts(
                            region_counts[row],
                            float(region_exposure[row]),
                            station_counts[row],
                            float(station_exposure[row]),
                            uniform_prior_draws=uniform_prior,
                            station_prior_draws=eb[region],
                        )
                        for row in range(len(source))
                    ]
                )
                strategy = _config_name(half_life, uniform_prior)
                frame = _prediction_frame(
                    source.loc[evaluation].reset_index(drop=True),
                    actual[evaluation],
                    expected[evaluation],
                    strategy=strategy,
                )
                all_predictions.append(frame)
                selected_prediction_cache[(region, strategy)] = frame
        print(
            f"{region.upper()}: {len(source)} draws, EB prior={eb[region]:.2f}",
            flush=True,
        )

    predictions = pd.concat(all_predictions, ignore_index=True)
    summary = summarize(predictions)
    selected = {region: _select(summary, region) for region in ("xsmn", "xsmt")}
    selected_predictions = pd.concat(
        [selected_prediction_cache[(region, selected[region])] for region in selected],
        ignore_index=True,
    )
    selected_summary = summarize(selected_predictions)
    selected_summary = selected_summary.loc[
        selected_summary.apply(
            lambda row: row["strategy"] == selected[str(row["region"])], axis=1
        )
    ].reset_index(drop=True)
    summary.to_csv(output / "candidate_summary.csv", index=False)
    selected_predictions.to_csv(output / "selected_predictions.csv", index=False)
    selected_summary.to_csv(output / "selected_summary.csv", index=False)
    deployment = {
        "model": "RegionalHierarchicalCountPredictor",
        "status": "experimental_paper_trading",
        "wagering_enabled": False,
        "recommendation": "NO_BET",
        "reason": (
            "No stable out-of-sample log-score or profitability advantage over "
            "the uniform baseline."
        ),
        "selected_on": list(DEVELOPMENT_YEARS),
        "empirical_bayes_fit_through": DISCOVERY_END.strftime("%Y-%m-%d"),
        "regions": {
            region: {
                "strategy": selected[region],
                "region_half_life_days": (
                    None
                    if "region_all_" in selected[region]
                    else int(selected[region].split("_")[1][:-1])
                ),
                "station_half_life_days": None,
                "uniform_prior_draws": float(
                    selected[region].split("_")[-1].replace("draws", "")
                ),
                "station_prior_draws": eb[region],
            }
            for region in selected
        },
        "top_k": TOP_K,
        "expected_count_total": REGIONAL_DRAW_COUNT,
    }
    (output / "deployment_config.json").write_text(
        json.dumps(deployment, indent=2), encoding="utf-8"
    )
    protocol = {
        "discovery_end": DISCOVERY_END.strftime("%Y-%m-%d"),
        "development_years": list(DEVELOPMENT_YEARS),
        "validation_years": list(VALIDATION_YEARS),
        "audit_years": list(AUDIT_YEARS),
        "region_half_lives": list(REGION_HALF_LIVES),
        "uniform_prior_draws": list(UNIFORM_PRIOR_DRAWS),
        "selection_metric": "minimum mean per-outcome multinomial log loss",
        "source_sha256": source_hashes,
        "economics": {
            "top_k": TOP_K,
            "stake_per_number_vnd": STAKE_PER_NUMBER,
            "payout_per_occurrence_vnd": PAYOUT_PER_OCCURRENCE,
        },
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    baseline_path = args.source_dir / "summary_by_region.csv"
    baseline = pd.read_csv(baseline_path) if baseline_path.exists() else None
    _write_report(
        output,
        selected_results=selected_summary,
        eb=eb,
        selected=selected,
        baseline_2025=baseline,
    )
    print(f"Wrote {output / 'report.md'}", flush=True)
    return output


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
        default=Path("work/reports/regional_hierarchical_eb_2020_2026"),
    )
    return parser.parse_args(argv)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
