"""Forecast scheduled XSMN/XSMT province draws with the frozen EB model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.regional_hierarchical import RegionalHierarchicalCountPredictor
from src.regional_prize_features import (
    normalize_regional_prize_source,
    read_regional_prize_source,
)


DEFAULT_CONFIG = Path(
    "work/reports/regional_hierarchical_eb_2020_2026/deployment_config.json"
)


def _date(value: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("Expected YYYY-MM-DD target date.") from exc
    if result.strftime("%Y-%m-%d") != value:
        raise argparse.ArgumentTypeError("Expected YYYY-MM-DD target date.")
    return result


def _load_source(region: str, path: Path | None) -> pd.DataFrame:
    if path is None:
        return read_regional_prize_source(region)
    raw = pd.read_csv(path, dtype="string", keep_default_na=False)
    return normalize_regional_prize_source(raw, region=region)


def scheduled_provinces(
    source: pd.DataFrame,
    target_date: pd.Timestamp,
    *,
    lookback_days: int = 370,
) -> list[str]:
    """Infer scheduled stations from their observed recent weekday cadence."""
    exact = source.loc[source["date"].eq(target_date), "province_slug"]
    if not exact.empty:
        return sorted(exact.astype(str).unique())
    history = source.loc[
        source["date"].between(
            target_date - pd.Timedelta(days=lookback_days),
            target_date - pd.Timedelta(days=1),
        )
    ]
    weekday = target_date.day_of_week
    result = [
        str(slug)
        for slug, rows in history.groupby("province_slug", sort=True)
        if weekday in set(rows["date"].dt.day_of_week)
    ]
    if not result:
        raise ValueError("Could not infer any province scheduled on target_date.")
    return result


def run(args: argparse.Namespace) -> Path:
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("model") != "RegionalHierarchicalCountPredictor":
        raise ValueError("Deployment config is for a different model.")
    region_config = config["regions"][args.region]
    source = _load_source(args.region, args.source)
    provinces = (
        args.province_slug
        if args.province_slug
        else scheduled_provinces(source, args.target_date)
    )
    unknown = sorted(set(provinces) - set(source["province_slug"].astype(str)))
    if unknown:
        raise ValueError(f"Unknown province slugs: {unknown}")
    model = RegionalHierarchicalCountPredictor(
        region_half_life_days=region_config["region_half_life_days"],
        station_half_life_days=region_config["station_half_life_days"],
        uniform_prior_draws=float(region_config["uniform_prior_draws"]),
        station_prior_draws=float(region_config["station_prior_draws"]),
    ).fit(source, target_date=args.target_date)
    province_names = (
        source[["province_slug", "province"]]
        .drop_duplicates()
        .set_index("province_slug")["province"]
    )
    rows: list[dict[str, object]] = []
    for slug in provinces:
        prediction = model.predict(str(slug), top_k=args.top_k)
        rows.append(
            {
                "region": args.region,
                "province": str(province_names.loc[slug]),
                "province_slug": str(slug),
                "target_date": args.target_date.strftime("%Y-%m-%d"),
                "model": config["model"],
                "status": config.get("status", "unknown"),
                "wagering_enabled": bool(config.get("wagering_enabled", False)),
                "recommendation": config.get("recommendation", "NO_BET"),
                "strategy": region_config["strategy"],
                "top_numbers": " ".join(number for number, _ in prediction),
                "expected_counts": " ".join(
                    f"{score:.8f}" for _, score in prediction
                ),
                "region_effective_draws": model.region_effective_draws_,
                "station_prior_draws": model.station_prior_draws,
                "expected_count_total": float(model.predict_scores(str(slug)).sum()),
            }
        )
    result = pd.DataFrame(rows)
    output = args.output or Path(
        "work/forecasts/regional_hierarchical"
    ) / f"{args.target_date:%Y-%m-%d}_{args.region}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.to_string(index=False), flush=True)
    print(f"Wrote {output}", flush=True)
    return output


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=("xsmn", "xsmt"), required=True)
    parser.add_argument("--target-date", type=_date, required=True)
    parser.add_argument("--province-slug", action="append", default=[])
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional local source snapshot; otherwise download the live region feed.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be in 1..100")
    return args


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
