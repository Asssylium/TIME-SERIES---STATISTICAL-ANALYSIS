"""Score the timestamped Frequency 90d vs No-number-ID Poisson paper trial."""

from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.data_loader import XSMBDataLoader
from src.factored_eb_model import extract_slot_digits_and_counts
from src.forecast_timing import DRAW_TIMEZONE, validate_prospective_timestamp
from src.prize_features import RAW_PRIZE_URL, normalize_prizes


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FORECASTS = ROOT / "work/reports/prospective_shadow_forecasts"
PICK_COUNT = 3
MODEL_NAMES = ("frequency90", "no_number_id")


def forecast_status(forecast: dict) -> tuple[str, str | None]:
    """Validate pair completeness and pre-draw provenance without repairing old gaps."""
    try:
        target = date.fromisoformat(forecast["target_date"])
        recorded = datetime.fromisoformat(forecast["recorded_at_utc"].replace("Z", "+00:00"))
        if target.isoformat() != forecast["target_date"]:
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError):
        return "invalid", "missing or invalid target, timestamp, or source-through date"
    if forecast.get("last_source_draw") != (target - timedelta(days=1)).isoformat():
        return "invalid", "forecast source does not end on the previous calendar day"
    try:
        validate_prospective_timestamp(target, recorded)
    except ValueError as exc:
        return "invalid", str(exc)
    if forecast.get("source_sha256") is None:
        return "invalid", "missing common source snapshot hash"
    forecasts = forecast.get("forecasts", {})
    if not isinstance(forecasts, dict) or any(not isinstance(forecasts.get(name), dict) for name in MODEL_NAMES):
        return "invalid", "baseline/challenger pair is incomplete"
    for name in MODEL_NAMES:
        picks = forecasts[name].get("top3", [])
        if (not isinstance(picks, list) or len(picks) != PICK_COUNT
                or any(not isinstance(pick, str) or len(pick) != 2 or not pick.isascii() or not pick.isdigit() for pick in picks)
                or len(set(picks)) != PICK_COUNT):
            return "invalid", f"{name} must have three distinct two-digit picks"
    metadata = forecast.get("paper_trial_comparison")
    if metadata:
        if (not isinstance(metadata, dict) or metadata.get("baseline") != "frequency90"
                or metadata.get("challenger") != "no_number_id"
                or metadata.get("same_source_snapshot") is not True
                or metadata.get("source_sha256") != forecast["source_sha256"]):
            return "invalid", "trial metadata does not match the paired model/snapshot protocol"
    protocol = forecast.get("protocol")
    if protocol is not None and (
        not isinstance(protocol, dict) or protocol.get("window_calendar_days") != 90
        or protocol.get("top_k") != PICK_COUNT or not protocol.get("code_sha256")
        or not protocol.get("model_parameters") or not protocol.get("environment")
    ):
        return "invalid", "paired model protocol is incomplete"
    return "pending", None


def score_forecasts(
    forecast_dir: Path,
    actuals: dict[str, list[int]],
    now: datetime | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Score only valid paired forecasts; unavailable outcomes remain pending."""
    local_now = (now or datetime.now(timezone.utc)).astimezone(DRAW_TIMEZONE)
    rows = []
    invalid = []
    protocol_sha256 = None
    legacy_count = 0
    forecast_files = sorted(forecast_dir.glob("*.json"))
    for path in forecast_files:
        try:
            forecast = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            invalid.append({"file": path.name, "reason": f"Invalid forecast JSON: {exc}"})
            continue
        status, reason = forecast_status(forecast)
        if status == "invalid":
            invalid.append({"file": path.name, "reason": reason})
            continue
        target = forecast["target_date"]
        protocol = forecast.get("protocol")
        if protocol is None:
            legacy_count += 1
        else:
            encoded = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
            fingerprint = hashlib.sha256(encoded).hexdigest()
            if protocol_sha256 is not None and fingerprint != protocol_sha256:
                invalid.append({"file": path.name, "reason": "Different model protocol; score in its own trial directory."})
                continue
            protocol_sha256 = fingerprint
        baseline = forecast["forecasts"]["frequency90"]["top3"]
        challenger = forecast["forecasts"]["no_number_id"]["top3"]
        actual = actuals.get(target)
        baseline_set, challenger_set = set(baseline), set(challenger)
        shared = sorted(baseline_set & challenger_set)
        baseline_only = sorted(baseline_set - challenger_set)
        challenger_only = sorted(challenger_set - baseline_set)
        target_date = pd.Timestamp(target).date()
        results_released = (target_date < local_now.date()
                            or (target_date == local_now.date()
                                and local_now.time() >= time(19)))
        settled = actual is not None and results_released
        row = {
            "date": target,
            "recorded_at_utc": forecast["recorded_at_utc"],
            "source_through": forecast["last_source_draw"],
            "source_sha256": forecast["source_sha256"],
            "status": "settled" if settled else "pending",
            "frequency90_picks": " ".join(baseline),
            "no_number_id_picks": " ".join(challenger),
            "shared_picks": " ".join(shared),
            "frequency90_only_picks": " ".join(baseline_only),
            "no_number_id_only_picks": " ".join(challenger_only),
            "frequency90_paid_occurrences": sum(actual[int(number)] for number in baseline) if settled else None,
            "no_number_id_paid_occurrences": sum(actual[int(number)] for number in challenger) if settled else None,
            "shared_pick_occurrences": sum(actual[int(number)] for number in shared) if settled else None,
            "frequency90_disagreeing_pick_occurrences":
                sum(actual[int(number)] for number in baseline_only) if settled else None,
            "no_number_id_disagreeing_pick_occurrences":
                sum(actual[int(number)] for number in challenger_only) if settled else None,
        }
        rows.append(row)

    columns = [
        "date", "recorded_at_utc", "source_through", "source_sha256", "status",
        "frequency90_picks", "no_number_id_picks", "shared_picks",
        "frequency90_only_picks", "no_number_id_only_picks",
        "frequency90_paid_occurrences", "no_number_id_paid_occurrences",
        "shared_pick_occurrences", "frequency90_disagreeing_pick_occurrences",
        "no_number_id_disagreeing_pick_occurrences",
    ]
    daily = pd.DataFrame(rows, columns=columns).sort_values("date").reset_index(drop=True)
    occurrence_columns = [
        "frequency90_paid_occurrences", "no_number_id_paid_occurrences",
        "shared_pick_occurrences", "frequency90_disagreeing_pick_occurrences",
        "no_number_id_disagreeing_pick_occurrences",
    ]
    for column in occurrence_columns:
        daily[column] = pd.array(daily[column], dtype="Int64")
    if daily.date.duplicated().any():
        raise ValueError("Duplicate target dates found in timestamped forecast files.")
    settled = daily.loc[daily.status.eq("settled")] if not daily.empty else daily
    paired_days = len(settled)
    baseline_occurrences = int(settled.frequency90_paid_occurrences.sum()) if paired_days else 0
    challenger_occurrences = int(settled.no_number_id_paid_occurrences.sum()) if paired_days else 0
    summary = {
        "forecast_records_found": len(forecast_files),
        "valid_paired_forecasts": len(daily),
        "settled_paired_days": paired_days,
        "pending_paired_days": int(daily.status.eq("pending").sum()) if not daily.empty else 0,
        "invalid_records": invalid,
        "protocol_sha256": protocol_sha256,
        "legacy_records_without_protocol": legacy_count,
        "frequency90_paid_occurrences": baseline_occurrences,
        "no_number_id_paid_occurrences": challenger_occurrences,
        "paid_occurrence_delta_challenger_minus_baseline": challenger_occurrences - baseline_occurrences,
        "frequency90_disagreeing_pick_occurrences":
            int(settled.frequency90_disagreeing_pick_occurrences.sum()) if paired_days else 0,
        "no_number_id_disagreeing_pick_occurrences":
            int(settled.no_number_id_disagreeing_pick_occurrences.sum()) if paired_days else 0,
    }
    return daily, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", type=Path, default=DEFAULT_FORECASTS)
    parser.add_argument("--url", default=RAW_PRIZE_URL, help="Settled prize source URL or file URL.")
    parser.add_argument("--output", type=Path, default=None, help="Output directory (defaults beside forecasts).")
    args = parser.parse_args()

    raw = XSMBDataLoader(url=args.url).load_data()
    prizes = normalize_prizes(raw)
    dates, _, _, counts, _ = extract_slot_digits_and_counts(prizes.reset_index())
    actuals = {date.strftime("%Y-%m-%d"): row.tolist() for date, row in zip(dates, counts)}
    daily, summary = score_forecasts(args.forecasts, actuals)
    output = args.output or args.forecasts / "frequency90_vs_no_number_id"
    output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output / "daily.csv", index=False, encoding="utf-8-sig")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "daily_csv": str(output / "daily.csv")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
