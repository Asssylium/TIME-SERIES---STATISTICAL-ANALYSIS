"""Pre-Draw Cryptographic Shadow Forecast Logger for Prospective XSMB Paper Trials.

Drop-in script intended for `scripts/operations/shadow_log_factored_eb.py`.

Extends `work/reports/prospective_shadow_forecasts/YYYY-MM-DD.json` by logging:
- UTC generation timestamp and optional pre-draw cutoff enforcement
- Git commit hash (frozen code provenance) and SHA-256 hash of the input prize CSV
- Complete 100-element calibrated expected count vectors for every locked model
- Track A (forced Top-3) and Track B (uniformity-gated EV selection, K in {0..3})
- Immutable payload SHA-256 digest appended to `manifest_ledger.jsonl`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) >= 3 else Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from src.factored_eb_model import (
        FactoredEBConfig,
        FactoredEBPredictor,
        NUM_ENDINGS,
        SLOTS_PER_DRAW,
        UNIFORM_ENDING_MEAN,
        extract_slot_digits_and_counts,
        rank_top_k_ascending_tiebreak,
    )
except ImportError:
    from factored_eb_model import (
        FactoredEBConfig,
        FactoredEBPredictor,
        NUM_ENDINGS,
        SLOTS_PER_DRAW,
        UNIFORM_ENDING_MEAN,
        extract_slot_digits_and_counts,
        rank_top_k_ascending_tiebreak,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit_hash(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "UNKNOWN_NON_GIT"


def plain_frequency_vector(
    dates: pd.DatetimeIndex,
    counts: np.ndarray,
    origin_ts: pd.Timestamp,
    window_calendar_days: int,
) -> np.ndarray:
    start_ts = origin_ts - pd.Timedelta(days=window_calendar_days - 1)
    mask = (dates >= start_ts) & (dates <= origin_ts)
    raw = counts[mask].sum(axis=0).astype(np.float64)
    total = raw.sum()
    if total <= 0:
        return np.full(NUM_ENDINGS, UNIFORM_ENDING_MEAN, dtype=np.float64)
    return raw * (SLOTS_PER_DRAW / total)


def create_shadow_forecast_record(
    data_csv: Path,
    target_date_str: str,
    eb_config: FactoredEBConfig,
    output_dir: Path,
    poisson_scores_npz: Optional[Path] = None,
    enforce_cutoff_utc: Optional[str] = None,
    overwrite: bool = False,
) -> Path:
    now_utc = datetime.now(timezone.utc)
    if enforce_cutoff_utc is not None:
        cutoff_dt = datetime.fromisoformat(enforce_cutoff_utc.replace("Z", "+00:00"))
        if now_utc >= cutoff_dt:
            raise RuntimeError(
                f"Refusing to write shadow forecast after draw cutoff: "
                f"now={now_utc.isoformat()} >= cutoff={cutoff_dt.isoformat()}"
            )

    raw = pd.read_csv(data_csv, dtype=str)
    from src.prize_features import normalize_prizes

    df = normalize_prizes(raw).reset_index()

    dates, tens, units, counts, tier_slot_indices = extract_slot_digits_and_counts(df)
    target_ts = pd.Timestamp(target_date_str).normalize()
    origin_ts = target_ts - pd.Timedelta(days=1)

    if dates.max().normalize() >= target_ts:
        raise RuntimeError(
            f"Leakage guard triggered: input CSV contains date {dates.max().date()} >= target {target_ts.date()}."
        )
    if origin_ts not in set(dates.normalize()):
        raise RuntimeError(
            f"Eligibility guard triggered: immediately preceding draw {origin_ts.date()} missing from input CSV."
        )

    predictor = FactoredEBPredictor(eb_config)
    eb_res = predictor.predict_for_origin(dates, tens, units, tier_slot_indices, target_ts)

    f90_scores = plain_frequency_vector(dates, counts, origin_ts, 90)
    f365_scores = plain_frequency_vector(dates, counts, origin_ts, 365)

    models_payload: Dict[str, object] = {
        "factored_eb": {
            "track_a_top3": [f"{i:02d}" for i in eb_res.top3_indices],
            "track_b_gated_picks": [f"{i:02d}" for i in eb_res.gated_indices],
            "uniformity_chi2": eb_res.uniformity_chi2,
            "uniformity_df": eb_res.uniformity_df,
            "uniformity_pvalue": eb_res.uniformity_pvalue,
            "uniformity_gate_passed": eb_res.uniformity_gate_passed,
            "window_observed_draws": eb_res.window_observed_draws,
            "tier_summary": eb_res.tier_summary,
            "all_100_scores": [round(float(x), 8) for x in eb_res.expected_counts],
        },
        "plain_frequency_90d": {
            "top3": [f"{i:02d}" for i in rank_top_k_ascending_tiebreak(f90_scores, k=3)],
            "all_100_scores": [round(float(x), 8) for x in f90_scores],
        },
        "plain_frequency_365d": {
            "top3": [f"{i:02d}" for i in rank_top_k_ascending_tiebreak(f365_scores, k=3)],
            "all_100_scores": [round(float(x), 8) for x in f365_scores],
        },
    }

    if poisson_scores_npz is not None and poisson_scores_npz.exists():
        with np.load(poisson_scores_npz) as npz:
            if "prize" in npz:
                p_vec = np.asarray(npz["prize"], dtype=np.float64)
                models_payload["poisson_prize_90d"] = {
                    "top3": [f"{i:02d}" for i in rank_top_k_ascending_tiebreak(p_vec, k=3)],
                    "all_100_scores": [round(float(x), 8) for x in p_vec],
                }

    payload = {
        "schema_version": "2.0-prospective-eb",
        "generated_at_utc": now_utc.isoformat(),
        "target_date": str(target_ts.date()),
        "last_observed_draw_date": str(dates.max().date()),
        "git_commit": get_git_commit_hash(REPO_ROOT),
        "input_csv_path": str(data_csv),
        "input_csv_sha256": sha256_file(data_csv),
        "frozen_eb_config": eb_config.__dict__,
        "models": models_payload,
    }

    canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_sha256 = hashlib.sha256(canonical_bytes).hexdigest()
    envelope = {
        "payload_sha256": payload_sha256,
        "payload": payload,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{target_ts.date()}.json"
    if out_file.exists() and not overwrite:
        raise FileExistsError(
            f"Shadow record already exists at {out_file}. Pass --overwrite only if re-running intentionally."
        )
    out_file.write_text(json.dumps(envelope, indent=2), encoding="utf-8")

    # Append tamper-evident ledger entry
    ledger_path = output_dir / "manifest_ledger.jsonl"
    ledger_entry = {
        "generated_at_utc": now_utc.isoformat(),
        "target_date": str(target_ts.date()),
        "record_file": out_file.name,
        "payload_sha256": payload_sha256,
        "input_csv_sha256": payload["input_csv_sha256"],
        "git_commit": payload["git_commit"],
    }
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ledger_entry) + "\n")

    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Write pre-draw cryptographic shadow forecast JSON.")
    parser.add_argument("--data-csv", type=Path, required=True)
    parser.add_argument("--target-date", required=True, help="Target draw date YYYY-MM-DD")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("work/reports/prospective_shadow_forecasts"),
    )
    parser.add_argument("--window-days", type=int, default=365)
    parser.add_argument("--alpha", type=float, default=500.0)
    parser.add_argument("--grouping", choices=("pooled", "by_width"), default="by_width")
    parser.add_argument("--uniformity-p", type=float, default=0.01)
    parser.add_argument("--ev-margin", type=float, default=0.003)
    parser.add_argument("--poisson-scores-npz", type=Path, default=None)
    parser.add_argument(
        "--enforce-cutoff-utc",
        default=None,
        help="Optional ISO-8601 UTC deadline (e.g. 2026-11-24T10:15:00Z); aborts if now >= cutoff.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = FactoredEBConfig(
        window_calendar_days=args.window_days,
        alpha=args.alpha,
        grouping=args.grouping,
        uniformity_pvalue_threshold=args.uniformity_p,
        ev_margin_delta=args.ev_margin,
    )
    out = create_shadow_forecast_record(
        data_csv=args.data_csv,
        target_date_str=args.target_date,
        eb_config=cfg,
        output_dir=args.output_dir,
        poisson_scores_npz=args.poisson_scores_npz,
        enforce_cutoff_utc=args.enforce_cutoff_utc,
        overwrite=args.overwrite,
    )
    print(f"Wrote immutable shadow forecast: {out}")


if __name__ == "__main__":
    main()
