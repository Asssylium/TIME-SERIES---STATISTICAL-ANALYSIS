"""Rebuild the archived daily-refit Count and Prize Poisson score cache."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from src.count_features import COUNT_TARGET, build_count_feature_dataset
from src.count_models import CountLGBMPredictor
from src.data_loader import XSMBDataLoader
from src.forecast_timing import ONE_DAY, eligible_next_draw_targets
from src.prize_features import build_prize_feature_dataset, normalize_prizes
from src.prize_models import PrizeLGBMPredictor


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/xsmb_prizes_2026-11-06.csv"
CACHE = ROOT / "work/reports/poisson_model_comparison_2020_2026_daily_refit_verified/cache"
CODE_FILES = (
    "scripts/backtests/build_poisson_score_cache.py", "src/forecast_timing.py", "src/data_loader.py",
    "src/features.py", "src/count_features.py", "src/count_models.py", "src/prize_features.py",
    "src/prize_models.py", "src/regularized_models.py",
)


def protocol_digest(protocol: dict) -> str:
    encoded = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def score_cache_digest(source: Path, cache: Path, *, allow_legacy: bool = False) -> str | None:
    """Check source identity and return the protocol ID stored in each score file."""
    manifest = cache / "protocol.json"
    if not manifest.is_file():
        if allow_legacy and cache.is_dir():
            return None
        raise ValueError(f"No score cache protocol in {cache}. Run scripts.backtests.build_poisson_score_cache first.")
    protocol = json.loads(manifest.read_text(encoding="utf-8"))
    if (protocol.get("schema") != 1 or protocol.get("prize_history_days") != 90
            or not protocol.get("environment") or not protocol.get("code_sha256")
            or protocol.get("source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest()):
        raise ValueError(f"Poisson score cache protocol or source differs in {manifest}.")
    return protocol_digest(protocol)


def read_cached_scores(path: Path, name: str, digest: str | None) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if digest is not None and (
            "protocol_sha256" not in archive or "target_date" not in archive
            or archive["protocol_sha256"].item() != digest or archive["target_date"].item() != path.stem
        ):
            raise ValueError(f"Cached score date or protocol differs in {path}.")
        if name not in archive:
            raise ValueError(f"Missing {name} scores in {path}.")
        scores = np.asarray(archive[name], dtype=float)
    if scores.shape != (100,) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError(f"Invalid {name} scores in {path}.")
    return scores


def build_cache(source: Path, cache: Path, start: pd.Timestamp, end: pd.Timestamp, workers: int) -> None:
    raw = XSMBDataLoader(url=source.resolve().as_uri()).load_data()
    prizes = normalize_prizes(raw)
    frequency, binary = XSMBDataLoader().preprocess_and_build_matrices(prizes.reset_index())
    dates = pd.date_range(start, end)
    targets = dates[eligible_next_draw_targets(dates, frequency.index)]
    if not len(targets) or end > frequency.index[-1]:
        raise ValueError("Choose a range with eligible dates in the frozen source.")

    protocol = {
        "schema": 1,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "prize_history_days": 90,
        "count_history": "expanding",
        "prize_params": PrizeLGBMPredictor("poisson", history_days=90).params,
        "count_params": CountLGBMPredictor().params,
        "code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                        for name in CODE_FILES},
        "environment": {"python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")
        }},
    }
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != protocol:
            raise ValueError(f"Cache source, code, or environment changed. Choose a new --cache: {cache}")
    elif any(cache.glob("*.npz")):
        raise ValueError(f"Legacy cache already exists. Choose a separate --cache: {cache}")
    else:
        with manifest.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(protocol, indent=2) + "\n")
    digest = protocol_digest(protocol)

    pending = []
    for target in targets:
        path = cache / f"{target:%Y-%m-%d}.npz"
        if path.exists():
            for name in ("count", "prize"):
                read_cached_scores(path, name, digest)
        else:
            pending.append(target)
    print(f"{len(targets) - len(pending)} verified cached draws, {len(pending)} fits remaining.", flush=True)
    if not pending:
        return

    count_data = build_count_feature_dataset(frequency, binary, include_unlabeled=True)
    prize_data = build_prize_feature_dataset(
        raw, include_unlabeled=True, start=pending[0] - pd.Timedelta(days=91),
    )
    count_origins = count_data.index.get_level_values(0)
    prize_origins = prize_data.index.get_level_values(0)
    count_labels, prize_labels = count_origins + ONE_DAY, prize_origins + ONE_DAY
    count_labeled = count_data[COUNT_TARGET].notna().to_numpy()
    prize_labeled = prize_data[COUNT_TARGET].notna().to_numpy()

    def score(target: pd.Timestamp) -> None:
        origin = target - ONE_DAY
        count_train = count_data.loc[count_labeled & (count_labels < target)]
        count_input = count_data.loc[count_origins == origin].drop(columns=COUNT_TARGET)
        count = CountLGBMPredictor().fit(count_train).predict_expected_counts(count_input).to_numpy()
        prize_train = prize_data.loc[prize_labeled & (prize_labels < target)
                                    & (prize_labels >= target - pd.Timedelta(days=90))]
        prize_input = prize_data.loc[prize_origins == origin].drop(columns=COUNT_TARGET)
        prize = PrizeLGBMPredictor("poisson", history_days=90).fit(prize_train).predict_scores(prize_input).to_numpy()
        key = target.strftime("%Y-%m-%d")
        with NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
        try:
            with temp.open("wb") as handle:
                np.savez_compressed(handle, count=count, prize=prize, target_date=key, protocol_sha256=digest)
            temp.replace(cache / f"{key}.npz")
        finally:
            temp.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(score, pending), start=1):
            if index % 25 == 0 or index == len(pending):
                print(f"Fitted {index}/{len(pending)} draws.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-11-05")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    build_cache(args.source, args.cache, pd.Timestamp(args.start), pd.Timestamp(args.end), args.workers)


if __name__ == "__main__":
    main()
