"""Freeze and validate the upstream XSMB CSV through a requested end date.

This is a research-data operation. Existing snapshots are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.prize_features import normalize_prizes

SOURCE = 'https://raw.githubusercontent.com/khiemdoan/vietnam-lottery-xsmb-analysis/refs/heads/main/data/xsmb.csv'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--through', default='2026-11-29')
    ap.add_argument('--prior', type=Path, default=ROOT / 'data/processed/xsmb_prizes_2026-11-06.csv')
    args = ap.parse_args()
    target = pd.Timestamp(args.through)
    raw_path = ROOT / f'data/raw/xsmb_{target.date()}.csv'
    processed_path = ROOT / f'data/processed/xsmb_prizes_{target.date()}.csv'
    if raw_path.exists() or processed_path.exists():
        raise FileExistsError('Target snapshot already exists; refusing to overwrite it.')
    req = urllib.request.Request(SOURCE, headers={'User-Agent': 'XSMB-research-snapshot/1.0'})
    with urllib.request.urlopen(req, timeout=45) as response:
        payload = response.read()
    fetched = pd.read_csv(io.BytesIO(payload), dtype=str)
    fetched['date'] = pd.to_datetime(fetched['date'])
    if fetched.date.max() != target:
        raise ValueError(f'Upstream latest date is {fetched.date.max().date()}, expected {target.date()}')
    fetched = fetched.loc[fetched.date <= target].copy()
    current = normalize_prizes(fetched.assign(date=fetched.date.dt.strftime('%Y-%m-%d')))
    prior = normalize_prizes(pd.read_csv(args.prior, dtype=str))
    overlap = prior.index.intersection(current.index)
    if not overlap.equals(prior.index) or not prior.loc[overlap].equals(current.loc[overlap]):
        raise ValueError('Historical rows changed or are missing; review before refreshing.')
    new_dates = current.index.difference(prior.index)
    expected = pd.date_range(prior.index.max() + pd.Timedelta(days=1), target)
    if not new_dates.equals(expected):
        raise ValueError(f'Expected {len(expected)} consecutive new dates, got {len(new_dates)}.')
    # Preserve the upstream bytes and a normalized fixed-width research snapshot.
    raw_path.write_bytes(payload)
    current.reset_index().assign(date=lambda d: d.date.dt.strftime('%Y-%m-%d')).to_csv(processed_path, index=False)
    print(f'Upstream: {SOURCE}')
    print(f'Raw: {raw_path} SHA-256 {hashlib.sha256(payload).hexdigest()}')
    print(f'Processed: {processed_path} SHA-256 {hashlib.sha256(processed_path.read_bytes()).hexdigest()}')
    print(f'Validated {len(overlap)} unchanged historical draws and {len(new_dates)} new draws through {target.date()}')


if __name__ == '__main__':
    main()
