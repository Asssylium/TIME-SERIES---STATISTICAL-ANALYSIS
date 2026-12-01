"""Cross-check flagged XSMB draws and every 2024 prize against a second archive.

The SQLite repository is third party and does not document its upstream source.
Matching records establish transcription agreement, not source independence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chisquare

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.prize_features import PRIZE_COLUMNS, PRIZE_WIDTHS, normalize_prizes

ARCHIVE = 'https://raw.githubusercontent.com/itgi8vn/api-kqxs-archives-quarterly/main/archives'
QUARTERS = [(2022, 1), (2022, 3), (2023, 1)] + [(2024, q) for q in range(1, 5)]
FLAG_DATES = ('2022-02-10', '2022-09-18', '2023-02-26', '2024-02-08')
GROUPS = {'DB': ['special'], 'G1': ['prize1']}
GROUPS.update({f'G{g}': [f'prize{g}_{i}' for i in range(1, size + 1)]
               for g, size in ((2, 2), (3, 6), (4, 4), (5, 6), (6, 3), (7, 4))})


def read_quarter(year: int, quarter: int) -> tuple[dict[str, dict[str, str]], dict[str, object]]:
    name = f'kqxs_{year}_Q{quarter}.sqlite'
    url = f'{ARCHIVE}/{year}/Q{quarter}/{name}'
    req = urllib.request.Request(url, headers={'User-Agent': 'Codex XSMB archive audit'})
    with urllib.request.urlopen(req, timeout=45) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    # sqlite3 needs a file path. Keep this intermediate under ignored work/.
    cache = ROOT / 'work' / 'xsmb_archive_audit' / name
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(payload)
    conn = sqlite3.connect(f'file:{cache.as_posix()}?mode=ro', uri=True)
    try:
        if conn.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError(f'Archive quick_check failed: {url}')
        rows = conn.execute('''
            SELECT d.draw_date, r.prize_code, r.prize_order, r.result_number
            FROM lottery_draws d JOIN lottery_results r ON r.draw_key = d.draw_key
            WHERE d.region_code = 'MB'
            ORDER BY d.draw_date, r.prize_code, r.prize_order
        ''').fetchall()
    finally:
        conn.close()
    grouped: dict[str, dict[str, list[tuple[int, str]]]] = {}
    for date, code, order, value in rows:
        grouped.setdefault(date, {}).setdefault(code, []).append((int(order), str(value)))
    draws: dict[str, dict[str, str]] = {}
    for date, prizes in grouped.items():
        record: dict[str, str] = {}
        for code, names in GROUPS.items():
            values = sorted(prizes.get(code, []))
            if len(values) != len(names):
                raise ValueError(f'{date} {code}: {len(values)} results, expected {len(names)}')
            for name, (_, value) in zip(names, values):
                record[name] = value.zfill(PRIZE_WIDTHS[name])
        draws[date] = record
    return draws, {'url': url, 'sha256': digest, 'mb_draws': len(draws), 'mb_prize_rows': len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=ROOT / 'data/processed/xsmb_prizes_2026-11-29.csv')
    ap.add_argument('--out', type=Path, default=ROOT / 'reports/research/xsmb_independent_archive_audit')
    args = ap.parse_args()
    frozen = normalize_prizes(pd.read_csv(args.data, dtype=str))
    archive: dict[str, dict[str, str]] = {}
    manifests = []
    for year, quarter in QUARTERS:
        draws, manifest = read_quarter(year, quarter)
        if set(draws) & set(archive):
            raise ValueError('Quarterly archives have overlapping dates')
        archive.update(draws)
        manifests.append(manifest)
        print(f'Read {year} Q{quarter}: {len(draws)} XSMB dates', flush=True)
    targets = sorted(set([str(d.date()) for d in frozen.index if d.year == 2024] + list(FLAG_DATES)))
    comparisons = []
    independent_2024_units: list[int] = []
    independent_2024_rows: list[list[int]] = []
    for date in targets:
        record = archive.get(date)
        if record is None:
            comparisons.append({'date': date, 'status': 'missing_archive', 'different_slots': ''})
            continue
        expected = frozen.loc[pd.Timestamp(date), PRIZE_COLUMNS].to_dict()
        changed = [name for name in PRIZE_COLUMNS if record[name] != expected[name]]
        comparisons.append({'date': date, 'status': 'match' if not changed else 'mismatch',
                            'different_slots': '; '.join(f'{name}:{expected[name]}!={record[name]}' for name in changed)})
        if date.startswith('2024-'):
            row = [int(record[name][-1]) for name in PRIZE_COLUMNS]
            independent_2024_rows.append(row)
            independent_2024_units.extend(row)
    counts = np.bincount(independent_2024_units, minlength=10)
    frozen_units = np.bincount([int(value[-1]) for row in frozen.loc['2024', PRIZE_COLUMNS].itertuples(index=False)
                                  for value in row], minlength=10)
    pvalue = float(chisquare(counts).pvalue) if counts.sum() else None
    # A descriptive label-exchangeability check on the already-noticed 2024
    # anomaly. One shared rotation per draw retains within-draw coincidences.
    unit_rows = np.asarray(independent_2024_rows, dtype=np.int8)
    observed_chi = float(chisquare(counts).statistic)
    rng = np.random.default_rng(20261201)
    exceed = 0
    for _ in range(5000):
        shifted = (unit_rows + rng.integers(10, size=(len(unit_rows), 1))) % 10
        simulated = np.bincount(shifted.ravel(), minlength=10)
        exceed += float(chisquare(simulated).statistic) >= observed_chi
    rotation_p = (exceed + 1) / 5001
    archive_only = sorted(set(d for d in archive if d.startswith('2024-')) -
                          set(str(d.date()) for d in frozen.index if d.year == 2024))
    summary = {'snapshot_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
               'archive_quarters': manifests, 'target_dates': len(targets),
               'status_counts': pd.Series([row['status'] for row in comparisons]).value_counts().to_dict(),
               'archive_only_2024_dates': archive_only,
               'archive_only_2024_all_zero': all(set(archive[d].values()) ==
                                                  {('0' * PRIZE_WIDTHS[name]) for name in PRIZE_COLUMNS}
                                                  for d in archive_only),
               'independent_2024_units_counts': counts.tolist(), 'snapshot_2024_units_counts': frozen_units.tolist(),
               'independent_2024_naive_chisquare_p': pvalue,
               'independent_2024_chisquare_statistic': observed_chi,
               'independent_2024_draw_rotation_p': rotation_p,
               'caveat': 'Independent repository, but upstream source independence and draw procedures are undocumented.'}
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comparisons).to_csv(args.out / 'archive_comparison.csv', index=False)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('target_dates', 'status_counts', 'independent_2024_units_counts', 'independent_2024_naive_chisquare_p')}, indent=2))


if __name__ == '__main__':
    main()
