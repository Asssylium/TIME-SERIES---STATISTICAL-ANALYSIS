"""Retrospective, draw-level XSMB signal audit. No production integration.

Hypotheses and protocol are fixed in this file; all historical years are already
explored and the resulting p-values are descriptive rather than confirmatory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.factored_eb_model import extract_slot_digits_and_counts
from src.prize_features import normalize_prizes


def block_interval(x: np.ndarray, seed: int, block: int = 90, reps: int = 3000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    starts = rng.integers(n, size=(reps, (n + block - 1) // block))
    offsets = np.arange(block)
    indices = (starts[:, :, None] + offsets).reshape(reps, -1)[:, :n] % n
    return tuple(float(v) for v in np.quantile(x[indices].mean(axis=1), [.025, .975]))


def holm(p: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p, key=p.get)
    out, last = {}, 0.0
    for i, name in enumerate(ordered):
        last = max(last, min(1.0, (len(p) - i) * p[name]))
        out[name] = last
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=ROOT / 'data/processed/xsmb_prizes_2026-11-29.csv')
    ap.add_argument('--out', type=Path, default=ROOT / 'reports/research/stable_signal_2005_2026')
    args = ap.parse_args()
    source_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
    dates, tens, units, counts, tiers = extract_slot_digits_and_counts(normalize_prizes(pd.read_csv(args.data, dtype=str)).reset_index())
    n = len(dates)
    assert counts.shape == (n, 100) and np.all(counts.sum(1) == 27)
    missing = pd.date_range(dates.min(), dates.max()).difference(dates)
    eras = [dates < pd.Timestamp('2016-01-01'), dates >= pd.Timestamp('2016-01-01')]

    # H1/H2: persistent pooled tens/units label bias. Statistic is the dot
    # product of the two era frequency deviations, positive only for alignment.
    # Null: independent random digit relabeling per DRAW, shared by all 27 slots.
    # This retains the complete within-draw equality and cross-slot structure.
    # H3/H4: prize slot effects and their persistence within each width tier, conditional on each day's
    # tier multiset. Null: independently permute slots within that tier per draw.
    rng = np.random.default_rng(20261130)
    reps = 2000
    obs, exceed = {}, {'tens_persistence': 0, 'units_persistence': 0, 'slot_position': 0, 'slot_persistence': 0}
    for label, a in [('tens_persistence', tens), ('units_persistence', units)]:
        hist = [np.bincount(a[m].ravel(), minlength=10) / (m.sum() * 27) - .1 for m in eras]
        obs[label] = float(np.dot(*hist))
    def slot_stat(t: np.ndarray, u: np.ndarray) -> tuple[float, float]:
        value, persistence = 0.0, 0.0
        for a in (t, u):
            for idx in tiers.values():
                if len(idx) < 2:
                    continue
                freq = np.stack([np.bincount(a[:, j], minlength=10) for j in idx]) / n
                value += float(np.square(freq - freq.mean(axis=0)).sum())
                h = [np.stack([np.bincount(a[m, j], minlength=10) for j in idx]) / m.sum() for m in eras]
                persistence += float(np.sum((h[0] - h[0].mean(axis=0)) * (h[1] - h[1].mean(axis=0))))
        return value, persistence
    obs['slot_position'], obs['slot_persistence'] = slot_stat(tens, units)
    for _ in range(reps):
        for label, a in [('tens_persistence', tens), ('units_persistence', units)]:
            # Each draw gets one random rotation: shared labels preserve any
            # within-draw dependence, but eliminate a fixed global digit label.
            rotated = (a + rng.integers(10, size=(n, 1))) % 10
            h = [np.bincount(rotated[m].ravel(), minlength=10) / (m.sum() * 27) - .1 for m in eras]
            exceed[label] += float(np.dot(*h)) >= obs[label]
        pt, pu = tens.copy(), units.copy()
        for idx in tiers.values():
            if len(idx) < 2:
                continue
            order = np.argsort(rng.random((n, len(idx))), axis=1)
            pt[:, idx] = np.take_along_axis(tens[:, idx], order, axis=1)
            pu[:, idx] = np.take_along_axis(units[:, idx], order, axis=1)
        slot, persistent = slot_stat(pt, pu)
        exceed['slot_position'] += slot >= obs['slot_position']
        exceed['slot_persistence'] += persistent >= obs['slot_persistence']
    p = {k: (v + 1) / (reps + 1) for k, v in exceed.items()}
    adjusted = holm(p)

    # Forecast rules fixed before evaluation. Start 2010-01-01 to have long
    # prior history; require yesterday's draw and >=75/300 draws in the windows.
    # Frequency-90 uses Jeffreys 0.5 count per ending to keep log score finite.
    # Strong EB reuses the previously selected pooled 365d alpha=5000 model.
    prefix = np.vstack([np.zeros((1, 100), dtype=np.int64), counts.cumsum(0, dtype=np.int64)])
    tcounts = np.stack([np.bincount(tens[i], minlength=10) for i in range(n)]).cumsum(0)
    ucounts = np.stack([np.bincount(units[i], minlength=10) for i in range(n)]).cumsum(0)
    tcounts = np.vstack([np.zeros((1, 10), dtype=np.int64), tcounts])
    ucounts = np.vstack([np.zeros((1, 10), dtype=np.int64), ucounts])
    rows = []
    for i, date in enumerate(dates):
        if date < pd.Timestamp('2010-01-01') or i == 0 or dates[i-1] != date - pd.Timedelta(days=1):
            continue
        l90 = dates.searchsorted(date - pd.Timedelta(days=90))
        l365 = dates.searchsorted(date - pd.Timedelta(days=365))
        if i-l90 < 75 or i-l365 < 300:
            continue
        f = (prefix[i] - prefix[l90] + .5).astype(float)
        f /= f.sum()
        tc, uc = tcounts[i] - tcounts[l365], ucounts[i] - ucounts[l365]
        tprob = (tc + 5000) / (tc.sum() + 50000)
        uprob = (uc + 5000) / (uc.sum() + 50000)
        eb = np.outer(tprob, uprob).ravel()
        y = counts[i]
        uniform_log = 27 * np.log(100)
        # The per-draw multinomial factorial is common to all models and cancels.
        rows.append((str(date.date()), uniform_log, -float(y @ np.log(f)), -float(y @ np.log(eb))))
    daily = pd.DataFrame(rows, columns=['date', 'uniform_nll', 'frequency90_nll', 'smoothed_eb_nll'])
    yearly = daily.assign(year=daily.date.str[:4]).groupby('year', sort=True).agg(
        draws=('date','size'), uniform_nll=('uniform_nll','mean'),
        frequency90_nll=('frequency90_nll','mean'), smoothed_eb_nll=('smoothed_eb_nll','mean'))
    yearly['frequency90_minus_uniform'] = yearly.frequency90_nll - yearly.uniform_nll
    yearly['smoothed_eb_minus_uniform'] = yearly.smoothed_eb_nll - yearly.uniform_nll
    diffs = {model: (daily[f'{model}_nll'] - daily.uniform_nll).to_numpy() for model in ('frequency90', 'smoothed_eb')}
    intervals = {name: {'mean': float(x.mean()), 'block90_ci95': block_interval(x, 500 + j)} for j, (name, x) in enumerate(diffs.items())}
    args.out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.out / 'daily_scores.csv', index=False)
    yearly.to_csv(args.out / 'yearly_scores.csv')
    output = {'source_sha256': source_hash, 'source_first': str(dates.min().date()), 'source_last': str(dates.max().date()),
              'observed_draws': n, 'missing_dates': [str(d.date()) for d in missing],
              'hypotheses': {'statistics': obs, 'permutation_p': p, 'holm_adjusted_p': adjusted, 'repetitions': reps},
              'forecast_draws': len(daily), 'forecast_first': daily.date.iloc[0], 'forecast_last': daily.date.iloc[-1],
              'nll_difference_vs_uniform': intervals}
    (args.out / 'results.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({k: output[k] for k in ('observed_draws', 'forecast_draws', 'hypotheses', 'nll_difference_vs_uniform')}, indent=2))


if __name__ == '__main__':
    main()
