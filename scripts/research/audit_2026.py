"""Audit script to investigate the high 2026 ROI values."""
import pandas as pd
import numpy as np

df = pd.read_csv('work/reports/three_model_5yr_comparison/daily.csv')
df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year

STAKE = 27_000
PAYOUT = 99_000
TOP_K = 3

print("=== occ/day by year for all 3 models ===")
header = f"{'Year':5} {'Days':5} {'Freq90_occ/d':14} {'Poisson_occ/d':14} {'EB_occ/d':10}"
print(header)
for yr, grp in df.groupby('year'):
    n = len(grp)
    f = grp['freq90_occ'].mean()
    p = grp['poisson_prize_occ'].mean()
    e = grp['eb_occ'].mean()
    print(f"{yr:5} {n:5} {f:14.4f} {p:14.4f} {e:10.4f}")

print()
print("=== Manual stake/receipts sanity check for 2026 ===")
df26 = df[df['year'] == 2026]
n26 = len(df26)
stake = n26 * TOP_K * STAKE
print(f"Days=304, Total Stake = {n26} x {TOP_K} x {STAKE:,} = {stake:,}")
for name, col in [('Freq90', 'freq90_occ'), ('PoissonPrize90d', 'poisson_prize_occ'), ('FactoredEB', 'eb_occ')]:
    total_occ = int(df26[col].sum())
    receipts = total_occ * PAYOUT
    pnl = receipts - stake
    roi = pnl / stake
    print(f"  {name}: occ={total_occ}, receipts={receipts:,}, P&L={pnl:+,}, ROI={roi:+.2%}")

print()
print("=== Distribution of daily occurrences in 2026 ===")
for name, col in [('Freq90', 'freq90_occ'), ('PoissonPrize90d', 'poisson_prize_occ'), ('FactoredEB', 'eb_occ')]:
    occ = df26[col].astype(float)
    print(f"  {name}: mean={occ.mean():.4f}, median={occ.median():.1f}, max={occ.max():.0f}, days_occ>=2: {int((occ >= 2).sum())}")

print()
print("=== ALL-YEAR occ/day baseline (all 27 slots) ===")
# Load raw counts to check actual occ/day across all endings (should average 0.27 per ending)
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from src.prize_features import normalize_prizes
from src.factored_eb_model import extract_slot_digits_and_counts
raw = pd.read_csv('data/processed/xsmb_prizes_2026-11-06.csv', dtype='string')
pz = normalize_prizes(raw).reset_index()
pz_dates, tens, units, counts, _ = extract_slot_digits_and_counts(pz)
pz_df = pd.DataFrame({'date': pz_dates, 'total': counts.sum(axis=1)})
pz_df['year'] = pd.DatetimeIndex(pz_df['date']).year
print("Year | Draws | Mean total counts per draw (should always be 27)")
for yr, grp in pz_df.groupby('year'):
    print(f"  {yr}: {len(grp)} draws, mean={grp['total'].mean():.2f}")

print()
print("=== Check for data duplication or extra rows in 2026 ===")
pz['year_check'] = pd.DatetimeIndex(pz['date']).year
raw_2026 = pz[pz['year_check'] == 2026]
print(f"Raw 2026 rows: {len(raw_2026)}")
print(f"Unique 2026 dates: {pz_df[pz_df['year']==2026]['date'].nunique()}")
# Also check if any dates appear more than once
dup_dates = pz.groupby('date').size()
print(f"Max occurrences of a single date in full prize dataset: {dup_dates.max()}")

print()
print("=== Month-by-month occ/day in 2026 (Freq90) ===")
df26 = df[df['year'] == 2026].copy()
df26['month'] = df26['date'].dt.month
for m, grp in df26.groupby('month'):
    n = len(grp)
    f = grp['freq90_occ'].mean()
    p = grp['poisson_prize_occ'].mean()
    e = grp['eb_occ'].mean()
    print(f"  2026-{m:02d}: {n} days | Freq90={f:.4f} | Poisson={p:.4f} | EB={e:.4f}")

print()
print("=== High-occurrence days in 2026 (occ >= 3 for ANY model) ===")
high = df26[(df26['freq90_occ'] >= 3) | (df26['poisson_prize_occ'] >= 3) | (df26['eb_occ'] >= 3)]
print(f"Days with >=3 occurrences for at least 1 model: {len(high)}")
print(high[['date', 'freq90_occ', 'poisson_prize_occ', 'eb_occ', 'freq90_picks', 'poisson_prize_picks', 'eb_picks']].to_string(index=False))
