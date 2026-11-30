"""Deep audit: Check whether 2026 high ROI is luck, data error, or model skill."""
import sys, pandas as pd, numpy as np
sys.path.insert(0, '.')
from src.prize_features import normalize_prizes
from src.factored_eb_model import extract_slot_digits_and_counts

raw = pd.read_csv('data/processed/xsmb_prizes_2026-11-06.csv', dtype='string')
pz = normalize_prizes(raw).reset_index()
dates, tens, units, counts, _ = extract_slot_digits_and_counts(pz)

pz_df = pd.DataFrame({'date': dates})
pz_df['year'] = pd.DatetimeIndex(dates).year

# --- 1. Random fixed-endings control ---
# If we always pick endings 00, 01, 02 every day, what occ/day do we see per year?
# This is a pure-luck baseline with no model at all
fixed_occ = counts[:, [0, 1, 2]].sum(axis=1)
print("Fixed endings 00/01/02 occ/day by year (zero-skill control):")
for yr, grp in pz_df.groupby('year'):
    n = len(grp)
    occ = fixed_occ[grp.index.to_numpy()].mean()
    print(f"  {yr}: {n:3d} draws, occ/day={occ:.4f}")

# --- 2. Statistical bounds for 304-day mean ---
print()
print("Statistical bounds for N=304 days, true rate=0.81 (uniform model):")
# X per day ~ Binomial(27, 3/100) => E=0.81, Var~=0.7857, SD~=0.886
sd_per_day = (27 * 0.03 * 0.97)**0.5  # ~0.886
sd_mean = sd_per_day / (304**0.5)
print(f"  E[occ/day]=0.81, SD[day]={sd_per_day:.4f}, SD[mean over 304]={sd_mean:.4f}")
print(f"  95% expected range: [{0.81 - 1.96*sd_mean:.4f}, {0.81 + 1.96*sd_mean:.4f}]")
print(f"  2026 Freq90=0.9638 -> z={(0.9638 - 0.81)/sd_mean:.2f} SD above mean")
print(f"  2026 Poisson=0.9375 -> z={(0.9375 - 0.81)/sd_mean:.2f} SD above mean")
print(f"  2026 EB=0.8849 -> z={(0.8849 - 0.81)/sd_mean:.2f} SD above mean")

# --- 3. All-year occ/day for ACTUAL uniform endings ---
# What was the actual daily occ/day for a randomly chosen set of 3 (the uniform draws across all 100)?
# = counts.mean(axis=1).mean() * 3 ... actually counts.sum(axis=1) always = 27
# A better question: what does the ACTUAL year-level occ/day look like for the uniform draw?
# = 27/100 * 3 = 0.81 expected, but actual realizations vary

# Let's compute mean occ/day for RANDOM 1000 triple-picks per year
print()
print("Monte-Carlo random top-3: mean occ/day by year (1000 random pick-sets):")
rng = np.random.default_rng(99)
for yr, grp in pz_df.groupby('year'):
    idx = grp.index.to_numpy()
    c_yr = counts[idx]
    # 1000 random triple picks
    picks = rng.integers(0, 100, size=(1000, 3))
    mc_occ = c_yr[:, picks].sum(axis=2).mean(axis=0).mean()  # mean over pick-sets and days
    print(f"  {yr}: {len(grp):3d} draws, random_occ/day={mc_occ:.4f}")

# --- 4. Top endings in 2026 ---
print()
pz26 = pz_df[pz_df['year'] == 2026]
counts26 = counts[pz26.index.to_numpy()]
c26_mean = counts26.mean(axis=0)
c_all_mean = counts.mean(axis=0)
top10_2026 = np.argsort(c26_mean)[::-1][:10]
print("Top 10 endings by 2026 occ/draw vs historical mean:")
print("  Ending  2026_occ/d  All-hist_occ/d  Ratio")
for e in top10_2026:
    ratio = c26_mean[e] / c_all_mean[e] if c_all_mean[e] > 0 else 0
    print(f"  {e:02d}      {c26_mean[e]:.4f}      {c_all_mean[e]:.4f}         {ratio:.2f}x")

# --- 5. 2026 April deep dive (occ/day > 1.3) ---
print()
print("April 2026 raw picks (Freq90) and occurrences:")
df = pd.read_csv('work/reports/three_model_5yr_comparison/daily.csv')
df['date'] = pd.to_datetime(df['date'])
apr = df[(df['date'].dt.year == 2026) & (df['date'].dt.month == 4)]
print(apr[['date','freq90_occ','poisson_prize_occ','eb_occ','freq90_picks']].to_string(index=False))
