# XSMB ending-count serial-dependence test

## Frozen protocol

The lag unit is an observed draw. Each ending's count is centered by its calendar-year mean; lag pairs stay within that year. For each lag, the statistic is the average of 100 Pearson correlations. The six-lag sum is the only prespecified continuation gate. The split was frozen before calculation: pre-2022 draws estimate the lag pattern; 2022–2026 draws are tested against 500 whole-draw within-year shuffles. The shuffles use the same seed and draw-preserving permutation sequence as the earlier window diagnostic. Two-sided add-one tails use absolute deviation from each shuffle distribution's mean. Individual lag tails are descriptive, and no score is added unless the later sum tail is at most 0.05.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Config SHA-256: `2ba9e590115700476d1a6a421a2f78c26d713616c79a82f9626692f1382bfc53`. Pre-2022 observed draws: 5855; later observed draws: 1750. The payout comparator, if needed, uses the existing 1,745 eligible dates and the unchanged 27,000 VND stake per ending / 99,000 VND gross per paid occurrence.

## Pre-2022 lag pattern

| Lag (observed draws) | Observed mean correlation | Shuffle mean | Two-sided add-one tail |
|---:|---:|---:|---:|
| 1 | +0.000254 | -0.002915 | 0.0200 |
| 7 | -0.003334 | -0.002923 | 0.7725 |
| 14 | -0.002769 | -0.002946 | 0.8922 |
| 30 | -0.000696 | -0.002957 | 0.1098 |
| 60 | -0.001732 | -0.002923 | 0.4611 |
| 90 | -0.002150 | -0.002735 | 0.7146 |
| sum | -0.010427 | -0.017398 | 0.0399 |

## Later-period test: 2022–2026

| Lag (observed draws) | Observed mean correlation | Shuffle mean | Two-sided add-one tail |
|---:|---:|---:|---:|
| 1 | -0.001491 | -0.003017 | 0.5150 |
| 7 | +0.000132 | -0.002875 | 0.2375 |
| 14 | -0.005231 | -0.003019 | 0.3493 |
| 30 | -0.003874 | -0.002825 | 0.6647 |
| 60 | -0.003536 | -0.002753 | 0.7385 |
| 90 | -0.000048 | -0.002694 | 0.3134 |
| sum | -0.014047 | -0.017183 | 0.5868 |

## Decision

The prespecified six-lag sum has a later-period add-one tail probability of 0.5868. It does not clear the 0.05 gate. Stop pooled-count work; no lag-weighted Top-3 score or payout comparison was run.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_xsmb_serial_dependence -v
.venv/Scripts/python.exe -m scripts.research.xsmb_serial_dependence
```

The per-permutation lag statistics and summary are retained beside this report. Production behavior is unchanged.
