# Controlled XSMB objective × refit experiment

## Frozen protocol

The configuration was saved before the replay. At each January 1 or first of month, both models train on exactly the same 100-candidate draw groups with target labels in the preceding 365 calendar days. Each group preserves all 27 repeated prize occurrences. Both use the same causal prize and count features, categorical candidate identity, tree settings, target dates, stable score ties, Top-3 picks and payout. The Poisson objective models per-number count; the direct ranker optimizes the smooth Top-3 occurrence surrogate. Models remain fixed until their next scheduled refit. Daily 90-day frequency is the external benchmark.

The repository payout assumption is 27,000 VND stake per selected ending and 99,000 VND gross per paid occurrence, including repeats, without a separate stake refund. Every payout was reconciled with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository assumptions, not externally verified betting terms.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Config SHA-256: `77889ff5c3cb53f8833b87ec65edbf934cc2c60012ba9777e387ea8a44224c65`. Eligible dates: 1,745. Feature columns: 206. Full period ends 2026-11-05.

## Yearly outcomes

| Year | Rule | Draws | Paid occurrences | Net VND | ROI | Max drawdown VND |
|---|---|---:|---:|---:|---:|---:|
| 2022 | frequency_90d | 360 | 311 | +1,629,000 | +5.59% | 990,000 |
| 2022 | poisson_annual | 360 | 261 | -3,321,000 | -11.39% | 3,573,000 |
| 2022 | poisson_monthly | 360 | 273 | -2,133,000 | -7.31% | 3,186,000 |
| 2022 | ranker_annual | 360 | 304 | +936,000 | +3.21% | 1,782,000 |
| 2022 | ranker_monthly | 360 | 273 | -2,133,000 | -7.31% | 2,403,000 |
| 2023 | frequency_90d | 360 | 315 | +2,025,000 | +6.94% | 1,656,000 |
| 2023 | poisson_annual | 360 | 278 | -1,638,000 | -5.62% | 2,331,000 |
| 2023 | poisson_monthly | 360 | 275 | -1,935,000 | -6.64% | 2,997,000 |
| 2023 | ranker_annual | 360 | 295 | +45,000 | +0.15% | 2,304,000 |
| 2023 | ranker_monthly | 360 | 290 | -450,000 | -1.54% | 2,349,000 |
| 2024 | frequency_90d | 361 | 307 | +1,152,000 | +3.94% | 1,044,000 |
| 2024 | poisson_annual | 361 | 288 | -729,000 | -2.49% | 1,998,000 |
| 2024 | poisson_monthly | 361 | 285 | -1,026,000 | -3.51% | 2,556,000 |
| 2024 | ranker_annual | 361 | 277 | -1,818,000 | -6.22% | 2,889,000 |
| 2024 | ranker_monthly | 361 | 301 | +558,000 | +1.91% | 1,440,000 |
| 2025 | frequency_90d | 360 | 277 | -1,737,000 | -5.96% | 3,159,000 |
| 2025 | poisson_annual | 360 | 293 | -153,000 | -0.52% | 1,251,000 |
| 2025 | poisson_monthly | 360 | 280 | -1,440,000 | -4.94% | 2,520,000 |
| 2025 | ranker_annual | 360 | 256 | -3,816,000 | -13.09% | 4,158,000 |
| 2025 | ranker_monthly | 360 | 294 | -54,000 | -0.19% | 1,719,000 |
| 2026 | frequency_90d | 304 | 293 | +4,383,000 | +17.80% | 1,296,000 |
| 2026 | poisson_annual | 304 | 247 | -171,000 | -0.69% | 1,800,000 |
| 2026 | poisson_monthly | 304 | 266 | +1,710,000 | +6.94% | 1,521,000 |
| 2026 | ranker_annual | 304 | 264 | +1,512,000 | +6.14% | 1,539,000 |
| 2026 | ranker_monthly | 304 | 230 | -1,854,000 | -7.53% | 4,005,000 |

## Overall

| Rule | Coverage | Paid occurrences | Stake VND | Receipts VND | Net VND | ROI | Max drawdown VND |
|---|---:|---:|---:|---:|---:|---:|---:|
| frequency_90d | 1745/1745 | 1,503 | 141,345,000 | 148,797,000 | +7,452,000 | +5.27% | 4,050,000 |
| poisson_annual | 1745/1745 | 1,367 | 141,345,000 | 135,333,000 | -6,012,000 | -4.25% | 6,615,000 |
| poisson_monthly | 1745/1745 | 1,379 | 141,345,000 | 136,521,000 | -4,824,000 | -3.41% | 6,750,000 |
| ranker_annual | 1745/1745 | 1,396 | 141,345,000 | 138,204,000 | -3,141,000 | -2.22% | 6,867,000 |
| ranker_monthly | 1745/1745 | 1,388 | 141,345,000 | 137,412,000 | -3,933,000 | -2.78% | 4,653,000 |

## Paired objective and cadence contrasts

The intervals are descriptive circular bootstrap intervals of paired paid-occurrence differences using 14-observed-draw blocks. They do not account for earlier searches on these years.

| Contrast | Occurrences/draw difference | 95% block interval | Net VND difference |
|---|---:|---:|---:|
| poisson_monthly_minus_annual | +0.0069 | [-0.0430, +0.0579] | +1,188,000 |
| ranker_monthly_minus_annual | -0.0046 | [-0.0567, +0.0470] | -792,000 |
| ranker_minus_poisson_annual | +0.0166 | [-0.0355, +0.0699] | +2,871,000 |
| ranker_minus_poisson_monthly | +0.0052 | [-0.0539, +0.0653] | +891,000 |
| poisson_annual_minus_frequency | -0.0779 | [-0.1375, -0.0166] | -13,464,000 |
| poisson_monthly_minus_frequency | -0.0711 | [-0.1318, -0.0120] | -12,276,000 |
| ranker_annual_minus_frequency | -0.0613 | [-0.1284, +0.0080] | -10,593,000 |
| ranker_monthly_minus_frequency | -0.0659 | [-0.1272, -0.0052] | -11,385,000 |
| cadence_by_objective_interaction | -0.0115 | [-0.0825, +0.0579] | -1,980,000 |

## Ranker optimization and identity diagnostics

Training soft paid occurrences per draw are shown before boosting (zero scores) and after fitting. Hard training Top-3 payout checks whether the smooth surrogate improved the selected set in sample. Number-ID gain share and Top-3 overlap after rotating IDs by one are sensitivity diagnostics; correlated candidate digits and out-of-distribution rotations prevent a causal attribution to identity alone.

| Cadence | Fits | Initial soft | Final soft | Final hard | Median identity gain share | Median rotated-ID Top-3 overlap |
|---|---:|---:|---:|---:|---:|---:|
| annual | 5 | 0.810 | 0.818 | 0.983 | 0.771 | 0.086 |
| monthly | 59 | 0.810 | 0.818 | 1.008 | 0.797 | 0.144 |

| Rule | Unique Top-3 sets | Most common Top-3 | Share of dates |
|---|---:|---|---:|
| frequency_90d | 766 | 91 09 30 | 1.9% |
| poisson_annual | 1241 | 81 63 45 | 1.3% |
| poisson_monthly | 1541 | 63 68 18 | 0.3% |
| ranker_annual | 134 | 10 11 12 | 17.8% |
| ranker_monthly | 602 | 10 11 12 | 2.3% |

The ranker's mean soft training occurrences rose only from 0.810 to 0.818 annually and 0.810 to 0.818 monthly. Candidate identity supplied most recorded tree gain in both cadences, and rotating its encoded value sharply changed Top-3 picks. Monthly refitting reduced concentration (602 unique Top-3 sets versus 134 annually), yet its realized ranker profit was lower. These diagnostics support identity sensitivity and a small smooth-objective gain; they do not establish that identity caused the payout gap.

## Decision

No complex arm exceeded fixed 90-day frequency on realized net profit. Discard the complex models as an improvement and leave production unchanged.
The 2×2 contrasts isolate realized changes from objective choice at each cadence and cadence choice within each objective. The interaction reports whether the cadence effect differs between objectives. Monthly refitting improved Poisson by 12 paid occurrences (+1,188,000 VND) but reduced ranker payout by 8 (-792,000 VND). The annual ranker had 29 more paid occurrences than annual Poisson; the monthly ranker had 9 more than monthly Poisson. Thus neither a general monthly-refit improvement nor a direct-ranking improvement sufficient to beat frequency appears here. The observed differences are retrospective and do not establish a cause of the earlier concentrated picks.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_xsmb_objective_refit -v
.venv/Scripts/python.exe -m scripts.research.xsmb_objective_refit
```

Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `fits.csv`, `provenance.json`. No production behavior changed.
