# Direct Top-3 learning-to-rank experiment for XSMB

## Frozen protocol

The model and evaluation settings were written to `scripts/research/xsmb_direct_top3_ranker_config.json` before running test-year fits. Each group is one draw with exactly 100 ending candidates. Relevance is the actual next-draw occurrence count, including repeated paid endings, and group relevance sums to 27. Inputs are the repository's causal count-history and ordered-prize features, the same feature family as Prize Poisson. The ranker is LightGBM with a custom smooth Top-3 occurrence-sum loss: a groupwise sigmoid threshold gives soft selection probabilities summing to three; training minimizes the negative paid count under those selections. Its gradient is exact for that smooth surrogate, while LightGBM uses a positive diagonal curvature proxy. Final evaluation uses hard Top-3 picks and real paid counts, since the smooth training loss is not itself payout.

Before each January 1, fit on the preceding 365 calendar days of complete target-date groups, requiring at least 300 draws. Freeze the model through that test year while updating causal feature inputs each day. Labels must end before the test year. No test-year result tunes the configuration. The paired baselines are plain 90-day frequency and the repository's daily-refit Poisson Prize 90d archive; the ranker's annual fit cadence differs from Poisson's daily cadence and is a limitation of causal model-objective comparison.

All three use identical eligible target dates, stable ascending-ending score ties, three distinct picks, and the same repository payout assumption: 27,000 VND stake per pick per draw and 99,000 VND gross per matching occurrence, with no separate stake refund. The payout terms are not externally verified. All paid counts and profits reconcile with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Config SHA-256: `9ff669b7f7580f136699197fa2f5ee9af2470d4a274412577374e1d4353ab66f`. Poisson archive files: 2,443; paired test dates: 1,745 (2022–November 5, 2026).

## Annual fit cutoffs

| Test year | Training draw groups | Training labels through | Test draws |
|---|---:|---|---:|
| 2022 | 360 | 2021-12-31 | 360 |
| 2023 | 360 | 2022-12-31 | 360 |
| 2024 | 360 | 2023-12-31 | 361 |
| 2025 | 360 | 2024-12-31 | 360 |
| 2026 | 360 | 2025-12-31 | 304 |

## Yearly Top-3 payout

| Year | Rule | Paid occurrences | Stake VND | Gross receipts VND | Net VND | ROI | Max drawdown VND |
|---|---|---:|---:|---:|---:|---:|
| 2022 | frequency_90d | 311 | 29,160,000 | 30,789,000 | +1,629,000 | +5.59% | 990,000 |
| 2022 | poisson_prize_90d | 290 | 29,160,000 | 28,710,000 | -450,000 | -1.54% | 1,755,000 |
| 2022 | direct_top3_ranker | 304 | 29,160,000 | 30,096,000 | +936,000 | +3.21% | 1,782,000 |
| 2023 | frequency_90d | 315 | 29,160,000 | 31,185,000 | +2,025,000 | +6.94% | 1,656,000 |
| 2023 | poisson_prize_90d | 285 | 29,160,000 | 28,215,000 | -945,000 | -3.24% | 1,917,000 |
| 2023 | direct_top3_ranker | 295 | 29,160,000 | 29,205,000 | +45,000 | +0.15% | 2,304,000 |
| 2024 | frequency_90d | 307 | 29,241,000 | 30,393,000 | +1,152,000 | +3.94% | 1,044,000 |
| 2024 | poisson_prize_90d | 294 | 29,241,000 | 29,106,000 | -135,000 | -0.46% | 2,016,000 |
| 2024 | direct_top3_ranker | 277 | 29,241,000 | 27,423,000 | -1,818,000 | -6.22% | 2,889,000 |
| 2025 | frequency_90d | 277 | 29,160,000 | 27,423,000 | -1,737,000 | -5.96% | 3,159,000 |
| 2025 | poisson_prize_90d | 284 | 29,160,000 | 28,116,000 | -1,044,000 | -3.58% | 1,890,000 |
| 2025 | direct_top3_ranker | 256 | 29,160,000 | 25,344,000 | -3,816,000 | -13.09% | 4,158,000 |
| 2026 | frequency_90d | 293 | 24,624,000 | 29,007,000 | +4,383,000 | +17.80% | 1,296,000 |
| 2026 | poisson_prize_90d | 285 | 24,624,000 | 28,215,000 | +3,591,000 | +14.58% | 1,125,000 |
| 2026 | direct_top3_ranker | 264 | 24,624,000 | 26,136,000 | +1,512,000 | +6.14% | 1,539,000 |

## Overall paired outcome

| Rule | Forecasts / eligible | Paid occurrences | Net VND | ROI | Max drawdown VND |
|---|---:|---:|---:|---:|---:|
| frequency_90d | 1745/1745 | 1,503 | +7,452,000 | +5.27% | 4,050,000 |
| poisson_prize_90d | 1745/1745 | 1,438 | +1,017,000 | +0.72% | 3,465,000 |
| direct_top3_ranker | 1745/1745 | 1,396 | -3,141,000 | -2.22% | 6,867,000 |

## Paired uncertainty

| Benchmark | Ranker minus benchmark occurrences/draw | 95% block interval | Net profit difference VND |
|---|---:|---:|---:|
| frequency_90d | -0.0613 | [-0.1284, +0.0080] | -10,593,000 |
| poisson_prize_90d | -0.0241 | [-0.0906, +0.0430] | -4,158,000 |

## Pick concentration

The annual ranker sometimes repeated one Top-3 set across many test dates. This is a descriptive symptom of limited adaptation within the year; it does not identify a unique cause of poor payout.

| Year | Unique Top-3 sets | Most common set | Days using that set |
|---|---:|---|---:|
| 2022 | 22 | 07 10 11 | 161 |
| 2023 | 37 | 01 07 10 | 95 |
| 2024 | 8 | 05 08 10 | 227 |
| 2025 | 4 | 10 11 12 | 310 |
| 2026 | 63 | 03 16 22 | 34 |

The direct ranker does not improve on fixed 90-day frequency: -3,141,000 VND versus +7,452,000 VND. This is retrospective, and overlapping years have been inspected in earlier research. The block intervals describe paired day variation; they do not adjust for broader historical model search. No production choice follows from this result.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_xsmb_direct_top3_ranker -v
.venv/Scripts/python.exe -m scripts.research.xsmb_direct_top3_ranker
```

Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `annual_fits.csv`, `pick_diagnostics.csv`, and `provenance.json`. The script trains five annual rankers; it does not change production behavior.
