# Change-point-aware 90-day XSMB frequency experiment

## Frozen protocol

The primary score is each ending's exact repeated paid-occurrence count per observed draw in the preceding 90 calendar days. The fixed detector compares the latest 30 days with the preceding 60 for each ending. Conditional on total occurrences under equal Poisson rates, its 30-day count follows a binomial law with probability proportional to the observed draw exposures. A conservative doubled-tail p-value is screened across the 100 endings using Benjamini-Hochberg q=0.10 separately for each target date. At least 20 recent and 40 older observed draws are required; otherwise no ending is adapted. This is a fixed screening heuristic, not a guaranteed false-discovery-rate bound for dependent endings.

Only detected endings change score: baseline rate plus half the difference between recent 30-day rate and baseline rate. Every undetected ending keeps its exact baseline rate. Scores rank descending with ascending-ending ties. Thus the detector gates faster adaptation instead of continuously blending windows. All histories stop before the target draw and preserve repeated occurrences. Settings and the success rule were saved before replay; no test results tuned them.

Both strategies make three picks on the same 1,745 dates. Stake is 27,000 VND per ending and gross payout is 99,000 VND per paid occurrence, with no separate stake refund. Both streams reconcile with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository payout assumptions, not externally verified betting terms. Success means strictly more overall paid occurrences, equivalent to higher profit and ROI at equal stake.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Reference daily SHA-256: `d25430079aafdb7f27cba80f7691fa26fa3d68b3278f2ad94e167ef2c63e8413`. Config SHA-256: `96dd10901f216bac02e8f1977a0a0382abc65fc570b0920846866b5c32e8b2d1`. The recomputed frequency benchmark matches the earlier picks and paid counts exactly.

## Yearly Top-3 payout

| Year | Rule | Paid occurrences | Net VND | ROI | Max drawdown VND |
|---|---|---:|---:|---:|---:|
| 2022 | frequency_90d | 311 | +1,629,000 | +5.59% | 990,000 |
| 2022 | frequency_90d_change_point | 307 | +1,233,000 | +4.23% | 1,026,000 |
| 2023 | frequency_90d | 315 | +2,025,000 | +6.94% | 1,656,000 |
| 2023 | frequency_90d_change_point | 315 | +2,025,000 | +6.94% | 1,656,000 |
| 2024 | frequency_90d | 307 | +1,152,000 | +3.94% | 1,044,000 |
| 2024 | frequency_90d_change_point | 309 | +1,350,000 | +4.62% | 1,044,000 |
| 2025 | frequency_90d | 277 | -1,737,000 | -5.96% | 3,159,000 |
| 2025 | frequency_90d_change_point | 275 | -1,935,000 | -6.64% | 3,159,000 |
| 2026 | frequency_90d | 293 | +4,383,000 | +17.80% | 1,296,000 |
| 2026 | frequency_90d_change_point | 293 | +4,383,000 | +17.80% | 1,296,000 |

## Overall

| Rule | Coverage | Paid occurrences | Stake VND | Receipts VND | Net VND | ROI | Max drawdown VND |
|---|---:|---:|---:|---:|---:|---:|---:|
| frequency_90d | 1745/1745 | 1503 | 141,345,000 | 148,797,000 | +7,452,000 | +5.27% | 4,050,000 |
| frequency_90d_change_point | 1745/1745 | 1499 | 141,345,000 | 148,401,000 | +7,056,000 | +4.99% | 4,050,000 |

## Detection and changed picks

| Year | Eligible draws | Draws with enough history | Draws with a detected ending | Detected ending-dates | Changed Top-3 sets | Detected endings in proposed Top-3 |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 360 | 360 | 9 | 9 | 8 | 8 |
| 2023 | 360 | 360 | 11 | 11 | 0 | 0 |
| 2024 | 361 | 361 | 7 | 7 | 3 | 3 |
| 2025 | 360 | 360 | 9 | 10 | 8 | 8 |
| 2026 | 304 | 304 | 1 | 1 | 1 | 1 |

## Paired difference and decision

Candidate minus baseline: -4 paid occurrences and -396,000 VND, or -0.0023 occurrences per draw. The rule found shifts on 37 dates, changed the Top-3 set on 20, gained +2 occurrences on 2 dates and lost -6 on 5 dates. A descriptive 95% circular 14-observed-draw block interval for the paired difference is [-0.0074, +0.0017] occurrences per draw. It does not correct for earlier searches on these same years.

The candidate did not improve under the frozen criterion. Keep plain 90-day frequency as the benchmark.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_frequency90_change_point -v
.venv/Scripts/python.exe -m scripts.research.frequency90_change_point
```

Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `detection_diagnostics.csv`, and `provenance.json`. Production behavior is unchanged.
