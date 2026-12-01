# XSMB direct-ranker candidate-identity ablation

## Frozen protocol

The configuration was written before replay. The two rankers share the original smooth Top-3 occurrence objective, LightGBM parameters, 365-calendar-day target-label windows, complete 100-number draw groups, annual January 1 refits, causal inputs, 1,745 target dates, and stable score ties. The sole ablation removes `number_id`; candidate tens/units and all other historical count and ordered-prize features remain. Both rankers are fitted afresh in this run. Daily 90-day frequency Top-3 is the external benchmark.

The repository payout assumption is 27,000 VND stake per selected ending per draw and 99,000 VND gross per paid occurrence, including repeated endings. No stake refund is added. All three arms use the same per-occurrence payout reconciliation through `src.diagnostics.evaluate_payouts`. These are repository assumptions, not externally verified betting terms.

The predeclared improvement criterion is strictly more overall paid occurrences, which equals higher net profit and ROI under equal stake. If the no-ID ranker improves, the next step is a separate exploratory tens/units shrinkage model. Otherwise, ranker work stops and frequency remains the benchmark. Yearly variation and concentration are diagnostics.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Config SHA-256: `bcfe9f7d886bac8f7519768e7cbed518028308629785924f84c8e0aac41e4d0d`. Eligible dates: 1,745; last date: 2026-11-05.

## Yearly Top-3 payout

| Year | Rule | Paid occurrences | Net VND | ROI | Max drawdown VND | Unique Top-3 sets | Modal set share |
|---|---|---:|---:|---:|---:|---:|---:|
| 2022 | frequency_90d | 311 | +1,629,000 | +5.59% | 990,000 | 173 | 5.0% |
| 2022 | ranker_with_id | 304 | +936,000 | +3.21% | 1,782,000 | 22 | 44.7% |
| 2022 | ranker_without_id | 296 | +144,000 | +0.49% | 1,125,000 | 108 | 4.2% |
| 2023 | frequency_90d | 315 | +2,025,000 | +6.94% | 1,656,000 | 149 | 3.9% |
| 2023 | ranker_with_id | 295 | +45,000 | +0.15% | 2,304,000 | 37 | 26.4% |
| 2023 | ranker_without_id | 291 | -351,000 | -1.20% | 1,737,000 | 143 | 7.8% |
| 2024 | frequency_90d | 307 | +1,152,000 | +3.94% | 1,044,000 | 172 | 3.0% |
| 2024 | ranker_with_id | 277 | -1,818,000 | -6.22% | 2,889,000 | 8 | 62.9% |
| 2024 | ranker_without_id | 292 | -333,000 | -1.14% | 1,953,000 | 318 | 1.1% |
| 2025 | frequency_90d | 277 | -1,737,000 | -5.96% | 3,159,000 | 174 | 2.8% |
| 2025 | ranker_with_id | 256 | -3,816,000 | -13.09% | 4,158,000 | 4 | 86.1% |
| 2025 | ranker_without_id | 303 | +837,000 | +2.87% | 1,899,000 | 84 | 61.1% |
| 2026 | frequency_90d | 293 | +4,383,000 | +17.80% | 1,296,000 | 104 | 11.2% |
| 2026 | ranker_with_id | 264 | +1,512,000 | +6.14% | 1,539,000 | 63 | 11.2% |
| 2026 | ranker_without_id | 248 | -72,000 | -0.29% | 2,403,000 | 183 | 5.3% |

## Overall

| Rule | Coverage | Paid occurrences | Stake VND | Receipts VND | Net VND | ROI | Max drawdown VND | Unique Top-3 sets | Modal set share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| frequency_90d | 1745/1745 | 1,503 | 141,345,000 | 148,797,000 | +7,452,000 | +5.27% | 4,050,000 | 766 | 1.9% |
| ranker_with_id | 1745/1745 | 1,396 | 141,345,000 | 138,204,000 | -3,141,000 | -2.22% | 6,867,000 | 134 | 17.8% |
| ranker_without_id | 1745/1745 | 1,430 | 141,345,000 | 141,570,000 | +225,000 | +0.16% | 2,709,000 | 800 | 13.3% |

## Paired contrasts

Descriptive 95% circular bootstrap intervals use 14-observed-draw blocks of same-date paid-occurrence differences. They do not account for previous research choices on overlapping dates.

| Contrast | Paid occurrence difference | Mean difference/draw | 95% block interval | Net VND difference |
|---|---:|---:|---:|---:|
| ranker_without_id_minus_ranker_with_id | +34 | +0.0195 | [-0.0413, +0.0785] | +3,366,000 |
| ranker_without_id_minus_frequency_90d | -73 | -0.0418 | [-0.1049, +0.0189] | -7,227,000 |
| ranker_with_id_minus_frequency_90d | -107 | -0.0613 | [-0.1284, +0.0080] | -10,593,000 |

## Fit and pick diagnostics

| Ranker | Mean initial soft paid/draw | Mean final soft paid/draw | Mean final hard paid/draw | Features |
|---|---:|---:|---:|---:|
| ranker_with_id | 0.810 | 0.818 | 0.983 | 206 |
| ranker_without_id | 0.810 | 0.813 | 0.981 | 205 |

The per-year and overall pick-concentration tables are also saved as `concentration.csv`. Digit features can still encode a candidate's identity indirectly; this ablation removes the explicit categorical ID column only.

## Decision

The no-ID ranker improved under the frozen criterion. Build a separately identified exploratory model using shrunk tens/units effects.

The conditional follow-on is complete: [shrunk tens/units results](../xsmb_tens_units_shrinkage_2022_2026/report.md). The structured rule trailed frequency, so frequency remains the benchmark.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_xsmb_ranker_identity_ablation -v
.venv/Scripts/python.exe -m scripts.research.xsmb_ranker_identity_ablation
```

Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `concentration.csv`, `annual_fits.csv`, `provenance.json`. Production behavior is unchanged.
