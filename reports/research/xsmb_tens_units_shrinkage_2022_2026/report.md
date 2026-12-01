# Exploratory shrunk tens/units XSMB Top-3 model

This follow-on was triggered because the frozen explicit-ID ablation improved the direct ranker overall. Its rule and shrinkage strengths were written to the configuration before this replay. It is a separate structured model, with no LightGBM training or custom ranker objective.

## Fixed rule

For each target, use only earlier draws. Aggregate paid occurrences by tens and units group over the preceding 365 calendar days. Shrink each ten-ending group toward 2.7 occurrences per draw with 365 uniform prior-draw equivalents. A candidate's additive prior is its shrunken tens rate per ending plus its shrunken units rate per ending minus the uniform 0.27 occurrence rate. Shrink its own preceding 90-day occurrence rate toward that prior using 90 prior-draw equivalents. Rank the resulting expected occurrences with ascending-ending ties and select three. All 27 repeated paid occurrences are preserved. Strengths were not tuned to these test dates.

All rules use the same 1,745 dates and assumed payout: 27,000 VND stake per selected ending, 99,000 VND gross per paid occurrence, no separate stake refund. Results reconcile with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository assumptions, not externally verified betting terms.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Reference daily SHA-256: `7e28dc291ef8eae3938b4beea7175c58b68f89f0f599ba1e42fa2e0eebd365ae`. Config SHA-256: `f89406094dd98821ba027c89a28da9642eb9089aa0c7cf4802a014fb2eb29482`.

## Yearly Top-3 payout

| Year | Rule | Paid occurrences | Net VND | ROI | Max drawdown VND | Unique Top-3 sets | Modal set share |
|---|---|---:|---:|---:|---:|---:|---:|
| 2022 | frequency_90d | 311 | +1,629,000 | +5.59% | 990,000 | 173 | 5.0% |
| 2022 | ranker_with_id | 304 | +936,000 | +3.21% | 1,782,000 | 22 | 44.7% |
| 2022 | ranker_without_id | 296 | +144,000 | +0.49% | 1,125,000 | 108 | 4.2% |
| 2022 | tens_units_shrunk | 312 | +1,728,000 | +5.93% | 1,296,000 | 165 | 5.6% |
| 2023 | frequency_90d | 315 | +2,025,000 | +6.94% | 1,656,000 | 149 | 3.9% |
| 2023 | ranker_with_id | 295 | +45,000 | +0.15% | 2,304,000 | 37 | 26.4% |
| 2023 | ranker_without_id | 291 | -351,000 | -1.20% | 1,737,000 | 143 | 7.8% |
| 2023 | tens_units_shrunk | 303 | +837,000 | +2.87% | 2,133,000 | 153 | 2.5% |
| 2024 | frequency_90d | 307 | +1,152,000 | +3.94% | 1,044,000 | 172 | 3.0% |
| 2024 | ranker_with_id | 277 | -1,818,000 | -6.22% | 2,889,000 | 8 | 62.9% |
| 2024 | ranker_without_id | 292 | -333,000 | -1.14% | 1,953,000 | 318 | 1.1% |
| 2024 | tens_units_shrunk | 295 | -36,000 | -0.12% | 1,881,000 | 181 | 3.3% |
| 2025 | frequency_90d | 277 | -1,737,000 | -5.96% | 3,159,000 | 174 | 2.8% |
| 2025 | ranker_with_id | 256 | -3,816,000 | -13.09% | 4,158,000 | 4 | 86.1% |
| 2025 | ranker_without_id | 303 | +837,000 | +2.87% | 1,899,000 | 84 | 61.1% |
| 2025 | tens_units_shrunk | 258 | -3,618,000 | -12.41% | 3,798,000 | 187 | 5.6% |
| 2026 | frequency_90d | 293 | +4,383,000 | +17.80% | 1,296,000 | 104 | 11.2% |
| 2026 | ranker_with_id | 264 | +1,512,000 | +6.14% | 1,539,000 | 63 | 11.2% |
| 2026 | ranker_without_id | 248 | -72,000 | -0.29% | 2,403,000 | 183 | 5.3% |
| 2026 | tens_units_shrunk | 293 | +4,383,000 | +17.80% | 1,098,000 | 96 | 9.9% |

## Overall

| Rule | Coverage | Paid occurrences | Net VND | ROI | Max drawdown VND | Unique Top-3 sets | Modal set share |
|---|---:|---:|---:|---:|---:|---:|---:|
| frequency_90d | 1745/1745 | 1,503 | +7,452,000 | +5.27% | 4,050,000 | 766 | 1.9% |
| ranker_with_id | 1745/1745 | 1,396 | -3,141,000 | -2.22% | 6,867,000 | 134 | 17.8% |
| ranker_without_id | 1745/1745 | 1,430 | +225,000 | +0.16% | 2,709,000 | 800 | 13.3% |
| tens_units_shrunk | 1745/1745 | 1,461 | +3,294,000 | +2.33% | 6,273,000 | 780 | 1.7% |

## Paired contrasts

Descriptive 95% circular 14-observed-draw block intervals use same-date paid-occurrence differences; they do not correct for the conditional follow-on or previous research on these dates.

| Contrast | Paid occurrence difference | Mean difference/draw | 95% block interval | Net VND difference |
|---|---:|---:|---:|---:|
| tens_units_shrunk_minus_frequency_90d | -42 | -0.0241 | [-0.0441, -0.0052] | -4,158,000 |
| tens_units_shrunk_minus_ranker_without_id | +31 | +0.0178 | [-0.0430, +0.0797] | +3,069,000 |
| tens_units_shrunk_minus_ranker_with_id | +65 | +0.0372 | [-0.0292, +0.1014] | +6,435,000 |

## Decision

The structured rule did not exceed daily 90-day frequency on realized Top-3 payout. Keep frequency as the benchmark; do not promote this exploratory rule.

## Reproduce

Run the ID-ablation replay first, then from the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_xsmb_tens_units_shrinkage -v
.venv/Scripts/python.exe -m scripts.research.xsmb_tens_units_shrinkage
```

Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `concentration.csv`, `provenance.json`. Production behavior is unchanged.
