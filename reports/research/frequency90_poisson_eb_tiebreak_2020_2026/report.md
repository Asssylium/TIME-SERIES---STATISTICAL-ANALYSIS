# Frequency 90d Poisson/Factored EB tie-break: historical replay

Source draw range ends **2026-11-05**. Cached Poisson forecasts: **2,443**.

This is an exploratory causal replay, not prospective evidence. The 2024+ period is a reuse check because these dates were already examined in repository research. Factored EB configuration and tie policy were held fixed throughout.

## Main results

| Period | Draws | Changed days | Replaced appearances (changed days) | Replacement appearances (changed days) | Changed-pick delta | Baseline Top-3 occurrences | Variant Top-3 occurrences | Top-3 delta | Baseline ROI | Variant ROI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all_cached_draws | 2,443 | 354 (14.49%) | 102 | 92 | -10 | 2,089 | 2,079 | -10 | +4.51% | +4.01% |
| development_2020_2023 | 1,418 | 201 (14.17%) | 60 | 56 | -4 | 1,212 | 1,208 | -4 | +4.47% | +4.12% |
| reuse_check_2024_to_source_end | 1,025 | 153 (14.93%) | 42 | 36 | -6 | 877 | 871 | -6 | +4.57% | +3.86% |

For both strategies, every forecast day stakes 27,000 VND on each of three distinct endings; each matching occurrence pays 99,000 VND gross. ROI uses net profit divided by stake. The revised strategy changes at most one pick, so its all-days occurrence delta equals the changed-pick delta.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m scripts.research.frequency90_poisson_eb_tiebreak_backtest
```

Daily paired picks and actual counts are in `daily.csv`; period and annual summaries are in `summary.csv`; frozen inputs and caveats are in `provenance.json`.
