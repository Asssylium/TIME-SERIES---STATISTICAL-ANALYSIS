# XSMB 90-day frequency tie-break experiment

## Frozen rule

The 90-calendar-day paid occurrence count remains the primary ranking. The existing benchmark breaks exact 90-day count ties by ascending ending number. The candidate uses each tied ending's earlier 365-calendar-day occurrence count with a uniform prior equal to 365 draws (0.27 occurrence per ending per draw). Within a tied group, it starts with the lowest remaining ending and promotes the highest posterior-rate ending only when its posterior exceeds that default by at least 0.02 occurrences per draw. It repeats until the tie group is ordered. The evidence gap was fixed before replay. Shrinkage toward the same uniform rate by itself cannot change the ordering of candidates observed for identical durations; the fixed gap is what makes the stronger shrinkage affect decisions. No target-day count enters either ranking.

Both rules forecast three endings on the same 1,745 dates through November 5, 2026. Stake is 27,000 VND per ending and gross payout is 99,000 VND per paid occurrence, preserving repeated endings without a separate stake refund. Both payout streams reconcile with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository assumptions, not externally verified betting terms. Success was fixed as strictly more overall paid occurrences, equivalent to higher profit and ROI at equal stake.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Existing benchmark daily SHA-256: `7e28dc291ef8eae3938b4beea7175c58b68f89f0f599ba1e42fa2e0eebd365ae`. Config SHA-256: `37c2d45c17a36c7485404737e869c62dbee60117e419995c7b6f092396809f41`. The recomputed benchmark matches the existing benchmark picks and paid occurrences exactly.

## Yearly results

| Year | Rule | Paid occurrences | Net VND | ROI | Max drawdown VND |
|---|---|---:|---:|---:|---:|
| 2022 | frequency_90d | 311 | +1,629,000 | +5.59% | 990,000 |
| 2022 | frequency_90d_shrunk_365d_tiebreak | 313 | +1,827,000 | +6.27% | 1,161,000 |
| 2023 | frequency_90d | 315 | +2,025,000 | +6.94% | 1,656,000 |
| 2023 | frequency_90d_shrunk_365d_tiebreak | 314 | +1,926,000 | +6.60% | 1,755,000 |
| 2024 | frequency_90d | 307 | +1,152,000 | +3.94% | 1,044,000 |
| 2024 | frequency_90d_shrunk_365d_tiebreak | 306 | +1,053,000 | +3.60% | 1,044,000 |
| 2025 | frequency_90d | 277 | -1,737,000 | -5.96% | 3,159,000 |
| 2025 | frequency_90d_shrunk_365d_tiebreak | 277 | -1,737,000 | -5.96% | 3,303,000 |
| 2026 | frequency_90d | 293 | +4,383,000 | +17.80% | 1,296,000 |
| 2026 | frequency_90d_shrunk_365d_tiebreak | 293 | +4,383,000 | +17.80% | 1,296,000 |

## Overall

| Rule | Coverage | Paid occurrences | Stake VND | Receipts VND | Net VND | ROI | Max drawdown VND |
|---|---:|---:|---:|---:|---:|---:|---:|
| frequency_90d | 1745/1745 | 1503 | 141,345,000 | 148,797,000 | +7,452,000 | +5.27% | 4,050,000 |
| frequency_90d_shrunk_365d_tiebreak | 1745/1745 | 1503 | 141,345,000 | 148,797,000 | +7,452,000 | +5.27% | 4,194,000 |

## Tie opportunities and decisions

A boundary tie means the baseline's third and fourth ranked endings have the same 90-day count. A changed pick set is the relevant opportunity for a payout difference; changes only to order preserve the Top-3 stake and paid occurrences.

| Year | Eligible dates | Top-3 boundary ties | Changed Top-3 sets | Changed Top-3 order |
|---|---:|---:|---:|---:|
| 2022 | 360 | 174 | 26 | 46 |
| 2023 | 360 | 133 | 21 | 45 |
| 2024 | 361 | 178 | 18 | 41 |
| 2025 | 360 | 181 | 68 | 86 |
| 2026 | 304 | 103 | 13 | 20 |

## Paired uncertainty and decision

Candidate minus baseline: +0 paid occurrences and +0 VND, or +0.0000 occurrences per draw. Across 769 boundary-tie dates, the rule changed the Top-3 set on 146 dates. It gained paid occurrences on 26 dates (+34 occurrences) and lost them on 30 dates (-34 occurrences). The descriptive 95% circular 14-observed-draw block interval is [-0.0109, +0.0103] occurrences per draw. It does not correct for the earlier model searches on these years.

The candidate did not improve under the frozen criterion. Keep the existing lower-number tie-break and close this model-search line.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_frequency90_shrunk_tiebreak -v
.venv/Scripts/python.exe -m scripts.research.frequency90_shrunk_tiebreak
```

Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `tie_diagnostics.csv`, and `provenance.json`. Production behavior is unchanged.
