# Fixed frequency 90d: payout-aware Top-K walk-forward

## Protocol

The K candidates and annual decision rule were frozen in `scripts/research/frequency90_topk_config.json` before the replay. The only ranking is 90-calendar-day occurrence frequency of endings 00–99. Target-date counts are excluded; score ties favor lower-numbered endings. Every K uses a prefix of the same daily ranking and the same eligible target dates. A target requires an observed previous calendar-day draw and at least 90 calendar days since source start.

On January 1 of each test year, choose K=1…10 with the highest mean net profit per common eligible draw in the previous two calendar years of out-of-sample rankings. Exact ties favor smaller K. At least 500 prior draws are required; otherwise fall back to K=3. Freeze K through the test year. No current-year result affects its choice. Fixed K=3 is the paired benchmark. The test period is 2022–November 5, 2026, with 2020–2021 available for initial selection.

The repository's assumed stake is 27,000 VND per selected ending per draw; each matching prize occurrence, including a repeated ending, pays 99,000 VND gross, with no separate stake refund. For K picks, break-even is more than `K × 27,000 / 99,000` paid occurrences per draw (equality yields zero profit). These terms are not externally verified. Every daily result is reconciled with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Config SHA-256: `9ebe735bdd3fb21e736219349bd2d817e11582ef41d3d610b88c9239f4c036aa`. Eligible decision-history dates: 2,443; test dates: 1,745.

## Annual choices

| Test year | Prior draws | Chosen K | Prior profit VND/draw | Annual profit VND | Annual ROI | Annual drawdown VND | Top-3 profit VND | Top-3 ROI | Top-3 drawdown VND |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 698 | 4 | +2,489 | +1,611,000.0 | +4.14% | 1,368,000.0 | +1,629,000.0 | +5.59% | 990,000.0 |
| 2023 | 720 | 4 | +3,925 | +324,000.0 | +0.83% | 2,457,000.0 | +2,025,000.0 | +6.94% | 1,656,000.0 |
| 2024 | 720 | 3 | +5,075 | +1,152,000.0 | +3.94% | 1,044,000.0 | +1,152,000.0 | +3.94% | 1,044,000.0 |
| 2025 | 721 | 10 | +7,502 | -2,259,000.0 | -2.32% | 3,915,000.0 | -1,737,000.0 | -5.96% | 3,159,000.0 |
| 2026 | 721 | 10 | +4,619 | +3,555,000.0 | +4.33% | 1,746,000.0 | +4,383,000.0 | +17.80% | 1,296,000.0 |

## Overall K sweep and risk

All rules cover every eligible test draw. Losing streak counts consecutive forecast draws with negative daily profit; drawdown starts from zero capital and follows cumulative net profit.

| Rule | Picks | Paid occurrences | Net profit VND | ROI | Coverage | Longest losing streak | Max drawdown VND |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed_k1 | 1,745 | 497 | +2,088,000 | +4.43% | 1,745/1,745 | 19 | 2,250,000 |
| fixed_k2 | 3,490 | 990 | +3,780,000 | +4.01% | 1,745/1,745 | 12 | 3,591,000 |
| fixed_k3 | 5,235 | 1,503 | +7,452,000 | +5.27% | 1,745/1,745 | 9 | 4,050,000 |
| fixed_k4 | 6,980 | 1,960 | +5,580,000 | +2.96% | 1,745/1,745 | 19 | 4,725,000 |
| fixed_k5 | 8,725 | 2,423 | +4,302,000 | +1.83% | 1,745/1,745 | 19 | 5,796,000 |
| fixed_k6 | 10,470 | 2,890 | +3,420,000 | +1.21% | 1,745/1,745 | 16 | 5,499,000 |
| fixed_k7 | 12,215 | 3,367 | +3,528,000 | +1.07% | 1,745/1,745 | 8 | 6,858,000 |
| fixed_k8 | 13,960 | 3,848 | +4,032,000 | +1.07% | 1,745/1,745 | 15 | 6,345,000 |
| fixed_k9 | 15,705 | 4,336 | +5,229,000 | +1.23% | 1,745/1,745 | 11 | 6,219,000 |
| fixed_k10 | 17,450 | 4,841 | +8,109,000 | +1.72% | 1,745/1,745 | 8 | 6,039,000 |
| annual_choice | 10,603 | 2,936 | +4,383,000 | +1.53% | 1,745/1,745 | 19 | 4,563,000 |

## Marginal payoff of each added pick

This descriptive decomposition holds the rank order fixed. A rank adds 27,000 VND stake per draw and needs more than 0.272727 occurrences per draw to add positive profit.

| Rank added | Occurrences per draw | Marginal net VND | Marginal ROI |
|---:|---:|---:|---:|
| 1 | 0.285 | +2,088,000 | +4.43% |
| 2 | 0.283 | +1,692,000 | +3.59% |
| 3 | 0.294 | +3,672,000 | +7.79% |
| 4 | 0.262 | -1,872,000 | -3.97% |
| 5 | 0.265 | -1,278,000 | -2.71% |
| 6 | 0.268 | -882,000 | -1.87% |
| 7 | 0.273 | +108,000 | +0.23% |
| 8 | 0.276 | +504,000 | +1.07% |
| 9 | 0.280 | +1,197,000 | +2.54% |
| 10 | 0.289 | +2,880,000 | +6.11% |

The annual K choice changes total profit by -3,069,000 VND versus fixed Top-3 on identical dates; its ROI is +1.53% versus +5.27%. Fixed fixed_k10 had the largest realized net profit (+8,109,000 VND) across this historical sweep, but its ROI was +1.72% and its maximum drawdown was 6,039,000 VND. It was identified using the test years and is not a valid prospective choice. Marginal ranks 4–6 lost money in aggregate while ranks 7–10 gained; this nonmonotonic pattern cautions against treating the apparent K=10 edge as a stable rank-quality curve. Selecting among ten cutoffs from prior years does not remove historical selection bias, and these years have been inspected in earlier research. A prospective paper trial would be needed to establish a repeatable advantage.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_frequency90_topk_walkforward -v
.venv/Scripts/python.exe -m scripts.research.frequency90_topk_walkforward
```

The script writes `daily_candidates.csv`, `annual_selection.csv`, `yearly.csv`, `overall.csv`, `marginal_ranks.csv`, and `provenance.json`. `yearly.csv` includes profit, ROI, coverage, paid occurrences, losing streak, and drawdown for each K and the annual rule. No production behavior was changed.
