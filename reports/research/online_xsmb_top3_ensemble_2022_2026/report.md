# Online weighted Top-3 vote on XSMB

## Frozen protocol

The candidate rule was specified in `scripts/research/online_xsmb_top3_ensemble_config.json` before evaluation. The three voters are plain 90-calendar-day frequency, plain 365-calendar-day frequency, and the archived daily-refit Poisson Prize 90d. Each casts one vote for each of its three highest-ranked endings. Weighted votes are summed; ties favor ascending ending. Fixed 90-day frequency Top-3 is the benchmark. Equal-weight voting is a diagnostic for the value of online updates, not an alternate rule selected after the test.

Before each forecast, use up to 90 *earlier settled eligible draws* to estimate each voter's Top-3 paid occurrences per draw. Exponential recency has a 30-observed-draw half-life. Shrink each recent mean toward the three-model pooled mean with 30 neutral draw-equivalents, then softmax the three shrunken means with temperature 6. No prior draws means equal weights. Today's result updates the weights only after today's picks are frozen. All three vote rankings use earlier draws; Poisson scores are from the existing causal daily-refit archive. The same 27-prize target dates are used for all five reported rules.

The assumed payout is 27,000 VND stake per selected ending per draw, 99,000 VND gross per matching prize occurrence (including repeats), and no separate stake refund. Every strategy makes three picks per eligible date and every payout reconciles to `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository assumptions, not externally verified betting terms.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Config SHA-256: `840fe68881d694b9fd4dec8142714065e68e04dd051de8fd1f98cf536b258307`. Poisson archive files: 2,443; paired test dates: 1,745 (2022–November 5, 2026).

## Yearly paired outcomes

| Year | Rule | Forecasts | Paid occurrences | Net VND | ROI | Max drawdown VND |
|---|---|---:|---:|---:|---:|---:|
| 2022 | frequency_90d | 360/360 | 311 | +1,629,000 | +5.59% | 990,000 |
| 2022 | frequency_365d | 360/360 | 301 | +639,000 | +2.19% | 1,242,000 |
| 2022 | poisson_prize_90d | 360/360 | 290 | -450,000 | -1.54% | 1,755,000 |
| 2022 | equal_weight_vote | 360/360 | 306 | +1,134,000 | +3.89% | 1,314,000 |
| 2022 | online_weighted_vote | 360/360 | 298 | +342,000 | +1.17% | 1,107,000 |
| 2023 | frequency_90d | 360/360 | 315 | +2,025,000 | +6.94% | 1,656,000 |
| 2023 | frequency_365d | 360/360 | 286 | -846,000 | -2.90% | 2,673,000 |
| 2023 | poisson_prize_90d | 360/360 | 285 | -945,000 | -3.24% | 1,917,000 |
| 2023 | equal_weight_vote | 360/360 | 295 | +45,000 | +0.15% | 1,845,000 |
| 2023 | online_weighted_vote | 360/360 | 304 | +936,000 | +3.21% | 1,998,000 |
| 2024 | frequency_90d | 361/361 | 307 | +1,152,000 | +3.94% | 1,044,000 |
| 2024 | frequency_365d | 361/361 | 310 | +1,449,000 | +4.96% | 1,809,000 |
| 2024 | poisson_prize_90d | 361/361 | 294 | -135,000 | -0.46% | 2,016,000 |
| 2024 | equal_weight_vote | 361/361 | 290 | -531,000 | -1.82% | 1,710,000 |
| 2024 | online_weighted_vote | 361/361 | 311 | +1,548,000 | +5.29% | 1,386,000 |
| 2025 | frequency_90d | 360/360 | 277 | -1,737,000 | -5.96% | 3,159,000 |
| 2025 | frequency_365d | 360/360 | 273 | -2,133,000 | -7.31% | 2,430,000 |
| 2025 | poisson_prize_90d | 360/360 | 284 | -1,044,000 | -3.58% | 1,890,000 |
| 2025 | equal_weight_vote | 360/360 | 279 | -1,539,000 | -5.28% | 2,538,000 |
| 2025 | online_weighted_vote | 360/360 | 282 | -1,242,000 | -4.26% | 3,159,000 |
| 2026 | frequency_90d | 304/304 | 293 | +4,383,000 | +17.80% | 1,296,000 |
| 2026 | frequency_365d | 304/304 | 263 | +1,413,000 | +5.74% | 2,115,000 |
| 2026 | poisson_prize_90d | 304/304 | 285 | +3,591,000 | +14.58% | 1,125,000 |
| 2026 | equal_weight_vote | 304/304 | 286 | +3,690,000 | +14.99% | 1,206,000 |
| 2026 | online_weighted_vote | 304/304 | 284 | +3,492,000 | +14.18% | 972,000 |

## Overall

| Rule | Paid occurrences | Net VND | ROI | Coverage | Max drawdown VND |
|---|---:|---:|---:|---:|---:|
| frequency_90d | 1,503 | +7,452,000 | +5.27% | 1745/1745 | 4,050,000 |
| frequency_365d | 1,433 | +522,000 | +0.37% | 1745/1745 | 3,888,000 |
| poisson_prize_90d | 1,438 | +1,017,000 | +0.72% | 1745/1745 | 3,465,000 |
| equal_weight_vote | 1,456 | +2,799,000 | +1.98% | 1745/1745 | 3,987,000 |
| online_weighted_vote | 1,479 | +5,076,000 | +3.59% | 1745/1745 | 3,159,000 |

## Interpretation and uncertainty

The online vote changes net profit by -2,376,000 VND versus fixed 90-day Top-3 on identical dates. Its ROI is +3.59% versus +5.27%. It beats the benchmark in 2 of 5 test years, and its maximum drawdown is 3,159,000 versus 4,050,000 VND. Equal-weight voting returns +1.98%; online updates improve on equal voting by +2,277,000 VND but do not overcome the loss from combining weaker voters. Across test dates, adaptive weights range from 0.112 to 0.666.

The paired mean paid-occurrence difference (online minus benchmark) is -0.0138 per draw. A descriptive 95% circular 14-observed-draw-block interval is [-0.0550, +0.0269]. The interval includes zero and does not correct for earlier research on overlapping years. Because the frozen online rule loses to fixed 90-day Top-3 on both realized ROI and net profit, discard it as an improvement and leave production unchanged.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_online_xsmb_top3_ensemble -v
.venv/Scripts/python.exe -m scripts.research.online_xsmb_top3_ensemble
```

Outputs: `model_predictions.csv`, `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, and `provenance.json`. Production behavior is unchanged.
