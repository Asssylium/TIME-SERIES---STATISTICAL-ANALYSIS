# Selective XSMB Top-3 ranking experiment

## Frozen protocol

The candidate set and decision rule were written to `scripts/research/selective_xsmb_top3_config.json` before this evaluation was run. This is retrospective research; prior inspection of some overlapping years elsewhere in the repository limits any prospective claim. No production code was changed.

The 11 candidate rankings are plain 90-day frequency, archived daily-refit Poisson Prize 90d, and nine blends: three fixed (30d, 90d, 365d) weights × three uniform-prior strengths. Weights are short (0.5, 0.3, 0.2), balanced (1/3 each), and long (0.2, 0.3, 0.5). Prior strengths are 0, 90, or 365 observed draw days; each window rate is `(occurrences + alpha × 0.27)/(observed days + alpha)`. These rates are ranking scores, not calibrated forecasts. Descending score and ascending number break ties.

Each January 1, selection uses only the preceding two calendar years of common-date, out-of-sample daily candidate outcomes (at least 500 draws). A circular moving bootstrap samples 14-observed-draw blocks 4,000 times. The one-sided lower quantile is 0.05/11 for each candidate (Bonferroni familywise adjustment). The highest lower bound must strictly exceed 81,000/99,000 = 0.818182 paid occurrences per draw, or the year abstains. The choice is frozen for the entire test year. The 2026 test ends November 5.

## Payout and dates

The repository assumes 27,000 VND staked per distinct ending per draw and 99,000 VND **gross** received per matching prize occurrence. Three picks cost 81,000 VND per draw; no separate stake refund is added. Repeated same-day endings pay repeatedly. Break-even is 27,000/99,000 = 0.272727 occurrences per pick (0.818182 per Top-3 draw). These are repository assumptions, not externally verified betting terms. The experiment reconciles all outcomes with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`.

All candidates use the same eligible target dates: a validated 27-prize draw, an observed immediately preceding draw, 365 calendar days of prior history, and an archived Poisson score. Every frequency window stops before its target. The Poisson archive was made with the prior 90 target-calendar-day labels and a fresh fit before each target. Missing dates are omitted for every candidate together. No current-year result enters its January decision.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Config SHA-256: `4d9950e317da2f99c76541cb18b093bc7102c423bf372e1bd065ee311abc3427`. Common archived dates including decision history: 2,443; Poisson score files present: 2,443.

## Overall test years, 2022–2026

ROI is net profit divided by stake; it is undefined for abstention. Losing streaks count consecutive forecast draws with negative daily profit. Maximum drawdown uses the cumulative profit path starting at zero.

| Rule | Forecasts / eligible | Paid occurrences | Net VND | ROI | Longest losing streak | Max drawdown VND |
|---|---:|---:|---:|---:|---:|---:|
| selective | 0 / 1,745 | 0 | +0 | undefined (no stake) | 0 | 0 |
| frequency_90d | 1,745 / 1,745 | 1,503 | +7,452,000 | +5.27% | 9 | 4,050,000 |
| poisson_prize_90d | 1,745 / 1,745 | 1,438 | +1,017,000 | +0.72% | 13 | 3,465,000 |
| annual_choice_no_gate | 1,745 / 1,745 | 1,488 | +5,967,000 | +4.22% | 9 | 4,347,000 |
| blend_balanced_a0 | 1,745 / 1,745 | 1,475 | +4,680,000 | +3.31% | 10 | 3,159,000 |
| no_forecast | 0 / 1,745 | 0 | +0 | undefined (no stake) | 0 | 0 |

## Frozen annual decisions and outcomes

| Year | Eligible draws | Choice | Best prior adjusted lower bound | Abstention reason | Selective ROI | Always 90d ROI | Ungated annual choice ROI |
|---|---:|---|---:|---|---:|---:|---:|
| 2022 | 360 | no_forecast | 0.758 | no_adjusted_lower_bound_above_break_even | undefined (no stake) | +5.59% | +5.59% |
| 2023 | 360 | no_forecast | 0.767 | no_adjusted_lower_bound_above_break_even | undefined (no stake) | +6.94% | +6.94% |
| 2024 | 361 | no_forecast | 0.777 | no_adjusted_lower_bound_above_break_even | undefined (no stake) | +3.94% | +3.94% |
| 2025 | 360 | no_forecast | 0.770 | no_adjusted_lower_bound_above_break_even | undefined (no stake) | -5.96% | -5.96% |
| 2026 | 304 | no_forecast | 0.755 | no_adjusted_lower_bound_above_break_even | undefined (no stake) | +17.80% | +11.77% |

### Yearly cash flow and risk on identical eligible dates

| Year | Rule | Coverage | Paid occurrences | Net VND | ROI | Losing streak | Max drawdown VND |
|---|---|---:|---:|---:|---:|---:|---:|
| 2022 | frequency_90d | 360/360 | 311 | +1,629,000 | +5.59% | 6 | 990,000 |
| 2022 | poisson_prize_90d | 360/360 | 290 | -450,000 | -1.54% | 8 | 1,755,000 |
| 2022 | selective | 0/360 | 0 | +0 | undefined (no stake) | 0 | 0 |
| 2022 | annual_choice_no_gate | 360/360 | 311 | +1,629,000 | +5.59% | 6 | 990,000 |
| 2023 | frequency_90d | 360/360 | 315 | +2,025,000 | +6.94% | 8 | 1,656,000 |
| 2023 | poisson_prize_90d | 360/360 | 285 | -945,000 | -3.24% | 7 | 1,917,000 |
| 2023 | selective | 0/360 | 0 | +0 | undefined (no stake) | 0 | 0 |
| 2023 | annual_choice_no_gate | 360/360 | 315 | +2,025,000 | +6.94% | 8 | 1,656,000 |
| 2024 | frequency_90d | 361/361 | 307 | +1,152,000 | +3.94% | 9 | 1,044,000 |
| 2024 | poisson_prize_90d | 361/361 | 294 | -135,000 | -0.46% | 13 | 2,016,000 |
| 2024 | selective | 0/361 | 0 | +0 | undefined (no stake) | 0 | 0 |
| 2024 | annual_choice_no_gate | 361/361 | 307 | +1,152,000 | +3.94% | 9 | 1,044,000 |
| 2025 | frequency_90d | 360/360 | 277 | -1,737,000 | -5.96% | 9 | 3,159,000 |
| 2025 | poisson_prize_90d | 360/360 | 284 | -1,044,000 | -3.58% | 5 | 1,890,000 |
| 2025 | selective | 0/360 | 0 | +0 | undefined (no stake) | 0 | 0 |
| 2025 | annual_choice_no_gate | 360/360 | 277 | -1,737,000 | -5.96% | 9 | 3,159,000 |
| 2026 | frequency_90d | 304/304 | 293 | +4,383,000 | +17.80% | 5 | 1,296,000 |
| 2026 | poisson_prize_90d | 304/304 | 285 | +3,591,000 | +14.58% | 6 | 1,125,000 |
| 2026 | selective | 0/304 | 0 | +0 | undefined (no stake) | 0 | 0 |
| 2026 | annual_choice_no_gate | 304/304 | 278 | +2,898,000 | +11.77% | 5 | 1,314,000 |

Adjusted lower bounds by year: 2022: 0.758, 2023: 0.767, 2024: 0.777, 2025: 0.770, 2026: 0.755; all are below the 0.818 break-even threshold. Selective coverage is 0%; it makes no forecast and has undefined ROI. The abstention gate avoids the 2025 loss but also forgoes positive years. It does not improve realized net profit versus always forecasting 90-day frequency (+7,452,000 VND).

## Component contribution

The balanced unsmoothed blend returned +3.31% ROI, versus +5.27% for plain 90-day frequency and +0.72% for Poisson. Their paid occurrences were 1,475, 1,503, and 1,438, respectively. The ungated annual strategy choice returned +4.22% overall, versus +5.27% for always using 90-day frequency. In 2026 it chose blend_short_a0, yielding +11.77% versus +17.80% for frequency. Selection without abstention did not help on these years. All nine blend results and yearly drawdowns are in the CSV files; apparent winners among them are descriptive, not independent confirmation.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_selective_xsmb_top3 -v
.venv/Scripts/python.exe -m scripts.research.selective_xsmb_top3
```

The script reads the frozen JSON and local Poisson score archive. If the archive must be rebuilt, its existing runner is `work/reports/poisson_model_comparison_2020_2026_daily_refit/runner.py`; use the same frozen source and date range, and expect a costly daily LightGBM refit. `daily_candidates.csv`, `annual_selection.json`, `yearly.csv`, `overall.csv`, and `provenance.json` contain the auditable results. Historical archive reuse and earlier research on overlapping dates mean a future paper trial is needed to assess genuine out-of-sample ROI.
