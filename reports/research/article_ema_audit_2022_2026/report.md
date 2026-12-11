# Time-series tutorial applicability and EMA audit

## Scope and conclusion

Reviewed [GeeksforGeeks, “Time Series Analysis and Forecasting”](https://www.geeksforgeeks.org/machine-learning/time-series-analysis-and-forecasting/) (page displayed “Last Updated: 19 Dec, 2025”) against this repository's XSMB next-day two-digit ending-count forecast. Its broad advice to preserve temporal order, inspect lag structure, compare simple baselines, and report forecast errors applies. Its worked monthly continuous-valued SARIMA workflow does **not** directly match a daily, sparse, 100-ending count vector whose counts sum to 27. The article's EMA idea can be tested as a ranking rule; the fixed variant tested below did not beat the existing 90-calendar-day frequency rule on the inspected history. No issued model was changed.

## Article correctness and project mapping

| Article item | Assessment for this project |
|---|---|
| Trend/seasonality, ACF/PACF, decomposition | Useful diagnostics only after checking that the pattern is stable across periods. The existing [serial-dependence study](../xsmb_serial_dependence_2022_2026/report.md) tested six lags and found no later-period replication (two-sided tail 0.5868). A seasonal ARIMA fit to individual sparse endings would require a separate causal, same-date benchmark and count-constraint handling. |
| Missing-value interpolation | Inappropriate for absent lottery draws: the project correctly leaves calendar gaps absent. Whole-series interpolation can use observations after a forecast origin. |
| Global z-score outlier replacement | Inappropriate for legitimate repeated endings and can leak validation-period information because the article computes whole-series mean, standard deviation, and median before showing any split. |
| SARIMA demonstration | The article refers to `train` and `test` in steps 9–10 but does not define them in the displayed steps. Thus the shown code is not runnable end-to-end as written. An order search must use training data only; a chronological test set should be reserved before fitting transformations or selecting orders. |
| Random forest, GBM, deep learning | GBM already exists in [the model reference](../../../MODEL_REFERENCE.md); more model complexity is not evidence of a gain. RNN/LSTM/GRU have no demonstrated advantage here, and the number of **independent draw dates** is far smaller than the 100 candidate rows per day might suggest. |
| EMA | A fixed, past-only calendar-time exponential weighting is a defensible *candidate*. It is tested below without fitting its half-life to outcomes. |

The article's monthly example imports MAE and RMSE helpers but never actually reports either metric. This repository's Top-3 payout objective instead depends on the **sum of selected ending counts**, including repeated prizes. The [evaluator](../../../src/diagnostics.py) and [model reference](../../../MODEL_REFERENCE.md) distinguish paid occurrences from distinct hits and describe the assumed payout. Proper full-distribution scores are a separate question; the [signal audit](../stable_signal_2005_2026/report.md) found that 90-day frequency underperforms uniform on all-ending log score despite some positive retrospective Top-3 payouts.

## Fixed exploratory comparison

The replay uses the validated [29 November snapshot](../../../data/processed/xsmb_prizes_2026-11-29.csv), SHA-256 `6c59d4ec42c1c85718badbeb7e239641602519ee18a47ed08138da1b8163e084`. It considers target dates from 1 January 2022 through 29 November 2026. Both rules use only draws **strictly before** the target. An eligible target requires its preceding calendar day's draw and at least 75 observed draws in the prior 90 calendar days. No missing results are imputed. Both rank all 100 endings by descending score, break ties by ascending ending, and select Top-3 on exactly the same 1,769 dates.

- **Frequency 90d:** count all occurrences in `[target − 90 days, target)`. This matches the existing issued ranking rule.
- **EMA 45d:** sum earlier occurrence vectors with weight `2^(−calendar_days_since_draw / 45)`. The 45-day half-life was fixed for this one comparison; no grid search or test-period tuning was performed. Gaps decay the state by elapsed calendar time, never by a made-up zero draw.
- **Scoring:** three picks cost 81,000 VND per date; each selected occurrence returns 99,000 VND gross. These repository payout assumptions are not independently verified.

| Year | Eligible draws | Frequency 90d paid occurrences | EMA 45d paid occurrences | Difference EMA − frequency | Frequency ROI | EMA ROI |
|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 360 | 311 | 295 | −16 | +5.59% | +0.15% |
| 2023 | 360 | 315 | 304 | −11 | +6.94% | +3.21% |
| 2024 | 361 | 307 | 305 | −2 | +3.94% | +3.26% |
| 2025 | 360 | 277 | 284 | +7 | −5.96% | −3.58% |
| 2026 through 29 Nov | 328 | 309 | 306 | −3 | +15.14% | +14.02% |
| **Total** | **1,769** | **1,519** | **1,494** | **−25** | **+4.95%** | **+3.22%** |

The paired EMA-minus-frequency difference is −0.0141 occurrences per draw. A descriptive 5,000-resample circular seven-observed-draw-block 95% interval is **[−0.0543, +0.0266]** occurrences per draw. It spans zero, so the historical comparison does not establish a stable difference. Both positive aggregate ROIs are *retrospective* and cannot establish future profitability: these years and the 90-day rule were explored repeatedly. No new model should be promoted from this result. On the older common cutoff through 5 November 2026, the frequency replay gives **1,503 occurrences on 1,745 dates**, exactly matching the [prior selective comparison](../selective_xsmb_top3_2022_2026/report.md); the new snapshot adds 24 eligible dates.

## Reproduce and checks

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_audit_article_ema tests.test_models tests.test_features tests.test_diagnostics -q
.\.venv\Scripts\python.exe -m scripts.research.audit_article_ema
```

The [research script](../../../scripts/research/audit_article_ema.py) writes [daily picks and paid occurrences](./daily.csv), [yearly results](./yearly.csv), [summary](./summary.json), and [source/protocol provenance](./provenance.json). The [timing test](../../../tests/test_audit_article_ema.py) verifies target exclusion, future-outcome invariance, and correct decay across a 10-day calendar gap. Existing model, feature, and diagnostic tests also pass. This is an exploratory check of one article-inspired idea, not an exhaustive search or a clean prospective test.
