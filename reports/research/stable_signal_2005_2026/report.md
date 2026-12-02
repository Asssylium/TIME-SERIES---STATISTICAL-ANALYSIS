# XSMB historical predictive-signal audit

**Conclusion.** The frozen 2005–2026 history does not establish a stable, usable predictive distribution. Plain 90-day ending frequencies are consistently worse than uniform on all-100-ending log score. A strongly smoothed adaptive digit model is nearly tied with uniform, with a draw-block uncertainty interval spanning zero. Prior Top-3 backtests can be positive without resolving this predictive question. **Every year in 2005–2026 has been explored in this repository; none is a pristine holdout.** This report makes no claim of future profitability and changes no production behavior.

## Data and provenance

The analyzed [snapshot](../../../data/processed/xsmb_prizes_2026-11-29.csv) has SHA-256 `6c59d4ec42c1c85718badbeb7e239641602519ee18a47ed08138da1b8163e084`, 7,629 dated draws from 2005-10-01 through **2026-11-29**, and 27 fixed-width prize strings per observed date. The new [raw upstream download](../../../data/raw/xsmb_2026-11-29.csv) has SHA-256 `ad0ed78afce5926f1ae265e44db54d3b0d49070b3dcd84d0e31ef831a9afbe43`. The [third-party feed](https://github.com/khiemdoan/vietnam-lottery-xsmb-analysis/blob/main/data/xsmb.csv) now supplies the full range. After leading-zero normalization, all **7,605** draws in the prior 2026-11-06 snapshot have identical prize values; 24 consecutive dates were added. The earlier snapshot's final date had been appended from [xskt.com.vn](https://xskt.com.vn/xsmb/ngay-5-11-2026), as recorded in the [earlier source audit](../poisson_daily_refit_comparison_2026_nov01_05/report.md). Independent published result pages agree with the new snapshot's 27 prizes on [15 November](https://ketqua.one/ket-qua-xsmb/15-11-2026) and [29 November](https://luatnhanqua.biz/xsmb/). These spot checks and local revision comparison do not certify the entire history against an official archive.

There are **101 absent calendar dates**: 2 each around Lunar New Year in 2006–2009, 4 each around Lunar New Year in 2010–2026 (except 2009), 2009-06-09, 2011-04-26–27, and **2020-04-01–22**. The full date list is in [results.json](./results.json). Most gaps align with Lunar New Year, and the 2020 gap is consistent with the pandemic interruption, but the snapshot alone cannot prove why any particular date is absent. No zero-result draws were invented. The [earlier integrity audit](../../../work/reports/factored_eb_benchmark/data_and_skew_audit.md) found no near-duplicate 27-prize rows in 2020–2026; it flagged two same-day duplicate full prize values and two unusual concentration/leading-zero dates. The subsequent [independent archive check](../xsmb_independent_archive_audit/report.md) found exact agreement for those four flagged dates and every observed 2024 draw, while also identifying all-zero holiday placeholders in the second archive that were excluded from analysis.

The [prize schema](../../../data/processed/xsmb_prize_schema.json) records a user-confirmed order of 27 positions, but explicitly says that temporal order was **not independently verified**. The same named 27-position schema is present throughout this snapshot. We found no documented change in ball machines, procedures, or position definitions in the local evidence. Therefore historical stationarity across an actual procedure change cannot be established; claims of a known mechanical change would require dated primary-source records. The 2020 gap is a possible regime boundary, not evidence of a changed draw mechanism.

## Fixed hypotheses and uncertainty

The four tests and their statistics were written into [audit_stable_xsmb_signal.py](../../../scripts/research/audit_stable_xsmb_signal.py) before the initial run and were unchanged for this refresh. The two eras are 2005-10-01–2015-12-31 and 2016-01-01–2026-11-29. H1/H2 ask whether the same tens/units labels have aligned frequency deviations in both eras; the statistic is the dot product of era deviations from 10%. H3 asks whether positions within the same prize-width group have different digit distributions. H4 asks whether those within-group position deviations align across eras. These are one-sided tests for *persistent positive alignment* or slot heterogeneity, not tests that every historical draw was perfectly uniform.

H1/H2 use 2,000 null replicates with one random digit rotation shared across all 27 positions **within each draw**. H3/H4 shuffle positions within each prize-width group **within each draw**. These nulls preserve same-draw dependence, repeated endings, and, for H3/H4, each draw's group multiset. They assume the corresponding label or within-group position exchangeability under the null; they do not certify the physical lottery. Monte Carlo p-values include the observed-tail correction `(exceedances + 1)/2001`; Holm correction covers all four tests. Temporal dependence between draws is not fully captured by these permutations, so p-values are descriptive on the already explored history.

| Planned test | Statistic | Raw p | Holm p |
| --- | ---: | ---: | ---: |
| H1 tens-digit era persistence | -0.00000352 | 0.8896 | 1.0000 |
| H2 units-digit era persistence | +0.00000403 | 0.0720 | 0.2879 |
| H3 within-width slot heterogeneity | 0.005321 | 0.6187 | 1.0000 |
| H4 slot-bias era persistence | -0.000269 | 0.6977 | 1.0000 |

No test meets familywise 5%. An earlier descriptive audit found a strong **2024 units-digit** imbalance, especially among four-digit prizes, which did not persist in 2025; see its [annual frequencies](../../../work/reports/factored_eb_benchmark/data_and_skew_audit.md). The subsequent [independent archive check](../xsmb_independent_archive_audit/report.md) found exact agreement for every observed 2024 draw. Selecting 2024 after inspection still does not establish a stable signal.

## Year-by-year walk-forward distribution forecasts

Each target uses only draws dated before that target. Evaluation starts in 2010 to provide several years of prior data; a target also needs an observed draw on the immediately preceding calendar day, at least 75 observed draws in the previous 90 calendar days, and at least 300 in the previous 365 days. Gaps are neither filled nor scored. These rules yield **5,992** targets through 2026-11-29; in particular the April 2020 gap suppresses many subsequent eligible dates while the 90-day window refills. All three distributions are evaluated on identical dates.

The uniform model assigns `1/100` to every ending. The 90-day model counts all 27 prize occurrences in its trailing window, adds a fixed Jeffreys pseudocount of `0.5` to every ending, then normalizes. The adaptive model reuses the earlier [factored EB benchmark](../../../work/reports/factored_eb_benchmark/benchmark_summary.json)'s pooled **365-calendar-day** digit model with strong Dirichlet smoothing `alpha=5000` per digit; it multiplies posterior tens and units probabilities. These fixed settings were previously selected or used after historical exploration, so the new score comparison is diagnostic, not independent validation. Both adaptive rules change with each target's past data, never its outcome.

The proper score for the **100-ending marginal distribution** is minus the sum of log probabilities over all 27 observed endings. It is proper for the expected ending distribution of a randomly chosen prize even if the 27 outcomes within a draw are dependent. It does **not** score the full joint distribution of the ordered 27 prizes. Lower is better; the uniform score is 124.3396 per draw. Each row below is a calendar-year walk-forward result, not a model refit using that year's future results. Columns show score differences versus uniform; negative favors the model.

| Year | Draws | 90d frequency − uniform | Smoothed adaptive − uniform |
| --- | ---: | ---: | ---: |
| 2010 | 360 | +0.4540 | -0.0023 |
| 2011 | 357 | +0.5653 | +0.0056 |
| 2012 | 361 | +0.5273 | +0.0024 |
| 2013 | 360 | +0.5405 | -0.0037 |
| 2014 | 360 | +0.5137 | -0.0053 |
| 2015 | 360 | +0.5168 | -0.0018 |
| 2016 | 361 | +0.5260 | +0.0004 |
| 2017 | 360 | +0.5815 | +0.0022 |
| 2018 | 360 | +0.5438 | -0.0020 |
| 2019 | 360 | +0.5411 | +0.0011 |
| 2020 | 264 | +0.5130 | -0.0021 |
| 2021 | 360 | +0.4863 | -0.0027 |
| 2022 | 360 | +0.5470 | -0.0008 |
| 2023 | 360 | +0.5646 | -0.0005 |
| 2024 | 361 | +0.4669 | -0.0129 |
| 2025 | 360 | +0.5913 | +0.0036 |
| 2026 through Nov 29 | 328 | +0.4934 | -0.0014 |

Overall, 90-day frequency is **+0.5282 nats/draw worse** than uniform (90-observed-draw circular block-bootstrap 95% interval **+0.5057 to +0.5507**). The smoothed adaptive distribution is **-0.00117 nats/draw better** (interval **-0.00268 to +0.00022**). Blocks resample whole forecast draws, keeping all 27 prize outcomes together and allowing short-range calendar dependence. These intervals do not account for historical model selection or source errors. Full precision is in [yearly_scores.csv](./yearly_scores.csv), [daily_scores.csv](./daily_scores.csv), and [results.json](./results.json).

## Top-3 payout interpretation and decision

Under the repository's **unverified** rule of 27,000 VND stake per ending and 99,000 VND gross per paid occurrence, a fixed uniform Top-3 has -1% expected ROI. Earlier research reported positive retrospective 90-day-frequency Top-3 returns on some periods, including a 5,774-date backtest, while the [factored EB benchmark](../../../work/reports/factored_eb_benchmark/benchmark_summary.json) found the smoothed model's Top-3 ROI varied across its development and later inspected periods. Those are ranking/payout findings, not evidence of a calibrated full predictive distribution, and the strategies and years were repeatedly examined. The proper-score evidence here is insufficient to trigger a new ROI or abstention-policy search. No new Top-3 ROI, drawdown, or ROI interval is claimed from this audit; the existing [handoff](../xsmb_top3_model_handoff_2026-11-23.md) records same-date yearly comparisons and payout limitations. No abstention rule was specified for this evaluation.

## Reproduce

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\research\audit_stable_xsmb_signal.py
```

The [refresh script](../../../scripts/research/refresh_xsmb_snapshot.py) was used to freeze this snapshot with `--through 2026-11-29`; it validated 27 fixed-width prizes, historical overlap, and contiguous new dates. It refuses to overwrite an existing snapshot. Reproduce the analysis from the archived processed CSV with the command above, without depending on a mutable live feed. The audit script prints statistics and score intervals and writes three machine-readable files beside this report. NumPy random seeds are fixed (`20261130` for permutations, `500`/`501` for score intervals). The source SHA-256 is stored in [results.json](./results.json). A convincing next step would require an independently checked data source, a frozen forecasting rule and score threshold before new draws, and a prospective pre-draw prediction log over a sufficient period. Retrospective results here do not authorize betting or a production change.
