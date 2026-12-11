# XSMB two digit Top 3 models and ROI research handoff

**Scope and status, 23 November 2026.** This document describes the repository's XSMB two-digit, next-draw Top-3 research and the experiments discussed through 22 November. It is intended for another analyst or AI to reproduce the calculations, challenge the assumptions, and propose a *prospectively testable* improvement. It does not claim that any strategy is profitable or authorize betting. XSMN/XSMT regional models and three-digit XSMB experiments are separate problems and are not pooled into the figures below.

**Main finding.** No tested replacement has a chronologically confirmed ROI advantage over Poisson Prize 90d. More importantly, even Poisson's positive 2024–2026 retrospective ROI is unstable: the same daily-refit rule loses on the combined 2020–2023 period, and its 2024–2026 interval includes losses. The most promising-looking alternative discovered later, a 365-day digit-frequency rule, is exploratory because the later years had already been inspected.

## Data, prediction target, and chronology

The raw source is the third-party [XSMB prize dataset](https://github.com/khiemdoan/vietnam-lottery-xsmb-analysis/blob/main/data/xsmb.csv). The primary frozen local research snapshot is [`data/processed/xsmb_prizes_2026-11-06.csv`](../../data/processed/xsmb_prizes_2026-11-06.csv); **despite its filename, its last actual draw is 5 November 2026**. Separate later audits used a live feed and cover through 21 November. Never silently combine their date ranges.

Each observed calendar date has exactly 27 prize values. [`normalize_prizes`](../../src/prize_features.py) checks the named prize columns and digit widths, restores leading zeros, rejects malformed/duplicate dates, and preserves the 27 configured ordered slots. [`XSMBDataLoader`](../../src/data_loader.py) extracts the last two digits of every prize and constructs:

- `C[d,n]`: number of appearances of ending `n` on draw date `d`, for `n = 00..99`. Each row sums to 27; values can exceed one.
- `B[d,n] = 1(C[d,n] > 0)`: whether the ending appeared at least once.

For a target draw `d`, features are computed only from completed draws through `t = d − 1 calendar day`. The training label for candidate `n` at origin `t` is `Y[t,n] = C[t+1,n]`. A missing target-day draw yields no label, never an invented zero; calendar gaps are not filled. All 100 candidate rows of a date stay together when splitting training and evaluation. A forecast is eligible only when both the target draw and the immediately preceding draw exist.

**Terminology matters:** a *same-day repeated ending* has `C[d,n] >= 2`. That is not the same as an ending appearing on consecutive days, or a model repeating yesterday's pick. A **hit day** means at least one selected ending has positive count; **paid occurrences** are the sum of the selected counts, including doubles and triples. The user's final optimization objective is **net ROI**, not hit-day rate or double capture by itself.

## Payout and evaluation calculations

The repository's assumed, **not externally verified**, terms are 27,000 VND stake per selected ending per day and 99,000 VND **gross** payout per matching prize occurrence. There is no separate stake refund in this formula. For `K` distinct picks on each of `D` evaluated dates:

```text
selected_occurrences[d] = sum(C[d,n] for n in selected_numbers[d])
total_cost                 = 27,000 * K * D
gross_receipts             = 99,000 * sum(selected_occurrences[d])
net_profit                 = gross_receipts - total_cost
ROI                        = net_profit / total_cost
```

For Top-3, break-even requires `27,000 / 99,000 = 0.272727` occurrences per paid selection, equivalently `0.81818` per day. A fixed, outcome-independent selection has expected count `27/100 = 0.27` per ending per draw and **−1.0% expected ROI** under these assumed terms. This is an expectation, not a guarantee for a finite sample. For example, if three picks collect counts `2, 1, 0` on one day, cost is 81,000 VND, receipts are 297,000 VND, and daily ROI is +266.67%. With counts `1, 0, 0`, daily ROI is +22.22%; with all zero, it is −100%.

For comparisons with identical `K`, dates, and payout, ranking by ROI is exactly ranking by **paid occurrences**. Hit days and repeat catches are diagnostics only. If real payout, stake, fees, limits, or settlement rules differ, every ROI must be recalculated. Percentages from different date sets or fit schedules must not be compared as if they were paired experiments.

Reported paired uncertainty uses **5,000 circular seven-observed-draw-block bootstrap resamples** of the chronological daily difference `Δ[d] = challenger_occurrences[d] − baseline_occurrences[d]`. For fixed Top-3 stake and payout, each resample's ROI difference is `99,000 * mean(Δ) / (3 * 27,000)`; its 2.5th and 97.5th percentiles form the descriptive 95% interval. A zero-spanning interval does not establish an advantage. The block choice and repeated historical model searches mean these are not fully selection-adjusted confidence guarantees.

## Feature construction used by learned models

[`build_count_feature_dataset`](../../src/count_features.py) produces one row per `(feature date t, ending n)` with 15 count-history features plus the next-day count label. The count-history predictors are `number_id` (categorical), today's count and presence, calendar days since last observation (`-1` before first observation), whether ever seen, a flag indicating whether a missing calendar interval makes the gap incomplete, rolling occurrence rates and observed-day counts over 7/14/30/60 calendar days, and historical same-day co-occurrence per observed day. A rolling rate is the summed past occurrences divided by the number of **observed** days in that window. Co-occurrence uses presence, not duplicate count: for each day when `n` appears, it adds the number of other distinct endings seen that day.

[`build_prize_feature_dataset`](../../src/prize_features.py) adds 191 predictors to those 15: the candidate's tens and units digits and seven features for each of 27 ordered prize slots. For slot `j`, it records the previous draw's two-digit tail as a numeric 0–99 value; exact ending match with `n`; tens-digit match; units-digit match; how many leading prize digits match either digit of `n`; whether the same slot matched `n` on the previous calendar day (`-1` if missing); and that slot's trailing 30-calendar-day match rate. Thus the Prize model has approximately **206 inputs per candidate row**. All slot values are observed at `t`, never at target `d`. Raw numeric slot tails may permit arbitrary tree thresholds with no natural lottery meaning.

The 90-day Prize fit therefore has roughly 9,000 candidate rows but only about **90 distinct target dates**. Rows within one date are dependent because their outcomes sum to 27. This distinction matters when judging feature count, overfitting, confidence intervals, and any claimed predictive signal.

## Main implemented models and scoring rules

| Name | Training target and inputs | Score and selection | Implementation |
|---|---|---|---|
| **Poisson Prize 90d** | LightGBM Poisson regression on next-day count `Y`; count-history plus all ordered-prize features; last 90 target-calendar-day labels; refit before each historical target in the daily protocol | Predict nonnegative count score for each of 100 endings, rescale that day's scores to sum to 27, take three largest; ties by ascending ending | [`PrizeLGBMPredictor`](../../src/prize_models.py), [`forecast_prize_poisson_90d.py`](../../scripts/operations/forecast_prize_poisson_90d.py) |
| **Poisson Count** | LightGBM Poisson regression on `Y`; 15 count-history features, no ordered-prize slots. Its `main.py` style can use all available earlier labels; separate experiments tested bounded 30/60/90/120-day windows | Same expected-count score normalization and Top-3 ranking | [`CountLGBMPredictor`](../../src/count_models.py) |
| **Binary Prize** | LightGBM binary classifier on `1(Y>0)` with prize features, typically a bounded trailing window | Rank uncalibrated probabilities of *at least one* appearance, not paid occurrence means | [`PrizeLGBMPredictor`](../../src/prize_models.py) with `objective="binary"` |
| **Regularized binary count** | LightGBM presence classifier on normalized count-history inputs; default 1,095-day window | Rank uncalibrated presence probabilities | [`RegularizedLGBMPredictor`](../../src/regularized_models.py) |
| **Basic LightGBM presence** | Binary classifier on the older general feature set | Rank uncalibrated presence probabilities | [`LGBMPredictor`](../../src/models.py) |
| **Plain frequency** | No fitted model; sum earlier occurrence counts for each ending over the specified calendar window (30, 90, 365, or 1,095 days in different tests) | Top-3 by past count; stable ties by ending number | [`BaselinePredictor`](../../src/models.py), research scripts below |

The regularized Poisson Prize and Count tree defaults are 100 trees, learning rate 0.03, seven leaves, minimum 200 samples per leaf, L2 penalty 20, fixed seed 42, and one deterministic CPU worker. `number_id` is categorical when retained. The Prize model's post-prediction rescaling enforces a total of 27 expected occurrences across 100 endings but **does not change their ranking**. Those scores have not been calibrated sufficiently to use as betting probabilities or reliable literal expected counts.

There are several **distinct backtest protocols**. The archived [daily-refit runner](../../work/reports/poisson_model_comparison_2020_2026_daily_refit/runner.py) refits Poisson Prize on the immediately prior 90 target days and Count Poisson on all earlier labels before each target, then stores 100 scores per model in `cache/YYYY-MM-DD.npz` (`prize` and `count`). The [annual-holdout comparison](../../work/reports/poisson_model_comparison_2020_2026_annual_holdout/report.md) instead fits once before each year and holds parameters fixed throughout that year while updating causal input features. **Do not merge the two protocols' metrics.**

## Alternative hypotheses tested

All alternatives below still take three endings unless explicitly noted.

1. **Poisson windows and count-only variant.** The [2026 window comparison](../../reports/research/poisson_variants_2026_to_2026-11-05/report.md) daily-refitted Count Poisson at 30/60/90/120 days and all history, and Prize Poisson at 30/60/90/120/1095 days. On the same 304 dates through 5 November, Prize 90d had 285 occurrences and +14.58% ROI; Count 90d had 279 and +12.17%; Prize 30d had 227 and −8.74%. The choice of 90 days was made after inspecting some historical results, so its best-looking 2026 result is not a clean confirmation.
2. **Feature ablations.** [`ablate_poisson_features.py`](../../scripts/research/ablate_poisson_features.py) refits a 90-day Prize Poisson without `number_id`, or without the 27 raw numeric slot-tail inputs while retaining match indicators. [`test_ablation_blends.py`](../../scripts/research/test_ablation_blends.py) also combines the baseline rank with an ablated rank at 25/50/75% challenger weight. No removal or blend gave a stable ROI advantage. The [ablation report](../../work/reports/poisson_ablation_2026-11-22/report.md) records paired days and uncertainty.
3. **Repeat-frequency and count-score reranking.** For each day, [`test_repeat_reranking.py`](../../scripts/research/test_repeat_reranking.py) compares Poisson to Count Poisson, past-90-day ending frequency, and past-90-day count of dates on which an ending appeared at least twice. For each competing score it converts the 100 scores to percentile ranks and forms `(1−w)*Poisson_rank + w*other_rank`, with `w = 0.25, 0.50, 0.75`. A rule selected for repeat catches on 2024 (75% repeat-frequency rank) improved that year's outcomes but lost 28 paid occurrences relative to Poisson over 2025–2026. See the [reranking report](../../work/reports/repeat_reranking_test_2026-11-22/report.md).
4. **Direct repeat classifier.** [`test_repeat_classifier.py`](../../scripts/research/test_repeat_classifier.py) trains a 90-day binary LightGBM model with target `1(Y>=2)`, both with and without categorical candidate ID, plus 25/50/75% Poisson-rank blends. It optimizes a rare event, not directly the ROI payout. With ID, its 2025 Top-3 had 299 occurrences versus Poisson's 284, but 2026 through 5 November had only 224 versus Poisson's 285. No variant has a validated ROI gain. See the [repeat-classifier report](../../work/reports/repeat_classifier_2026-11-22/report.md).
5. **Co-occurrence diversification.** [`test_coverage_top3.py`](../../scripts/research/test_coverage_top3.py) chooses a triple among Poisson's Top-20. It approximates each candidate's presence chance as `1−exp(−Poisson_score)`, sums those chances, then subtracts a weighted penalty for positive historical pair covariance using the preceding 365 days, with covariance shrunk toward zero. Penalty weights 0.5/1/2/4 did not win consistently across 2024–2026. This targets coverage, not directly the total paid-count objective. See the [coverage report](../../work/reports/coverage_top3_2026-11-22/report.md).
6. **Independent non-Poisson signals.** [`test_independent_roi_signals.py`](../../scripts/research/test_independent_roi_signals.py) scores each ending using (a) its count in the last 7 days, (b) its count in the last 365 days, (c) its count in the last 1,095 days, (d) 365-day tens-digit total plus units-digit total, and (e) 730-day same-weekday count plus a shrunken 730-day overall-frequency term. All windows exclude the target day. It chose the highest-ROI rule on 2020–2023 and then evaluated the unchanged choice on 2024–2026. See the [independent-signal report](../../work/reports/independent_roi_signals_2026-11-22/report.md).

## ROI results on comparable daily-refit dates

The core same-date comparison has **1,025 target draws**: 361 in 2024, 360 in 2025, and 304 in 2026 through 5 November. Each model spends 81,000 VND per date under the assumed Top-3 payout. The following are selected descriptive results, not a list of confirmed winners:

| Ranking | 2024 occurrences / ROI | 2025 occurrences / ROI | 2026 through Nov 5 occurrences / ROI |
|---|---:|---:|---:|
| Poisson Prize 90d | 294 / −0.46% | 284 / −3.58% | 285 / +14.58% |
| No candidate ID | 300 / +1.57% | 277 / −5.96% | 266 / +6.94% |
| No raw slot tails | 273 / −7.57% | 289 / −1.88% | 275 / +10.56% |
| Repeat classifier with ID | 295 / −0.12% | 299 / +1.51% | 224 / −9.94% |
| Last-7-day frequency | 298 / +0.89% | 312 / +5.93% | 238 / −4.31% |
| 365-day digit-frequency sum | 325 / +10.03% | 304 / +3.21% | 266 / +6.94% |

**These rows are not all at the same evidence level.** The digit rule looks promising in this period but was not chosen by the earlier development period; it is a post-hoc candidate for a future paper trial. The last-7-day rule was the *preselected* independent challenger because it had the best 2020–2023 development ROI (+4.64% versus Poisson −2.95%). On the later 1,025 dates it returned **+1.12%**, below Poisson's **+2.91%**. The digit rule's later ROI was +6.72% versus Poisson +2.91%, a +3.82-percentage-point paired difference with a seven-day-block 95% interval of approximately **−6.44 to +13.59 points**. That interval includes no improvement; the 2024–2026 outcomes had already been examined in other research. Full machine-readable figures are in the [independent-signal annual table](../../work/reports/independent_roi_signals_2026-11-22/annual.csv), [ablation table](../../work/reports/poisson_ablation_2026-11-22/summary.csv), and [repeat-classifier table](../../work/reports/repeat_classifier_2026-11-22/summary_with_id.csv).

The [ROI-only audit](../../work/reports/roi_only_2026-11-22/report.md) compared 33 Top-3 rankings (original plus 32 variants) on precisely those same 1,025 days. Selecting the best ROI from 2024 picked a 50/50 Poisson plus past-double-frequency rank blend: +9.02% ROI in 2024, then only +0.32% combined over 2025–2026, versus Poisson's +4.74% over those later dates. Its paired later difference was −4.42 points, with a seven-day-block interval from −14.17 to +5.34 points. The apparent 2024 gain did not reproduce.

The daily-refit Poisson Prize archive covers **2,443 evaluated draws in 2020–5 November 2026**. It recorded 1,126 paid occurrences / −2.95% ROI in 2020–2023 (1,418 days) and 863 / +2.91% in 2024–2026 (1,025 days). Combined, that is 1,989 occurrences and approximately **−0.49% ROI** under the assumed payout. This combined figure is computed from the [daily-refit period table](../../work/reports/independent_roi_signals_2026-11-22/periods.csv), not from the annual holdout. In the separate **once-per-year fit** experiment, Prize 90d returned 2,076 occurrences and **+3.86% ROI** over the same 2,443 eligible dates, but lost money in three of the seven years; the different refit schedule explains why these are different strategies, not contradictory arithmetic.

An expanded archived Poisson Top-3 comparison through **21 November 2026** contains 1,041 draws in 2024–2026, 879 paid occurrences, and **+3.20% historical ROI**, with a descriptive seven-day-block 95% interval of **−3.73% to +10.48%**. The 2026 subset had 301 occurrences in 320 draws and +14.97% ROI. These are different end dates from the 1,025-date alternative-model audit. The [Top-K ROI report](../../work/reports/roi_only_2026-11-22/report.md) finds that Top-4/5/6 reduce no-hit days but do not exceed Top-3's historical ROI under the same payout, and they require more paid selections.

## Why repeated winners are missed

The [repeat-miss audit](../../work/reports/multi_occurrence_miss_diagnosis_2026-11-21/report.md) examined 320 daily-refit Poisson Prize forecasts in 2026 through 21 November. At least one ending appeared twice or more on **317/320** actual draw days; repeated endings therefore exist on nearly every hit day and nearly every miss day. There were **962** repeated-ending number-days, but Poisson Top-3 selected only **37** of them; random Top-3 selection conditioned on each realized draw would capture about **28.86**. The exploratory one-sided tail probability for 37 or more was 0.0756, before accounting for prior strategy selection. Some signal may exist, but it is weak and not sufficient to identify tomorrow's doubles reliably.

The immediate 18–21 November cases show the issue concretely (an `×` suffix is the realized count; `#` is Poisson's pre-draw rank):

| Target draw | Poisson Top-3 and outcome | Actual same-day repeated endings and Poisson ranks |
|---|---|---|
| 18 Nov | `77×0 62×0 64×0`, miss | `00×2 #32`, `14×2 #17`, `15×2 #87`, `45×2 #62` |
| 19 Nov | `64×0 93×0 40×1`, hit on singleton | `29×2 #76`, `52×2 #35`, `63×2 #42` |
| 20 Nov | `64×0 40×0 14×0`, miss | `19×2 #46`, `60×2 #88`, `84×2 #56`, `87×2 #45`, `92×3 #73` |
| 21 Nov | `64×0 93×0 32×0`, miss | `04×2 #26`, `06×2 #13`, `08×2 #58`, `45×3 #59` |

None of these 16 actual repeated endings was inside Poisson's Top-10; widening to Top-5 would not have recovered those doubles. This is an outcome analysis, not a way to know the repeated winner in advance. The repeat classifier and past-double-frequency reranker both failed to give a stable subsequent fix.

The [hit-versus-miss audit](../../work/reports/hit_miss_comparison_2026-11-22/report.md) found little usable advance separation. On 1,041 draws, there were 589 hit and 452 no-hit days. The model-based proxy `1−exp(−sum of Top-3 predicted counts)` averaged 65.80% on hit days and 65.65% on miss days, only **0.15 percentage points apart**, while its overall implied 65.73% chance exceeded the actual 56.58% hit rate. A small 2024–2025-trained hit-day confidence model scored AUC 0.529 on 2026, near chance. There is currently no validated confidence threshold for skipping low-quality days to raise ROI.

## Validation risks and handoff questions

1. **Model and period selection.** The 90-day window, several feature choices, and many challengers were inspected against overlapping historical years. A nominal interval or p-value for the eventual winner does not adjust for the full search. The 2024–2026 “reuse check” is not a pristine holdout. The statistical issue is [backtest overfitting under repeated selection](https://escholarship.org/uc/item/4w1110bb).
2. **Score meaning.** Poisson predicts conditional means, not the probability of a Top-3 hit. Its 2026 Top-3 predicted 1.075 counts/day but realized 0.941; the first-ranked ending produced fewer occurrences than ranks two and three. Simple `1−exp(−sum λ)` confidence is an additional independence approximation and proved overconfident. Calibration can fix interpretation but not Top-3 ranking by itself.
3. **Dominant candidate identity.** In the inspected 22 November fit, categorical `number_id` accounted for about 70% of LightGBM gain. This can reflect genuine persistent bias or chance “hot-number” memorization. Removing ID helped 2024 but hurt 2025–2026, so feature importance alone does not establish that deletion is a fix.
4. **Source and settlement.** Verify every target's 27 prizes, source revision, missing dates, actual stake and gross payout, whether repeated appearances are separately paid, fees, and any wagering restrictions. The local historical snapshot is not automatically current. The pre-draw [22 November shadow record](../../work/reports/prospective_shadow_forecasts/2026-11-22.json) saved Poisson `46 93 64`, no-ID `76 72 96`, and frequency-90 `34 48 06` at 07:24 UTC using input through 21 November; it is a one-day forecast record, not proof of a model's ROI.
5. **A useful next investigation.** Ask whether any candidate-level signal survives **paired, chronological, selection-aware** testing against fixed random/exchangeable, simple-frequency, Count Poisson, and Prize Poisson baselines. Separate *predictive ranking* from *payout optimization*. If a new rule is proposed, freeze its features, fit schedule, Top-3 and abstention policy, payout, and stopping criteria **before new draws**, then save every full ranking and timestamp prior to the result. Evaluate paid occurrences and net ROI on those new draws; never choose a different historical winner after seeing the evaluation period.

## Reproduction map

From the repository root on Windows, use the project interpreter at `.venv/Scripts/python.exe` if available. The principal historical score cache is `work/reports/poisson_model_comparison_2020_2026_daily_refit/cache/YYYY-MM-DD.npz`; the local processed source and most `work/` results may be ignored by Git, so include the relevant data files when handing the project to another AI. The main code paths are [`src/data_loader.py`](../../src/data_loader.py), [`src/features.py`](../../src/features.py), [`src/count_features.py`](../../src/count_features.py), [`src/prize_features.py`](../../src/prize_features.py), [`src/count_models.py`](../../src/count_models.py), and [`src/prize_models.py`](../../src/prize_models.py). The exact 33-strategy ROI reconciliation is [`scripts/research/roi_only_audit.py`](../../scripts/research/roi_only_audit.py); the distinct-signal test is [`scripts/research/test_independent_roi_signals.py`](../../scripts/research/test_independent_roi_signals.py). Their reports contain day-level CSVs, not just summary statistics.

## Prospective Frequency 90d vs No-number-ID Poisson trial

The active paired comparison keeps Frequency 90d as the default and No-number-ID Poisson as the challenger. Both Top-3 rankings are created from the exact same normalized source snapshot and written together to one immutable timestamped record. The challenger uses the same rolling 90-day target-label window and Poisson Prize features as Prize Poisson 90d, excluding only the candidate `number_id`. Each model stakes on its own three picks; repeated prize endings count once per paid occurrence. Missing daily records are not backfilled.

The existing pre-result 22 November record is retained. The 8 December record remains pending until that draw settles. To record a later draw, run before 18:00 UTC+7, only for today's target date, with the source ending on yesterday; the script refuses past-date writes and refuses to overwrite an existing record:

```powershell
.\.venv\Scripts\python.exe -m scripts.research.freeze_shadow_forecast --target (Get-Date -Format yyyy-MM-dd)
```

After results are available, score only valid, paired, timestamped records:

```powershell
.\.venv\Scripts\python.exe -m scripts.operations.score_shadow_model_comparison
```

The scorer reports both models' paid occurrences, occurrences on picks unique to each model, and pending dates. It deliberately focuses on paired occurrence counts rather than ROI from a handful of prospective days. The existing shadow records and the separate locked Top-5 paper journal are not rewritten.

### Closed prior tie-break exploration (retrospective only)

The fixed rule was also replayed on the 2,443 cached Poisson 90d forecasts from 1 January 2020 through 5 November 2026. It changed 354 third picks: the replaced endings appeared 102 times on those target draws, while the replacements appeared 92 times (−10 occurrences). Across all three picks, Frequency 90d fell from 2,089 to 2,079 occurrences; at the assumed payout, ROI moved from +4.51% to +4.01%. In the 2024–5 November 2026 reuse-check period, changed picks scored 36 replacement occurrences versus 42 replaced occurrences, and overall ROI moved from +4.57% to +3.86%. The [full replay report](./frequency90_poisson_eb_tiebreak_2020_2026/report.md) includes annual results, paired daily picks, payout assumptions, and provenance. This retrospective comparison is not prospective confirmation and does not support promoting the tie-break as an improvement.
