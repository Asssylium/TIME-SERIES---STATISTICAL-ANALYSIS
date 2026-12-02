# Model reference: construction, operation, and results

This document is for a reviewer of the models currently implemented in this repository. Results below are **historical backtests**, not prospective proof of an advantage. A model name alone is insufficient to identify an experiment: check its candidate set, training window, refit schedule, evaluation dates, payout, and source revision in the linked protocol. The [README](README.md) covers setup and commands; the [report index](reports/README.md) lists the retained studies.

## 1. Shared XSMB two-digit problem

Each observed XSMB date contains 27 prize values. The target for ending `n` in `00`–`99` on target date `D` is `Y(D,n) = sum over the 27 prizes of 1(last two digits = n)`. Thus `Y` ranges from 0 to 27, repetitions count, and `sum_n Y(D,n) = 27`. The binary label is `B(D,n) = 1(Y(D,n) > 0)`. After the draw on feature date `t`, the model predicts the **next calendar date** `D = t + 1`. An absent date is not relabeled as the next observed draw. [data_loader.py](src/data_loader.py), [features.py](src/features.py), [count_features.py](src/count_features.py), and [prize_features.py](src/prize_features.py) implement validation and causal feature construction.

All learned two-digit models fit one shared model across rows `(feature date, ending)`, with 100 rows per observed date. Those rows share a draw and are not 100 independent trials. Training labels and prediction features must be strictly earlier than the target outcome. Missing target dates are excluded rather than scored as losses. A stable descending sort selects Top-K; ties favor smaller endings.

The **15 count-history inputs** contain candidate identity, today's count/presence, gap and coverage flags, rolling occurrence rates over 7/14/30/60 calendar days, corresponding numbers of observed days, and a historical co-occurrence measure. A rolling rate divides occurrences by *observed* days; missing dates are never imputed. The **Prize inputs** add 191 columns: candidate tens and units plus seven descriptors for each of 27 ordered prize positions (current two-digit tail, exact/tens/units match, leading-digit matches, prior-calendar-day slot match, and 30-day slot match rate). Prize models therefore use 206 predictors. The feature rows for target `D` use results no later than `D-1`.

### Ranking and payout calculations

For selected distinct endings `S_D`, `occurrences_D = sum(n in S_D) Y(D,n)` and `hit_D = 1(occurrences_D > 0)`. Under the **Top-3 two-digit comparison rule**, each number costs 27,000 VND and each matching occurrence returns **99,000 VND gross**, including repeats:

```text
cost_D     = 3 × 27,000 = 81,000 VND
receipts_D = 99,000 × occurrences_D
profit_D   = receipts_D - cost_D
ROI        = sum(profit_D) / sum(cost_D)
```

The stake is not refunded separately. One occurrence means +18,000 VND for that date; zero means −81,000 VND. At fixed dates, Top-K, and payout, ROI order is exactly paid-occurrence order. **Hit rate** measures dates with at least one selected ending present; **distinct hits** counts selected endings present and differs from paid occurrences when an ending repeats. Presence models optimize `B`, while Poisson models target `Y`; the two targets need not rank candidates identically. The exact evaluator is [diagnostics.py](src/diagnostics.py). Other studies use different payout rules and are labeled below.

For Top-3, **break-even is `81,000 / 99,000 = 0.81818` paid occurrences per day**. A uniformly random three-ending selection has `27 × 3 / 100 = 0.81` expected occurrences per day, so it is slightly below break-even under this payout. A small apparent advantage can be erased by normal variation or a change in the draw process.

## 2. Implemented two-digit model families

| Model | Construction and score | Main implementation |
|---|---|---|
| **Frequency baseline** | No learned parameters. Sum each ending's occurrences in a trailing calendar window (30 days by default); rank by that count. A 90-day version appears in research. Count scores are not probabilities. | [BaselinePredictor](src/models.py), [frequency research](scripts/research/research_top3_short_horizon.py) |
| **Basic LightGBM** | Binary LightGBM classifier on the original causal history features; label `B(D,n)`. Defaults: 200 trees, learning rate 0.05, 15 leaves, minimum 50 samples per leaf, L2 penalty 1, seed 42. Rank uncalibrated presence estimates. | [LGBMPredictor](src/models.py) |
| **Regularized binary count** | Binary LightGBM on the 15 normalized count-history inputs; label `B`. Defaults: 100 trees, learning rate 0.03, seven leaves, minimum 200 samples per leaf, L2 penalty 20, seed 42. Default window is 1,095 calendar target days, but the 2026 comparison sets it to 90. Rank uncalibrated presence estimates. | [RegularizedLGBMPredictor](src/regularized_models.py) |
| **Poisson Count** | Poisson LightGBM on the 15 count-history inputs; label `Y`, so repeats affect training. Same small-tree defaults as the regularized model. The `main.py --model poisson` command fits this family on all available earlier labels; separate studies test bounded windows. Rank predicted occurrence counts. | [CountLGBMPredictor](src/count_models.py) |
| **Binary Prize** | Binary LightGBM on the 206 count-plus-ordered-prize inputs; label `B`. Same small-tree defaults. Its 2026 comparison uses a 90-day daily refit; the constructor default is 1,095 days. Rank uncalibrated presence estimates. | [PrizeLGBMPredictor](src/prize_models.py) |
| **Poisson Prize** | Poisson LightGBM on the same 206 inputs; label `Y`. Same small-tree defaults. **Poisson Prize 90d** remains an explicit comparison forecast and API model `poisson_prize_90d`; the comparison refits it before each historical target. | [PrizeLGBMPredictor](src/prize_models.py), [comparison command](scripts/operations/forecast_prize_poisson_90d.py) |

`number_id` is categorical for the learned models. Both Poisson families rescale their 100 nonnegative daily predictions `r_n` to `s_n = 27 × r_n / sum_j r_j`. This enforces the known 27-result total and **does not change rank**. It does not establish calibration: a displayed expected count is a model score, and a binary probability is uncalibrated. The Prize 90-day fit has up to about 90 target draws and 9,000 dependent candidate rows. The [forecast command](scripts/operations/forecast_prize_poisson_90d.py) uses the latest complete source draw and only target labels in the preceding 90 calendar days. [main.py](main.py) is a different command and its `poisson` option is **Poisson Count**.

## 3. Comparable 2026 model results

The [curated daily-refit comparison](reports/current/model_comparison_90d_2026/report.md) evaluates the four learned models on the **same 300 eligible target dates, 1 January–1 November 2026**, with Top-3, 90 calendar days of earlier labels, and the 27,000/99,000 VND per-occurrence rule. Five calendar dates were excluded because a target or preceding draw was absent. A fresh model was fit before each eligible target. The [protocol](reports/current/model_comparison_90d_2026/protocol.json) includes source SHA-256 and parameters; [daily results](reports/current/model_comparison_90d_2026/daily.csv) permit reconciliation.

| Model | Paid occurrences | Hit days | Stake | Gross receipts | Net profit | ROI |
|---|---:|---:|---:|---:|---:|---:|
| Regularized binary count | 258 | 173/300 | 24,300,000 VND | 25,542,000 VND | +1,242,000 VND | +5.11% |
| Poisson Prize | 280 | 180/300 | 24,300,000 VND | 27,720,000 VND | +3,420,000 VND | +14.07% |
| Binary Prize | 264 | 176/300 | 24,300,000 VND | 26,136,000 VND | +1,836,000 VND | +7.56% |
| Basic LightGBM | 264 | 169/300 | 24,300,000 VND | 26,136,000 VND | +1,836,000 VND | +7.56% |

**Independent reconciliation of the retained files:** the [daily CSV](reports/current/model_comparison_90d_2026/daily.csv) has 1,200 rows (four models × 300 dates). Summing its Poisson rows gives 280 occurrences, 24,300,000 VND stake, 27,720,000 VND receipts, and 3,420,000 VND profit. For every model-date row, recalculating occurrences from its three selected endings and the 27 prizes in the retained [prize snapshot](data/processed/xsmb_prizes_2026-11-06.csv) found **zero mismatches**; all rows also satisfy the stated stake, receipt, and profit formulas. This checks scoring arithmetic against that snapshot, not whether the original model predictions were produced before each draw.

These are descriptive results on dates already used repeatedly in research. The [extended 304-day comparison](reports/research/all_models_2026_90d_daily_refit_to_2026-11-05/report.md) ends on **5 November 2026** and reports Poisson Prize at 285 occurrences and +14.58% ROI; it is a later end date, not a second estimate for the 300-day period. Its other models had 259 regularized, 270 binary Prize, and 270 basic LightGBM occurrences. Do not mix the 300- and 304-day denominators.

### Different windows and refit schedules

- The [2026 Prize/Count window comparison](reports/research/poisson_variants_2026_to_2026-11-05/report.md) uses 304 common dates through 5 November. Prize Poisson 30/60/90/120/1095-day windows yielded **227/263/285/255/239** paid occurrences, respectively. Count Poisson 30/60/90/120/all-history yielded **235/276/279/278/266**. All variants use daily refits in this report. Selecting the best 2026 row after viewing the results does not create an untouched test period.
- The [fixed all-history Count Poisson holdout](reports/research/default_poisson_2026/report.md) fit once before 2026, updated causal features during the year, and **did not refit**. It recorded 239 occurrences on 303 eligible dates through 4 November, −882,000 VND and **−3.59% ROI**. This is a different protocol from the daily-refit Count rows above.
- The [1095-day quarterly Prize comparison](reports/current/poisson_binary_1095d_2025_2026/report.md) uses Top-3 on 360 days in 2025 and 297 in 2026, refitting before each quarter. Prize Poisson returned **−1.54% ROI in 2025** and **+7.00% in 2026**; Binary Prize returned **−0.52%** and **+8.64%**, respectively. Its [paired 90-day versus 1095-day report](reports/current/comparison_90d_vs_1095d_2026/report.md) uses a common 297-day 2026 subset. Fit frequency, window, and dates all matter.
- The [simple frequency study](reports/research/short_horizon_persistence_2005_2026/report.md) found the 90-day Top-3 frequency rule averaged **0.8424 expected paid occurrences/day when ties at the selection boundary are randomized** over 5,774 forecasts from September 2010 to November 2026, versus **0.8100/day** for a uniform random Top-3 selection. The deterministic lower-number tie rule recorded **0.8467/day** on those dates. Both are historical results; 0.8424 is only about 0.0242 above the 0.8182 break-even threshold. This candidate was identified after historical inspection and needs prospective confirmation. In the [2025/2026 repeat-strategy report](reports/research/repeat_strategy_90d/report.md), frequency 90d had **277 occurrences, −5.96% ROI** in 2025 and **284 occurrences, +15.70% ROI** in 2026 on 360 and 300 respective dates. Frequency 90d is an alternative window, not the 30-day `BaselinePredictor` default.

## 4. Additional two-digit research prototype

The [factored empirical Bayes model](src/factored_eb_model.py) estimates tens- and units-digit probabilities from earlier XSMB prize positions, smooths them toward uniform with a symmetric Dirichlet prior, combines them into scores for the 100 two-digit endings, and ranks Top-3. Its grouping, history window, and smoothing strength are chosen using causal all-ending count loss on a development period, rather than Top-3 ROI. The [benchmark script](scripts/research/test_factored_eb_benchmark.py) evaluates this prototype. The later [signal audit](reports/research/stable_signal_2005_2026/report.md) scores a fixed factored digit variant against uniform and 90-day frequency as a full predictive distribution. Its proper-score result is descriptive and does not establish a Top-3 payout gain. The [structured Top-3 comparison](reports/research/xsmb_tens_units_shrinkage_2022_2026/report.md) also trails fixed 90-day frequency on the common 2022–2026 dates.

The [paper journal](PAPER_TRADING.md) is an operational trial with its **own frozen protocol**, including Top-5 and a gross-per-occurrence amount recorded in its [summary](reports/paper_trial/summary.json). Its outcomes must not be combined with the Top-3 backtests above. The browser's confirmed forecast journal is another prospective record; historical chart mode assumes forecasts on every available date. Neither is an additional statistical model.

## 5. How to review or reproduce a result

1. Open the linked `protocol.json` and check source hash, target dates, exclusions, candidate set, model parameters, window, refit policy, Top-K, and payout.
2. Read the linked daily CSV. Recompute paid occurrences from realized counts for selected endings, then recompute `receipts − stake` and aggregate ROI. Do not substitute distinct hits for repeated paid occurrences.
3. Check that the preceding draw exists for each target and that no target result enters features or training. Quarterly and yearly fits must use only labels available before their fit cutoff.
4. Compare models only on the same dates and payout. Treat repeated searches over the same historical years as exploratory, even when a block interval or p-value is reported.
5. For evidence about future performance, freeze one model, Top-K, payout and stopping rule before new draws, timestamp every full forecast before its target result, and evaluate all eligible future dates without picking a new historical winner afterward.

### Ranking benchmark and prospective validation (not yet started)

The [same-date selective comparison](reports/research/selective_xsmb_top3_2022_2026/report.md) records **1,503 paid occurrences, +7,452,000 VND, and +5.27% ROI** for deterministic 90-day frequency on 1,745 dates from 2022 through 5 November 2026. Poisson Prize 90d recorded **1,438 occurrences and +0.72% ROI** on those dates: 65 occurrences and 6,435,000 VND less. The later [nonmonotone-score experiment](reports/research/xsmb_nonmonotone_scores_2022_2026/report.md) keeps the same frequency benchmark and tie-break; neither lag-1 nor tier-specific digit transitions beat it. Its fixed-90-day within-year shuffle tail is 0.010, but the best-of-seven window-selection tail is 0.084. The separate [serial-dependence test](reports/research/xsmb_serial_dependence_2022_2026/report.md) finds no later-period replication of the pre-2022 six-lag pattern (two-sided tail 0.587) and stops further pooled-count work. The [shrunk tie-break](reports/research/frequency90_shrunk_tiebreak_2022_2026/report.md) and [change-point rule](reports/research/frequency90_change_point_2022_2026/report.md) also failed to improve its paid occurrences. **The issued Top-3 is now the deterministic 90-day frequency rule with ascending-ending ties** in the default browser, API, and main CLI flows. Poisson Prize remains available for explicit comparison.

For a prospective test of the **fixed 90-day frequency Top-3 rule itself**, freeze the exact code revision, source-validation rules, 90-calendar-day counting window, ascending-ending tie-break, payout, exclusions, and stopping date before the first future draw. Timestamp every full forecast and source revision before the target draw. Include all eligible dates for at least one full year and report paid occurrences, stake, receipts, profit, ROI, and maximum drawdown. The repository payout break-even is **81,000 / 99,000 = 0.81818 paid occurrences per draw**; a uniform random Top-3 expects **0.81**. Prespecify a date-block uncertainty analysis and any comparator before collection. Historical model and window searches, including the seven-window date-shuffle diagnostic, do not provide independent prospective evidence.

The ranking reports above use the [6 November snapshot](data/processed/xsmb_prizes_2026-11-06.csv) and stop on 5 November. The [signal audit](reports/research/stable_signal_2005_2026/report.md) and [archive check](reports/research/xsmb_independent_archive_audit/report.md) use the later [29 November snapshot](data/processed/xsmb_prizes_2026-11-29.csv). Their source revisions and evaluation periods should not be conflated.
