# Daily Lottery Draw Forecasting

A Python-based research project for forecasting daily lottery draw outcomes using time-series features and machine learning. The project treats each number from 00 to 99 as a separate time series and builds causal features from historical daily results to rank the most likely numbers for the next draw.

This repository is designed for experimentation, backtesting, and research analysis. It is not a production gambling system and does not place bets or execute live transactions.

**Start here for review:** [Model and calculation details](#model-and-calculation-details), [Reported results and limits](#reported-results-and-limits), and the [curated report index](reports/README.md). The main live forecast, historical backtests, and browser chart use related but distinct protocols; identify the model, date range, and refit schedule before comparing their numbers.

## Project goal

The objective is to model the probability or expected frequency of each number appearing on the next day, then select a Top-K list of the most promising numbers based on predicted scores.

The system combines:
- historical daily draw data
- robust validation with time-based splits
- causal feature engineering
- baseline and LightGBM models
- evaluation of predictive quality and payout-style metrics

## What the project does

- Loads daily draw CSV data and validates integrity
- Converts raw prize draws into 100-number frequency and binary matrices
- Builds date-indexed features such as:
  - lagged frequency
  - presence/absence indicators
  - rolling-window counts
  - gap days since last appearance
  - co-occurrence summaries
- Fits forecast models for next-day ranking
- Evaluates models with chronological train/test splits
- Prints summary reports and Top-K forecasts
- Supports research and paper-trading simulations using companion scripts and reporting docs

## Technology stack

- Python 3.10+
- NumPy
- pandas
- scikit-learn
- LightGBM
- unittest for automated validation

## Repository layout

```text
.
├── main.py                     # Stable CLI pipeline entry point
├── public/                     # Browser dashboard served locally and on Vercel
├── api/                        # Vercel serverless API
├── scripts/
│   ├── research/               # Research experiments
│   ├── reports/                # Report generation
│   ├── backtests/              # Backtests and model comparisons
│   └── operations/             # Forecasting, training, paper trading
├── src/                        # Reusable forecasting library
├── tests/                      # Automated tests
├── data/                       # Raw and processed datasets
├── reports/                    # Curated and generated outputs
├── requirements.txt
├── RESEARCH.md
└── PAPER_TRADING.md
```
## Core pipeline

The main execution path is handled in `main.py`.

The workflow is roughly:

1. Load source CSV data
2. Validate date integrity and draw counts
3. Convert to 100-column frequency and binary matrices
4. Build causal features using only information available through each feature date
5. Create chronological holdout splits
6. Train models on earlier data
7. Forecast next-day scores for the test period
8. Evaluate hits, precision, payout-style summaries, and final Top-K recommendations

## Model types

### Baseline predictor

Uses rolling historical frequencies over a fixed window (default 30 days) to rank numbers by count.

### LightGBM predictor

Fits a binary LightGBM classifier on per-number rows. The label indicates whether a number appears at least once on the next day. Probabilities are uncalibrated model outputs, not final betting odds.

### Regularized model

An experimental alternative that uses normalized count-based features and regularized training dynamics. It is designed for research comparison rather than being treated as the default production model.

### Poisson count model

Fits a Poisson LightGBM regressor to next-day occurrence counts, including repeats. Its ranked scores estimate expected occurrence counts, not appearance probabilities. It uses normalized count features and is available alongside the other models in the common command.

### Issued Top-3: 90-day frequency

Count every occurrence of each two-digit ending in the 90 calendar days before
the target, rank descending, and break equal counts by ascending ending. The
issued forecast always selects three distinct endings. No target-date draw
enters its score. The browser, API default, and `python main.py` use this rule.

### Poisson Prize 90d

The separate [Prize Poisson comparison forecast](scripts/operations/forecast_prize_poisson_90d.py) adds features from all 27 ordered prize positions and fits on the latest 90 **calendar days of target labels** available before the forecast date. This is the model named `poisson_prize_90d` in the API; it is not `main.py --model poisson`.

## Model and calculation details

**Unit of prediction.** An XSMB draw has 27 prize results. For every observed date `t` and each two-digit ending `n` from `00` to `99`, the code builds one feature row. Its label is the number of times `n` occurs across all 27 prizes on **calendar date `t + 1`**: `Y(t+1,n) = sum over 27 prizes of 1(last two digits = n)`. Repeated endings count repeatedly, so the 100 labels for a complete target date sum to 27. If the next calendar date is absent, that label block is missing, not shifted to the next observed draw. See [count_features.py](src/count_features.py) and [prize_features.py](src/prize_features.py).

**Inputs available at forecast time.** The 15 count-history inputs include candidate identity, current count and presence, gap since its last appearance, observed-day coverage, 7/14/30/60-calendar-day occurrence rates, and a historical co-occurrence summary. A rolling rate divides total occurrences by **observed** days in its window. The Prize model adds candidate tens and units digits plus seven features for each ordered prize position: its current two-digit ending, exact/tens/units matches, matching leading digits, prior-calendar-day match, and trailing 30-day match rate. Missing draw dates are not filled. Every input for a target date `D` comes from draws dated no later than `D - 1`; the target itself is excluded. The [feature builders](src/) define the exact columns.

**Poisson comparison fit and rank.** For target date `D`, Prize Poisson fits a LightGBM Poisson regressor to labeled target dates in `[D - 90 days, D - 1 day]`, retaining all 100 candidate rows for each available labeled date. Thus 90 days means up to 90 independent draw dates, roughly 9,000 dependent candidate rows, not 9,000 independent draws. Its model settings are 100 trees, learning rate 0.03, seven leaves, at least 200 rows per leaf, L2 penalty 20, seed 42, and one CPU worker; `number_id` is categorical. It predicts a nonnegative raw score `r_n` for each ending, then reports `s_n = 27 * r_n / sum(r_00 ... r_99)`. The scale makes the daily scores total 27 but cannot change their ranking. Select the three largest `s_n`; ties retain ascending ending order. These scores are not calibrated probabilities of a hit or validated betting odds. See [prize_models.py](src/prize_models.py) and the [comparison command](scripts/operations/forecast_prize_poisson_90d.py).

**Scoring and assumed cash flow.** For chosen set `S_D` of three distinct endings, `paid_occurrences_D = sum(n in S_D) Y(D,n)` and `hit_D = 1(paid_occurrences_D > 0)`. Daily stake is `3 * 27,000 = 81,000 VND`; gross receipts are `99,000 * paid_occurrences_D`; profit is receipts minus stake; aggregate ROI is `sum(profit) / sum(stake)`. There is no separate stake refund. One matched occurrence produces **18,000 VND profit** at Top-3; two occurrences produce 117,000 VND profit. For identical dates, Top-K, and payout, higher ROI is equivalent to more paid occurrences. A different real payout or settlement rule changes the result.

**Backtest protocol.** The [2026 model comparison](reports/current/model_comparison_90d_2026/report.md) refits each model before *every* eligible target date using only earlier labels, scores the same Top-3 target dates, and excludes dates whose draw or preceding calendar draw is unavailable. Its [protocol](reports/current/model_comparison_90d_2026/protocol.json) records the source URL and SHA-256, model parameters, payout, and excluded dates. A quarterly refit or once-per-year fit is a different strategy even if its model name is similar. The [1095-day comparison](reports/current/poisson_binary_1095d_2025_2026/report.md) uses quarterly refits and should be read separately.

## Reported results and limits

The curated [2026 daily-refit comparison](reports/current/model_comparison_90d_2026/report.md) used 300 eligible draws from 1 January through 1 November 2026 (five calendar dates excluded). With three selections per draw and the payout above, Prize Poisson 90d caught **280 paid occurrences**, had **180 profitable days**, spent **24,300,000 VND**, received **27,720,000 VND**, and returned **3,420,000 VND profit (14.07% ROI)**. On those same dates the regularized, binary Prize, and basic LightGBM models returned 5.11%, 7.56%, and 7.56% ROI respectively. [Daily rows](reports/current/model_comparison_90d_2026/daily.csv) and [summary rows](reports/current/model_comparison_90d_2026/summary.csv) permit independent recalculation.

The [Prize-window experiment](reports/research/poisson_variants_2026_to_2026-11-05/report.md) ends **5 November 2026**, so its 304-day Prize 90d total of 285 occurrences and 14.58% ROI is a later snapshot, not a discrepancy in the 300-day report. The 90-day window and other variants have been compared on overlapping historical results. The [2025–2026 quarterly 1095-day report](reports/current/poisson_binary_1095d_2025_2026/report.md) shows substantially different year-by-year behavior: Poisson lost 1.54% in 2025 and gained 7.00% in 2026. Its different training window and refit schedule prevent a direct paired comparison with the daily 90-day figures. Historical positive ROI is therefore descriptive, not evidence of a reliable future edge. A prospective assessment should freeze the model and payout rule before new draws and log each forecast before results arrive.

### Regional XSMN/XSMT Poisson research

The regional research path reads the validated combined CSV feeds published by
`Asssylium/vietnam-lottery-xsmn-analysis`. It treats each province as a separate
scheduled series, converts its 18 ordered prizes to two-digit occurrence counts,
and builds every target from that province's immediately preceding observed draw.
It does not assume that a weekly province draws on the next calendar day.

Run the complete 2025 Top-3 walk-forward backtest with a trailing 90-calendar-day
label window:

```powershell
python -m scripts.backtests.backtest_regional_prize_poisson `
  --region all --start 2025-01-01 --end 2025-12-31 `
  --history-days 90 --top-k 3
```

The resumable run writes a protocol with source hashes and model parameters,
per-draw predictions, regional/province/month summaries, and a Markdown report
under `work/reports/regional_prize_poisson_90d_top3_2025_all/`.

### Hierarchical empirical-Bayes regional model

The XSMN/XSMT count alternative models each province draw as an 18-trial
multinomial. It estimates a pooled regional distribution and shrinks each
province toward it with a Dirichlet prior fitted only on the discovery period.
Hyperparameters are selected on 2020-2022, validated on 2023-2024, and audited
on 2025-2026 without refitting to the audit result.

```powershell
python -m scripts.research.research_regional_hierarchical
```

The frozen configuration can then produce paper-trading forecasts. When no
province is supplied, the command infers the provinces scheduled on that
weekday from the recent source history.

```powershell
python -m scripts.operations.forecast_regional_hierarchical `
  --region xsmn --target-date 2026-11-18
```

Current research selected extremely strong shrinkage toward the uniform
distribution and did not establish a stable out-of-sample edge. Deployment is
therefore explicitly marked experimental with wagering disabled (`NO_BET`).

## Validation strategy

The project uses time-series validation instead of random cross-validation:
- training and test periods are ordered chronologically
- the final held-out fold is selected as the most recent valid split
- gaps are enforced so training labels do not overlap with future feature periods
- all 100 numbers for each day move together as a group

This avoids leakage and reflects the constraints of real forecasting.

## Quick start (Windows PowerShell)

### Web application

Run the Flask API locally to use the same browser dashboard deployed on Vercel.
Open PowerShell in the repository root, then run:

```powershell
uv run --with-requirements requirements.txt python -m flask --app api.index run --port 8000
```

Open `http://localhost:8000`. Press Ctrl+C in the terminal to stop the server.

### Vercel deployment

The project uses a serverless Flask API and a browser dashboard. The Vercel entry point is
`api/index.py`. The API and dashboard offer the validated GitHub prize feed and
the editable [local prize CSV](data/raw/xsmb_local.csv). The local file has the
same `date` plus 27 ordered prize columns as the GitHub feed. The initial copy
ended on 2026-12-01; the 2026-12-02 row was cross-checked against
[TT Xổ Số](https://ttxs.vn/xsmb/02-12-2026/) and
[HPSC](https://hpsc.com.vn/xsmb-2-12-2026.html). To add a completed draw, append one `YYYY-MM-DD` row with
all 27 actual prize values, then select **Local editable prize CSV** and click
**Refresh selected source**. Invalid or incomplete rows are rejected. Locally,
the file is read from disk; on Vercel, it is a bundled snapshot that changes
only after redeployment. No browser upload or server-side file editing is used.

Install the Vercel CLI, link the repository once, and start a local Vercel
environment:

```powershell
npm install --global vercel
vercel login
vercel link
vercel dev
```

Open `http://localhost:3000`. To publish a preview or production deployment:

```powershell
vercel
vercel --prod
```

The deployment uses `vercel.json` and exposes `/api/health`, `/api/sources`,
`POST /api/forecast`, `POST /api/confirmed/confirm`, and `POST
/api/confirmed/settle` for the browser UI or other clients.

The dashboard's **Refresh selected source** action calls `POST
/api/sources/refresh` with the selected source ID. It reloads and validates
that source, updates its date limits, and carries the returned
`source_revision` into later forecasts so a warm instance cannot reuse its
older cached data.

Chart analysis has its own **Chart data source** selector. Both assumption
charts and confirmed-result settlement use that source; the local CSV remains
available when the GitHub fetch fails.

Every settled forecast response includes an `analytics` object using schema
version `1.0`. Its `models[].series[]` rows use stable names for `date`, `hits`,
`paid_occurrences`, `stake`, `receipts`, `profit`, `roi`, `cumulative_profit`,
`cumulative_roi`, and `drawdown`. Rates are decimal ratios and currency values
are VND.

The issued Top-3 is **90-calendar-day occurrence frequency**, with repeated
prizes counted and equal counts broken by ascending two-digit ending. The
browser, `POST /api/forecast` without a model, and `python main.py` default to
this rule. Poisson Prize 90d remains an explicit comparison model. The
[same-date ranking report](reports/research/selective_xsmb_top3_2022_2026/report.md)
records 1,503 versus 1,438 paid occurrences on 1,745 dates through 5 November
2026. This is retrospective evidence, not a prospective profit guarantee.

The browser's Chart page has two explicitly separated Top-3 views. **Confirmed
forecasts** is the default prospective journal. After a single unresolved
90-day frequency forecast is run, checking **Confirm this Top-3 forecast** asks
the API to verify that the target draw is still absent and timestamps the
three numbers. It is prospective **only if saved on the target date before 18:00
UTC+7**; stale source data cannot turn an older date into a prospective entry.
Late entries and legacy records with late timestamps are labeled retrospective
and have separate settled performance totals. The immutable confirmation record is stored in browser
`localStorage`. On later visits, `POST /api/confirmed/settle` compares only those
saved confirmations with available real draws. Unconfirmed dates are not
treated as bets or losses and are excluded from hit rate, stake, profit, and
ROI. Pending confirmed dates also remain outside performance totals until their
draw is available.
Use **Add a confirmed date** beside the ledger to generate and save a Top-3 for
another selected date and model. Past dates are explicitly labeled
retrospective; adding one is not evidence of a pre-draw commitment.

Switch the Chart basis to **Assume every draw date** to run the historical
walk-forward view. It treats every eligible settled draw date in the selected period as
an assumed forecast and remains fixed to Top-3. Selected models are scored on
the intersection of eligible dates, and the dashboard lists skipped dates. Its controls, results, model
filter, and CSV export are independent from the confirmed journal so historical
assumptions are never presented as user-confirmed performance.

This browser journal is local to one browser profile and is not an externally
notarized record. Clearing site data or using another browser removes access to
the saved confirmations. Export the confirmation ledger CSV from the Chart page
when a portable copy is needed. The separate SQLite paper journal remains the
stronger append-only local audit workflow.

`poisson_prize_90d` accepts a historical `target_date` only if the immediately
preceding calendar day's draw is present. The same rule applies to Frequency 90d.
Missing calendar dates remain unobserved and are excluded from scoring. Add `target_end_date` to run an inclusive
walk-forward range; every date is independently refitted with labels strictly
before its target. Range end dates must be after the start date, and dashboard
queries are limited to 365 calendar days. The dashboard automatically splits
long selections into 31-day requests and combines the daily results. Direct API
clients should do the same so each Vercel invocation stays within its execution
window.

```json
{
  "source": "live",
  "model": "poisson_prize_90d",
  "top_k": 3,
  "target_date": "2026-10-01",
  "target_end_date": "2026-10-31"
}
```

Python is pinned to 3.12 in `.python-version`. The empty `installCommand` in
`vercel.json` skips the static site's automatic Python dependency installation;
the Python API builder still installs `requirements.txt`. The OpenMP build
step uses only the standard library. Do not add a second pip/uv install to the
static build: it creates `.vercel_python_packages`, duplicating the API's
dependencies and potentially exceeding the function bundle limit. This folder
is explicitly excluded, including when restored from an older build cache.

After changing these deployment settings, redeploy without the build cache.

For command-line examples below, open PowerShell in the repository folder and use [uv](https://docs.astral.sh/uv/getting-started/installation/) with the checked-in requirements:

```powershell
function py { uv run --with-requirements requirements.txt python @args }
```

Run this setup in each new PowerShell window. The `py` function below is a local shorthand for `uv run`; it is not the Windows Python launcher. Alternatively, with Python already installed, install dependencies once and replace `py` in the examples with `python`:

```powershell
python -m pip install -r requirements.txt
```

Run the default chronological evaluation and forecast:

```powershell
py main.py
```

The default forecast date is the day after the latest available draw in the source data. The command also evaluates a recent chronological holdout; it is not an automated daily schedule.

## Commands and when to run them

There is no required weekday for the command-line forecasting or research scripts. Run them when you need an evaluation or a forecast. A forecast for date **D** requires the draw for **D − 1** to be present in the input data; run it after that result is published. If you omit `--forecast-date`, `main.py` uses the latest observed date plus one day.

| Workflow | When to run |
|---|---|
| `main.py` forecast | On demand, after the previous day's draw is available; no fixed weekday |
| Paper journal forecast | Every day by 18:00 UTC+7 |
| Paper journal settlement | Every day after 19:00 UTC+7; scheduled run is 19:30 |
| Research/backtest/diagnostics | On demand for a planned study; not daily |
| Tests | After code changes |

### Forecast and evaluate

To run all models at once and print a separate Top 3 for each, run this after the previous day's draw has been published:

```powershell
py main.py --model all --top-k 3
```

The output contains separate sections for `BASELINE TOP 3`, `LIGHTGBM TOP 3`, `REGULARIZED TOP 3`, and `POISSON TOP 3`. The scores are not merged: baseline gives 30-day counts, LightGBM and regularized give uncalibrated appearance estimates, and Poisson gives expected counts including repeats. To run Poisson by itself, use `--model poisson`. To forecast a specific date, specify it explicitly; the source must contain the preceding day's draw:

```powershell
py main.py --model all --top-k 3 --forecast-date 2026-10-31
```

```powershell
py main.py --model poisson --top-k 3
```

`main.py --model poisson` is the **Poisson Count** model (count/frequency features and all available history); it is not the Prize-feature model. To forecast the next draw with **Poisson Prize 90d** (ordered features from all 27 prize positions, rolling 90-day training window), run:

```powershell
uv run --with-requirements requirements.txt python -m scripts.operations.forecast_prize_poisson_90d
```

The forecast command downloads the raw prize feed and prints the Top 3 for the day after its latest complete draw. Use `--top-k 5` to print five endings, or `--url <CSV_URL>` to supply another raw prize feed. `compare_models_2026.py --model poisson --history-days 90` is for historical evaluation/backtesting, not forecasting an outcome that has not been published.

`main.py` downloads its default live frequency feed each time it runs; it does not reuse the previous run's data. For a refreshed 2026 profit/loss comparison of Regularized, Poisson, Binary, and LightGBM using a rolling 90-day training window, run:

```powershell
py -m scripts.backtests.compare_models_2026
```

This downloads the latest raw-prize CSV, evaluates all models on the same available dates and Top 3 using the current payout rule, and writes a dated run under `work/reports/`. Run it again after the source publishes a new draw to refresh the comparison. Promote only reviewed results to the curated `reports/` tree. The source may lag, and missing dates are excluded rather than counted as losses; this command is on demand, not a scheduled background job.

To see each day's Top 3 hit/miss and cash flow for Poisson in October:

```powershell
py -m scripts.backtests.compare_models_2026 --start 2026-10-01 --end 2026-10-31 --model poisson
```

The report includes the winning numbers and occurrence counts, daily cost, gross receipts, and net profit/loss. It also downloads the current feed each time; `--end` limits scored target dates even when the feed has newer draws.

To research whether a different Top-3 ranking or repeat filter improves hit rate without changing the forecast command, first generate daily walk-forward scores for a selection period, then compare them with the previously reviewed 2026 stress-test cache:

```powershell
py -m scripts.backtests.compare_models_2026 --start 2025-01-01 --end 2025-12-31 --history-days 90 --top-k 3 --model all --output work\reports\repeat_selection_2025
py -m scripts.backtests.compare_models_2026 --start 2026-01-01 --end 2026-10-31 --history-days 90 --top-k 3 --model all --output work\reports\repeat_stress_2026
py -m scripts.research.analyze_repeat_strategies --selection-cache work\reports\repeat_selection_2025\cache --stress-cache work\reports\repeat_stress_2026\cache --output work\reports\repeat_strategy_analysis
```

The research report compares Poisson, binary presence ranking, trailing 90-day frequency, and Poisson selections that exclude numbers chosen in the preceding one or three calendar days. It selects by hit rate on 2025 and reports 2026 only as a previously reviewed stress test; it does not change `main.py` or establish future profitability.

```powershell
# Issue the default 90-day frequency Top-3 for the next date available in the data
py main.py

# Compare baseline and LightGBM on a 90-day chronological holdout
py main.py --model both --test-days 90 --top-k 5

# Forecast a specific date; the previous calendar day's result must be available
py main.py --model lightgbm --top-k 5 --forecast-date 2026-11-02

# Use the experimental regularized model
py main.py --model regularized --top-k 5 --forecast-date 2026-11-02

# Use a custom CSV source
py main.py --model baseline --url 'https://example.com/draws.csv'

# Show available options
py main.py --help
```

Available `--model` values are `plain_frequency_90d` (default), `baseline` (older 30-day count rule), `lightgbm`, `regularized`, `poisson`, `both` (30-day baseline + LightGBM), and `all` (30-day baseline and all three machine-learning models). Poisson Prize 90d is a separate comparison in [forecast_prize_poisson_90d.py](scripts/operations/forecast_prize_poisson_90d.py). Other useful options include `--n-splits`, `--gap`, `--n-estimators`, `--n-jobs`, `--timeout`, and `--inspect`.

### Paper journal: daily run times

The paper journal is the only workflow in this repository with a defined daily schedule. It is simulation only; it does not place bets or send predictions externally.

The existing journal at `reports/paper_trial/journal.sqlite3` is the original **2026-10-30 to 2027-01-27 Top-5 trial**, with its immutable **23,000 VND stake per pick and 80,000 VND gross payout per occurrence**. These are not the current guide's Top-3 27,000/99,000 terms. The wrapper automatically uses the archived frozen runtime for this journal; do not change its protocol or use the current Python entry point to run it. Missing forecast dates are coverage failures, not losses. The journal is append-only: later settlements or forecasts must remain in it rather than restoring an older snapshot.

Initialize once, preferably before **18:00 UTC+7**:

```powershell
.\run_paper.ps1 init
```

The trial lasts 90 calendar days. Initialization before 18:00 starts the trial today; initialization after 18:00 starts it tomorrow. Re-running `init` preserves the original trial.

Run the daily journal:

```powershell
# Forecast checkpoint: run by 18:00 UTC+7
.\run_paper.ps1 run

# Settlement/report checkpoint: run after 19:00 UTC+7 (scheduled at 19:30)
.\run_paper.ps1 run
```

The first run records a forecast if today's draw is not yet in the source. The later run settles eligible earlier forecasts once the source contains all 27 results. If a day is missed or results are not yet available, run again later; the journal will not backdate a forecast.

Inspect or verify the journal at any time:

```powershell
.\run_paper.ps1 status
.\run_paper.ps1 verify
```

To install or repair the Windows scheduled task for this journal, run:

```powershell
.\install_paper_schedule.ps1
Get-ScheduledTask -TaskName 'XSMB-Paper-90Day-Trial'
```

The task runs every day at **17:00 and 19:30 UTC+7** until the trial end date. The computer must be awake and the same Windows account must be logged in. The schedule requires a Windows timezone set to UTC+07:00 without daylight-saving time. To pause or resume it:

```powershell
Disable-ScheduledTask -TaskName 'XSMB-Paper-90Day-Trial'
Enable-ScheduledTask -TaskName 'XSMB-Paper-90Day-Trial'
```

The local `run_paper.ps1` wrapper selects the archived frozen runtime for the existing 2026-10-30 journal. A **new, separate journal** may use the current Python entry point and its own newly frozen protocol:

```powershell
py -m scripts.operations.paper_trade init --directory work/new_paper_trial
py -m scripts.operations.paper_trade run --directory work/new_paper_trial
py -m scripts.operations.paper_trade status --directory work/new_paper_trial
py -m scripts.operations.paper_trade verify --directory work/new_paper_trial
```

### Research and historical backtests

These are on-demand, potentially lengthy experiments, not daily commands. Choose a new output directory to avoid replacing an earlier run.

```powershell
# Full research workflow
py -m scripts.research.research --output work/reports/research_run_01

# Period-based backtest over a chosen historical date range
py -m scripts.backtests.backtest_periods --start 2026-01-01 --end 2026-10-29 --period-days 90 --workers 2 --output work/reports/backtest_run_01

# Daily-refit regularized-model backtest
py -m scripts.backtests.backtest_regularized --year 2025 --end 2025-12-31 --top-k 10 --workers 2 --output work/reports/regularized_run_01

# Train and compare ordered-prize models; choose the forecast date explicitly
py -m scripts.operations.train_prize_model --forecast-date 2026-11-02 --top-k 5 --output work/reports/prize_model_run_01

# Run signal diagnostics against a local CSV source
py -m scripts.operations.diagnose_signal --source data/processed/xsmb_prizes_2026-10-30.csv --output work/reports/signal_diagnostics_run_01 --permutations 499

# Test pairwise co-occurrence against a fair independent-draw null
py -m scripts.research.analyze_pair_dependence --source data/processed/xsmb_prizes_2026-10-30.csv --output work/reports/pair_dependence_research_run_01

# Research Top-3 predictions over three-digit endings (000-999)
py -m scripts.research.research_top3_3digit --source reports/prize_model_2026-10-30/source_snapshot.csv --output work/reports/top3_3digit_research_run_01

# Restrict evaluation to the May-July 2026 draw dates
py -m scripts.research.research_top3_3digit --source reports/prize_model_2026-10-30/source_snapshot.csv --start-date 2026-05-01 --end-date 2026-07-31 --output work/reports/top3_3digit_research_2026_may_july

# Evaluate August-October 2026 and apply the 23-to-900 per-occurrence payout
py -m scripts.research.research_top3_3digit --source reports\prize_model_2026-10-30\source_snapshot.csv --start-date 2026-08-01 --end-date 2026-10-31 --output work\reports\top3_3digit_research_2026_aug_oct

# Historical two-digit-target research (not the three-digit experiment)
py -m scripts.research.research_top3_excluding_prize4 --source reports/prize_model_2026-10-30/source_snapshot.csv --output work/reports/top3_excluding_prize4_research_run_01
```

`analyze_pair_dependence.py` tests all 4,950 number pairs on a fixed 2005–2022 discovery and 2023+ replication split. It uses exact binomial tests with Holm correction separately in each period. Its findings are retrospective diagnostics, not proof of a forecast edge; the command does not change production defaults.

`research_top3_3digit.py` evaluates Top-3 predictions among 1,000 three-digit endings (000–999). It uses the last three digits of each prize result except the four two-digit Giải bảy results. Giải tư and Giải sáu results remain eligible, including leading-zero three-digit endings such as 007. Thus there are 23 eligible outcomes per draw, with no artificial 0xx conversions from two-digit results. It compares LightGBM Poisson, binary-presence, and recent-frequency rankings with chronological quarterly refits. It reports hit rates, repeats, miss streaks, and uncertainty. Profit is computed using the configured per-selection payout assumption. This is separate from the earlier two-digit-target experiment in `research_top3_excluding_prize4.py`; the latter does not answer a three-digit prediction request. Earlier three-digit reports with a different target definition are retained for audit and superseded by reruns using this corrected target definition.

Both experiments are isolated from the default forecast command and refuse to overwrite an existing report directory.

`audit_experiment.py` is a fixed, retrospective audit that reads a particular existing snapshot under `reports/` and writes to its preset audit directory. Run it only when intentionally reproducing that audit:

```powershell
py -m scripts.operations.audit_experiment
```

### Tests

Run the full unittest suite after code changes:

```powershell
py -m unittest discover -s tests -v
```

## Data handling

The project expects daily CSV data with either:
- a complete 00..99 frequency schema, or
- raw prize-value columns that are parsed into the last two digits of each prize result

The data loader checks for:
- valid dates
- duplicate dates
- missing or malformed rows
- daily total counts of exactly 27 result entries
- consistent 100-number representation

Missing calendar dates are preserved as gaps instead of being imputed.

## Output and reporting

Disposable commands generate runs under `work/reports/`. The curated `reports/` directory keeps only reviewed outputs, organized by purpose:

- `reports/current/` for the current model comparisons
- `reports/research/` for selected long-lived experiments
- `reports/audits/` for integrity and reproducibility checks
- `reports/paper_trial/` and the retained prize-model snapshot for operational state

See `reports/README.md` for the report index. Generated outputs can include:
- metrics summaries
- daily evaluation files
- forecast snapshots
- comparative ranking outputs
- paper-trial or audit-style experiment notes

The companion research and paper-trading documents explain how results should be interpreted and how trials are structured over time.

## Important notes

- This project is research-focused and experimental.
- Results are not guarantees of future performance.
- Forecast probabilities are model estimates and may require calibration before being treated as trading odds.
- The project is intentionally designed around historical validation and transparent methodology, not black-box automation.
- The code is organized to preserve causal timing rules: features are built using only information available up to the forecast date.

## Research docs

For deeper context, read:
- `RESEARCH.md`
- `PAPER_TRADING.md`

These documents explain the study protocol, validation assumptions, payout logic, and the rules for how experiments and paper-trading simulations are conducted.

## Disclaimer

This repository is for analytical and academic use. It does not provide financial advice, guarantee returns, or automate real-world betting or market transactions.
