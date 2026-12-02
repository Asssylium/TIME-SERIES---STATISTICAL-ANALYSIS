# XSMB nonmonotone score comparison and date-shuffle null

## Frozen protocol

All three forecasts use identical eligible target dates from 2022-01-01 through 2026-11-05, three distinct endings, repeated paid occurrence counts, ascending-ending score ties, and the same payout calculation. The fixed external benchmark is the preceding 90-calendar-day pooled ending count. Lag-1 ranks exact counts from the immediately previous observed draw. The digit-wheel score uses only same-slot tens and units transitions within each of the eight prize tiers: transition target dates in the preceding 365 calendar days, 200 uniform pseudo-transitions per conditioning digit and axis, separate tens and units conditional distributions, and a product score for each of the 27 previous-draw slots. Their expected counts sum to 27. It does not use pooled ending counts. All transition labels precede each forecast target.

The separate null permutes whole 27-prize draws among observed date slots within each calendar year. The implementation shuffles each draw's intact 100-ending count histogram, which is sufficient for these frequency rankings and occurrence payouts and is equivalent to moving all 27 original prize values together. Thus no prizes are reassigned between draws or tiers; annual marginals, multiplicities, and the missing-date pattern remain fixed. Each of 500 shuffled timelines chooses its own best window from 7, 14, 30, 60, 90, 180, and 365 calendar days using Top-3 paid occurrences on the same target dates. This randomization diagnostic accounts for choosing the best of these seven windows; it does not account for the larger history of model search. No null ranking is deployed.

Payout assumption: 27,000 VND stake per ending and 99,000 VND gross per paid occurrence, including repeats, with no separate stake refund. Every arm reconciles with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`. These are repository assumptions, not externally verified betting terms. All settings were written before replay; K, coverage, and production behavior are unchanged.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Reference daily SHA-256: `fee7041dfbf2f2d6f60697b520842a46cd2c3ea1cd8bc5ba2f44cec0947fd61c`. Config SHA-256: `4d741ccd444db305479e897a251f7b369dcdb65b2e041b00a6b3f4b95d590158`. The recomputed 90-day benchmark matches the reference picks and paid occurrences exactly.

## Yearly Top-3 payout

| Year | Rule | Paid occurrences | Net VND | ROI | Max drawdown VND | Changed Top-3 sets |
|---|---|---:|---:|---:|---:|
| 2022 | frequency_90d | 311 | +1,629,000 | +5.59% | 990,000 | 0/360 |
| 2022 | lag1_count | 291 | -351,000 | -1.20% | 1,242,000 | 360/360 |
| 2022 | tier_digit_transition | 289 | -549,000 | -1.88% | 1,737,000 | 360/360 |
| 2023 | frequency_90d | 315 | +2,025,000 | +6.94% | 1,656,000 | 0/360 |
| 2023 | lag1_count | 302 | +738,000 | +2.53% | 1,287,000 | 360/360 |
| 2023 | tier_digit_transition | 302 | +738,000 | +2.53% | 1,782,000 | 360/360 |
| 2024 | frequency_90d | 307 | +1,152,000 | +3.94% | 1,044,000 | 0/361 |
| 2024 | lag1_count | 277 | -1,818,000 | -6.22% | 3,249,000 | 361/361 |
| 2024 | tier_digit_transition | 339 | +4,320,000 | +14.77% | 1,188,000 | 361/361 |
| 2025 | frequency_90d | 277 | -1,737,000 | -5.96% | 3,159,000 | 0/360 |
| 2025 | lag1_count | 277 | -1,737,000 | -5.96% | 2,574,000 | 360/360 |
| 2025 | tier_digit_transition | 268 | -2,628,000 | -9.01% | 3,168,000 | 360/360 |
| 2026 | frequency_90d | 293 | +4,383,000 | +17.80% | 1,296,000 | 0/304 |
| 2026 | lag1_count | 235 | -1,359,000 | -5.52% | 1,503,000 | 304/304 |
| 2026 | tier_digit_transition | 236 | -1,260,000 | -5.12% | 2,061,000 | 304/304 |

## Overall

| Rule | Coverage | Paid occurrences | Net VND | ROI | Max drawdown VND | Changed Top-3 sets |
|---|---:|---:|---:|---:|---:|---:|
| frequency_90d | 1745/1745 | 1503 | +7,452,000 | +5.27% | 4,050,000 | 0/1745 |
| lag1_count | 1745/1745 | 1382 | -4,527,000 | -3.20% | 5,967,000 | 1745/1745 |
| tier_digit_transition | 1745/1745 | 1434 | +621,000 | +0.44% | 4,788,000 | 1745/1745 |

## Paired differences from 90-day frequency

Descriptive 95% circular 14-observed-draw block intervals use same-date paid-occurrence differences. They do not correct for earlier model searches.

| Rule | Paid occurrence delta | Net VND delta | Mean delta/draw | 95% block interval |
|---|---:|---:|---:|---:|
| lag1_count | -121 | -11,979,000 | -0.0693 | [-0.1255, -0.0114] |
| tier_digit_transition | -69 | -6,831,000 | -0.0395 | [-0.0986, +0.0183] |

## Prize-tier paid occurrences

The tier counts preserve repeated paid slots. The complete year-by-tier table for all arms is in `paid_by_tier.csv`; the transition score totals are:

| Tier | Slots/draw | Transition paid occurrences | 90-day frequency paid occurrences |
|---|---:|---:|---:|
| special | 1 | 46 | 72 |
| prize1 | 1 | 59 | 55 |
| prize2 | 2 | 111 | 113 |
| prize3 | 6 | 301 | 325 |
| prize4 | 4 | 207 | 211 |
| prize5 | 6 | 331 | 334 |
| prize6 | 3 | 149 | 172 |
| prize7 | 4 | 230 | 221 |

Transition-score paid occurrences by year and tier:

| Year | special | prize1 | prize2 | prize3 | prize4 | prize5 | prize6 | prize7 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 11 | 11 | 27 | 64 | 40 | 67 | 28 | 41 | 289 |
| 2023 | 9 | 14 | 17 | 72 | 45 | 67 | 28 | 50 | 302 |
| 2024 | 12 | 13 | 32 | 73 | 46 | 86 | 29 | 48 | 339 |
| 2025 | 12 | 11 | 18 | 44 | 43 | 58 | 31 | 51 | 268 |
| 2026 | 2 | 10 | 17 | 48 | 33 | 53 | 33 | 40 | 236 |

## Fixed 90-day within-year draw-shuffle null

The observed fixed 90-day Top-3 paid 1503 occurrences. Its 500 shuffled paid-occurrence totals have mean 1428.1 and 95th percentile 1484.0. 4 of 500 shuffles paid at least the observed total, so the add-one tail probability is (4 + 1) / (500 + 1) = 0.00998. This comparison holds the 90-day window fixed within the null and does not correct for having selected that window during earlier research.

## Separate best-of-seven window-selection diagnostic

| Window days | Observed paid occurrences |
|---:|---:|
| 7 | 1457 |
| 14 | 1410 |
| 30 | 1467 |
| 60 | 1443 |
| 90 | 1503 |
| 180 | 1413 |
| 365 | 1433 |

The observed best of these windows was 90 days with 1503 paid occurrences. Across 500 within-year whole-draw shuffles, the best-window null mean was 1466.5, median 1465.0, 95th percentile 1508.0, and maximum 1533. 41 shuffles reached or exceeded the observed best, giving an add-one tail probability of 0.0838. This selection diagnostic is conditional on exchangeability of draw order within years; it does not account for the larger history of model search or establish future profit.

## Decision

Neither alternative score exceeded fixed 90-day frequency on realized Top-3 payout. Keep the current 90-day Top-3 rule and lower-number tie-break.

The fixed-window shuffle tail probability is 0.00998, while the best-of-seven selection diagnostic is 0.08383. The fixed-window result is unusual under the within-year shuffle, but the window-selection comparison is less distinctive and neither diagnostic validates a prospective edge. No additional pooled-count estimator is proposed.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_xsmb_nonmonotone_scores -v
.venv/Scripts/python.exe -m scripts.research.xsmb_nonmonotone_scores
```

Outputs: `daily.csv`, `yearly.csv`, `overall.csv`, `paired.csv`, `changed_top3.csv`, `paid_by_tier.csv`, `null_permutations.csv`, `null_summary.json`, and `provenance.json`. No production behavior changed.
