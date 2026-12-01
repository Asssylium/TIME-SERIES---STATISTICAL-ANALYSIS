# Fixed frequency 90d: marginal-rank gate

## Frozen decision rule

The 90-calendar-day occurrence-frequency ranking is fixed. For each target, use only earlier draws and break score ties by ascending ending. At each January 1, the preceding two calendar years of out-of-sample daily rank outcomes determine which ranks 1–10 to buy. Rank sets may have gaps: rank 7 can be bought while rank 4 is skipped. Each annual set stays fixed through that entire test year; no target-year outcome enters its choice. At least 500 prior common dates are required, otherwise the rule buys no picks.

For each rank, circular moving blocks of 14 observed draw dates are resampled 4,000 times, preserving all ten rank outcomes together. The one-sided lower quantile is 0.05/10 per rank (Bonferroni across ten decisions). Buy a rank only if its lower bound strictly exceeds 27,000/99,000 = 0.272727 paid occurrences per draw. If none qualify, the rule makes no forecast. These settings were frozen in `scripts/research/frequency90_marginal_rank_config.json` before evaluation.

The assumed stake is 27,000 VND per chosen ending per draw; every matching prize occurrence pays 99,000 VND gross, including repeats, with no separate stake refund. These are repository assumptions, not externally verified payout terms. Every cash flow is reconciled with `src.diagnostics.evaluate_payouts(..., payout_mode='per_occurrence')`.

Source SHA-256: `24b847a8b4f3db5acecbc9f93c8b6478b617460401b4000cf842f5dc7e46f9cc`. Config SHA-256: `2cf6501ebba5a5555ba58c550371c65bc0a2903cc48858324bba6416e9f563c7`. Common test dates: 1,745, 2022–November 5, 2026. Fixed Top-3 and the rank gate have identical eligible dates.

## Annual rank decisions

| Year | Prior draws | Ranks bought | Gate coverage | Gate paid occurrences | Gate net VND | Gate ROI | Gate drawdown VND | Top-3 net VND | Top-3 ROI | Top-3 drawdown VND |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 698 | none | 0/360 | 0 | +0 | undefined (no stake) | 0 | +1,629,000 | +5.59% | 990,000 |
| 2023 | 720 | none | 0/360 | 0 | +0 | undefined (no stake) | 0 | +2,025,000 | +6.94% | 1,656,000 |
| 2024 | 720 | none | 0/361 | 0 | +0 | undefined (no stake) | 0 | +1,152,000 | +3.94% | 1,044,000 |
| 2025 | 721 | none | 0/360 | 0 | +0 | undefined (no stake) | 0 | -1,737,000 | -5.96% | 3,159,000 |
| 2026 | 721 | none | 0/304 | 0 | +0 | undefined (no stake) | 0 | +4,383,000 | +17.80% | 1,296,000 |

## Overall

| Rule | Coverage | Picks | Paid occurrences | Net VND | ROI | Max drawdown VND |
|---|---:|---:|---:|---:|---:|---:|
| fixed_top3 | 1745/1745 | 5,235 | 1,503 | +7,452,000 | +5.27% | 4,050,000 |
| marginal_rank_gate | 0/1745 | 0 | 0 | +0 | undefined (no stake) | 0 |

## Prior-data evidence by rank

Each row below describes the estimate available at the *start* of the named test year. The threshold is 0.272727 paid occurrences per draw. The lower bound, rather than the mean, controls purchase.

| Test year | Rank | Prior mean | Adjusted lower bound | Bought? |
|---|---:|---:|---:|---|
| 2022 | 1 | 0.251 | 0.201 | no |
| 2022 | 2 | 0.284 | 0.238 | no |
| 2022 | 3 | 0.305 | 0.254 | no |
| 2022 | 4 | 0.277 | 0.231 | no |
| 2022 | 5 | 0.246 | 0.201 | no |
| 2022 | 6 | 0.249 | 0.203 | no |
| 2022 | 7 | 0.264 | 0.221 | no |
| 2022 | 8 | 0.262 | 0.219 | no |
| 2022 | 9 | 0.304 | 0.254 | no |
| 2022 | 10 | 0.282 | 0.231 | no |
| 2023 | 1 | 0.268 | 0.217 | no |
| 2023 | 2 | 0.289 | 0.242 | no |
| 2023 | 3 | 0.297 | 0.243 | no |
| 2023 | 4 | 0.276 | 0.232 | no |
| 2023 | 5 | 0.253 | 0.210 | no |
| 2023 | 6 | 0.246 | 0.200 | no |
| 2023 | 7 | 0.287 | 0.237 | no |
| 2023 | 8 | 0.261 | 0.221 | no |
| 2023 | 9 | 0.278 | 0.232 | no |
| 2023 | 10 | 0.287 | 0.237 | no |
| 2024 | 1 | 0.292 | 0.236 | no |
| 2024 | 2 | 0.272 | 0.226 | no |
| 2024 | 3 | 0.306 | 0.249 | no |
| 2024 | 4 | 0.249 | 0.204 | no |
| 2024 | 5 | 0.265 | 0.217 | no |
| 2024 | 6 | 0.243 | 0.199 | no |
| 2024 | 7 | 0.286 | 0.233 | no |
| 2024 | 8 | 0.261 | 0.219 | no |
| 2024 | 9 | 0.278 | 0.232 | no |
| 2024 | 10 | 0.293 | 0.244 | no |
| 2025 | 1 | 0.276 | 0.232 | no |
| 2025 | 2 | 0.276 | 0.227 | no |
| 2025 | 3 | 0.311 | 0.258 | no |
| 2025 | 4 | 0.244 | 0.201 | no |
| 2025 | 5 | 0.276 | 0.225 | no |
| 2025 | 6 | 0.291 | 0.240 | no |
| 2025 | 7 | 0.273 | 0.225 | no |
| 2025 | 8 | 0.287 | 0.239 | no |
| 2025 | 9 | 0.288 | 0.240 | no |
| 2025 | 10 | 0.280 | 0.233 | no |
| 2026 | 1 | 0.264 | 0.219 | no |
| 2026 | 2 | 0.264 | 0.215 | no |
| 2026 | 3 | 0.283 | 0.233 | no |
| 2026 | 4 | 0.257 | 0.209 | no |
| 2026 | 5 | 0.280 | 0.230 | no |
| 2026 | 6 | 0.300 | 0.252 | no |
| 2026 | 7 | 0.257 | 0.214 | no |
| 2026 | 8 | 0.307 | 0.259 | no |
| 2026 | 9 | 0.279 | 0.234 | no |
| 2026 | 10 | 0.286 | 0.240 | no |

The rank gate changes historical net profit by -7,452,000 VND versus fixed Top-3; its ROI is undefined (no stake) versus +5.27%. The largest adjusted prior lower bound across all years and ranks was 0.259, below 0.273. For ranks 7–10, 15 of 20 prior means exceeded break-even, but none of their adjusted lower bounds did. Thus the late-rank pattern did not pass this predeclared decision rule. Failure to clear a lower bound is not proof that a rank has negative expected value. Overlapping years have been examined in prior research, so this remains retrospective and needs prospective paper testing before any real-world claim.

## Reproduce

From the repository root in PowerShell:

```powershell
.venv/Scripts/python.exe -m unittest tests.test_frequency90_marginal_rank_walkforward -v
.venv/Scripts/python.exe -m scripts.research.frequency90_marginal_rank_walkforward
```

Outputs: `daily_rank_outcomes.csv`, `annual_selection.csv`, `annual_rank_bounds.csv`, `daily_comparison.csv`, `yearly.csv`, `overall.csv`, and `provenance.json`. No production behavior was changed.
