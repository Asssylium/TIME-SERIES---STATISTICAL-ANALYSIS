# Independent archive check of flagged draws and the 2024 digit imbalance

**Finding, 1 December 2026.** A second public, quarterly SQLite archive agrees with the frozen XSMB snapshot on **all 27 prize values for all 362 observed 2024 draws** and on three additional flagged dates. The 2024 units-digit imbalance therefore is not a discrepancy between these two datasets. The archive does not document its upstream source, so agreement cannot prove independent collection or a physical draw bias. It provides no reason to add another predictive model or change production behavior.

## Sources and scope

The reference is the [frozen snapshot](../../../data/processed/xsmb_prizes_2026-11-29.csv), SHA-256 `6c59d4ec42c1c85718badbeb7e239641602519ee18a47ed08138da1b8163e084`. The comparison source is the separate [API KQXS quarterly archive](https://github.com/itgi8vn/api-kqxs-archives-quarterly), specifically seven V1 SQLite files: 2022 Q1/Q3, 2023 Q1, and all four quarters of 2024. [summary.json](./summary.json) records each exact download URL and SHA-256. Its [README](https://github.com/itgi8vn/api-kqxs-archives-quarterly/blob/main/README.md) describes the SQLite schema and states that source URLs and provenance are absent from the archives.

The [comparison script](../../../scripts/research/verify_xsmb_sqlite_archive.py) checks SQLite integrity, extracts the northern (`MB`) draw rows, restores each prize's fixed width, and compares named positions one by one. The [date-level comparison](./archive_comparison.csv) reports **365 matches, zero mismatches, zero missing archive dates**: 362 observed dates in 2024 and the three earlier flagged dates. This represents 9,855 matching prize positions. The corresponding [dated result pages](https://xskt.com.vn/xsmb/ngay-8-2-2024) from a separate web archive provide additional manual context for the flagged draws, but that site also is not an official record.

## Flagged draws

| Date | Original flag | Independent archive check |
| --- | --- | --- |
| [2022-02-10](https://xskt.com.vn/xsmb/ngay-10-2-2022) | Full value `3767` occurs twice | All 27 positions match; both occurrences are retained. |
| [2022-09-18](https://xskt.com.vn/xsmb/ngay-18-9-2022) | Ten prize values have leading zeroes after width restoration | All 27 positions match; the dated page visibly includes values such as `09941`, `02170`, `0074`, `0880`, `0407`, `0423`, `0222`, `007`, `05`, and `00`. |
| [2023-02-26](https://xskt.com.vn/xsmb/ngay-26-2-2023) | One two-digit ending occurs five times | All 27 positions match; the ending `41` appears in `4141`, `7341`, `7841`, `6441`, and `41`. |
| [2024-02-08](https://xskt.com.vn/xsmb/ngay-8-2-2024) | Full value `7388` occurs twice | All 27 positions match; `7388` appears in G4 and G5. |

These unusual rows are **confirmed as recorded by both archives**. They are plausible outcomes, not demonstrated scraper errors. Without original draw sheets or broadcaster recordings, this check cannot establish that either publisher recorded the physical result correctly.

## 2024 units-digit imbalance

Recounting the second archive's 362 observed draws yields **9,774 prize endings**, with units-digit counts `0:990, 1:934, 2:1086, 3:977, 4:895, 5:969, 6:1037, 7:924, 8:876, 9:1086`. This exactly reproduces the frozen snapshot counts. The expected count under a uniform marginal is 977.4 per digit. The Pearson statistic is **50.31**; the usual independent-prize chi-square reference gives `p = 9.40e-8`. That reference ignores within-draw dependence.

As a descriptive dependence-preserving check, the script applies one random digit rotation to all 27 units digits **within each draw**, independently across draws, in 5,000 replicates. It retains each draw's repeated-digit pattern and gives `p = 0.00020` (no replicate exceeded the observed statistic). The 2024 anomaly was identified after inspecting the same history; this p-value is **not adjusted for the selection of year, digit position, or prior searches**, and the rotation null assumes digit-label exchangeability. The earlier [annual audit](../../../work/reports/factored_eb_benchmark/data_and_skew_audit.md) shows that the pattern did not persist into 2025. A genuine one-year imbalance would still not, by itself, yield a usable next-draw predictor.

## Calendar and procedure caveat

The SQLite archive contains rows for **2024-02-09 through 2024-02-12** with all 27 prizes set to fixed-width zeroes. These dates are absent from the frozen snapshot and were excluded from the 362-draw comparison and digit count. The zeros are archive placeholders and must **not** be interpreted as actual lottery draws or added to model training. The independent archive's draw metadata does not provide a dated explanation for the 2024 imbalance or evidence of a change to the physical draw procedure. No official result-sheet series or equipment-change log was verified here.

## Reproduce and decision

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\research\verify_xsmb_sqlite_archive.py
```

The script downloads the seven quarterly files, saves temporary copies under `work/`, and writes [archive_comparison.csv](./archive_comparison.csv) and [summary.json](./summary.json). The saved hashes allow later runs to detect changed source files. The 2024 test uses seed `20261201`. Since all 2005–2026 data has been previously explored, this audit is a provenance check, **not** a new holdout. The current finding remains **no demonstrated stable predictive signal**. Keep forecasting experimental, avoid presenting picks as reliable, and stop tuning against these years. A stronger source audit would require dated primary draw records and procedure logs.
