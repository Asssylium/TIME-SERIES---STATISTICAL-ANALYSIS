---
description: Chronological validation rules for XSMB forecast and ROI research
applyTo: 'scripts/research/**,scripts/backtests/**'
---

For an ROI-oriented lottery comparison, compute gross returns from paid prize occurrences (including repeated endings), not just hit days. State stake, gross payout, dates, and break-even yield. Choose any model or threshold only on a development period, then evaluate it unchanged on later dates with the same daily coverage as its baseline. Label later dates already inspected in other experiments as a reuse check, not a pristine holdout; do not promote a post-hoc winner as a validated improvement. Example: if a 7-day recency rule wins on 2020–2023 but a digit rule wins on 2024–2026, report the recency rule's later ROI as the selected test; the digit rule is exploratory until prospectively tested.
