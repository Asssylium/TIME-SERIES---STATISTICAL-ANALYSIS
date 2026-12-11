"""Calendar and cutoff rules for next-draw forecasts."""

from datetime import date, datetime, time, timedelta, timezone

import pandas as pd


DRAW_TIMEZONE = timezone(timedelta(hours=7))
FORECAST_DEADLINE = time(18)
ONE_DAY = pd.Timedelta(days=1)


def validate_prospective_timestamp(target: date, recorded_at: datetime) -> None:
    """Require a timezone-aware timestamp on the target date before 18:00 UTC+7."""
    if recorded_at.utcoffset() is None:
        raise ValueError("Forecast timestamp must include a timezone.")
    local = recorded_at.astimezone(DRAW_TIMEZONE)
    if target != local.date():
        raise ValueError("Only today's target can be recorded; missing forecasts are never backfilled.")
    if local.time() >= FORECAST_DEADLINE:
        raise ValueError("Forecast deadline passed; no backdated forecast permitted.")


def eligible_next_draw_targets(
    targets: pd.DatetimeIndex, observed: pd.DatetimeIndex, *, include_next: bool = False,
):
    """Return a mask requiring the previous draw and, for scoring, the target draw."""
    known_targets = observed
    if include_next and len(observed):
        known_targets = observed.append(pd.DatetimeIndex([observed.max() + ONE_DAY]))
    return targets.isin(known_targets) & (targets - ONE_DAY).isin(observed)
