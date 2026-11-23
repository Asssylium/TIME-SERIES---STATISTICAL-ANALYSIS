"""Causal ordered-prize features for province-level XSMN and XSMT draws.

The published regional feeds contain one row per ``(region, province, date)``
draw and 18 ordered prize results.  Unlike XSMB, a province normally draws
weekly rather than every calendar day.  Feature rows are therefore indexed by
the *next observed province draw date*.  Every feature in such a row is built
strictly from the immediately preceding draw and its earlier history.
"""

from __future__ import annotations

from io import BytesIO
import re
from typing import Final
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .count_features import COUNT_TARGET
from .data_loader import MATRIX_WIDTH, NUMBER_COLUMNS


REGIONAL_DRAW_COUNT: Final = 18
REGIONAL_SOURCE_URLS: Final = {
    "xsmn": (
        "https://raw.githubusercontent.com/Asssylium/"
        "vietnam-lottery-xsmn-analysis/refs/heads/main/data/xsmn.csv"
    ),
    "xsmt": (
        "https://raw.githubusercontent.com/Asssylium/"
        "vietnam-lottery-xsmn-analysis/refs/heads/main/data/xsmt.csv"
    ),
}
REGIONAL_METADATA_COLUMNS: Final = ("region", "province", "province_slug", "date")
REGIONAL_PRIZE_WIDTHS: Final = {
    "special": 6,
    "prize1": 5,
    "prize2": 5,
    "prize3_1": 5,
    "prize3_2": 5,
    **{f"prize4_{index}": 5 for index in range(1, 8)},
    "prize5": 4,
    "prize6_1": 4,
    "prize6_2": 4,
    "prize6_3": 4,
    "prize7": 3,
    "prize8": 2,
}
REGIONAL_PRIZE_COLUMNS: Final = tuple(REGIONAL_PRIZE_WIDTHS)
REGIONAL_SLOT_FEATURES: Final = (
    "tail",
    "match",
    "tens_match",
    "units_match",
    "prefix_digit_hits",
    "previous_draw_match",
    "rate_30d",
)
REGIONAL_EXTRA_FEATURES: Final = (
    "candidate_tens",
    "candidate_units",
    *(
        f"slot_{position:02d}_{suffix}"
        for position in range(1, REGIONAL_DRAW_COUNT + 1)
        for suffix in REGIONAL_SLOT_FEATURES
    ),
)
BASE_WINDOWS: Final = (7, 14, 30, 60)
_XSMT_FIVE_DIGIT_SPECIAL_END: Final = pd.Timestamp("2017-03-31")


def read_regional_prize_source(
    region: str, *, url: str | None = None, timeout: float = 60.0,
) -> pd.DataFrame:
    """Download and validate one combined regional ordered-prize CSV."""
    if region not in REGIONAL_SOURCE_URLS:
        raise ValueError("region must be 'xsmn' or 'xsmt'.")
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive.")
    with urlopen(url or REGIONAL_SOURCE_URLS[region], timeout=timeout) as response:
        payload = BytesIO(response.read())
    try:
        raw = pd.read_csv(
            payload, dtype="string", keep_default_na=False, encoding="utf-8-sig"
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"Invalid {region.upper()} ordered-prize CSV: {exc}") from exc
    return normalize_regional_prize_source(raw, region=region)


def normalize_regional_prize_source(raw: pd.DataFrame, *, region: str) -> pd.DataFrame:
    """Return a canonical combined regional frame with prize strings intact.

    The date column becomes timezone-naive ``datetime64`` while prize values
    remain strings so leading zeros and the historical five-digit XSMT special
    prize are preserved.  Composite keys must be unique; duplicate calendar
    dates across different provinces are expected.
    """
    if region not in REGIONAL_SOURCE_URLS:
        raise ValueError("region must be 'xsmn' or 'xsmt'.")
    if not isinstance(raw, pd.DataFrame) or raw.empty or not raw.columns.is_unique:
        raise ValueError("Expected a nonempty regional prize table with unique columns.")
    frame = raw.copy(deep=True)
    frame.columns = [str(column).lstrip("\ufeff").strip() for column in frame.columns]
    expected = {*REGIONAL_METADATA_COLUMNS, *REGIONAL_PRIZE_COLUMNS}
    actual = set(frame.columns)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Invalid regional prize schema; missing={missing}, unexpected={extra}.")
    frame = frame.loc[:, [*REGIONAL_METADATA_COLUMNS, *REGIONAL_PRIZE_COLUMNS]]
    for column in ("region", "province", "province_slug", "date", *REGIONAL_PRIZE_COLUMNS):
        frame[column] = frame[column].astype("string").str.strip()
    if not frame["region"].eq(region).all():
        raise ValueError(f"Regional source contains rows outside {region!r}.")
    if frame["province"].eq("").any():
        raise ValueError("Province names must be nonempty.")
    if not frame["province_slug"].str.fullmatch(
        r"[a-z0-9]+(?:-[a-z0-9]+)*"
    ).fillna(False).all():
        raise ValueError("Province slugs must be stable lowercase ASCII slugs.")
    date_text = frame["date"]
    valid_date_text = date_text.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").fillna(False)
    parsed_dates = pd.to_datetime(date_text, format="%Y-%m-%d", errors="coerce")
    if not valid_date_text.all() or parsed_dates.isna().any():
        raise ValueError("Regional dates must be valid YYYY-MM-DD values.")
    frame["date"] = parsed_dates
    if frame.duplicated(["region", "province_slug", "date"]).any():
        raise ValueError("Duplicate regional composite key (region, province_slug, date).")

    for column, default_width in REGIONAL_PRIZE_WIDTHS.items():
        widths = np.full(len(frame), default_width, dtype=np.int64)
        if column == "special" and region == "xsmt":
            widths[frame["date"].le(_XSMT_FIVE_DIGIT_SPECIAL_END).to_numpy()] = 5
        values = frame[column]
        digits = values.str.fullmatch(r"[0-9]+").fillna(False).to_numpy()
        lengths = values.str.len().fillna(-1).to_numpy(dtype=np.int64)
        if not np.all(digits & (lengths == widths)):
            row = int(np.flatnonzero(~(digits & (lengths == widths)))[0])
            raise ValueError(
                f"Invalid {column} at {frame.iloc[row]['province']} "
                f"{frame.iloc[row]['date']:%Y-%m-%d}: expected {widths[row]} digits."
            )

    return frame.sort_values(
        ["date", "region", "province", "province_slug"], kind="stable"
    ).reset_index(drop=True)


def province_prizes(source: pd.DataFrame, province_slug: str) -> pd.DataFrame:
    """Select one province as a unique, chronological date-indexed prize table."""
    if not isinstance(province_slug, str) or not re.fullmatch(
        r"[a-z0-9]+(?:-[a-z0-9]+)*", province_slug
    ):
        raise ValueError("province_slug must be a lowercase ASCII slug.")
    rows = source.loc[source["province_slug"].eq(province_slug)].copy()
    if rows.empty:
        raise ValueError(f"Province slug not found in source: {province_slug}")
    if rows["province"].nunique() != 1 or rows["region"].nunique() != 1:
        raise ValueError("A province slug must identify exactly one region and province.")
    rows = rows.sort_values("date", kind="stable")
    dates = pd.DatetimeIndex(rows["date"], name="date")
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Province draw dates must be unique and chronological.")
    prizes = rows.loc[:, list(REGIONAL_PRIZE_COLUMNS)].copy()
    prizes.index = dates
    prizes.attrs.update(
        region=str(rows["region"].iloc[0]),
        province=str(rows["province"].iloc[0]),
        province_slug=province_slug,
    )
    return prizes


def regional_frequency_matrix(prizes: pd.DataFrame) -> pd.DataFrame:
    """Convert 18 ordered prizes into a date-indexed 00..99 count matrix."""
    if tuple(prizes.columns) != REGIONAL_PRIZE_COLUMNS or prizes.empty:
        raise ValueError("Expected a nonempty normalized 18-prize province table.")
    endings = prizes.to_numpy(dtype=str)
    endings = np.asarray(
        [[int(value[-2:]) for value in row] for row in endings], dtype=np.int64
    )
    row_offsets = np.arange(len(prizes), dtype=np.int64)[:, None] * MATRIX_WIDTH
    counts = np.bincount(
        (endings + row_offsets).ravel(), minlength=len(prizes) * MATRIX_WIDTH
    ).reshape(len(prizes), MATRIX_WIDTH)
    if not np.all(counts.sum(axis=1) == REGIONAL_DRAW_COUNT):
        raise AssertionError("Regional frequency rows must total 18.")
    return pd.DataFrame(
        counts.astype(np.uint8), index=prizes.index, columns=NUMBER_COLUMNS
    )


def build_regional_prize_feature_dataset(
    source: pd.DataFrame,
    province_slug: str,
    *,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build target-draw rows using only the preceding province draw history.

    The first level of the returned index is the known *target draw date*.
    Features for target ``T`` use the latest province draw strictly before
    ``T``.  ``target_next_count`` is the exact 18-result frequency vector at
    ``T``.  This target-date convention makes weekly and twice-weekly province
    schedules explicit instead of pretending that every target is tomorrow.
    """
    prizes = province_prizes(source, province_slug)
    if len(prizes) < 2:
        raise ValueError("At least two province draws are required.")
    frequency = regional_frequency_matrix(prizes)
    presence = frequency.gt(0).astype(np.uint8)
    values = frequency.to_numpy(dtype=np.int64)
    binary = presence.to_numpy(dtype=np.int64)
    dates = prizes.index
    day_values = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)
    n_draws = len(dates)
    candidates = np.arange(MATRIX_WIDTH, dtype=np.int64)
    tens, units = candidates // 10, candidates % 10

    gaps = np.full((n_draws, MATRIX_WIDTH), -1, dtype=np.int64)
    last_seen = np.full(MATRIX_WIDTH, -1, dtype=np.int64)
    for row in range(n_draws):
        appeared = binary[row] > 0
        last_seen[appeared] = day_values[row]
        known = last_seen >= 0
        gaps[row, known] = day_values[row] - last_seen[known]

    distinct = binary.sum(axis=1, keepdims=True)
    co_occurrence = np.cumsum(binary * (distinct - 1), axis=0)
    history_draws = np.arange(1, n_draws + 1, dtype=np.int64)
    cumulative = np.empty((n_draws + 1, MATRIX_WIDTH), dtype=np.int64)
    cumulative[0] = 0
    np.cumsum(values, axis=0, dtype=np.int64, out=cumulative[1:])
    rolling: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for window in BASE_WINDOWS:
        starts = np.searchsorted(day_values, day_values - window + 1, side="left")
        sums = cumulative[1:] - cumulative[starts]
        observed = np.arange(n_draws) + 1 - starts
        rolling[window] = (sums, observed)

    origin_rows = np.arange(n_draws - 1)
    target_dates = dates[1:]
    index = pd.MultiIndex.from_product(
        [target_dates, NUMBER_COLUMNS], names=["target_date", "number"]
    )
    columns: dict[str, np.ndarray] = {
        "number_id": np.tile(candidates.astype(np.uint8), len(origin_rows)),
        "frequency_today": values[origin_rows].ravel(),
        "present_today": binary[origin_rows].ravel(),
        "gap_days": gaps[origin_rows].ravel(),
        "seen_before": (gaps[origin_rows] >= 0).astype(np.uint8).ravel(),
        "history_draws": np.repeat(history_draws[origin_rows], MATRIX_WIDTH),
        "co_occurrence_per_draw": (
            co_occurrence[origin_rows] / history_draws[origin_rows, None]
        ).ravel(),
        "gap_observation_complete": (
            gaps[origin_rows] >= 0
        ).astype(np.uint8).ravel(),
    }
    for window, (sums, observed) in rolling.items():
        columns[f"rolling_rate_{window}d"] = (
            sums[origin_rows] / observed[origin_rows, None]
        ).ravel()
        columns[f"observed_draws_{window}d"] = np.repeat(
            observed[origin_rows], MATRIX_WIDTH
        )

    extras: dict[str, np.ndarray] = {
        "candidate_tens": np.tile(tens.astype(np.uint8), len(origin_rows)),
        "candidate_units": np.tile(units.astype(np.uint8), len(origin_rows)),
    }
    for position, column in enumerate(REGIONAL_PRIZE_COLUMNS, 1):
        prefix = f"slot_{position:02d}_"
        full = prizes[column].astype("string")
        endings_all = full.str[-2:].astype(int).to_numpy()
        endings = endings_all[origin_rows]
        extras[prefix + "tail"] = np.repeat(endings.astype(np.uint8), MATRIX_WIDTH)
        extras[prefix + "match"] = (
            endings[:, None] == candidates
        ).astype(np.uint8).ravel()
        extras[prefix + "tens_match"] = (
            endings[:, None] // 10 == tens
        ).astype(np.uint8).ravel()
        extras[prefix + "units_match"] = (
            endings[:, None] % 10 == units
        ).astype(np.uint8).ravel()

        prefix_hits = np.zeros((len(origin_rows), MATRIX_WIDTH), dtype=np.uint8)
        for row, value in enumerate(full.iloc[:-1]):
            for digit_text in str(value)[:-2]:
                digit = int(digit_text)
                prefix_hits[row] += ((digit == tens) | (digit == units)).astype(np.uint8)
        extras[prefix + "prefix_digit_hits"] = prefix_hits.ravel()

        previous = np.full(len(origin_rows), -1, dtype=np.int64)
        if len(origin_rows) > 1:
            previous[1:] = endings_all[: len(origin_rows) - 1]
        previous_match = np.where(
            previous[:, None] < 0, -1, previous[:, None] == candidates
        )
        extras[prefix + "previous_draw_match"] = previous_match.astype(np.int8).ravel()

        indicator = (endings_all[:, None] == candidates).astype(np.int64)
        indicator_cumulative = np.empty(
            (n_draws + 1, MATRIX_WIDTH), dtype=np.int64
        )
        indicator_cumulative[0] = 0
        np.cumsum(indicator, axis=0, out=indicator_cumulative[1:])
        starts = np.searchsorted(day_values, day_values - 29, side="left")
        counts = indicator_cumulative[1:] - indicator_cumulative[starts]
        observed = np.arange(n_draws) + 1 - starts
        extras[prefix + "rate_30d"] = (
            counts[origin_rows] / observed[origin_rows, None]
        ).astype(np.float32).ravel()

    if tuple(extras) != REGIONAL_EXTRA_FEATURES:
        raise AssertionError("Unexpected regional ordered-prize feature order.")
    result = pd.DataFrame({**columns, **extras}, index=index)
    result[COUNT_TARGET] = pd.array(values[1:].ravel(), dtype="UInt8")
    if not result.groupby(level=0)[COUNT_TARGET].sum().eq(REGIONAL_DRAW_COUNT).all():
        raise AssertionError("Every regional target must contain 18 results.")
    if start is not None:
        result = result.loc[
            result.index.get_level_values(0) >= pd.Timestamp(start)
        ]
    if end is not None:
        result = result.loc[result.index.get_level_values(0) <= pd.Timestamp(end)]
    if result.empty:
        raise ValueError("No regional target draws remain in the requested range.")
    result.attrs.update(prizes.attrs)
    return result
