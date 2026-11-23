"""Guards for the causal rolling-score research protocol."""

import numpy as np

from scripts.research.test_independent_roi_signals import rolling_sum, roi, score_candidates


def test_rolling_windows_exclude_target_draw() -> None:
    dates = np.array(["2026-11-19", "2026-11-20", "2026-11-21"], dtype="datetime64[ns]")
    history = np.zeros((3, 100), dtype=np.int64)
    history[0, 3] = 27
    history[1, 4] = 27
    history[2, 5] = 27
    prefix = np.concatenate([np.zeros((1, 100), dtype=np.int64), history.cumsum(axis=0)])
    day = np.datetime64("2026-11-21")
    assert rolling_sum(prefix, dates, day, 7)[5] == 0
    scores = score_candidates(history, dates, prefix, day)
    assert scores["recency7"][5] == 0
    assert scores["frequency365"][5] == 0


def test_roi_counts_repeated_prizes() -> None:
    assert roi(3, 3) == 99_000 * 3 / (27_000 * 3 * 3) - 1
