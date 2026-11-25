from collections.abc import Sequence

import numpy as np
import pandas as pd

from easyicu.scores.urine_output import (
    collection_intervals,
    collection_windows,
    window_availability,
)
from easyicu.utils.thresholds import gt


def _original_collection_windows(
    ends: np.ndarray,
    amounts: np.ndarray,
    windows: Sequence[int],
    *,
    source_is_rate: bool = False,
    first_hours: float = 1.,
    max_gap: float = 12.,
    source_times: np.ndarray | None = None,
    record_gaps: np.ndarray | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    ends = np.asarray(ends, dtype=float)
    if not len(ends):
        return {w: (ends.copy(), ends.copy(), ends.copy()) for w in windows}
    starts, lengths, rates, valid, segment = collection_intervals(
        ends, amounts, source_is_rate=source_is_rate, first_hours=first_hours,
        max_gap=max_gap, source_times=source_times, record_gaps=record_gaps,
    )
    available_times = ends if source_times is None else np.asarray(source_times, dtype=float)
    covered_lengths = np.where(valid, lengths, 0.)
    cumulative_h = np.r_[0., np.cumsum(covered_lengths)]
    cumulative_v = np.r_[0., np.cumsum(rates * covered_lengths)]
    right = np.arange(len(ends))
    result = {}
    for window in windows:
        left_edge = ends - window
        left = np.searchsorted(ends, left_edge, side="right")
        left = np.maximum(np.minimum(left, right), segment)
        trimmed = np.minimum(np.maximum(left_edge - starts[left], 0.), lengths[left])
        trimmed = np.where(valid[left], trimmed, 0.)
        covered = np.maximum(cumulative_h[right + 1] - cumulative_h[left] - trimmed, 0.)
        volume = np.maximum(cumulative_v[right + 1] - cumulative_v[left] - rates[left] * trimmed, 0.)
        available = np.where(gt(covered, 0.0), window_availability(available_times, left, valid), np.nan)
        result[window] = (volume, covered, available)
    return result



def _window_frame(result):
    columns = {}
    for window, (volume, coverage, availability) in result.items():
        columns[window, "volume"] = volume
        columns[window, "coverage"] = coverage
        columns[window, "availability"] = availability
        columns[window, "availability_sign"] = np.signbit(availability)
    return pd.DataFrame(columns)


def test_collection_windows_matches_original_oracle():
    windows = (1.0, 2.0, 6.0, 12.0, 24.0)
    cases = [
        (np.array([]), np.array([]), {}),
        (np.array([1.0]), np.array([np.nan]), {"source_times": [np.nan]}),
        (np.arange(1.0, 5.0), np.ones(4), {"source_times": [9.0, 2.0, 3.0, 4.0]}),
        (np.arange(1.0, 5.0), np.ones(4), {"source_times": [0.0, -0.0, -0.0, 0.0]}),
        (
            np.arange(1.0, 7.0),
            np.ones(6),
            {"source_times": [2.0, 0.0, -0.0, -0.0, np.inf, -np.inf]},
        ),
    ]
    for seed in (7, 19, 43):
        rng = np.random.default_rng(seed)
        for stay in range(80):
            size = rng.integers(1, 100)
            ends = np.cumsum(rng.choice([0, 0.25, 1, 2, 4, 12, 16], size=size))
            amounts = rng.choice([0, 0.1, 2.5, 25, -1, np.nan, np.inf], size=size)
            receipts = ends + rng.choice([0, 0, 1, 3, np.nan, np.inf, -np.inf], size=size)
            gaps = rng.choice([0, 1, 12, 12.0001, 16, np.nan], size=size)
            if stay % 4 == 0:
                order = rng.permutation(size)
                ends, amounts, receipts, gaps = (a[order] for a in (ends, amounts, receipts, gaps))
            if stay % 7 == 0:
                ends[-1] = np.nan
            kwargs = {
                "source_is_rate": stay % 2 == 0,
                "first_hours": (0.25, 1.0, 2.0)[stay % 3],
                "record_gaps": gaps if stay % 3 else None,
                "source_times": (None, ends.copy(), receipts)[stay % 3],
            }
            cases.append((ends, amounts, kwargs))

    for unit in ("s", "ms", "us", "ns"):
        offsets = pd.to_timedelta([0, 1, 1, 2, 6, 12], unit="h").as_unit(unit)
        dates = pd.Timestamp("2024-03-10 00:00", tz="America/New_York") + offsets
        for axis in (offsets, dates):
            elapsed = (axis - axis[0]) / pd.Timedelta(hours=1)
            cases.append((np.asarray(elapsed), np.ones(len(axis)), {}))

    for ends, amounts, kwargs in cases:
        expected = _original_collection_windows(ends, amounts, windows, **kwargs)
        actual = collection_windows(ends, amounts, windows, **kwargs)
        pd.testing.assert_frame_equal(_window_frame(actual), _window_frame(expected), check_exact=True)
