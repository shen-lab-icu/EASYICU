from collections.abc import Sequence

import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer

from easyicu.scores.urine_output import collection_intervals, collection_windows, _collection_window_max
from easyicu.utils.thresholds import gt


class _FrozenCollectionIndexer(BaseIndexer):

    def get_window_bounds(self, num_values=0, min_periods=None, center=None, closed=None, step=None):
        return (self.index_array, np.arange(1, num_values + 1, dtype=np.int64))

def _frozen_interval_availability(source_times):
    times = np.asarray(source_times, dtype=float)
    return np.fmax(times, np.r_[times[:1], times[:-1]])

def _frozen_window_availability(source_times, left, valid):
    values = np.where(valid, _frozen_interval_availability(source_times), np.nan)
    return pd.Series(values).rolling(_FrozenCollectionIndexer(index_array=left.astype(np.int64)), min_periods=1).max().to_numpy()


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
        available = np.where(gt(covered, 0.0), _frozen_window_availability(available_times, left, valid), np.nan)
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


def test_collection_windows_additional_oracle_edges():
    examples = [
        (np.array([1.0, 2.0]), (), {}),
        (np.array([1.0, 2.0]), (0.0,), {}),
        (np.array([-np.inf, 1.0, np.inf]), (1.0,), {}),
        (np.array([1.0, 2.0]), (1.0,), {"source_times": None}),
        (np.array([1.0, 2.0]), (1.0,), {"source_times": [None, 2.0]}),
        (np.array([1.0, 3.0, 2.0]), (10.0,), {}),
    ]
    for ends, windows, options in examples:
        amounts = np.ones(len(ends))
        expected = _original_collection_windows(ends, amounts, windows, **options)
        actual = collection_windows(ends, amounts, windows, **options)
        pd.testing.assert_frame_equal(_window_frame(actual), _window_frame(expected), check_exact=True)


def test_collection_window_max_empty_and_int32_backward_bounds():
    empty = np.array([], dtype=float)
    bounds = np.array([], dtype=np.int32)
    result = _collection_window_max(empty, bounds, bounds, bounds)
    assert result.size == 0
    assert result is not empty

    values = np.array([1.0, 3.0, 2.0])
    left = np.array([0, 1, 0], dtype=np.int32)
    right = np.array([1, 2, 3], dtype=np.int32)
    latest = np.array([0, 1, 2], dtype=np.int32)
    np.testing.assert_array_equal(
        _collection_window_max(values, left, right, latest), [1.0, 3.0, 3.0]
    )
