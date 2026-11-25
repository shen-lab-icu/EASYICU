import inspect
from functools import partial

import numpy as np
import pandas as pd
import pytest

from easyicu.scores import urine_output
from easyicu.scores.urine_output import _cached_signature, _CollectionIndexer, window_availability


def _example(first, second=1, *, flag=False):
    return first, second, flag


class _Methods:
    __hash__ = None

    def method(self, arg, /, *, flag=False):
        return arg, flag

    @classmethod
    def class_method(cls, *, flag=False):
        return flag


class _UnhashableCallable:
    __hash__ = None

    def __call__(self, arg, /):
        return arg


@pytest.mark.parametrize("target", [
    _example,
    _Methods().method,
    _Methods.class_method,
    partial(_example, 1),
    lambda arg, /, *, flag=False: arg,
    len,
    _UnhashableCallable(),
])
def test_signature_matches_inspect(target):
    assert _cached_signature(target) == inspect.signature(target)


@pytest.mark.parametrize("target", [dict, object()])
def test_signature_exception_matches_inspect(target):
    with pytest.raises((ValueError, TypeError)) as expected:
        inspect.signature(target)
    with pytest.raises(type(expected.value)):
        _cached_signature(target)


def test_distinct_temporary_callables_have_distinct_signatures():
    for default in range(8):
        def target(arg=default):
            return arg

        assert _cached_signature(target) == inspect.signature(target)
        del target


def test_repeated_function_is_inspected_once(monkeypatch):
    signature = inspect.signature
    seen = []

    def target(value, /):
        return value

    def count(obj):
        if obj is target:
            seen.append(obj)
        return signature(obj)

    monkeypatch.setattr(urine_output.inspect, "signature", count)
    expected = signature(target)
    for _ in range(20):
        assert _cached_signature(target) == expected
    assert len(seen) == 1


def test_rolling_uses_the_validated_indexer():
    times = np.array([1.0, 3.0, np.nan, 2.0])
    left = np.array([0, 0, 1, 2])
    valid = np.array([True, False, True, True])
    values = np.where(valid, urine_output.interval_availability(times), np.nan)
    indexer = _CollectionIndexer(index_array=left)
    expected = pd.Series(values).rolling(indexer, min_periods=1).max().to_numpy()
    assert np.array_equal(window_availability(times, left, valid), expected, equal_nan=True)


def test_window_availability_reuses_signature_cache(monkeypatch):
    import inspect

    import numpy as np

    from easyicu.scores import urine_output

    urine_output._function_signature.cache_clear()
    signature = inspect.signature
    calls = []

    def count_signature(obj, *args, **kwargs):
        calls.append(obj)
        return signature(obj, *args, **kwargs)

    monkeypatch.setattr(inspect, "signature", count_signature)
    source_times = np.array([1.0, 2.0, 3.0])
    left = np.array([0, 0, 1])
    valid = np.array([True, True, True])
    for _ in range(10):
        urine_output.window_availability(source_times, left, valid)

    assert 0 < len(calls) <= 2


def test_window_availability_rejects_mismatched_indexer_signature(monkeypatch):
    import numpy as np
    import pytest

    from easyicu.scores import urine_output

    def wrong_bounds(self, num_values, min_periods, center, closed, step, extra=None):
        return np.zeros(num_values, dtype=int), np.arange(1, num_values + 1)

    monkeypatch.setattr(urine_output._CollectionIndexer, "get_window_bounds", wrong_bounds)
    with pytest.raises(ValueError):
        urine_output.window_availability(
            np.array([1.0, 2.0]), np.array([0, 0]), np.array([True, True])
        )
