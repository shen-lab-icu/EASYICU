"""Synthetic coverage for Arrow stay pruning and native export order."""

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from easyicu.api.extraction import _canonicalise_native_export_row_order, _order_stream_patient_ids
from easyicu.datasource import FilterOp, FilterSpec, ICUDataSource


@pytest.mark.parametrize("filtered", [False, True])
def test_read_parquet_dataset_matches_direct_read(stay_file, filtered):
    expected = pd.read_parquet(stay_file)
    spec = None
    if filtered:
        selected = expected["stay_id"].iloc[::2].tolist()
        spec = FilterSpec("stay_id", FilterOp.IN, selected)
        expected = expected.loc[expected["stay_id"].isin(selected)].reset_index(drop=True)

    source = ICUDataSource.__new__(ICUDataSource)
    actual = source._read_parquet_dataset(stay_file.parent, filter_spec=spec)

    assert actual is not None
    pd.testing.assert_frame_equal(actual, expected)


@pytest.fixture
def stay_file(tmp_path):
    path = tmp_path / "events.parquet"
    table = pa.table(
        {
            "stay_id": pa.array(range(48 * 32), type=pa.int32()),
            "value": pa.array(range(48 * 32), type=pa.float32()),
        }
    )
    pq.write_table(table, path, row_group_size=4 * 32)
    return path


def _filter(dataset, values):
    return ICUDataSource._build_dataset_filter(FilterSpec("stay_id", FilterOp.IN, values), dataset.schema)


def _row_groups(dataset, predicate):
    return sum(
        len(part.row_groups)
        for fragment in dataset.get_fragments()
        for part in fragment.split_by_row_group(filter=predicate, schema=dataset.schema)
    )


def test_bounded_filter_preserves_rows_order_and_dtypes(stay_file):
    dataset = ds.dataset(stay_file)
    values = [14, 10, 12]
    before = dataset.to_table(filter=ds.field("stay_id").isin(values)).to_pandas()
    after = dataset.to_table(filter=_filter(dataset, values)).to_pandas()
    pd.testing.assert_frame_equal(before, after)


def test_contiguous_batches_prune_row_groups(stay_file):
    dataset = ds.dataset(stay_file)
    shuffled = [stay for offset in range(3) for stay in range(offset, 48 * 32, 3)]
    size = 16 * 32
    ordered, count, _ = _order_stream_patient_ids(shuffled, size, "eicu")
    assert count == 3
    for start in range(0, len(ordered), size):
        band = ordered[start : start + size]
        before = _row_groups(dataset, ds.field("stay_id").isin(band))
        after = _row_groups(dataset, _filter(dataset, band))
        assert after == 4 < before


@pytest.mark.parametrize(
    ("keys", "values"),
    [
        (["a", "b", "c"], ["a", "c"]),
        ([True, False, True], [1]),
        ([1, None, 2], [1, None]),
        ([1.0, float("nan"), 2.0], [1.0, float("nan")]),
    ],
)
def test_nonnumeric_or_missing_membership_stays_unbounded(keys, values):
    dataset = ds.dataset(pa.table({"stay_id": keys}))
    base = ds.field("stay_id").isin(values)
    candidate = _filter(dataset, values)
    assert str(candidate) == str(base)


def test_sorted_batches_preserve_canonical_publication(tmp_path):
    shuffled = [4, 1, 5, 2, 6, 3]
    ordered, count, _ = _order_stream_patient_ids(shuffled, 2, "eicu")
    assert count == 3
    assert ordered == sorted(shuffled)

    def publish(ids, name):
        path = tmp_path / name
        rows = pa.table(
            {
                "stay_id": [i for start in range(0, len(ids), 2) for i in sorted(ids[start : start + 2]) for _ in range(2)],
                "charttime": pd.to_timedelta([3, 1] * len(ids), unit="h"),
                "score": [1, 0] * len(ids),
            }
        )
        pq.write_table(rows, path, row_group_size=4)
        _canonicalise_native_export_row_order(path, module="sofa2_score")
        return path

    old = publish(shuffled, "old.parquet")
    new = publish(ordered, "new.parquet")
    pd.testing.assert_frame_equal(pq.read_table(old).to_pandas(), pq.read_table(new).to_pandas())
    assert old.read_bytes() == new.read_bytes()
