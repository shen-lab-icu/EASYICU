"""Missing logical outputs retain their declared type in sparse exports."""

import pandas as pd

from easyicu.concept import ConceptResolver


def test_missing_declared_logical_column_round_trips_with_object_producer(tmp_path):
    frame = pd.DataFrame({"clock": [1, 2]})
    merged = ConceptResolver._ensure_requested_concept_columns(
        frame,
        ["synthetic_event"],
        value_dtypes={"synthetic_event": object},
        logical_names={"synthetic_event"},
    )
    assert str(merged["synthetic_event"].dtype) == "boolean"
    target = tmp_path / "sparse.parquet"
    merged.to_parquet(target, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(target), merged)
