"""Protect reviewed output bounds and the metadata of unbounded calculations."""

from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept import ConceptResolver
from easyicu.concept.value_kind import declared_value_kind
from easyicu.config import load_src_cfg
from easyicu.resources import load_dictionary
from easyicu.table import ICUTable


@pytest.mark.parametrize(
    "name,lower,upper",
    [
        ("age", 0, 100),
        ("apache_iv", 0, 286),
        ("apache_iv_pred_hosp_mort", 0, 1),
        ("height", 10, 230),
        ("weight", 1, 500),
    ],
)
@pytest.mark.parametrize(
    "interval", [pd.Timedelta(hours=1), None], ids=["hourly", "native"]
)
def test_registered_bound_on_resolved_id_table(
    monkeypatch, name, lower, upper, interval
):
    source = SimpleNamespace(config=load_src_cfg("eicu"))
    resolver = ConceptResolver(load_dictionary(source_name="eicu"))
    key = "patientunitstayid"
    frame = pd.DataFrame(
        {
            key: range(1, 6),
            name: pd.array(
                [lower - 1, lower, upper, upper + 1, pd.NA], dtype="Float64"
            ),
        }
    )

    def source_result(concept_name, data_source, **kwargs):
        assert concept_name == name
        assert data_source is source
        assert kwargs["interval"] == interval
        return ICUTable(frame.copy(), [key], None, name)

    monkeypatch.setattr(resolver, "_load_single_concept", source_result)
    aggregate = {name: False} if interval is None else {}
    expected = frame.iloc[[1, 2, 4]]
    for _ in range(2):
        result = resolver._ensure_concept_loaded(
            name, source, aggregate, None, False, interval, True, {}
        )
        assert isinstance(result, ICUTable)
        assert result.id_columns == [key]
        assert result.index_column is None
        assert result.value_column == name
        pd.testing.assert_frame_equal(result.data, expected)


@pytest.mark.parametrize(
    "name",
    [
        "driving_pres",
        "driving_pres_controlled",
        "uo_6h",
        "uo_12h",
        "uo_24h",
        "urine24",
        "urine24_est",
    ],
)
def test_calculation_has_no_registered_output_limits(name):
    entry = load_dictionary()[name]
    assert entry.minimum is None
    assert entry.maximum is None
    assert declared_value_kind(entry, database="eicu") == "numeric"
