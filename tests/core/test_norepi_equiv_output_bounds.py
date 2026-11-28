"""The resolver applies the registered range after computing equivalent dose."""

from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept import ConceptResolver, sicdb_sources
from easyicu.config import load_src_cfg
from easyicu.resources import load_dictionary
from easyicu.table import ICUTable


@pytest.fixture(params=["miiv", "eicu"])
def source(request):
    return SimpleNamespace(config=load_src_cfg(request.param))


@pytest.fixture(params=["1h", None], ids=["hourly", "native"])
def interval(request):
    return pd.Timedelta(request.param) if request.param else None


def resolve(resolver, source, interval):
    return resolver._ensure_concept_loaded(
        "norepi_equiv",
        source,
        {"norepi_equiv": False} if interval is None else {},
        None,
        False,
        interval,
        True,
        {},
    )


def sample(source, interval, name, values):
    key = "stay_id" if source.config.name == "miiv" else "patientunitstayid"
    step = 1 if interval is not None else 0.25
    frame = pd.DataFrame(
        {
            key: 1,
            "charttime": [step * i for i in range(len(values))],
            name: pd.array(values, dtype="Float64"),
            "unit": "test",
        }
    )
    return ICUTable(frame, [key], "charttime", name, "unit", interval=interval)


def test_bounds_follow_recursive_sum(source, interval, monkeypatch):
    resolver = ConceptResolver(load_dictionary(source_name=source.config.name))
    load = resolver._load_single_concept

    def synthetic_drugs(name, data_source, **kwargs):
        if name == "norepi_equiv":
            return load(name, data_source, **kwargs)
        assert kwargs["interval"] == interval
        rates = {
            "epi_rate": [2, 1, 0, 0, 0],
            "norepi_rate": [4, 4, -0.25, 0, 2],
        }
        return sample(data_source, interval, name, rates.get(name, []))

    monkeypatch.setattr(resolver, "_load_single_concept", synthetic_drugs)
    result = resolve(resolver, source, interval)
    assert result.data["norepi_equiv"].tolist() == [5, 0, 2]
    assert result.index_column == "charttime"


def test_effective_bounds_preserve_table_and_missing_cell(
    source, interval, monkeypatch
):
    resolver = ConceptResolver(load_dictionary(source_name=source.config.name))
    source_definition = sicdb_sources.source_definition

    def effective(definition, database):
        assert database == source.config.name
        definition = source_definition(definition, database)
        return replace(definition, minimum=1, maximum=3)

    monkeypatch.setattr(sicdb_sources, "source_definition", effective)

    def callback_result(name, definition, data_source, **kwargs):
        assert kwargs["interval"] == interval
        return sample(data_source, interval, name, [0, 1, 3, 4, 5, pd.NA])

    monkeypatch.setattr(resolver, "_load_recursive_concept", callback_result)
    expected = callback_result("norepi_equiv", None, source, interval=interval)
    result = resolve(resolver, source, interval)
    assert type(result) is type(expected)
    assert result.index_column == expected.index_column
    assert result.id_columns == expected.id_columns
    assert result.unit_column == expected.unit_column
    assert result.interval == expected.interval
    pd.testing.assert_frame_equal(result.data, expected.data.iloc[[1, 2, 5]])
    pd.testing.assert_frame_equal(resolve(resolver, source, interval).data, result.data)
