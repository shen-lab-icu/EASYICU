"""Regression coverage for availability on callback-sourced concept loads."""

from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept import ConceptResolver
from easyicu.concept.availability_signal import (
    ConceptAvailabilityRecord,
    set_table_availability,
)
from easyicu.concept.schema import ConceptDefinition, ConceptDictionary, ConceptSource
from easyicu.config import DataSourceConfig, load_src_cfg
from easyicu.table import ICUTable


@pytest.mark.parametrize("concept, win_type", [("los_icu", "icustay"), ("los_hosp", "hadm")])
@pytest.mark.parametrize("has_values", [True, False], ids=["present", "empty"])
def test_los_callback_is_a_defined_source(concept, win_type, has_values):
    times = pd.to_datetime(["2100-01-01", "2100-01-03"])
    tables = {
        "icustays": pd.DataFrame({
            "stay_id": [101], "hadm_id": [11], "intime": times[:1], "outtime": times[1:],
        }),
        "admissions": pd.DataFrame({
            "hadm_id": [11], "admittime": times[:1], "dischtime": times[1:],
        }),
    }

    def load_table(name, columns=None, **kwargs):
        frame = tables[name]
        if not has_values:
            frame = frame.iloc[:0]
        return SimpleNamespace(data=frame if columns is None else frame[columns])

    source = SimpleNamespace(config=load_src_cfg("miiv"), load_table=load_table)
    definition = ConceptDefinition(
        name=concept, target="id_tbl",
        sources={"miiv": [ConceptSource(
            class_name="fun_itm", callback="los_callback", params={"win_type": win_type},
        )]},
    )
    resolver = ConceptResolver(ConceptDictionary({concept: definition}))
    sink = {}
    loaded = resolver.load_concepts(
        [concept], source, merge=False, r_compatible=False,
        verbose=False, concept_workers=1, availability_sink=sink,
    )

    assert bool(loaded[concept].data[concept].notna().any()) == has_values
    assert sink[concept].reason == ("mapped_present" if has_values else "data_missing")
    assert sink[concept].sources_defined == ("callback:los_callback",)


@pytest.mark.parametrize("receipt_reason", [None, "unmapped", "source_unavailable"])
def test_present_values_cannot_receive_a_blocked_reason(monkeypatch, receipt_reason):
    concept = "synthetic_measurement"
    table = ICUTable(
        data=pd.DataFrame({"stay_id": [101], concept: [0]}),
        id_columns=["stay_id"], value_column=concept,
    )
    if receipt_reason is not None:
        set_table_availability(table, ConceptAvailabilityRecord(
            concept=concept, database="unit", reason=receipt_reason,
        ))
    definition = ConceptDefinition(name=concept, target="id_tbl", sources={})
    resolver = ConceptResolver(ConceptDictionary({concept: definition}))
    monkeypatch.setattr(resolver, "_load_single_concept", lambda *args, **kwargs: table)
    sink = {}
    loaded = resolver.load_concepts(
        [concept], SimpleNamespace(config=DataSourceConfig(name="unit")),
        merge=False, r_compatible=False, verbose=False, concept_workers=1,
        availability_sink=sink,
    )

    assert loaded[concept].data[concept].notna().any()
    assert sink[concept].reason == "mapped_present"
