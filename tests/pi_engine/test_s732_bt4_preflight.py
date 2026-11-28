"""Synthetic preflight producer deferral coverage."""

from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.concept.schema import ConceptDefinition
from easyicu.pi_engine import tools_data as data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext


@pytest.mark.parametrize(
    "producer", ["callback", "sub_concepts", "depends_on", "output_alias"]
)
def test_preflight_defers_producer(producer, tmp_path, monkeypatch):
    key = "synthetic_measurement"
    definition = ConceptDefinition(name=key, sources={})
    if producer == "callback":
        definition.callback = "synthetic_callback"
    if producer in {"sub_concepts", "depends_on"}:
        setattr(definition, producer, ["synthetic_component"])
    if producer == "output_alias":
        monkeypatch.setattr(
            data, "CONCEPT_OUTPUT_LOAD_SOURCES", {key: "synthetic_producer"}
        )
    profile = SimpleNamespace(
        schema_database="miiv",
        icu_los=True,
        units=(),
        concept=lambda _: SimpleNamespace(defined=True, mapped=False),
    )
    monkeypatch.setattr(data, "_profile", lambda _: profile)
    monkeypatch.setattr(data, "registered_definition", lambda _: definition)
    monkeypatch.setattr(
        data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv")
    )
    monkeypatch.setattr(data, "concept_declares_event_status", lambda *_: False)
    monkeypatch.setattr(data.api, "get_id_col_for_database", lambda _: "stay_id")
    calls = []
    monkeypatch.setattr(data, "_select_stays", lambda *_: (list(range(20)), {}))

    def load(column, _database, _source, id_col, stays, **_options):
        calls.append(column.key)
        return pd.DataFrame({id_col: stays, column.key: [1] * len(stays)}), None

    monkeypatch.setattr(data, "_load_column", load)
    context = ToolContext(
        "test",
        "test",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    result = data._run_build_table(
        data.BuildTableParams(name="synthetic", concepts=[{"key": key}]), context
    )
    assert result.status == "ok", result
    assert calls == [key]
