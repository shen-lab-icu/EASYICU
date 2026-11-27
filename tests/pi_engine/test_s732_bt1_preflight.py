"""Synthetic source checks for table-builder availability preflight."""

from time import monotonic
from types import SimpleNamespace

import pandas as pd

from easyicu.concept.schema import ConceptDefinition
from easyicu.pi_engine import tools_data as data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext


def test_unmapped_leaf_fails_before_load_and_mapped_leaf_builds(tmp_path, monkeypatch):
    key = "synthetic_measurement"
    definition = ConceptDefinition(name=key, sources={})
    profile = SimpleNamespace(
        schema_database="miiv",
        icu_los=True,
        units=(),
        concept=lambda _: SimpleNamespace(defined=True, mapped=False),
    )
    monkeypatch.setattr(data, "_profile", lambda _: profile)
    monkeypatch.setattr(
        data, "registered_definition", lambda name: definition if name == key else None
    )
    monkeypatch.setattr(
        data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv")
    )
    monkeypatch.setattr(data.api, "get_id_col_for_database", lambda _: "stay_id")
    calls = []

    def select(*_):
        calls.append("select")
        return list(range(20)), {"source_icu_stays": {"n": 20}}

    def load(column, *_args, **_kwargs):
        calls.append("load")
        frame = pd.DataFrame({"stay_id": list(range(20)), column.key: [1] * 20})
        return frame, None

    monkeypatch.setattr(data, "_select_stays", select)
    monkeypatch.setattr(data, "_load_column", load)
    context = ToolContext(
        "test",
        "test",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    params = data.BuildTableParams(name="synthetic", concepts=[{"key": key}])
    started = monotonic()
    result = data._run_build_table(params, context)
    assert monotonic() - started < 30
    assert not calls
    assert result.error_code == "pe_column_unavailable"
    assert result.data == {
        "column": key,
        "reason": "The producer could not evaluate the concept.",
        "availability_reason": "unmapped",
    }
    for case in ("mapped", "callback", "event", "unknown"):
        definition.sources = {"miiv": [SimpleNamespace()]} if case == "mapped" else {}
        definition.callback = "synthetic_callback" if case == "callback" else None
        profile.concept = lambda _: SimpleNamespace(
            defined=True, **({} if case == "unknown" else {"mapped": False})
        )
        monkeypatch.setattr(
            data, "concept_declares_event_status", lambda *_: case == "event"
        )
        calls.clear()
        result = data._run_build_table(params, context)
        assert result.status == "ok", result
        assert calls == ["select", "load"]
