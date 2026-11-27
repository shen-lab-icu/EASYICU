"""Run-local terminal reuse must preserve column identity and options."""

from types import SimpleNamespace

import pandas as pd

from easyicu.pi_engine import tools_data as data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext


def test_terminal_reuse_is_exact_and_run_local(tmp_path, monkeypatch):
    profile = SimpleNamespace(
        schema_database="miiv",
        icu_los=True,
        units=(),
        concept=lambda _: SimpleNamespace(defined=True, mapped=True),
    )
    monkeypatch.setattr(data, "_profile", lambda _: profile)
    monkeypatch.setattr(
        data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv")
    )
    monkeypatch.setattr(data, "registered_definition", lambda _: None)
    monkeypatch.setattr(data.api, "get_id_col_for_database", lambda _: "stay_id")
    monkeypatch.setattr(data.api.concepts, "resolve_definition_versions", lambda *_: ())
    monkeypatch.setattr(data, "_select_stays", lambda *_: (list(range(20)), {}))
    calls = []

    def load(column, _database, _source, id_col, stays, **_options):
        calls.append(column.key)
        return pd.DataFrame({id_col: stays, column.key: [1] * len(stays)}), None

    monkeypatch.setattr(data, "_load_column", load)
    monkeypatch.setattr(
        data,
        "_terminal_clip",
        lambda *args, terminal, **kwargs: (terminal(terminal_key), None),
    )
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard",
    )
    for terminal_key, output, expected in (
        ("synthetic_shared", {"key": "synthetic_shared"}, 1),
        ("synthetic_other", {"key": "synthetic_shared"}, 2),
        ("synthetic_shared", {"key": "synthetic_shared", "absence": "as_recorded"}, 2),
        (
            "synthetic_shared",
            {
                "key": "synthetic_shared",
                "definition_versions": {"synthetic_definition": "v2"},
            },
            2,
        ),
        (
            "synthetic_shared",
            {
                "key": "synthetic_shared",
                "window": {"start_hours": 0, "end_hours": 1},
                "aggregation": "max",
            },
            2,
        ),
    ):
        params = data.BuildTableParams(
            name="synthetic",
            concepts=[
                {
                    "key": "synthetic_trigger",
                    "window": {"start_hours": 0, "end_hours": 1},
                    "aggregation": "max",
                },
                output,
            ],
        )
        for _ in range(2):
            calls.clear()
            result = data._run_build_table(params, ctx)
            assert result.status == "ok", result.error_code
            assert len(calls) == expected + 1
