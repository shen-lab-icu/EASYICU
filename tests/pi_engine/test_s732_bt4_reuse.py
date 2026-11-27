"""Reuse the two outputs of a single terminal mortality extraction within a build."""

import pandas as pd
import pytest
from types import SimpleNamespace

from easyicu.pi_engine import tools_data as data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext


def test_terminal_mortality_reuses_one_extraction_per_build(tmp_path, monkeypatch):
    calls = []

    def load(database, source, *, patient_ids):
        calls.append((database, source))
        ids = patient_ids["stay_id"]
        return pd.DataFrame(
            {
                "stay_id": ids,
                "icu_death": [True] * len(ids),
                data._ICU_DEATH_TIME: [2.0] * len(ids),
            }
        )

    monkeypatch.setattr(data.icu_mortality, "load_icu_death", load)
    for _ in range(2):
        cache = {}
        table = pd.DataFrame({"stay_id": [1, 2]})
        time = data._terminal_series(
            data._ICU_DEATH_TIME,
            table,
            "miiv",
            tmp_path,
            "stay_id",
            [1, 2],
            hospital_unit=False,
            loaded=cache,
        )
        status = data._terminal_series(
            "icu_death",
            table,
            "miiv",
            tmp_path,
            "stay_id",
            [1, 2],
            hospital_unit=False,
            loaded=cache,
        )
        assert time.tolist() == [2.0, 2.0]
        assert status.tolist() == [True, True]
    assert len(calls) == 2
    calls.clear()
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
    monkeypatch.setattr(data, "_select_stays", lambda *_: ([1, 2], {}))
    monkeypatch.setattr(
        data,
        "_load_column",
        lambda column, _db, _source, id_col, stays, **_kw: (
            pd.DataFrame({id_col: stays, column.key: [1] * len(stays)}),
            None,
        ),
    )
    monkeypatch.setattr(
        data,
        "_terminal_clip",
        lambda *_args, terminal, **_kw: (terminal(data._ICU_DEATH_TIME), None),
    )
    ctx = ToolContext(
        "test",
        "test",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard",
    )
    params = data.BuildTableParams(
        name="synthetic",
        concepts=[
            {
                "key": "synthetic_trigger",
                "window": {"start_hours": 0, "end_hours": 1},
                "aggregation": "max",
            },
            {"key": "los_icu", "los_death": "survivors_only"},
        ],
    )
    for _ in range(2):
        assert data._run_build_table(params, ctx).status == "ok"
    assert len(calls) == 2
    calls.clear()

    def load(*_args, **_kwargs):
        calls.append(None)
        raise ValueError("synthetic failure")

    monkeypatch.setattr(data.icu_mortality, "load_icu_death", load)
    cache = {}
    for key in (data._ICU_DEATH_TIME, "icu_death"):
        with pytest.raises(ValueError, match="synthetic failure"):
            data._terminal_series(
                key,
                pd.DataFrame(),
                "miiv",
                tmp_path,
                "stay_id",
                [1],
                hospital_unit=False,
                loaded=cache,
            )
    assert len(calls) == 2


def test_survivor_los_reuses_default_terminal_load(tmp_path, monkeypatch):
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
    monkeypatch.setattr(data, "_select_stays", lambda *_: ([1, 2], {}))
    calls = []

    def load(column, _db, _source, id_col, stays, **_kw):
        calls.append(column.key)
        return pd.DataFrame({id_col: stays, column.key: [1] * len(stays)}), None

    monkeypatch.setattr(data, "_load_column", load)
    monkeypatch.setattr(
        data,
        "_terminal_clip",
        lambda *_args, terminal, **_kw: (terminal("los_icu"), None),
    )
    monkeypatch.setattr(
        data.icu_mortality,
        "load_icu_death",
        lambda *_args, **_kw: pd.DataFrame(
            {
                "stay_id": [1, 2],
                "icu_death": [False, False],
                data._ICU_DEATH_TIME: [None, None],
            }
        ),
    )
    ctx = ToolContext(
        "test",
        "test",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard",
    )
    params = data.BuildTableParams(
        name="synthetic",
        concepts=[
            {
                "key": "synthetic_trigger",
                "window": {"start_hours": 0, "end_hours": 1},
                "aggregation": "max",
            },
            {"key": "los_icu", "los_death": "survivors_only"},
        ],
    )
    assert data._run_build_table(params, ctx).status == "ok"
    assert calls.count("los_icu") == 1
