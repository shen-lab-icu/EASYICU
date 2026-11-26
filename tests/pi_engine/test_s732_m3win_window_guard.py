from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from easyicu.pi_engine.tools_data import CohortCriterion, ConceptColumn
from easyicu.scores import icu_mortality
from easyicu.table import ICUTable

_BUILD = "pe_data_build_table"
_CRIT = lambda key="sep3", s=0, e=24: {  # noqa: E731
    "action": "include", "key": key, "window": {"start_hours": s, "end_hours": e}, "missing_policy": "complete_case"
}


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    ids = pd.RangeIndex(40, name="stay_id")
    los = pd.Series(3.0, index=ids)
    death = pd.Series(ids % 2 == 0, index=ids, dtype="boolean")
    dtime = pd.Series(60.0, index=ids).where(death)
    state = {"fail_keys": set()}
    ctx = ToolContext(
        "session", "run", tmp_path, {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"), tmp_path / "guard.jsonl",
    )
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv"))
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (ids.to_list(), {"source_icu_stays": {"n": len(ids)}}))

    def load_concepts(keys, **kwargs):
        req = [keys] if isinstance(keys, str) else list(keys)
        sel = kwargs["patient_ids"]["stay_id"]
        out = {}
        for k in req:
            if k in state["fail_keys"]:
                raise RuntimeError(f"unavailable:{k}")
            if k == "los_icu":
                out[k] = los.loc[sel].rename(k).reset_index()
            elif k == "icu_death":
                out[k] = death.loc[sel].rename(k).reset_index()
            elif k == "age":
                out[k] = pd.DataFrame({"stay_id": sel, "age": 60.0})
            elif k in {"sep3", "sep3_sofa1", "sep3_sofa2", "susp_inf", "vent_ind"}:
                rows = [{"stay_id": s, "charttime": -6.0 if s < 4 else 6.0, k: True} for s in sel if s < 34]
                out[k] = ICUTable(pd.DataFrame(rows, columns=["stay_id", "charttime", k]), id_columns=["stay_id"], index_column="charttime")
            else:
                out[k] = ICUTable(pd.DataFrame({"stay_id": sel, "charttime": 4.0, k: np.linspace(1.0, 4.0, len(sel))}), id_columns=["stay_id"], index_column="charttime")
        return out

    def load_deaths(*_, patient_ids):
        f = pd.DataFrame({"icu_death": death, "icu_death_time_hours": dtime}).loc[patient_ids["stay_id"]].reset_index()
        f.attrs["event_time_kind"] = "recorded"
        return f

    monkeypatch.setattr(tools_data.api, "load_concepts", load_concepts)
    monkeypatch.setattr(icu_mortality, "load_icu_death", load_deaths)
    return ctx, state


@pytest.mark.parametrize("fail_key,err_code,kind", [("lact", "pe_column_unavailable", "criterion"), ("sep3", "pe_population_unavailable", "concept")])
def test_post_error_window_change_refused_and_same_window_allowed(synthetic, fail_key, err_code, kind):
    ctx, state = synthetic
    state["fail_keys"].add(fail_key)
    base = {
        "name": "a1", "landmark_hours": 24, "population": {"criteria": [_CRIT("sep3", 0, 24)]},
        "concepts": [{"key": "lact", "window": {"start_hours": 0, "end_hours": 24}, "aggregation": "max"}],
        "outcomes": ["icu_death"],
    }
    first = dispatch_recorded(_BUILD, base, ctx)
    assert first["status"] == "error" and first["error_code"] == err_code
    assert first["data"]["column"] == fail_key
    fb = read_analysis(ctx)["failed_builds"]
    assert len(fb) == 1 and set(fb[0]) == {"error_code", "column", "windows"}
    assert fb[0] == {
        "error_code": err_code, "column": fail_key,
        "windows": {"sep3": {"start_hours": 0.0, "end_hours": 24.0}, "lact": {"start_hours": 0.0, "end_hours": 24.0}},
    }

    state["fail_keys"].clear()
    changed = (
        {"name": "chg", "population": {"criteria": [_CRIT("sep3", -24, 0)]}, "concepts": [{"key": "age"}], "outcomes": ["icu_death"]}
        if kind == "criterion"
        else {"name": "chg", "landmark_hours": 24, "population": {"criteria": [_CRIT("sep3", 0, 24)]},
              "concepts": [{"key": "lact", "window": {"start_hours": 0, "end_hours": 12}, "aggregation": "max"}], "outcomes": ["icu_death"]}
    )
    refused = dispatch_recorded(_BUILD, changed, ctx)
    assert refused["status"] == "error" and refused["error_code"] == "pe_window_fallback" and refused["guard"] == "passed"
    assert refused["data"]["failed_column"] == fail_key and "reuse the original window" in refused["summary"] and "deviation" not in refused["summary"].lower()
    assert not list(ctx.workspace.glob("tables/*.parquet"))
    assert dispatch_recorded(_BUILD, {**base, "name": "same_win"}, ctx)["status"] == "ok"


def test_unwindowed_failure_allows_initial_window(synthetic):
    ctx, state = synthetic
    state["fail_keys"].add("age")
    first = dispatch_recorded(_BUILD, {"name": "u1", "concepts": [{"key": "age"}], "outcomes": ["icu_death"]}, ctx)
    assert first["error_code"] == "pe_column_unavailable" and read_analysis(ctx)["failed_builds"][0]["windows"] == {}
    state["fail_keys"].clear()
    res = dispatch_recorded(_BUILD, {"name": "u2", "concepts": [{"key": "lact", "window": {"start_hours": 0, "end_hours": 24}, "aggregation": "max"}], "outcomes": ["icu_death"]}, ctx)
    assert res["status"] == "ok"


@pytest.mark.parametrize("key", ["sep3", "sep3_sofa1", "sep3_sofa2", "susp_inf"])
def test_pre_icu_sepsis_criterion_refused(synthetic, monkeypatch, key):
    ctx, _ = synthetic
    monkeypatch.setattr(tools_data, "_select_stays", lambda *a, **k: pytest.fail("reached stay selection"))
    res = dispatch_recorded(_BUILD, {"name": f"pre_{key}", "population": {"criteria": [_CRIT(key, -24, 0)]}, "concepts": [{"key": "age"}], "outcomes": ["icu_death"]}, ctx)
    assert res["status"] == "error" and res["error_code"] == "pe_criterion_window" and res["guard"] == "passed"
    assert res["data"]["reason"] == "pre_icu_sepsis_criterion" and res["data"]["column"] == key
    assert "landmark_hours" in res["summary"] and "deviation" not in res["summary"].lower()


@pytest.mark.parametrize("key,s,e,lm", [("sep3", 0, 24, 24), ("vent_ind", -24, 0, None)])
def test_sepsis_with_landmark_and_non_sepsis_pre_icu_allowed(synthetic, key, s, e, lm):
    ctx, _ = synthetic
    args = {"name": f"ok_{key}", "population": {"criteria": [_CRIT(key, s, e)]}, "concepts": [{"key": "age"}], "outcomes": ["icu_death"]}
    if lm is not None:
        args["landmark_hours"] = lm
    assert dispatch_recorded(_BUILD, args, ctx)["status"] == "ok"


def test_no_hidden_deviation_and_clean_receipt_bytes(synthetic):
    ctx, _ = synthetic
    assert "deviation" not in CohortCriterion.model_json_schema()["properties"]
    assert "deviation" not in ConceptColumn.model_json_schema()["properties"]
    with pytest.raises(ValidationError):
        CohortCriterion(**_CRIT("sep3", 0, 24), deviation="x")
    with pytest.raises(ValidationError):
        ConceptColumn(key="age", deviation="x")
    assert dispatch_recorded(_BUILD, {"name": "clean", "concepts": [{"key": "age"}], "outcomes": ["icu_death"]}, ctx)["status"] == "ok"
    raw = (ctx.workspace / "receipts" / "analysis_calls.json").read_bytes()
    parsed = json.loads(raw)
    assert "failed_builds" not in parsed and b"failed_builds" not in raw and b"deviation" not in raw
    assert raw == (json.dumps(parsed, allow_nan=False) + "\n").encode()
