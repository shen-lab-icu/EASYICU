from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.scores import icu_mortality
from easyicu.table import ICUTable


_BUILD = "pe_data_build_table"
_HOURS = 24
_EXPOSURE = "synthetic_marker"


@pytest.fixture
def source(tmp_path, monkeypatch):
    rng = np.random.default_rng(196)
    ids = pd.RangeIndex(112, name="stay_id")
    los = pd.Series(rng.uniform(2, 5, len(ids)), index=ids)
    death = pd.Series(ids % 2 == 0, index=ids, dtype="boolean")
    death_time = (los * 24 - 6).where(death)
    los.iloc[:13] = 1  # ICU exit exactly at the landmark.
    death.iloc[:13] = False
    death_time.iloc[:13] = np.nan
    death.iloc[13:26] = True
    death_time.iloc[13:26] = _HOURS  # Death at entry, with a longer owner LOS.
    death.iloc[26:29] = pd.NA
    death_time.iloc[26:29] = np.nan

    ctx = ToolContext("session", "run", tmp_path, {"database": "miiv", "path": str(tmp_path)},
                      EngineConfig(engine="pi"), tmp_path / "guard.jsonl")
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv"))
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (ids.to_list(), {"source_icu_stays": {"n": len(ids)}}))
    definition = tools_data.registered_definition
    monkeypatch.setattr(tools_data, "registered_definition", lambda key: (
        SimpleNamespace(sub_concepts=(), depends_on=()) if key == _EXPOSURE else definition(key)
    ))

    def extract(key, **kwargs):
        selected = kwargs["patient_ids"]["stay_id"]
        if key == _EXPOSURE:
            frame = pd.DataFrame({"stay_id": selected, "charttime": 0.5, key: rng.normal(size=len(selected))})
            return {key: ICUTable(frame, id_columns=["stay_id"], index_column="charttime")}
        columns = {"los_icu": los, "followup_days_28d": (death_time / 24).where(death, 28).where(death.notna())}
        return {key: columns[key].loc[selected].rename(key).reset_index()}

    def icu_deaths(*_, patient_ids):
        frame = pd.DataFrame({"icu_death": death, "icu_death_time_hours": death_time})
        frame = frame.loc[patient_ids["stay_id"]].reset_index()
        frame.attrs["event_time_kind"] = "recorded"
        return frame

    monkeypatch.setattr(tools_data.api, "load_concepts", extract)
    monkeypatch.setattr(icu_mortality, "load_icu_death", icu_deaths)
    return ctx, los, death, death_time


def _build(ctx, *, hours=_HOURS, end=_HOURS, outcomes=("icu_death",)):
    return dispatch(_BUILD, {
        "name": "synthetic", "landmark_hours": hours, "outcomes": list(outcomes), "concepts": [{
            "key": _EXPOSURE, "window": {"start_hours": 0, "end_hours": end}, "aggregation": "mean",
        }],
    }, ctx)


def test_landmark_risk_set_flow(source):
    ctx, *_ = source
    result = _build(ctx)
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    assert result["data"]["cohort_flow"]["landmark"] == {"n": 80, "excluded": 30, "n_unidentifiable": "<10"}
    assert result["data"]["landmark"]["hours"] == _HOURS


def test_landmark_flow_remains_visible_when_the_risk_set_is_small(source):
    ctx, *_ = source
    result = _build(ctx, hours=120)
    assert result["status"] == "ok"
    # Counts are suppressed inside the builder, so the guard need not remove anything; it must not block.
    assert result["guard"] in ("passed", "redacted")
    flow = result["data"].get("cohort_flow", {}).get("landmark", {})
    assert flow.get("n") == "<10"
    assert result["data"]["landmark"]["hours"] == 120


def test_exposure_window_must_close_by_landmark(source):
    ctx, *_ = source
    result = _build(ctx, end=_HOURS + 1)
    assert result.get("error_code") == "pe_landmark_window"
    assert "window.end_hours" in result["summary"] and "landmark_hours" in result["summary"]
    assert result["guard"] == "passed"
    assert not result["files"]


def test_mortality_horizon_must_extend_past_landmark(source):
    ctx, *_ = source
    result = _build(ctx, hours=28 * 24, outcomes=("mort_28d",))
    assert result.get("error_code") == "pe_landmark_horizon"
    assert "later endpoint" in result["summary"]
    assert not result["files"]


@pytest.mark.parametrize("duration", ["icu_followup_hours", "followup_days_28d", "los_icu"])
def test_outcome_times_start_at_landmark(source, duration):
    ctx, los, death, death_time = source
    result = _build(ctx, outcomes=("icu_death", "followup_days_28d", "los_icu"))
    assert result["status"] == "ok"
    table = pd.read_parquet(ctx.workspace / result["files"][0]).set_index("stay_id")
    expected = {
        "icu_followup_hours": death_time.where(death, los * 24) - _HOURS,
        "followup_days_28d": (death_time / 24).where(death, 28) - _HOURS / 24,
        "los_icu": los - _HOURS / 24,
    }[duration].reindex(table.index)
    matches = bool(np.allclose(table[duration], expected))
    assert matches


def _method(ctx, method, path, **declaration):
    endpoint = {"duration": "icu_followup_hours", "event": "icu_death"} if method == "cox" else {"outcome": "icu_death"}
    return dispatch(f"pe_methods_{method}", {
        "table_path": path, "model": {**endpoint, "covariates": [_EXPOSURE], **declaration},
    }, ctx)


@pytest.mark.parametrize("method", ["cox", "logistic"])
def test_methods_accept_the_table_landmark(source, method):
    ctx, *_ = source
    built = _build(ctx)
    assert built["status"] == "ok"
    result = _method(ctx, method, built["files"][0], risk_set="landmark", landmark_hours=_HOURS)
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    assert result["data"]["estimates"][0]["n"] == 80


@pytest.mark.parametrize("method", ["cox", "logistic"])
def test_methods_refuse_a_different_landmark(source, method):
    ctx, *_ = source
    built = _build(ctx)
    assert built["status"] == "ok"
    result = _method(ctx, method, built["files"][0], risk_set="landmark", landmark_hours=_HOURS + 1)
    assert result.get("error_code") == "method_risk_set_mismatch"
    assert result["guard"] == "passed"
    assert not result["files"]
