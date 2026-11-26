from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.scores import icu_mortality
from easyicu.table import ICUTable

_BUILD = "pe_data_build_table"


def _criterion(
    key: str = "sep3",
    *,
    start: float = 0,
    end: float = 24,
    deviation: str | None = None,
) -> dict:
    item = {
        "action": "include",
        "key": key,
        "window": {"start_hours": start, "end_hours": end},
        "missing_policy": "complete_case",
    }
    if deviation is not None:
        item["deviation"] = deviation
    return item


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    ids = pd.RangeIndex(40, name="stay_id")
    los = pd.Series(3.0, index=ids)
    death = pd.Series(ids % 2 == 0, index=ids, dtype="boolean")
    death_time = pd.Series(60.0, index=ids).where(death)
    state = {"fail_keys": set()}

    ctx = ToolContext(
        "session",
        "run",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    monkeypatch.setattr(
        tools_data, "verified_public_demo_raw", lambda _: SimpleNamespace(database="miiv")
    )
    monkeypatch.setattr(
        tools_data,
        "_select_stays",
        lambda *_: (ids.to_list(), {"source_icu_stays": {"n": len(ids)}}),
    )

    def load_concepts(keys, **kwargs):
        requested = [keys] if isinstance(keys, str) else list(keys)
        selected = kwargs["patient_ids"]["stay_id"]
        out = {}
        for key in requested:
            if key in state["fail_keys"]:
                raise RuntimeError(f"unavailable:{key}")
            if key == "los_icu":
                out[key] = los.loc[selected].rename(key).reset_index()
            elif key == "icu_death":
                out[key] = death.loc[selected].rename(key).reset_index()
            elif key == "age":
                out[key] = pd.DataFrame({"stay_id": selected, "age": 60.0})
            elif key in {"sep3", "sep3_sofa1", "sep3_sofa2", "susp_inf"}:
                # 4 pre-ICU rows (<10 -> suppressed on unguarded fallback) + 30 ICU rows
                rows = []
                for sid in selected:
                    if sid < 4:
                        rows.append({"stay_id": sid, "charttime": -6.0, key: True})
                    elif sid < 34:
                        rows.append({"stay_id": sid, "charttime": 6.0, key: True})
                frame = pd.DataFrame(rows, columns=["stay_id", "charttime", key])
                out[key] = ICUTable(frame, id_columns=["stay_id"], index_column="charttime")
            elif key == "lact":
                frame = pd.DataFrame(
                    {"stay_id": selected, "charttime": 4.0, "lact": np.linspace(1.0, 4.0, len(selected))}
                )
                out[key] = ICUTable(frame, id_columns=["stay_id"], index_column="charttime")
            else:
                frame = pd.DataFrame({"stay_id": selected, "charttime": 4.0, key: 1.0})
                out[key] = ICUTable(frame, id_columns=["stay_id"], index_column="charttime")
        return out

    def load_deaths(*_, patient_ids):
        frame = pd.DataFrame({"icu_death": death, "icu_death_time_hours": death_time})
        frame = frame.loc[patient_ids["stay_id"]].reset_index()
        frame.attrs["event_time_kind"] = "recorded"
        return frame

    monkeypatch.setattr(tools_data.api, "load_concepts", load_concepts)
    monkeypatch.setattr(icu_mortality, "load_icu_death", load_deaths)
    return ctx, state


def test_m3_observed_path_refuses_pre_icu_sepsis_fallback_after_column_error(synthetic):
    ctx, state = synthetic
    state["fail_keys"].add("lact")

    first = dispatch_recorded(
        _BUILD,
        {
            "name": "m3_attempt1",
            "landmark_hours": 24,
            "population": {"criteria": [_criterion("sep3", start=0, end=24)]},
            "concepts": [
                {"key": "lact", "window": {"start_hours": 0, "end_hours": 24}, "aggregation": "max"}
            ],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert first["status"] == "error"
    assert first["error_code"] == "pe_column_unavailable"
    assert first["data"]["column"] == "lact"

    state["fail_keys"].clear()
    fallback = dispatch_recorded(
        _BUILD,
        {
            "name": "m3_attempt2",
            "population": {"criteria": [_criterion("sep3", start=-24, end=0)]},
            "concepts": [{"key": "age"}],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert fallback["status"] == "error"
    assert fallback["error_code"] == "pe_window_fallback"
    assert fallback["data"]["column"] == "sep3"
    assert fallback["data"]["failed_column"] == "lact"
    assert fallback["data"]["prior_error_code"] == "pe_column_unavailable"
    assert fallback["data"]["prior_window"] == {"start_hours": 0.0, "end_hours": 24.0}
    assert fallback["data"]["window"] == {"start_hours": -24.0, "end_hours": 0.0}
    assert not list(ctx.workspace.glob("tables/*.parquet"))


def test_post_error_criterion_window_change_refused_without_deviation_and_allowed_with_deviation(
    synthetic,
):
    ctx, state = synthetic
    state["fail_keys"].add("los_icu")

    first = dispatch_recorded(
        _BUILD,
        {
            "name": "landmark_fail",
            "landmark_hours": 24,
            "population": {"criteria": [_criterion("sep3", start=0, end=24)]},
            "concepts": [{"key": "age"}],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert first["status"] == "error"
    assert first["error_code"] == "pe_column_unavailable"
    assert first["data"]["column"] == "los_icu"

    state["fail_keys"].clear()
    silent_shift = dispatch_recorded(
        _BUILD,
        {
            "name": "shifted_silent",
            "landmark_hours": 12,
            "population": {"criteria": [_criterion("sep3", start=0, end=12)]},
            "concepts": [{"key": "age"}],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert silent_shift["status"] == "error"
    assert silent_shift["error_code"] == "pe_window_fallback"
    assert silent_shift["data"]["column"] == "sep3"
    assert silent_shift["data"]["failed_column"] == "los_icu"

    declared = dispatch_recorded(
        _BUILD,
        {
            "name": "shifted_declared",
            "landmark_hours": 12,
            "population": {
                "criteria": [
                    _criterion("sep3", start=0, end=12, deviation="12h landmark sensitivity")
                ]
            },
            "concepts": [{"key": "age"}],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert declared["status"] == "ok", declared
    pop_def = next(d for d in declared["data"]["definitions"] if d["key"] == "population")
    assert (
        pop_def["population_rules"]["criteria"]["criterion_1"]["deviation"]
        == "12h landmark sensitivity"
    )


def test_post_error_concept_window_change_refused_without_deviation_and_allowed_with_deviation(
    synthetic,
):
    ctx, state = synthetic
    state["fail_keys"].add("lact")

    first = dispatch_recorded(
        _BUILD,
        {
            "name": "lact_fail",
            "concepts": [
                {"key": "lact", "window": {"start_hours": 0, "end_hours": 24}, "aggregation": "max"}
            ],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert first["status"] == "error"
    assert first["error_code"] == "pe_column_unavailable"

    state["fail_keys"].clear()
    silent = dispatch_recorded(
        _BUILD,
        {
            "name": "lact_shift",
            "concepts": [
                {"key": "lact", "window": {"start_hours": 0, "end_hours": 12}, "aggregation": "max"}
            ],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert silent["status"] == "error"
    assert silent["error_code"] == "pe_window_fallback"
    assert silent["data"]["column"] == "lact"
    assert silent["data"]["failed_column"] == "lact"

    same_window = dispatch_recorded(
        _BUILD,
        {
            "name": "lact_same",
            "concepts": [
                {"key": "lact", "window": {"start_hours": 0, "end_hours": 24}, "aggregation": "max"}
            ],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert same_window["status"] == "ok", same_window

    with_dev = dispatch_recorded(
        _BUILD,
        {
            "name": "lact_dev",
            "concepts": [
                {
                    "key": "lact",
                    "window": {"start_hours": 0, "end_hours": 12},
                    "aggregation": "max",
                    "deviation": "Early lactate sensitivity window",
                }
            ],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert with_dev["status"] == "ok", with_dev
    lact_def = next(d for d in with_dev["data"]["definitions"] if d["key"] == "lact")
    assert lact_def["window"]["deviation"] == "Early lactate sensitivity window"


@pytest.mark.parametrize("key", ["sep3", "sep3_sofa1", "sep3_sofa2", "susp_inf"])
def test_pre_icu_sepsis_criterion_window_refused_without_prior_error_and_allowed_with_deviation(
    synthetic, monkeypatch, key
):
    ctx, _ = synthetic

    def fail_if_reached(*_args, **_kwargs):
        pytest.fail("Pre-ICU Sepsis-3 criterion reached stay selection.")

    monkeypatch.setattr(tools_data, "_select_stays", fail_if_reached)
    refused = dispatch_recorded(
        _BUILD,
        {
            "name": f"pre_icu_{key}",
            "population": {"criteria": [_criterion(key, start=-24, end=0)]},
            "concepts": [{"key": "age"}],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert refused["status"] == "error"
    assert refused["error_code"] == "pe_criterion_window"
    assert refused["data"]["column"] == key
    assert refused["data"]["reason"] == "pre_icu_sepsis_criterion"
    assert not list(ctx.workspace.glob("tables/*.parquet"))


def test_pre_icu_sepsis_criterion_allowed_with_deviation_and_icu_anchored_allowed(synthetic):
    ctx, _ = synthetic

    icu_anchored = dispatch_recorded(
        _BUILD,
        {
            "name": "icu_sep3",
            "landmark_hours": 24,
            "population": {"criteria": [_criterion("sep3", start=0, end=24)]},
            "concepts": [{"key": "age"}],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert icu_anchored["status"] == "ok", icu_anchored
    assert icu_anchored["data"]["n_rows"] == 30

    pre_icu_dev = dispatch_recorded(
        _BUILD,
        {
            "name": "pre_icu_sep3_dev",
            "population": {
                "criteria": [
                    _criterion("sep3", start=-24, end=0, deviation="Pre-ICU sepsis sensitivity")
                ]
            },
            "concepts": [{"key": "age"}],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert pre_icu_dev["status"] == "ok", pre_icu_dev
    pop_def = next(d for d in pre_icu_dev["data"]["definitions"] if d["key"] == "population")
    assert (
        pop_def["population_rules"]["criteria"]["criterion_1"]["deviation"]
        == "Pre-ICU sepsis sensitivity"
    )


def test_criterion_load_failure_names_missing_column_and_blocks_silent_window_change(synthetic):
    ctx, state = synthetic
    state["fail_keys"].add("sep3")

    first = dispatch_recorded(
        _BUILD,
        {
            "name": "crit_fail",
            "landmark_hours": 24,
            "population": {"criteria": [_criterion("sep3", start=0, end=24)]},
            "concepts": [{"key": "age"}],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert first["status"] == "error"
    assert first["error_code"] == "pe_population_unavailable"
    assert first["data"]["column"] == "sep3"

    state["fail_keys"].clear()
    second = dispatch_recorded(
        _BUILD,
        {
            "name": "crit_shift",
            "landmark_hours": 12,
            "population": {"criteria": [_criterion("sep3", start=0, end=12)]},
            "concepts": [{"key": "age"}],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert second["status"] == "error"
    assert second["error_code"] == "pe_window_fallback"
    assert second["data"]["column"] == "sep3"
    assert second["data"]["failed_column"] == "sep3"
    assert second["data"]["prior_error_code"] == "pe_population_unavailable"


def test_unwindowed_column_error_allows_adding_initial_window(synthetic):
    ctx, _ = synthetic

    first = dispatch_recorded(
        _BUILD,
        {
            "name": "no_win",
            "concepts": [{"key": "lact"}],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert first["status"] == "error"
    assert first["error_code"] == "pe_column_unavailable"

    retry = dispatch_recorded(
        _BUILD,
        {
            "name": "with_win",
            "concepts": [
                {"key": "lact", "window": {"start_hours": 0, "end_hours": 24}, "aggregation": "max"}
            ],
            "outcomes": ["icu_death"],
        },
        ctx,
    )
    assert retry["status"] == "ok", retry
