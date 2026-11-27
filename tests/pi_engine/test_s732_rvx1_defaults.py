"""Failing-first tests for typed defaults and absence codes (s732rvx1)."""

from types import SimpleNamespace
import pandas as pd
import pytest

from easyicu.concept import ConceptDefinition
from easyicu.pi_engine import builder_definitions, receipts, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.table import ICUTable

STAYS = [f"syn-{i:02d}" for i in range(1, 21)]
WIN = {"start_hours": 0, "end_hours": 24}
FULL = {**WIN, "clip": {"start": "icu_admission", "end": "icu_discharge"}}


def _tbl(data, col, idx=None, **attrs):
    df = pd.DataFrame(data)
    df.attrs.update(attrs)
    return ICUTable(
        df,
        id_columns=["stay_id"],
        value_column=col,
        **(
            {"index_column": idx, "time_basis": tools_data.RELATIVE_HOURS}
            if idx
            else {}
        ),
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    defs = {
        k: ConceptDefinition(k, {}, category=c)
        for k, c in (
            ("syn_lab_full", "chemistry"),
            ("syn_lab_bare", "chemistry"),
            ("syn_tx", "medications"),
        )
    }
    orig = tools_data.registered_definition

    def reg(k):
        return defs.get(k) or orig(k)

    prof = SimpleNamespace(
        schema_database="miiv",
        icu_los=True,
        concept=lambda k: SimpleNamespace(
            defined=k in defs or k == "kdigo_aki", mapped=True
        ),
    )
    st = [1 if i < 10 else 0 for i in range(20)]
    bank = {
        "los_icu": _tbl({"stay_id": STAYS, "los_icu": [3.0] * 20}, "los_icu"),
        "icu_death": _tbl({"stay_id": STAYS, "icu_death": [False] * 20}, "icu_death"),
        "icu_death_time_hours": _tbl(
            {"stay_id": STAYS, "icu_death_time_hours": [float("nan")] * 20},
            "icu_death_time_hours",
        ),
        "syn_lab_full": _tbl(
            {"stay_id": STAYS, "t": [4.0] * 20, "syn_lab_full": [1.5] * 20},
            "syn_lab_full",
            "t",
            units="mmol/L",
            unit_validation="ok",
        ),
        "syn_lab_bare": _tbl(
            {"stay_id": STAYS, "t": [4.0] * 20, "syn_lab_bare": [1.5] * 20},
            "syn_lab_bare",
            "t",
        ),
        "syn_tx": _tbl(
            {"stay_id": STAYS[:12], "t": [2.0] * 12, "syn_tx": [0.1] * 12},
            "syn_tx",
            "t",
            units="ug/kg/min",
            unit_validation="ok",
        ),
        "kdigo_aki": _tbl(
            {
                "stay_id": STAYS,
                "t": [6.0] * 20,
                "aki_stage_reference": st,
                "aki_stage_creat_reference": st,
                "aki_stage_uo_reference": [float("nan")] * 20,
                "aki_stage_rrt_reference": [float("nan")] * 20,
                "creatinine_evidence_status": [
                    "positive" if x else "negative" for x in st
                ],
                "urine_evidence_status": ["not_observed"] * 20,
                "rrt_evidence_status": ["not_observed"] * 20,
            },
            "aki_stage_reference",
            "t",
            unit_validation="ok",
        ),
    }
    cap = SimpleNamespace(
        entry=lambda _db, k: (
            SimpleNamespace(absent_in_capture="absent_row_is_no_event")
            if k == "syn_tx"
            else None
        )
    )
    for obj, attr, val in (
        (tools_data, "_profile", lambda _: prof),
        (
            tools_data,
            "verified_public_demo_raw",
            lambda _: SimpleNamespace(database="miiv"),
        ),
        (
            tools_data,
            "_select_stays",
            lambda *_: (STAYS, {"source_icu_stays": {"n": 20}}),
        ),
        (tools_data, "_screen_dialysis", lambda *_: (STAYS, {"status": "not_used"})),
        (tools_data, "registered_definition", reg),
        (builder_definitions, "registered_definition", reg),
        (tools_data, "concept_declares_event_status", lambda k, _d: k == "syn_tx"),
        (
            tools_data,
            "packaged_treatment_capture_registry",
            lambda: SimpleNamespace(registry=cap),
        ),
        (
            tools_data.icu_mortality,
            "load_icu_death",
            lambda *_, **__: pd.DataFrame(
                {
                    "stay_id": STAYS,
                    "icu_death": [False] * 20,
                    "icu_death_time_hours": [float("nan")] * 20,
                }
            ),
        ),
        (
            tools_data.api,
            "load_concepts",
            lambda ks, **_: {k: bank[k] for k in ([ks] if isinstance(ks, str) else ks)},
        ),
    ):
        monkeypatch.setattr(obj, attr, val)
    return ToolContext(
        session_id="s",
        run_id="r",
        workspace=tmp_path,
        source={"database": "miiv", "path": str(tmp_path)},
        config=EngineConfig(engine="pi"),
        guard_log=tmp_path / "g.jsonl",
    )


def _build(ctx, name, concepts):
    res = receipts.dispatch_recorded(
        "pe_data_build_table", {"name": name, "concepts": concepts}, ctx
    )
    assert res["status"] == "ok", res
    assert res["guard"] == "passed" or (
        res["guard"] == "redacted" and res["data"]["observation_semantics_audit"]
    ), res
    return {d["key"]: d for d in res["data"]["definitions"]}


def _de(val, reason, code):
    return {"value": val, "reason": reason, "code": code}


def test_missing_units_and_unit_validation_recorded(env):
    defs = _build(
        env,
        "u1",
        [
            dict(key=k, window=FULL, aggregation="max", absence="as_recorded")
            for k in ("syn_lab_bare", "syn_lab_full")
        ],
    )
    want = {
        k: _de(None, "no_producer_declaration", f"missing_{k}")
        for k in ("units", "unit_validation")
    }
    assert defs["syn_lab_bare"]["defaults"] == want
    assert all("defaults" not in defs[key] for key in ("syn_lab_full", "population"))
    stored = receipts.read_builder_definitions(env)
    assert {d["key"]: d for d in stored[-1]["definitions"]}["syn_lab_bare"][
        "defaults"
    ] == want


def test_empty_build_skips_missing_producer_declarations(env, monkeypatch):
    monkeypatch.setattr(
        tools_data, "_select_stays", lambda *_: ([], {"source_icu_stays": {"n": 0}})
    )
    monkeypatch.setattr(
        tools_data,
        "_screen_dialysis",
        lambda stays, *_: (stays, {"status": "not_used"}),
    )
    concept = dict(
        key="syn_lab_full", window=FULL, aggregation="max", absence="as_recorded"
    )
    rec = _build(env, "empty", [concept])["syn_lab_full"]
    assert "defaults" not in rec


@pytest.mark.parametrize("clip", [None, {"start": "icu_admission"}, {"end": None}])
def test_default_window_clip_and_as_recorded_absence(env, clip):
    window = WIN if clip is None else {**WIN, "clip": clip}
    rec = _build(
        env, "c1", [{"key": "syn_lab_full", "window": window, "aggregation": "mean"}]
    )["syn_lab_full"]
    assert rec["window"]["clip"]["origin"] == "engine_default"
    assert rec["defaults"] == {
        "window.clip": _de(
            "icu_discharge_or_death", "engine_default", "default_terminal_clip"
        ),
        "absence": _de("as_recorded", "engine_default", "default_as_recorded"),
    }


def test_treatment_absence_typed_code_and_renderer(env):
    rec = _build(env, "t1", [{"key": "syn_tx", "window": FULL, "aggregation": "max"}])[
        "syn_tx"
    ]
    assert not rec["absence_rule"].startswith("⚠") and rec["defaults"] == {
        "absence": _de(
            "assessable_negative", "engine_default", "default_assessable_negative"
        )
    }
    rendered = builder_definitions.render_definitions(
        receipts.read_builder_definitions(env)
    )
    assert (
        "⚠ Default assessable_negative" in rendered
        and "default_assessable_negative" in rendered
    )


def test_kdigo_default_missing_components_and_absence(env):
    d_def = _build(
        env, "k1", [{"key": "kdigo_aki", "window": FULL, "aggregation": "max"}]
    )["kdigo_aki"]
    assert not d_def["absence_rule"].startswith("⚠")
    assert d_def["defaults"] == {
        "absence": _de(
            "assessable_negative", "engine_default", "default_assessable_negative"
        ),
        "missing_components": _de(
            "available_criteria", "engine_default", "default_missing_components"
        ),
    }
    d_exp = _build(
        env,
        "k2",
        [
            {
                "key": "kdigo_aki",
                "window": FULL,
                "aggregation": "max",
                "absence": "assessable_negative",
                "missing_components": "all_required",
            }
        ],
    )["kdigo_aki"]
    assert "defaults" not in d_exp
