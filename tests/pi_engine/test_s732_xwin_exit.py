"""Regression and boundary tests for X168 and X171."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from test_g4bb1_population_context import criterion

from easyicu.pi_engine import tools_data
from easyicu.pi_engine import discovery_safeguards as discovery
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded, read_builder_definitions
from easyicu.research_agent.trajectory import contract, panel
from easyicu.table import ICUTable
from tests.support.pi_plan_locks import with_plan_authority

_TABLE, _W0_24, _W0_48 = (
    "tables/panel.parquet",
    {"start_hours": 0, "end_hours": 24},
    {"start_hours": 0, "end_hours": 48},
)
_MODEL = {"variables": ["hr"], "group_by": "sex", "group_levels": ["0", "1"]}
_C_W = "cohort_whole_stay_substitution"
_C_M = "cohort_predicate_window_mismatch"
_C_U = "cohort_predicate_non_hour_unit"
_LM_DAYS = {"hours": 24, "time_columns": {"los_icu": "days"}}
pytest_plugins = ["test_g4bb1_population_context"]


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    stays = [f"syn-{i}" for i in range(40)]
    obs = [
        (s, h, 70 + 20 * (i % 2) + off)
        for h, off in [(0, 0), (24, 8)]
        for i, s in enumerate(stays)
    ]

    def load(key, **_):
        if key == "sex":
            df = pd.DataFrame(
                [(s, i % 2) for i, s in enumerate(stays)], columns=["stay_id", "sex"]
            )
            return {"sex": ICUTable(df, id_columns=["stay_id"])}
        df = pd.DataFrame(obs, columns=["stay_id", "charttime", key])
        return {key: ICUTable(df, id_columns=["stay_id"], index_column="charttime")}

    demo = SimpleNamespace(database="miiv")
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: demo)
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (stays, {}))
    monkeypatch.setattr(tools_data, "_terminal_clip", lambda *_, **__: (None, None))
    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    src = {"database": "miiv", "path": str(tmp_path), "format": "parquet"}
    return with_plan_authority(ToolContext(
        "s", "r", tmp_path, src, EngineConfig(engine="pi"), tmp_path / "g.log"
    ))


def _col(key, a=None, b=None, agg="mean"):
    if a is None:
        return {"key": key}
    return {
        "key": key,
        "window": {"start_hours": a, "end_hours": b},
        "aggregation": agg,
    }


def _crit(win=_W0_24, **extra):
    return {"key": "sep3", "action": "include", "window": win, **extra}


def _record(ctx):
    est = dict(id="p", label="HR", measure="HR", method="cox", estimate=1.1)
    est |= dict(ci_low=0.9, ci_high=1.3, n=40, events=20)
    defs = [{"role": "exposure", "key": "hr"}, {"role": "outcome", "key": "icu_death"}]
    args = dict(
        question="Syn study.", database="miiv", definitions=defs, estimates=[est]
    )
    assert dispatch_recorded("pe_results_record", args, ctx)["status"] == "ok"


def _write(ctx, build):
    path = ctx.workspace / "receipts" / "analysis_calls.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"builder_definitions": [build], "analyses": []}))


def _timing_codes(ctx):
    res = dispatch_recorded("pe_validators_timing", {"from_records": True}, ctx)
    assert res["status"] == "ok" and res.get("guard") != "blocked"
    return {f["code"]: f["severity"] for f in res["data"]["findings"]}


def _freeze(ctx, monkeypatch, idea, *, pop=None, outcome=None, covs=()):
    monkeypatch.setattr(discovery, "_registered_keys", lambda: {"sex", "hr", "sep3"})
    method = {
        "tool": "pe_methods_describe",
        "arguments": {"table_path": _TABLE, "model": _MODEL},
    }
    spec = {
        "idea_id": idea,
        "discovery_db": "miiv",
        "kind": "descriptive",
        "population": pop or {},
        "exposure": _col("sex"),
        "outcome": outcome or _col("hr", 0, 24),
        "covariates": list(covs),
        "method": method,
    }
    res = dispatch_recorded("pe_spec_freeze", spec, ctx)
    assert res["status"] == "ok", res
    return res["data"]["sha256"]


_BAD_CASES = [
    (_crit("stay-level"), None, None, _C_W),
    (_crit(representation_transform="whole_stay_any_truthy"), None, None, _C_W),
    (_crit(source_column="sep3_whole_stay"), None, None, _C_W),
    (_crit(column="sep3"), {"key": "sep3", "window": "stay-level"}, None, _C_W),
    (_crit(_W0_48), None, None, _C_M),
    (_crit(source_window=_W0_48), None, None, _C_M),
    (_crit(event_time_unit="days"), None, None, _C_U),
    (_crit({**_W0_24, "basis": "minutes_from_icu_admission"}), None, None, _C_U),
    (_crit({**_W0_24, "unit": ""}), None, None, _C_U),
    (_crit(event_time_column="los_icu"), None, _LM_DAYS, _C_U),
    (_crit({**_W0_24, "start_hours": True}), None, None, _C_M),
    (_crit({"start_hours": 0}), None, None, _C_M),
    (_crit() | {"key": " "}, None, None, _C_M),
]


@pytest.mark.parametrize(("crit", "extra_def", "lm", "expected"), _BAD_CASES)
def test_x168_rejects_bad_predicates(ctx, monkeypatch, crit, extra_def, lm, expected):
    pop = {"criteria": [{**_crit(), "missing_policy": "exclude"}]}
    _freeze(ctx, monkeypatch, "xwin_bad", pop=pop)
    rules = {"criteria": {"c1": crit}, **({"landmark": lm} if lm else {})}
    defs = [{"key": "population", "population_rules": rules}, _col("hr", 0, 24)]
    if extra_def:
        defs.append(extra_def)
    _record(ctx)
    _write(ctx, {"path": _TABLE, "definitions": defs})
    assert _timing_codes(ctx).get(expected) == "error"


def test_x168_accepts_valid_legacy_metadata(ctx, monkeypatch):
    pop = {"criteria": [{**_crit(), "missing_policy": "exclude"}]}
    _freeze(ctx, monkeypatch, "xwin_ok", pop=pop)
    win = {**_W0_24, "basis": "hours from ICU admission", "unit": " Hours "}
    defs = [
        {
            "key": "population",
            "population_rules": {"criteria": {"c1": _crit(win, source_column="hr")}},
        },
        {"key": "hr", "units": "bpm", "window": _W0_24},
    ]
    _record(ctx)
    _write(ctx, {"path": _TABLE, "definitions": defs})
    assert not (_timing_codes(ctx).keys() & {_C_W, _C_M, _C_U})


@pytest.mark.parametrize(
    ("metadata", "mismatch"),
    [
        ({"basis": " hours-from-ICU-admission ", "clip": {"end": "none"}}, False),
        ({"basis": "hours_from_hospital_admission"}, True),
        ({"origin": "hospital admission"}, True),
        ({"clip": {"start": "icu_admission"}}, True),
        ({"clip": {"end": "icu_discharge"}}, True),
    ],
)
def test_x168_compares_frozen_origin_and_clip(ctx, monkeypatch, metadata, mismatch):
    window = {"start_hours": -6, "end_hours": 6}
    _freeze(
        ctx,
        monkeypatch,
        "window_identity",
        pop={"criteria": [_crit(window, missing_policy="exclude")]},
    )
    rules = {"criteria": {"c1": _crit(window | metadata)}}
    _record(ctx)
    _write(ctx, {"path": _TABLE, "population_rules": rules, "definitions": []})
    assert (_timing_codes(ctx).get(_C_M) == "error") is mismatch


@pytest.mark.parametrize(
    "applied_field", ["source_window", "column_window", "definition"]
)
@pytest.mark.parametrize(
    ("metadata", "mismatch"),
    [
        ({}, False),
        ({"basis": " Hours-from-ICU-admission ", "clip": {"end": " None "}}, False),
        ({"basis": "hours_from_hospital_admission"}, True),
        ({"origin": "first eligible event"}, True),
        ({"clip": {"start": "icu_admission"}}, True),
        ({"clip": {"end": "icu_discharge"}}, True),
        ({"clip": {"start": " "}}, True),
        ({"clip": []}, True),
        ({"start_hours": None}, True),
    ],
)
def test_x168_compares_applied_window(
    ctx, monkeypatch, applied_field, metadata, mismatch
):
    window = {"start_hours": -6, "end_hours": 6}
    _freeze(
        ctx,
        monkeypatch,
        "applied_window",
        pop={"criteria": [_crit(window, missing_policy="exclude")]},
    )
    row = _crit(window, source_column="hr")
    applied = window | metadata
    defs = []
    if applied_field == "definition":
        defs.append({"key": "hr", "window": applied})
    else:
        row[applied_field] = applied
    rules = {"criteria": {"c1": row}}
    _record(ctx)
    _write(ctx, {"path": _TABLE, "population_rules": rules, "definitions": defs})
    assert (_timing_codes(ctx).get(_C_M) == "error") is mismatch


@pytest.mark.parametrize("unit", ["days", " Hours "])
@pytest.mark.parametrize("use_context", [False, True])
def test_x168_reads_named_event_column_units(ctx, unit, use_context):
    row = _crit(source_column="hr", event_time_column="event_at")
    defs = [{"key": "hr", "units": "bpm", "window": _W0_24}]
    build = {
        "path": _TABLE,
        "definitions": defs,
        "population_rules": {"criteria": {"c1": row}},
    }
    if use_context:
        build["population_context"] = {
            "variables": {"event_at": {"timing": "first_positive", "unit": unit}}
        }
    else:
        defs.append({"key": "event_at", "timing": "first_positive", "units": unit})
    _record(ctx)
    _write(ctx, build)
    assert (_timing_codes(ctx).get(_C_U) == "error") is (unit == "days")


@pytest.mark.parametrize("journal_defs", [{}, {"builder_definitions": []}])
def test_x168_legacy_build_matches_method_path_and_time(ctx, journal_defs):
    _record(ctx)
    receipts = ctx.workspace / "receipts"
    receipts.mkdir(exist_ok=True)
    call = {
        "arguments": {"table_path": _TABLE},
        "builder_definition_count": 0,
        "recorded_at": "2026-01-01T00:01:00+00:00",
    }
    (receipts / "analysis_calls.json").write_text(
        json.dumps(journal_defs | {"analyses": [call]})
    )
    selected = {
        "tool": "pe_data_build_table",
        "path": _TABLE,
        "definitions": [],
        "ts": "2026-01-01T00:00:00+00:00",
        "population_rules": {"criteria": {"c1": _crit(event_time_unit="days")}},
    }
    control = {"population_rules": {"criteria": {"c1": _crit(event_time_unit="hours")}}}
    later = selected | control | {"ts": "2026-01-01T00:02:00+00:00"}
    other = selected | control | {"path": "tables/other.parquet"}
    (receipts / "run_receipt.json").write_text(
        json.dumps({"tools_called": [selected, other, later]})
    )
    codes = _timing_codes(ctx)
    assert "definition_window_unavailable" not in codes
    assert codes.get(_C_U) == "error"


def test_x168_checks_the_native_population_receipt(synthetic, monkeypatch):
    ctx = with_plan_authority(synthetic)
    load = tools_data._load_column

    def load_balanced(column, *args, **kwargs):
        frame, metadata = load(column, *args, **kwargs)
        if column.key == "age":
            frame["age"] = frame.index % 2 == 0
        return frame, metadata

    monkeypatch.setattr(tools_data, "_load_column", load_balanced)
    criteria = [criterion("sep3", "include", 6), criterion("rrt", "exclude", 6)]
    criteria[0]["window"].update(start_hours=-6, pre_icu="user_specified")
    _freeze(ctx, monkeypatch, "native", pop={"criteria": criteria})
    _record(ctx)
    active_mismatch = False
    for end, clip in [(6, {}), (3, {}), (6, {"start": "icu_admission"})]:
        window = criteria[0]["window"] | {"end_hours": end, "clip": clip}
        first = criteria[0] | {"window": window}
        args = {
            "name": "panel",
            "concepts": [{"key": "age"}],
            "landmark_hours": 6,
            "population": {"criteria": [first, criteria[1]]},
        }
        result = dispatch_recorded("pe_data_build_table", args, ctx)
        assert result["status"] == "ok", result.get("error_code")
        receipt = read_builder_definitions(ctx)[-1]["population_context"]
        assert receipt["population"]["criteria"][0]["window"]["clip"][
            "start"
        ] == clip.get("start", "none")
        assert (_timing_codes(ctx).get(_C_M) == "error") is active_mismatch
        model = {"strategy": "prevalence", "variables": [{"column": "age"}]}
        args = {"table_path": _TABLE, "model": model}
        result = dispatch_recorded("pe_methods_describe", args, ctx)
        assert result["status"] == "ok", result.get("error_code")
        active_mismatch = end == 3 or bool(clip)
        assert (_timing_codes(ctx).get(_C_M) == "error") is active_mismatch


@pytest.mark.parametrize("peek", [None, "outcome", "covariate"])
def test_x171_classifies_outcome_reads_by_window(ctx, monkeypatch, peek):
    out, cov = _col("hr", 24, 48), _col("hr", 0, 24)
    monkeypatch.setattr(discovery, "_registered_keys", lambda: {"sex", "hr"})
    if peek:
        early = out if peek == "outcome" else cov
        args = {"name": "peek", "concepts": [_col("sex"), early]}
        assert dispatch_recorded("pe_data_build_table", args, ctx)["status"] == "ok"
    digest = _freeze(ctx, monkeypatch, "hr_protocol", outcome=out, covs=[cov])
    args = {"name": "panel", "concepts": [_col("sex"), out, cov]}
    assert dispatch_recorded("pe_data_build_table", args, ctx)["status"] == "ok"
    model = _MODEL | {"variables": [{"column": "hr"}]}
    args = dict(table_path=_TABLE, model=model, idea_id="hr_protocol", spec_hash=digest)
    dispatch_recorded("pe_methods_describe", args, ctx)
    (attempt,) = discovery._ledger(ctx).values()
    early = peek == "outcome"
    assert attempt.status == ("deviation" if early else "frozen")
    assert attempt.changed_fields == (["outcome_read_order"] if early else [])
    assert attempt.outcome_read_order == ("before_freeze" if early else "after_freeze")


def test_x171_rule_elements_preserves_window_concept_key(ctx):
    rep_args = {"name": "rep", "concepts": [_col("hr", 0, 24), _col("hr", 24, 48)]}
    assert dispatch_recorded("pe_data_build_table", rep_args, ctx)["status"] == "ok"
    recs = read_builder_definitions(ctx)[-1]["definitions"][1:]
    for entry, name in zip(recs, ("hr_h0_24", "hr_h24_48"), strict=True):
        assert entry["key"] == name and entry["window"]["concept_key"] == "hr"
        copied = entry["rule_elements"]["window"]["value"]
        assert copied["concept_key"] == "hr" and copied is not entry["window"]
    one_args = {"name": "one", "concepts": [_col("hr", 0, 24)]}
    single = dispatch_recorded("pe_data_build_table", one_args, ctx)
    assert single["status"] == "ok"
    rec = single["data"]["definitions"][1]
    assert "concept_key" not in rec["window"]
    assert "concept_key" not in rec["rule_elements"]["window"]["value"]


@pytest.mark.parametrize(
    ("start", "end"), [(-24, 0), (0, 24), (1e-5, 12), (12, 24), (-1.5e-5, 12.5)]
)
def test_x171_trajectory_bounds_signed_and_scientific(start, end):
    name = panel.fixed_window_column_name("hr", start, end)
    vals = pd.Series([70.0, 80.5])
    meta = contract.infer_fixed_window_trajectory_metadata(
        column_name=name, values=vals, source_scale="continuous"
    )
    assert meta is not None and meta.family == "hr"
    assert meta.window_start_hours == pytest.approx(start)
    assert meta.window_end_hours == pytest.approx(end)
    assert meta.window_width_hours == pytest.approx(end - start)


@pytest.mark.parametrize(
    "bad", ["hr_h24_0", "hr_h0_1e999", "hr_h1e_24", "hr_h--1_24", "", None]
)
def test_x171_trajectory_bounds_rejects_invalid(bad):
    vals = pd.Series([70.0])
    got = contract.infer_fixed_window_trajectory_metadata(
        column_name=bad, values=vals, source_scale="continuous"
    )
    assert got is None
