"""X210 checks at the registered PI entry points using synthetic metadata."""

import json
from dataclasses import replace

import pandas as pd
import pytest

from easyicu.pi_engine import tools_data, tools_methods
from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ToolResult
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.registry import dispatch
import test_f43_recorded_trial as recorded_trial

synthetic_trial = recorded_trial.synthetic_trial


@pytest.fixture
def ctx(tmp_path):
    workspace = tmp_path / "workspace"
    private = tmp_path / "private"
    workspace.mkdir()
    private.mkdir()
    return ToolContext(
        "synthetic",
        "synthetic",
        workspace,
        {"database": "miiv", "path": str(tmp_path / "source")},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
        private_dir=private,
    )


@pytest.fixture
def source_gate(monkeypatch):
    return _observe_source_gate(monkeypatch)


def _observe_source_gate(monkeypatch):
    visited = []

    def unverified(_):
        visited.append(True)
        return None

    monkeypatch.setattr(tools_data, "verified_public_demo_raw", unverified)
    monkeypatch.setattr(
        tools_data, "_select_stays", lambda *_: pytest.fail("extraction began")
    )
    return visited


@pytest.fixture
def frozen_trial(ctx, synthetic_trial, monkeypatch):
    synthetic_ctx, _ = synthetic_trial
    ctx = replace(ctx, source=synthetic_ctx.source)
    assert recorded_trial.build(ctx, name="study")["status"] == "ok"
    spec = recorded_trial.protocol() | {"idea_id": "study", "question": _FIXED}
    spec["method"]["arguments"]["table_path"] = "tables/study.parquet"
    assert recorded_trial.freeze(ctx, spec)["status"] == "ok"
    return ctx, _observe_source_gate(monkeypatch)


def _freeze(ctx, question, primary, *, table="study", secondary=None, **overrides):
    spec = dict(
        idea_id=table,
        question=question,
        discovery_db="miiv",
        population={},
        exposure={"key": "age"},
        outcome={"key": primary},
        covariates=[],
        method={
            "tool": "pe_methods_linear",
            "arguments": {
                "table_path": f"tables/{table}.parquet",
                "model": {"outcome": primary, "covariates": ["age"]},
            },
        },
    )
    if secondary:
        spec["endpoints"] = [
            dict(
                id="secondary",
                priority="secondary",
                kind="effect",
                measure="RR",
                outcome={"key": secondary},
            )
        ]
    reply = dispatch("pe_spec_freeze", spec | overrides, ctx)
    assert (reply["status"], reply["guard"]) == ("ok", "passed")
    return ctx.workspace / reply["files"][0]


_ICU = "ICU mortality"
_HOSPITAL = "in-hospital mortality"
_FIXED = "28-day mortality"
_BOTH = "ICU and in-hospital mortality"


@pytest.mark.parametrize(
    "question,primary,built,secondary,refused",
    [
        (_ICU, "death", ["death"], None, True),
        (_HOSPITAL, "icu_death", ["icu_death"], None, True),
        (_FIXED, "mort_90d", ["mort_90d"], None, True),
        (_FIXED, "mort_28d", ["mort_90d"], None, True),
        (_FIXED, "mort_28d", ["followup_days_28d"], None, True),
        (
            "28-day in-hospital mortality",
            "death",
            ["death", "mort_28d"],
            "mort_28d",
            True,
        ),
        (_BOTH, "icu_death", ["icu_death"], "death", True),
        (_BOTH, "icu_death", ["death", "icu_death"], "death", False),
        (
            f"{_ICU} and {_FIXED}",
            "icu_death",
            ["icu_death", "mort_28d"],
            "mort_28d",
            False,
        ),
        ("three-month mortality", "mort_90d", ["mort_90d"], None, False),
        (_HOSPITAL, "death", ["death"], None, False),
        (
            "mortality in ICU patients after a 7-day course",
            "death",
            ["death"],
            None,
            False,
        ),
        (_ICU, "icu_death", [], None, False),
    ],
)
def test_frozen_endpoint_clearance(
    ctx, source_gate, question, primary, built, secondary, refused
):
    _freeze(ctx, f"Does age predict {question}?", primary, secondary=secondary)
    # A frozen sibling with a different question must never decide this build.
    _freeze(ctx, "Does age predict 365-day mortality?", "mort_365d", table="sibling")
    args = {"name": "study", "concepts": [{"key": key} for key in ["age", *built]]}
    result = dispatch("pe_data_build_table", args, ctx)
    assert (result["status"], result["guard"]) == ("error", "passed")
    assert result["files"] == []
    assert bool(source_gate) is not refused
    if refused:
        assert result["error_code"] == "pe_outcome_definition_mismatch"
    else:
        assert result["summary"] == "A verified, bound analysis source is required."


@pytest.mark.parametrize("corrupt", [False, True])
def test_missing_or_corrupt_frozen_authority_refuses_before_source(
    ctx, source_gate, corrupt
):
    path = _freeze(ctx, "Does age predict 28-day mortality?", "mort_28d")
    if corrupt:
        path.write_text("{", encoding="utf-8")
    else:
        path.unlink()
    args = {"name": "study", "outcomes": ["mort_28d"]}
    result = dispatch("pe_data_build_table", args, ctx)
    assert (result["error_code"], result["guard"]) == ("plan_lock_mismatch", "blocked")
    assert not source_gate


@pytest.mark.parametrize("end,refused", [(6, False), (7, True)])
def test_target_trial_predicate_is_bound_to_time_zero(ctx, end, refused):
    context = dict(
        research_question="Does early vasopressor treatment change 28-day mortality in shock?",
        cohort=dict(cohort_name="synthetic", database="miiv", n_stays=100),
        variables=[
            {
                "name": "shock",
                "dtype": "int64",
                "analysis_window": f"icu_admission[0,{end}]h",
                "observed_domain": {"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            }
        ],
    )
    criterion = dict(
        id="c1",
        quote="shock",
        source="question",
        role="include",
        kind="condition_present",
        concepts_all_of=["shock"],
        window={"start_hours": 0, "end_hours": end},
    )
    stated = {"source": "question"}
    trial = dict(
        treatment=dict(
            stated,
            quote="early vasopressor",
            concepts=["vaso_ind", "other_vaso"],
            treatment_class="vasoactive",
        ),
        strategies=dict(
            stated,
            quote="early vs defer",
            initiate_label="early",
            defer_label="defer",
        ),
        time_zero=dict(stated, quote="Six hours", hours_after_icu_admission=6),
        grace_period=dict(stated, quote="One day", hours=24),
        outcome=dict(stated, quote="28-day mortality", endpoint="mort_28d"),
        indication=dict(stated, quote="shock", criterion_ids=["c1"]),
    )
    result = dispatch(
        "pe_validators_target_trial",
        {
            "context": context,
            "population": {"criteria": [criterion]},
            "trial": trial,
        },
        ctx,
    )
    assert (result["status"], result["guard"]) == ("ok", "passed")
    details = {item["location"] for item in result["data"]["findings"]}
    finding = "analysis_plan/target_trial/element/tte_eligibility_after_time_zero"
    assert (finding in details) is refused


def _build(ctx, keys, **overrides):
    args = {"name": "study", "concepts": [{"key": key} for key in keys]}
    return dispatch("pe_data_build_table", args | overrides, ctx)


def _denial(result, code="pe_outcome_definition_mismatch"):
    assert (result["status"], result["error_code"], result["guard"]) == (
        "error", code, "passed",
    )
    assert result["data"] == {}
    assert result["files"] == []


@pytest.mark.parametrize(
    "question,primary,secondary,concepts,outcomes",
    [
        (_ICU, "death", "icu_death", ["age", "death", "icu_death"], []),
        (_FIXED, "mort_90d", "mort_28d", ["age", "mort_90d", "mort_28d"], []),
        (_FIXED, "mort_28d", None, ["age"], ["mort_28d", "mort_90d"]),
        (_FIXED, "mort_28d", "mort_90d", ["age"], ["mort_28d", "mort_90d"]),
        (_FIXED, "mort_28d", None, ["age", "mort_90d_assumption_based"], []),
        (_FIXED, "mort_28d", None, ["age"], ["mort_90d_assumption_based"]),
        (
            "Estimate 28-day mortality. At 6 and 12 hours, predict death in the next 7 days.",
            "mort_90d", None, ["age"], ["mort_90d"],
        ),
        (
            "At 6 and 12 hours, predict death in the next 28 days.",
            "mort_28d", None, ["age"], ["mort_28d"],
        ),
    ],
)
def test_all_built_mortality_roles_must_match(ctx, source_gate, question, primary, secondary, concepts, outcomes):
    _freeze(ctx, question, primary, secondary=secondary)
    _denial(_build(ctx, concepts, outcomes=outcomes))
    assert not source_gate


def test_matching_static_and_registered_assumption_endpoint(ctx, source_gate):
    _freeze(
        ctx, "Estimate 28-day mortality. At 6 and 12 hours, predict death in the next 7 days.",
        "mort_28d_assumption_based",
    )
    result = _build(ctx, ["age"], outcomes=["mort_28d_assumption_based"])
    assert result["summary"] == "A verified, bound analysis source is required."
    assert source_gate


def test_renamed_table_and_newer_blank_freeze_cannot_escape_authority(ctx, source_gate):
    _freeze(ctx, _FIXED, "mort_28d", idea_id="original")
    _denial(
        _build(ctx, ["mort_90d"], name="renamed"),
        "pe_outcome_authority_unavailable",
    )
    _freeze(ctx, None, "mort_90d", idea_id="newer")
    _denial(_build(ctx, ["mort_90d"]))
    assert not source_gate


def test_column_clearance_skips_corrupt_unrelated_freeze(ctx):
    from easyicu.pi_engine.restricted_clearance import column_clearance

    sibling = _freeze(ctx, "90-day mortality", "mort_90d", table="sibling")
    _freeze(ctx, _FIXED, "mort_28d")
    table = "tables/study.parquet"
    assert column_clearance(ctx, table, ["mort_28d"]) is None
    assert column_clearance(ctx, table, ["mort_90d"]).error_code == "pe_outcome_definition_mismatch"
    sibling.write_text("{", encoding="utf-8")
    assert column_clearance(ctx, table, ["mort_28d"]) is None
    assert column_clearance(ctx, table, ["mort_90d"]).error_code == "pe_outcome_definition_mismatch"


@pytest.mark.parametrize("duration,include,allowed", [
    ("followup_days_28d", True, True),
    ("followup_days_28d", False, False),
    ("followup_days_90d", True, False),
])
def test_fixed_survival_requires_its_paired_followup(ctx, source_gate, duration, include, allowed):
    _freeze(
        ctx, "Estimate survival to day 28.", "mort_28d", covariates=[duration],
        method={"tool": "pe_methods_cox", "arguments": {
            "table_path": "tables/study.parquet",
            "model": {"event": "mort_28d", "duration": duration, "covariates": ["age"]},
        }},
    )
    result = _build(ctx, ["age", "mort_28d", *([duration] if include else [])])
    assert bool(source_gate) is allowed
    if not allowed:
        _denial(result)


def _criterion(key, end):
    return {"action": "include", "key": key, "window": {"start_hours": 0, "end_hours": end},
            "missing_policy": "complete_case"}


@pytest.mark.parametrize("end", [6, 7])
def test_build_uses_frozen_trial_time_zero_before_source(frozen_trial, end):
    ctx, source_gate = frozen_trial
    result = _build(ctx, ["age"], landmark_hours=7, population={"criteria": [_criterion("sep3", end)]})
    assert bool(source_gate) is (end == 6)
    if end == 7:
        _denial(result, "pe_criterion_window")


def test_denied_build_does_not_persist_unregistered_criterion(ctx, source_gate):
    from easyicu.pi_engine.discovery_safeguards import _BINDINGS

    marker = "synthetic free text criterion"
    _freeze(ctx, _FIXED, "mort_28d")
    _denial(_build(ctx, ["mort_90d"], population={"criteria": [_criterion(marker, 1)]}))
    assert marker not in (ctx.workspace / _BINDINGS).read_text()
    assert not source_gate


@pytest.mark.parametrize("role,end", [("inclusions", 6), ("inclusions", 7), ("exclusions", 7)])
def test_clone_censor_eligibility_uses_recorded_window(ctx, monkeypatch, role, end):
    from easyicu.pi_engine.tools_methods_tte import ccw

    path = "tables/study.parquet"
    monkeypatch.setattr(tools_data, "_run_build_table", lambda *_: ToolResult(
        status="ok", summary="Synthetic build.", files=[path],
    ))
    build = {"name": "study", "concepts": [
        {"key": "sep3", "aggregation": "any", "window": {"start_hours": 0, "end_hours": end}}
    ]}
    assert dispatch_recorded("pe_data_build_table", build, ctx)["status"] == "ok"
    monkeypatch.setattr(tools_methods, "_read", lambda *_, **__: (pd.DataFrame(columns=["sep3"]), None))
    visited = []

    def reconcile(*_, **__):
        visited.append(True)
        raise tools_methods._MethodError("Synthetic reconciliation boundary.")

    monkeypatch.setattr(ccw, "reconcile_eligibility", reconcile)
    model = {
        "strategy": "clone_censor",
        "stay_id": "stay_key",
        "onset_hours": "onset",
        "death_hours": "endpoint",
        "icu_exit_hours": "exit",
        "endpoint_observed": "observed",
        "covariates": ["age"],
        "time_zero_hours": 6,
        "grace_period_hours": 24,
        "horizon_hours": 48,
        "onset_window_hours": [-1, 48],
        role: ["sep3"],
    }
    result = dispatch("pe_methods_tte", {"table_path": path, "model": model}, ctx)
    expected = "method_failed" if end == 6 else "method_risk_set_mismatch"
    assert result["error_code"] == expected
    assert result["guard"] == "passed"
    assert bool(visited) is (end == 6)


@pytest.mark.parametrize("path", ["tables/study.parquet", "tables/./study.parquet"])
@pytest.mark.parametrize("endpoint", ["mort_28d", "mort_90d"])
def test_bound_method_checks_cached_endpoint(ctx, monkeypatch, path, endpoint):
    import hashlib

    spec = _freeze(ctx, _FIXED, "mort_28d")
    monkeypatch.setattr(tools_data, "_run_build_table", lambda *_: ToolResult(
        status="ok", summary="Synthetic build.", files=["tables/study.parquet"],
    ))
    assert _build(ctx, ["age", "mort_28d"])["status"] == "ok"
    visited = []

    def read(*_, **__):
        visited.append(True)
        raise tools_methods._MethodError("Synthetic read boundary.")

    monkeypatch.setattr(tools_methods, "_read", read)
    result = dispatch("pe_methods_linear", {
        "table_path": path, "model": {"outcome": endpoint, "covariates": ["age"]},
        "idea_id": "study", "spec_hash": hashlib.sha256(spec.read_bytes()).hexdigest(),
    }, ctx)
    if endpoint == "mort_90d":
        _denial(result)
    assert bool(visited) is (endpoint == "mort_28d")


@pytest.mark.parametrize("endpoint", ["mort_28d", "mort_90d"])
def test_replay_preflights_recorded_authority_before_target_source(ctx, monkeypatch, endpoint):
    import hashlib

    from easyicu.pi_engine import tools_replication

    spec = _freeze(ctx, _FIXED, "mort_28d")
    visited = []
    monkeypatch.setattr(tools_replication, "bind_demo_source", lambda _: visited.append(True))
    call = dict(
        idea_id="study", spec_hash=hashlib.sha256(spec.read_bytes()).hexdigest(),
        table={"name": "study", "outcomes": [endpoint]},
    )
    result = tools_replication._replicate("eicu", ctx, call, {}, None)
    expected = "no_verified_source" if endpoint == "mort_28d" else "pe_outcome_definition_mismatch"
    assert result.reason == expected
    assert bool(visited) is (endpoint == "mort_28d")


# Round 2: authority comes from the table's own immutable freeze, never caller names.
@pytest.mark.parametrize("stated", [True, False])
def test_blank_freeze_beside_stated_study_cannot_authorize(ctx, source_gate, stated):
    if stated:
        _freeze(ctx, _FIXED, "mort_28d")
    _freeze(ctx, None, "mort_90d", table="renamed")
    result = _build(ctx, ["age", "mort_90d"], name="renamed")
    assert bool(source_gate) is not stated
    if stated:
        _denial(result, "pe_outcome_authority_unavailable")


@pytest.mark.parametrize("end", [6, 7])
def test_unfrozen_table_eligibility_uses_every_frozen_trial(frozen_trial, end):
    ctx, source_gate = frozen_trial
    result = _build(ctx, ["age"], name="renamed", landmark_hours=7,
                    population={"criteria": [_criterion("sep3", end)]})
    assert bool(source_gate) is (end == 6)
    if end == 7:
        _denial(result, "pe_criterion_window")


@pytest.mark.parametrize("question", [
    "Estimate survival to day 28.", "Does age change the hazard of 28-day mortality?",
])
def test_survival_question_requires_frozen_followup(ctx, source_gate, question):
    _freeze(ctx, question, "mort_28d")
    _denial(_build(ctx, ["age", "mort_28d"]))
    assert not source_gate


def test_landmark_clause_horizon_is_not_an_admission_endpoint(ctx, source_gate):
    _freeze(ctx, "At 6 and 12 hours, predict 28-day mortality over the next 28 days.", "mort_28d")
    _denial(_build(ctx, ["age", "mort_28d"]))
    assert not source_gate


def _synthetic_build(monkeypatch):
    monkeypatch.setattr(tools_data, "_run_build_table", lambda *_: ToolResult(
        status="ok", summary="Synthetic build.", files=["tables/study.parquet"],
    ))


def test_corrupt_sibling_freeze_entry_does_not_change_successful_build(ctx, monkeypatch):
    from easyicu.pi_engine.discovery_safeguards import _BINDINGS, assert_plan_lock_byte_identity
    from easyicu.pi_engine.restricted_clearance import column_clearance

    _freeze(ctx, "90-day mortality", "mort_90d", table="sibling")
    _freeze(ctx, _FIXED, "mort_28d")
    table = "tables/study.parquet"
    assert column_clearance(ctx, table, ["mort_28d"]) is None
    before = assert_plan_lock_byte_identity(ctx)
    bindings = ctx.workspace / _BINDINGS
    sibling, study = bindings.read_text(encoding="utf-8").splitlines()
    row = json.loads(sibling)
    row["timestamp"] = None
    bindings.write_text(f"{json.dumps(row)}\n{study}\n", encoding="utf-8")

    assert assert_plan_lock_byte_identity(ctx) == before
    assert column_clearance(ctx, table, ["mort_28d"]) is None
    _synthetic_build(monkeypatch)
    result = _build(ctx, ["age", "mort_28d"])
    assert (result["status"], result["guard"]) == ("ok", "passed")


def test_corrupt_sibling_plan_lock_refuses_build(ctx, monkeypatch):
    from easyicu.webserver.pi_copilot.projections import project_pi_replay_event

    _freeze(ctx, _FIXED, "mort_28d")
    _freeze(ctx, "90-day mortality", "mort_90d", table="sibling")
    (ctx.private_dir / "plan_locks/sibling.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr(tools_data, "_run_build_table", lambda *_: pytest.fail("build ran"))

    result = _build(ctx, ["age", "mort_28d"])
    assert (result["status"], result["error_code"], result["guard"]) == (
        "error", "plan_lock_mismatch", "blocked",
    )
    assert not result["files"]
    assert result["data"]["forward_action"] == "restore_frozen_plan"
    event = {
        "type": "tool_end", "tool_name": "pe_data_build_table",
        "status": result["status"], "code": result["error_code"],
    }
    for live in (True, False):
        assert project_pi_replay_event(event, live=live)["forward_action"] == "restore_frozen_plan"
        assert "forward_action" not in project_pi_replay_event(event | {"status": "ok"}, live=live)


@pytest.mark.parametrize("binding", ["blank_sibling", "unknown", "unlabelled", "corrupt", "corrupt_newer", "control"])
def test_cached_method_authority_is_the_table_freeze(ctx, monkeypatch, binding):
    import hashlib

    from easyicu.pi_engine.restricted_clearance import method_clearance

    spec = _freeze(ctx, _FIXED, "mort_28d")
    _synthetic_build(monkeypatch)
    assert _build(ctx, ["age", "mort_28d"])["status"] == "ok"
    call = {"idea_id": "study", "spec_hash": hashlib.sha256(spec.read_bytes()).hexdigest()}
    if binding == "blank_sibling":
        newer = _freeze(ctx, None, "mort_90d", idea_id="newer")
        call = {"idea_id": "newer", "spec_hash": hashlib.sha256(newer.read_bytes()).hexdigest()}
    elif binding in ("unknown", "unlabelled"):
        call = {"idea_id": "unknown"} if binding == "unknown" else {}
    elif binding == "corrupt":
        spec.write_text("{", encoding="utf-8")
    elif binding == "corrupt_newer":
        _freeze(ctx, None, "mort_28d", idea_id="newer").write_text("{", encoding="utf-8")
        call = {"idea_id": "newer"}
    visited = []

    def read(*_, **__):
        visited.append(True)
        raise tools_methods._MethodError("Synthetic read boundary.")

    monkeypatch.setattr(tools_methods, "_read", read)
    endpoint = "mort_28d" if binding in ("control", "corrupt", "corrupt_newer") else "mort_90d"
    model = {"outcome": endpoint, "covariates": ["age"]}
    args = {"table_path": "tables/study.parquet", "model": model} | call
    result = dispatch("pe_methods_linear", args, ctx)
    assert bool(visited) is (binding == "control")
    if binding.startswith("corrupt"):
        assert (result["error_code"], result["guard"]) == ("plan_lock_mismatch", "blocked")
        assert method_clearance(ctx, args).error_code == "pe_outcome_authority_unavailable"
    elif binding != "control":
        _denial(result)


def test_replay_ignores_a_newer_blank_binding(ctx, monkeypatch):
    import hashlib

    from easyicu.pi_engine import tools_replication

    _freeze(ctx, _FIXED, "mort_28d")
    newer = _freeze(ctx, None, "mort_90d", idea_id="newer")
    visited = []
    monkeypatch.setattr(tools_replication, "bind_demo_source", lambda _: visited.append(True))
    call = dict(idea_id="newer", spec_hash=hashlib.sha256(newer.read_bytes()).hexdigest(),
                table={"name": "study", "outcomes": ["mort_90d"]})
    result = tools_replication._replicate("eicu", ctx, call, {}, None)
    assert (result.reason, visited) == ("pe_outcome_definition_mismatch", [])


@pytest.mark.parametrize("case,expected", [
    ("unrecorded_late", "method_risk_set_mismatch"),
    ("alias_early", "method_failed"),
    ("alias_late", "method_risk_set_mismatch"),
    ("corrupt_receipts", "method_risk_set_mismatch"),
])
def test_clone_censor_eligibility_reads_the_build_receipt(ctx, monkeypatch, case, expected):
    from easyicu.pi_engine.discovery_safeguards import _BINDINGS
    from easyicu.pi_engine.tools_methods_tte import ccw

    ends = {"unrecorded_late": [(0, 7)], "alias_early": [(0, 3), (3, 6)], "alias_late": [(0, 3), (3, 7)]}
    build = {"name": "study", "concepts": [
        {"key": "sep3", "aggregation": "any", "window": {"start_hours": s, "end_hours": e}}
        for s, e in ends.get(case, [(0, 6)])
    ]}
    _synthetic_build(monkeypatch)
    if case == "corrupt_receipts":
        # Without the observer the method itself must refuse an unreadable receipt.
        config = ctx.config.model_copy(update={"disabled_tool_groups": ("safeguards",)})
        ctx = replace(ctx, config=config)
        (ctx.workspace / _BINDINGS).parent.mkdir(parents=True)
        (ctx.workspace / _BINDINGS).write_text("{\n", encoding="utf-8")
    builder = dispatch if case == "unrecorded_late" else dispatch_recorded
    assert builder("pe_data_build_table", build, ctx)["status"] == "ok"
    mask = tools_data._output_names(tools_data.BuildTableParams.model_validate(build).concepts)[-1]
    monkeypatch.setattr(tools_methods, "_read", lambda *_, **__: (pd.DataFrame(columns=[mask]), None))
    visited = []

    def reconcile(*_, **__):
        visited.append(True)
        raise tools_methods._MethodError("Synthetic reconciliation boundary.")

    monkeypatch.setattr(ccw, "reconcile_eligibility", reconcile)
    model = {
        "strategy": "clone_censor", "stay_id": "stay_key", "onset_hours": "onset",
        "death_hours": "endpoint", "icu_exit_hours": "exit", "endpoint_observed": "observed",
        "covariates": ["age"], "time_zero_hours": 6, "grace_period_hours": 24,
        "horizon_hours": 48, "onset_window_hours": [-1, 48], "inclusions": [mask],
    }
    args = {"table_path": "tables/./study.parquet", "model": model}
    result = dispatch("pe_methods_tte", args, ctx)
    if case == "corrupt_receipts":
        assert (result["error_code"], result["guard"]) == ("plan_lock_mismatch", "blocked")
        tool = next(tool for tool in tools_methods.TOOLS if tool.name == "pe_methods_tte")
        assert tool.run(tool.params.model_validate(args), ctx).error_code == expected
    else:
        assert (result["error_code"], result["guard"]) == (expected, "passed")
    assert bool(visited) is (expected == "method_failed")
