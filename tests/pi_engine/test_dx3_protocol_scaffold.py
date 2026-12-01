import json
from dataclasses import replace

import pytest

from easyicu.pi_engine import discovery_safeguards as safeguards
from easyicu.pi_engine import tools_data, tools_results
from easyicu.pi_engine.contracts import (
    EngineConfig,
    ResultsDocument,
    ToolContext,
    ToolResult,
)
from easyicu.pi_engine.registry import dispatch
from tests.support.pi_plan_locks import with_plan_authority


def _context(path, **config):
    return with_plan_authority(ToolContext(
        session_id="synthetic",
        run_id="synthetic",
        workspace=path,
        source={"database": "miiv", "path": str(path / "source")},
        config=EngineConfig(engine="pi", **config),
        guard_log=path / "guard.log",
    ))


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    def fake_build(params, _ctx):
        if params.name == "failed":
            return ToolResult(status="error", summary="Synthetic build failed.")
        path = f"tables/{params.name}.parquet"
        return ToolResult(status="ok", summary="Synthetic build.", data={"path": path})

    monkeypatch.setattr(
        tools_data,
        "TOOLS",
        tuple(
            replace(t, run=fake_build) if t.name == "pe_data_build_table" else t
            for t in tools_data.TOOLS
        ),
    )
    return _context(tmp_path)


def _spec(outcome="death"):
    model = {"outcome": outcome, "covariates": ["age"]}
    return {
        "idea_id": "study",
        "discovery_db": "miiv",
        "kind": "confirmatory",
        "exposure": {"key": "age"},
        "outcome": {"key": outcome},
        "population": {},
        "covariates": [],
        "method": {
            "tool": "pe_methods_linear",
            "arguments": {"table_path": "tables/study.parquet", "model": model},
        },
    }


def _build(ctx, concepts=(), outcome="death", name="study"):
    args = {
        "name": name,
        "concepts": [{"key": key} for key in concepts],
        "outcomes": [outcome],
    }
    return dispatch("pe_data_build_table", args, ctx)


@pytest.mark.parametrize(
    "alias",
    [
        "aki_reference",
        "aki_stage_reference",
        "sep3_sofa1",
        "mort_28d",
        "icu_death",
        "charlson",
    ],
)
def test_builder_alias_freezes_and_stays_in_receipt(ctx, alias):
    assert dispatch("pe_spec_freeze", _spec(alias), ctx)["status"] == "ok"
    assert _build(ctx, ("age",), alias)["status"] == "ok"
    path = ctx.workspace / "receipts/discovery.jsonl"
    receipt = json.loads(path.read_text().splitlines()[-1])
    assert receipt["event"] == "build" and receipt["completed"]
    assert alias in receipt["design"]["columns"]
    assert "extra_columns" not in receipt["design"]


@pytest.mark.parametrize(
    ("path", "value", "field"),
    [
        ("discovery_db", "unknown_db", "discovery_db:"),
        ("method.tool", "pe_methods_nonexistent", "method.tool:"),
        ("method.arguments.model", {"outcome": "death"}, "method.arguments.model."),
        (
            "method.arguments.table_path",
            "outside/t.parquet",
            "method.arguments.table_path:",
        ),
        ("outcome.key", "unregistered_synthetic_xyz", "outcome.key:"),
        ("method.arguments.model.outcome", "age", "method.arguments.model:"),
        (
            "negative_control",
            {
                "outcome": {"key": "age"},
                "rationale": "Duplicate key must fail cleanly.",
            },
            "negative_control.outcome.key:",
        ),
    ],
)
def test_freeze_reports_invalid_field(ctx, path, value, field):
    spec = _spec()
    parts = path.split(".")
    parent = spec
    for part in parts[:-1]:
        parent = parent[part]
    parent[parts[-1]] = value
    result = dispatch("pe_spec_freeze", spec, ctx)
    assert result["status"] == "error"
    assert result["error_code"] == "invalid_discovery_spec"
    assert any(item.startswith(field) for item in result["data"]["invalid_fields"])


@pytest.mark.parametrize("concepts", [("age",), ("age", "hr"), ()])
def test_unfrozen_build_scaffold_round_trips_to_report(ctx, concepts):
    build = _build(ctx, concepts, "mort_28d" if concepts else "death")
    assert (build["status"], build["guard"]) == ("ok", "passed")
    # S2805/LB-6: the scaffold is guarded separately from the build summary.
    assert build["protocol_advisory"]["protocol_status"] == "missing"
    scaffold = build["protocol_advisory"]["protocol_scaffold"]
    assert dispatch("pe_spec_freeze", scaffold, ctx)["status"] == "ok"
    protocol = safeguards.latest_protocol(ctx)
    assert protocol is not None
    doc = ResultsDocument(
        question="Synthetic",
        database="miiv",
        cohort_flow=[],
        definitions=[],
        estimates=[],
    )
    design = tools_results._render_design(protocol, {"endpoints": {}}, doc, ctx)
    assert "Design not recorded" not in design and "protocol: missing" not in design


def test_unregistered_key_is_rejected_without_echo(ctx):
    spec = _spec()
    spec["covariates"] = [{"key": "subject_id: SYNTHETIC"}]
    result = dispatch("pe_spec_freeze", spec, ctx)
    assert result["error_code"] == "invalid_discovery_spec"
    assert "subject_id: SYNTHETIC" not in json.dumps(result)
    assert any(
        f.startswith("covariates[0].key:") for f in result["data"]["invalid_fields"]
    )


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("tables/1bad.parquet", "invalid table name"),
        ("tables/bad.name.parquet", "invalid table name"),
        # S2805/LB-8: preserve the field and rejection using the tip's error types.
        (None, "Expected string. missing"),
        (False, "Expected string. string_type"),
    ],
)
def test_freeze_reports_table_path_reason(ctx, path, reason):
    spec = _spec()
    arguments = spec["method"]["arguments"]
    if path is None:
        arguments.pop("table_path")
    else:
        arguments["table_path"] = path
    result = dispatch("pe_spec_freeze", spec, ctx)
    assert result["error_code"] == "invalid_discovery_spec"
    assert result["guard"] == "passed"
    expected = f"method.arguments.table_path: {reason}"
    assert result["data"]["invalid_fields"] == [expected]
    assert not (ctx.workspace / "receipts/discovery.jsonl").exists()


def test_freeze_reports_duplicate_columns(ctx):
    spec = _spec() | {"covariates": ["age"]}
    result = dispatch("pe_spec_freeze", spec, ctx)
    expected = "covariates: use distinct analysis columns"
    assert result["data"]["invalid_fields"] == [expected]


def test_long_table_name_scaffolds_distinct_freezable_ideas(ctx):
    name = "cohort_analysis_sensitivity_table_for_icu_outcomes"
    # S2805/LB-6: the scaffold is guarded separately from the build summary.
    first = _build(ctx, ("age",), name=name)["protocol_advisory"]["protocol_scaffold"]
    second = _build(ctx, ("age",), name=name + "_variant")["protocol_advisory"][
        "protocol_scaffold"
    ]
    assert first["idea_id"] != second["idea_id"]
    for scaffold in (first, second):
        assert dispatch("pe_spec_freeze", scaffold, ctx)["status"] == "ok"


@pytest.mark.parametrize("scenario", ["frozen", "disabled", "failed"])
def test_other_build_paths_omit_scaffold(ctx, scenario):
    if scenario == "frozen":
        assert dispatch("pe_spec_freeze", _spec(), ctx)["status"] == "ok"
    if scenario == "disabled":
        ctx = _context(ctx.workspace, disabled_tool_groups=("safeguards",))
    result = _build(ctx, ("age",), name="failed" if scenario == "failed" else "study")
    assert result["status"] == ("error" if scenario == "failed" else "ok")
    # S2805/LB-6: inspect the advisory field when present.
    assert {"protocol_status", "protocol_scaffold"}.isdisjoint(
        result.get("protocol_advisory", {})
    )
