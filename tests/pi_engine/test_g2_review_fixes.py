import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_m1c_results import COMPLETE_MANUSCRIPT

from easyicu.pi_engine import discovery_safeguards, registry
from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ToolResult
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.contracts.product_files import EMPTY_BIBTEX
from tests.support.pi_plan_locks import with_plan_authority


@pytest.fixture
def ctx(tmp_path):
    for directory in ("manuscript", "results", "receipts", "deliverables"):
        (tmp_path / directory).mkdir()
    for name in ("manuscript.md", "manuscript.pdf", "references.bib"):
        (tmp_path / "manuscript" / name).write_text("% synthetic\n" if name.endswith(".bib") else "synthetic")
    (tmp_path / "manuscript/manuscript.md").write_text(COMPLETE_MANUSCRIPT)
    return with_plan_authority(ToolContext(
        "session",
        "run",
        tmp_path,
        {"database": "miiv"},
        EngineConfig(engine="pi"),
        tmp_path / "guard",
    ))


def estimate(key="fit_response_term", **overrides):
    return {
        "id": key,
        "label": "intervention",
        "measure": "OR",
        "method": "synthetic",
        "model_id": "fit_response",
        "estimate": 1.4,
        **overrides,
    }


def record(ctx, *estimates):
    return dispatch(
        "pe_results_record",
        {"question": "Synthetic contrast", "database": "miiv", "estimates": list(estimates)},
        ctx,
    )


def freeze(ctx, monkeypatch, *endpoints):
    monkeypatch.setattr(discovery_safeguards, "_registered", lambda *args: True)
    result = dispatch(
        "pe_spec_freeze",
        {
            "idea_id": "synthetic",
            "discovery_db": "miiv",
            "population": {},
            "exposure": {"key": "intervention"},
            "outcome": {"key": "response"},
            "covariates": [],
            "method": {
                "tool": "pe_methods_logistic",
                "arguments": {
                    "table_path": "tables/synthetic.parquet",
                    "model": {"outcome": "response", "covariates": ["intervention"]},
                },
            },
            "endpoints": [
                {
                    "priority": "primary",
                    "kind": "effect",
                    "outcome": {"key": "response"},
                    "exposure": "intervention",
                    "measure": "OR",
                    **item,
                }
                for item in endpoints
            ],
        },
        ctx,
    )
    assert result["status"] == "ok"


def stub_tool(monkeypatch, name, result):
    all_tools = registry.all_tools
    monkeypatch.setattr(
        registry,
        "all_tools",
        lambda config: tuple(
            replace(spec, run=lambda _params, _ctx: result) if spec.name == name else spec
            for spec in all_tools(config)
        ),
    )


def stub_analysis(monkeypatch, name, row):
    if name.startswith("pe_sandbox_"):
        data = {"aggregates": {row["id"]: {"estimate": 1.4, "n": 40}}}
    else:
        public_row = {
            key: value for key, value in row.items() if key not in {"endpoint_id", "variant_id"}
        }
        data = {"estimates": [public_row], "tables": []}
    stub_tool(monkeypatch, name, ToolResult(status="ok", summary="Synthetic", data=data))


def export(ctx):
    result = dispatch("pe_export_package", {}, ctx)
    assert result["status"] == "ok"
    return result["data"]


@pytest.mark.parametrize(
    ("tool", "model", "measure"),
    [
        (
            "describe",
            {
                "variables": [{"column": "response"}],
                "group_by": "intervention",
                "group_levels": ["baseline", "enhanced"],
            },
            "proportion",
        ),
    ],
)
def test_method_schema_roles(ctx, monkeypatch, tool, model, measure):
    freeze(ctx, monkeypatch, {"id": "primary", "measure": measure}, {"id": "secondary"})
    row = estimate(measure=measure, endpoint_id="primary")
    name = "pe_methods_" + tool
    stub_analysis(monkeypatch, name, row)
    result = dispatch_recorded(
        name,
        {"table_path": "tables/synthetic.parquet", "model": model, "endpoint_id": "primary"},
        ctx,
    )
    assert result["status"] == "ok"
    unavailable = estimate(
        "unavailable",
        endpoint_id="secondary",
        supported=False,
        estimate=None,
        unsupported_reason="concept_unavailable",
        not_estimable_reason="concept_unavailable",
    )
    assert record(ctx, row, unavailable)["status"] == "ok"
    endpoints = export(ctx)["endpoints"]
    assert endpoints["delivered"] == ["primary"]
    assert endpoints["not_estimable"] == ["secondary"]


def test_regression_confounder_does_not_cover(ctx, monkeypatch):
    freeze(ctx, monkeypatch, {"id": "primary"})
    row = estimate(label="adjustment", endpoint_id="primary")
    name = "pe_methods_logistic"
    stub_analysis(monkeypatch, name, row)
    result = dispatch_recorded(
        name,
        {
            "table_path": "tables/synthetic.parquet",
            "model": {"outcome": "response", "covariates": ["intervention", "adjustment"]},
            "endpoint_id": "primary",
        },
        ctx,
    )
    assert result["status"] == "ok"
    assert record(ctx, row)["status"] == "ok"
    assert export(ctx)["endpoints"]["substituted"] == ["primary"]


def test_first_export_nudges_without_prior_run_artifacts(ctx):
    assert record(ctx, estimate())["status"] == "ok"
    ctx.guard_log.unlink(missing_ok=True)
    receipt = ctx.workspace / "receipts/deliverables.json"
    first = export(ctx)
    assert first["reason"] == "protocol_missing"
    assert first == {k: v for k, v in json.loads(receipt.read_text()).items() if k != "files"}
    second = export(ctx)
    assert second["analysis_status"] == "completed"
    assert second["protocol"] == "missing"


def test_bibliography_recovery_preserves_feedback_and_pending_nudge(ctx):
    assert record(ctx, estimate())["status"] == "ok"
    bibliography = ctx.workspace / "manuscript/references.bib"
    bibliography.write_text(EMPTY_BIBTEX)
    (ctx.workspace / "manuscript/manuscript.md").write_text(COMPLETE_MANUSCRIPT + "## Introduction\nSynthetic.")
    receipt = ctx.workspace / "receipts/deliverables.json"
    assert export(ctx) == {k: v for k, v in json.loads(receipt.read_text()).items() if k != "files"}
    bibliography.write_text("@article{synthetic, title={Synthetic}}")
    assert export(ctx)["reason"] == "protocol_missing"


def test_declared_status_and_reason_cannot_disagree(ctx):
    row = estimate(endpoint_id="primary", n=30, events=5)
    assert record(ctx, {**row, "status": "delivered"})["status"] == "error"
    assert (
        record(
            ctx,
            {
                **row,
                "status": "completed_with_suppression",
                "not_estimable_reason": "insufficient_events",
            },
        )["status"]
        == "error"
    )


def test_cp2_freezes_and_covers_an_unexposed_protocol(ctx, monkeypatch):
    monkeypatch.setattr(discovery_safeguards, "_registered", lambda *args: True)
    name = "pe_methods_describe"
    arguments = {
        "table_path": "tables/synthetic.parquet",
        "model": {
            "variables": [{"column": "response"}],
            "group_by": "context_group",
            "group_levels": ["baseline", "enhanced"],
        },
    }
    spec = {
        "idea_id": "descriptive_original",
        "discovery_db": "miiv",
        "kind": "descriptive",
        "population": {},
        "outcome": {"key": "response"},
        "covariates": [{"key": "context_group"}],
        "method": {"tool": name, "arguments": arguments},
        "estimand": {
            "population_summary": "Eligible observations",
            "contrast": "Observed proportion",
            "measure": "proportion",
            "intercurrent": "Report unavailable measurements",
        },
        "index_time": {"anchor": "icu_admission"},
        "endpoints": [
            {
                "id": "primary",
                "priority": "primary",
                "kind": "descriptive",
                "outcome": {"key": "response"},
                "measure": "proportion",
                "method_tool": name,
            }
        ],
        "sensitivity_variants": [
            {"id": "alternate", "axis": "missingness", "change": "Use eligible complete records"}
        ],
    }
    assert dispatch("pe_spec_freeze", spec, ctx)["status"] == "ok"
    amended = {**spec, "idea_id": "descriptive_revised", "amends": spec["idea_id"]}
    assert dispatch("pe_spec_freeze", amended, ctx)["status"] == "ok"
    protocol = discovery_safeguards.latest_protocol(ctx)
    assert protocol is not None and protocol.exposure is None
    assert protocol.amends == spec["idea_id"]
    assert protocol.sensitivity_variants[0].axis == "missingness"
    row = estimate(endpoint_id="primary", measure="proportion")
    stub_analysis(monkeypatch, name, row)
    assert dispatch_recorded(name, {**arguments, "endpoint_id": "primary"}, ctx)["status"] == "ok"
    assert record(ctx, row)["status"] == "ok"
    assert export(ctx)["endpoints"]["delivered"] == ["primary"]
    root = Path(discovery_safeguards.__file__).parent
    fields = ("kind", "estimand", "index_time", "sensitivity_variants", "amends")
    for filename in ("prompts/research_workflow.md", "agents/planner.md", "system_prompt.md"):
        contents = (root / filename).read_text()
        assert any(all(field in line for field in fields) for line in contents.splitlines())


def test_guard_suppressed_method_covers_endpoint(ctx, monkeypatch):
    endpoint = "aim 1: response"
    freeze(ctx, monkeypatch, {"id": endpoint})
    row = estimate(endpoint_id=endpoint, n=30, events=7)
    name = "pe_methods_logistic"
    stub_analysis(monkeypatch, name, row)
    result = dispatch_recorded(
        name,
        {
            "table_path": "tables/synthetic.parquet",
            "model": {"outcome": "response", "covariates": ["intervention"]},
            "endpoint_id": endpoint,
        },
        ctx,
    )
    assert result["status"] == "ok"
    guarded = result["data"]["estimates"][0]
    assert guarded["supported"] is False
    assert guarded["unsupported_reason"] == "small_cell"
    recorded = read_analysis(ctx)["analyses"][0]["estimates"][0]
    assert recorded["endpoint_id"] == endpoint
    assert record(ctx, row | {"events": None})["status"] == "ok"
    assert export(ctx)["endpoints"]["substituted"] == [endpoint]
    suppressed = row | recorded | {"events": None, "estimate": None}
    assert record(ctx, suppressed)["status"] == "ok"
    feedback = export(ctx)
    assert feedback["analysis_status"] == "completed"
    assert feedback["endpoints"]["suppressed"] == [endpoint]


def test_null_method_labels_are_omitted_from_receipt(ctx, monkeypatch):
    name = "pe_methods_logistic"
    stub_analysis(monkeypatch, name, estimate())
    result = dispatch_recorded(
        name,
        {
            "table_path": "tables/synthetic.parquet",
            "model": {"outcome": "response", "covariates": ["intervention"]},
            "endpoint_id": None,
            "variant_id": None,
        },
        ctx,
    )
    assert result["status"] == "ok"
    call = read_analysis(ctx)["analyses"][0]
    assert {"endpoint_id", "variant_id"}.isdisjoint(call)
    assert {"endpoint_id", "variant_id"}.isdisjoint(call["estimates"][0])


@pytest.mark.parametrize(
    ("label", "value"),
    [("endpoint_id", []), ("variant_id", []), ("endpoint_id", b"response")],
    ids=["endpoint", "variant", "bytes"],
)
def test_native_methods_reject_invalid_labels(ctx, monkeypatch, label, value):
    name = "pe_methods_logistic"
    stub_analysis(monkeypatch, name, estimate())
    args = {
        "table_path": "tables/synthetic.parquet",
        "model": {"outcome": "response", "covariates": ["intervention"]},
        label: value,
    }
    direct = dispatch(name, args, ctx)
    recorded = dispatch_recorded(name, args, ctx)
    assert direct == recorded
    assert direct["status"] == "error"
    assert direct["error_code"] == "pe_invalid_arguments"
    assert not read_analysis(ctx)["analyses"]
    assert [json.loads(line)["status"] for line in ctx.guard_log.read_text().splitlines()] == ["blocked"] * 2


@pytest.mark.parametrize("value", [9, True, None, 10.0, "10"])
def test_estimate_rejects_invalid_context_min_cell(value):
    from easyicu.pi_engine.contracts import Estimate
    with pytest.raises(ValueError, match="privacy: min_cell"):
        Estimate.model_validate(estimate(), context={"min_cell": value})


def test_first_results_read_rejects_copied_config_below_floor(ctx):
    from easyicu.pi_engine.validators import _read_results
    assert record(ctx, estimate())["status"] == "ok"
    weakened = replace(ctx, config=ctx.config.model_copy(update={"min_cell": 9}))
    with pytest.raises(ValueError, match="privacy: min_cell"):
        _read_results(weakened)
    from easyicu.pi_engine.contracts import Estimate
    from easyicu.pi_engine.guard import guard_output

    with pytest.raises(ValueError):
        Estimate.model_validate(estimate(n=9, estimate=1.2)).completion_status(weakened.config.min_cell)
    assert guard_output({"status": "ok", "data": {"n": 9, "estimate": 1.2}}, weakened)[0]["status"] == "error"


def test_g2b_configured_cell_status(ctx):
    ctx = replace(ctx, config=ctx.config.model_copy(update={"min_cell": 30}))
    row = estimate(endpoint_id="primary", n=40, events=20, status="completed_with_suppression")
    assert record(ctx, row)["status"] == "ok"
    assert record(ctx, estimate("another"))["status"] == "ok"
    path = ctx.workspace / "results/result_tables.json"
    assert json.loads(path.read_text())["estimates"][0]["status"] == "completed_with_suppression"
    assert dispatch("pe_validators_flow", {}, ctx)["status"] == "ok"
    assert export(ctx)


@pytest.mark.parametrize("endpoint", ({}, {"endpoint_id": "primary"}))
def test_g2b_recorded_cell_survives_default_export(ctx, endpoint):
    high = replace(ctx, config=EngineConfig(engine="pi", min_cell=20))
    assert record(high, estimate(n=40, events=15, estimate=1.5, **endpoint))["status"] == "ok"
    assert dispatch("pe_export_package", {}, ctx)["status"] == "ok"
    row = json.loads((ctx.workspace / "deliverables/result_tables.json").read_text())["estimates"][0]
    assert row["estimate"] is None and row["events"] is None
    assert json.loads((ctx.workspace / "results/result_tables.json").read_text())["min_cell"] == 20


def test_g2b_sandbox_receipt_keeps_published_contract(ctx, monkeypatch):
    name = "pe_sandbox_run_python"
    schema = next(tool["parameters"] for tool in registry.catalog(ctx.config) if tool["name"] == name)
    assert schema["required"] == ["code"] and not schema["additionalProperties"]
    assert set(schema["properties"]) == {"code"}
    stub_tool(monkeypatch, name, ToolResult(status="ok", summary="Synthetic", data={"aggregates": {"e1": {"n": "<10"}}}))
    args = {"code": "pass"}
    assert dispatch_recorded(name, {**args, "endpoint_id": "e1", "roles": {"outcome": "icu_death"}}, ctx)["status"] == "error"
    assert dispatch_recorded(name, args, ctx)["status"] == "ok"
    assert read_analysis(ctx)["analyses"] == [{"tool": name, "sandbox_script": None}]


def test_g2b_primary_endpoint_sections(ctx, monkeypatch):
    from types import SimpleNamespace

    from easyicu.pi_engine import tools_results

    freeze(
        ctx, monkeypatch, {"id": "28-day mortality", "outcome": {"key": "mort_28d"}},
        {"id": "follow-up", "outcome": {"key": "icu_death"}},
        {"id": "duplicate A", "outcome": {"key": "shared"}},
        {"id": "duplicate B", "outcome": {"key": "shared"}},
        {"id": "secondary", "priority": "secondary", "outcome": {"key": "secondary"}},
    )
    assert record(ctx, estimate(endpoint_id="primary"))["status"] == "ok"
    pdf = ctx.workspace / "synthetic.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr(tools_results, "render_pdf_for_run", lambda **_: SimpleNamespace(success=True, pdf_path=pdf))
    sections = dict.fromkeys(
        ("title", "abstract", "introduction", "methods", "results", "discussion", "limitations", "conclusion"),
        "Synthetic 28-day mortality. 主要终点icu_death如下。Duplicate A and duplicate B.",
    )
    tool = "pe_results_write_manuscript"
    for section in ("abstract", "results"):
        result = dispatch(tool, {"sections": {**sections, section: "Synthetic prose."}}, ctx)
        assert result["status"] == "ok"
        assert result["data"]["missing_primary_endpoints"] == {
            section: ["28-day mortality", "follow-up", "duplicate A", "duplicate B"],
        }
    result = dispatch(tool, {"sections": {**sections, "results": "Mort 28d, follow-upstream and shared."}}, ctx)
    assert result["data"]["missing_primary_endpoints"] == {"results": ["follow-up", "duplicate A", "duplicate B"]}
    covered = dispatch(tool, {"sections": sections}, ctx)
    assert covered["status"] == "ok" and "missing_primary_endpoints" not in covered["data"]
