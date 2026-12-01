import json
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from pydantic import ValidationError

from easyicu.pi_engine import discovery_safeguards, tools_methods, tools_results
from easyicu.pi_engine.contracts import (
    EngineConfig,
    Estimate,
    ResultsDocument,
    ToolContext,
)
from easyicu.pi_engine.receipts import read_analysis, record_analysis
from easyicu.pi_engine.registry import catalog, dispatch
from tests.support.cohort_membership_support import COMPLETE_MANUSCRIPT
from tests.support.pi_plan_locks import with_plan_authority

METHOD = "pe_methods_logistic"
MODEL = {"outcome": "response", "covariates": ["intervention"]}
ARGS = {"table_path": "tables/synthetic.parquet", "model": MODEL}


@pytest.fixture
def ctx(tmp_path):
    workspace = tmp_path / "work"
    private = tmp_path / "private"
    workspace.mkdir()
    private.mkdir(mode=0o700)
    for directory in ("manuscript", "receipts", "results"):
        (workspace / directory).mkdir()
    (workspace / "manuscript/manuscript.md").write_text(COMPLETE_MANUSCRIPT)
    (workspace / "manuscript/references.bib").write_text("% Synthetic artifact\n")
    with pymupdf.open() as manuscript:
        manuscript.new_page()
        manuscript.save(workspace / "manuscript/manuscript.pdf")
    return with_plan_authority(ToolContext(
        "session",
        "run",
        workspace,
        {"database": "miiv"},
        EngineConfig(engine="pi"),
        workspace / "guard",
        private_dir=private,
    ))


def estimate(name="main", **kwargs):
    return {
        "id": name,
        "label": name,
        "measure": "OR",
        "estimate": 1.5,
        "method": "logistic",
        **kwargs,
    }


def freeze(ctx, *ids, outcome="response"):
    protocol = {}
    if ids:
        protocol["endpoints"] = [
            {
                "id": name,
                "priority": "primary",
                "kind": "effect",
                "outcome": {"key": outcome},
                "exposure": "intervention",
                "measure": "OR",
            }
            for name in ids
        ]
    with patch.object(discovery_safeguards, "_registered", return_value=True):
        result = dispatch(
            "pe_spec_freeze",
            {
                "idea_id": "synthetic",
                "discovery_db": "miiv",
                "population": {},
                "exposure": {"key": "intervention"},
                "outcome": {"key": outcome},
                "covariates": [],
                "method": {
                    "tool": METHOD,
                    "arguments": {**ARGS, "model": {**MODEL, "outcome": outcome}},
                },
                **protocol,
            },
            ctx,
        )
    assert result["status"] == "ok", result.get("error_code")
    return result


def record(ctx, *estimates):
    result = tools_results._record(
        tools_results.RecordResultsParams(
            question="Synthetic question", database="miiv", estimates=list(estimates)
        ),
        ctx,
    )
    assert result.status == "ok"


def export(ctx):
    result = dispatch("pe_export_package", {}, ctx)
    assert result["status"] == "ok"
    return {k: v for k, v in result["data"].items() if k != "disclosure_findings"}


def analysis(ctx, row, *, model=MODEL):
    record_analysis(
        ctx,
        METHOD,
        {**ARGS, "model": model, "endpoint_id": row["endpoint_id"]},
        {"status": "ok", "guard": "passed", "data": {"estimates": [row.copy()]}},
    )


def test_coverage_delivered_suppressed_and_typed_failure(ctx):
    freeze(ctx, "main", "masked", "failed")
    main = estimate(endpoint_id="main")
    masked = estimate("masked", endpoint_id="masked", n=20, events=5)
    failed = estimate(
        "failed",
        endpoint_id="failed",
        estimate=None,
        supported=False,
        unsupported_reason="concept_unavailable",
        not_estimable_reason="concept_unavailable",
        error_code="pe_column_unavailable",
    )
    analysis(ctx, main)
    analysis(ctx, masked)
    record(ctx, main, masked, failed)
    assert export(ctx) == {
        "analysis_status": "completed",
        "endpoints": {
            "delivered": ["main"],
            "suppressed": ["masked"],
            "not_estimable": ["failed"],
            "open": [],
            "substituted": [],
        },
    }


@pytest.mark.parametrize(
    ("role", "measure"), [("alternate_response", "OR"), ("response", "RR")]
)
def test_substitution_does_not_cover_endpoint(ctx, role, measure):
    freeze(ctx, "main")
    row = estimate(endpoint_id="main", measure=measure)
    analysis(ctx, row, model={**MODEL, "outcome": role})
    record(ctx, row)
    feedback = export(ctx)
    assert feedback["analysis_status"] == "not_completed"
    assert feedback["endpoints"]["substituted"] == ["main"]


@pytest.mark.parametrize(
    ("analysed_outcome", "status", "coverage"),
    [
        pytest.param("icu_response_90d", "not_completed", "substituted", id="wrong-horizon"),
        pytest.param(
            "hospital_wide_response_28d", "not_completed", "substituted", id="wrong-setting"
        ),
        pytest.param("icu_response_28d", "completed", "delivered", id="exact-match"),
    ],
)
def test_endpoint_coverage_binds_outcome_horizon_and_setting(
    ctx, analysed_outcome, status, coverage
):
    freeze(ctx, "main", outcome="icu_response_28d")
    row = estimate(endpoint_id="main")
    analysis(ctx, row, model={**MODEL, "outcome": analysed_outcome})
    result = dispatch(
        "pe_results_record",
        {"question": "Synthetic question", "database": "miiv", "estimates": [row]},
        ctx,
    )
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    assert export(ctx) == {
        "analysis_status": status,
        "endpoints": {
            state: ["main"] if state == coverage else []
            for state in ("delivered", "suppressed", "not_estimable", "open", "substituted")
        },
    }


def test_all_not_estimable_is_distinct(ctx):
    freeze(ctx, "main", "pending")
    row = estimate(
        endpoint_id="main",
        estimate=None,
        supported=False,
        unsupported_reason="No stable fit",
        not_estimable_reason="computation_failed",
        error_code="sandbox_failed",
    )
    record(ctx, row)
    feedback = export(ctx)
    assert feedback["analysis_status"] == "not_completed"
    assert feedback["endpoints"]["open"] == ["pending"]
    record(ctx, row, {**row, "id": "pending", "endpoint_id": "pending"})
    assert export(ctx)["analysis_status"] == "completed_not_estimable"


def test_missing_protocol_nudges_once_and_is_disclosed(ctx):
    record(ctx, estimate())
    first = export(ctx)
    assert first["analysis_status"] == "not_completed"
    assert first["reason"] == "protocol_missing"
    second = export(ctx)
    assert second["analysis_status"] == "completed"
    assert "reason" not in second
    assert first["protocol"] == second["protocol"] == "missing"


def test_estimate_rejects_contradiction():
    with pytest.raises(ValidationError, match="estimate status"):
        Estimate.model_validate(estimate(supported=False, status="delivered"))
    with pytest.raises(ValidationError, match="estimate reason"):
        Estimate.model_validate(estimate(not_estimable_reason="concept_unavailable"))


def test_old_document_round_trips_unchanged():
    old = {
        "question": "Synthetic",
        "database": "miiv",
        "cohort_flow": [],
        "definitions": [],
        "estimates": [estimate()],
    }
    document = ResultsDocument.model_validate(old)
    assert document.estimates[0].status == "delivered"
    assert document.model_dump(exclude_unset=True) == old
    assert set(document.model_dump()["estimates"][0]).isdisjoint(
        {"endpoint_id", "variant_id", "status", "not_estimable_reason", "error_code"}
    )


def test_method_endpoint_arguments_are_injected_and_stamped(ctx, monkeypatch):
    from easyicu.pi_engine import tools_methods
    from easyicu.pi_engine.contracts import ToolResult
    from easyicu.pi_engine.receipts import dispatch_recorded

    method = next(tool for tool in tools_methods.TOOLS if tool.name == METHOD)
    from dataclasses import replace

    fake = replace(
        method,
        run=lambda *_: ToolResult(
            status="ok",
            summary="Synthetic",
            data={
                "estimates": [estimate("fit_response", model_id="fit")],
                "tables": [],
            },
        ),
    )
    monkeypatch.setattr(
        tools_methods,
        "TOOLS",
        tuple(fake if tool is method else tool for tool in tools_methods.TOOLS),
    )
    schema = next(
        tool["parameters"] for tool in catalog(ctx.config) if tool["name"] == METHOD
    )
    assert {"endpoint_id", "variant_id"} <= schema["properties"].keys()
    result = dispatch_recorded(
        METHOD, {**ARGS, "endpoint_id": "main", "variant_id": "alternate"}, ctx
    )
    assert result["status"] == "ok"
    journal = read_analysis(ctx)["analyses"]
    assert journal[0]["estimates"][0].get("endpoint_id") == "main"
    assert journal[0]["estimates"][0].get("variant_id") == "alternate"


def test_system_prompt_has_generic_endpoint_nudge():
    prompt = (Path(tools_results.__file__).parent / "system_prompt.md").read_text()
    assert (
        "for each id in endpoints.open or endpoints.substituted, estimate it or record it not_estimable with a reason code"
        in prompt
    )


def test_frozen_method_arguments_and_hash_remain_stable(ctx):
    result = freeze(ctx)
    frozen = (ctx.workspace / result["files"][0]).read_bytes()
    spec = discovery_safeguards.Spec.model_validate_json(frozen)
    # Build the expected payload with the original method model.
    method = next(tool for tool in tools_methods.TOOLS if tool.name == METHOD)
    arguments = method.params.model_validate(ARGS).model_dump(mode="json")
    expected = spec.model_copy(
        update={"method": spec.method.model_copy(update={"arguments": arguments})}
    )
    payload = discovery_safeguards.canonical_json(expected._frozen_payload())
    digest = discovery_safeguards.sha256_bytes(payload.encode())

    assert spec.method.arguments.keys() == arguments.keys() == {"model", "table_path"}
    assert result["data"]["sha256"] == digest

    receipts = discovery_safeguards._events(ctx, discovery_safeguards._BINDINGS)
    receipts.append(
        {
            "event": "build",
            "database": spec.discovery_db,
            "path": discovery_safeguards._table_key(ARGS["table_path"]),
            "completed": True,
            "design": discovery_safeguards._table_design(spec.table()),
        }
    )
    assert discovery_safeguards._classify(
        ctx, METHOD, ARGS, digest, spec, digest, 0, receipts
    ) == ("frozen", [], "after_freeze")


def test_effect_measure_uses_frozen_endpoints(ctx):
    args = {"requested_measures": ["OR"]}
    validator = "pe_validators_effect_measure"
    row = estimate(endpoint_id="second")
    record(ctx, row)
    assert dispatch(validator, args, ctx)["data"]["findings"] == []
    result = dispatch(validator, {}, ctx)
    assert [item["code"] for item in result["data"]["findings"]] == [
        "effect_measure_unspecified"
    ]
    freeze(ctx, "first", "second")
    result = dispatch(validator, {}, ctx)
    assert [item["code"] for item in result["data"]["findings"]] == [
        "requested_effect_measure_missing"
    ]


def test_legacy_protocol_uses_supported_estimate_completion(ctx):
    freeze(ctx)
    assert discovery_safeguards.latest_protocol(ctx).endpoints is None
    record(ctx, estimate())
    assert export(ctx) == {"analysis_status": "completed"}


@pytest.mark.parametrize("legacy", [METHOD, "pe_methods_describe"])
def test_null_legacy_analysis_arguments_do_not_block_export(ctx, legacy):
    freeze(ctx, "main")
    journal = read_analysis(ctx)
    journal["analyses"].append(
        {"tool": legacy, "arguments": None, "table": None, "estimates": []}
    )
    path = ctx.workspace / "receipts" / "analysis_calls.json"
    path.write_text(json.dumps(journal))
    row = estimate(endpoint_id="main")
    analysis(ctx, row)
    assert read_analysis(ctx)["analyses"][-1]["table"] is None
    record(ctx, row)
    assert export(ctx)["endpoints"]["delivered"] == ["main"]
