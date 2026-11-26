import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import discovery_safeguards as safeguards
from easyicu.pi_engine import registry
from easyicu.pi_engine import tools_methods
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.research_agent.canonical_json import canonical_json


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setattr(
        safeguards,
        "registered_variant_ids",
        lambda: {"feature_value", "response_flag", "adjustment_value"},
    )
    return ToolContext(
        "session",
        "run",
        tmp_path,
        {"database": "miiv"},
        EngineConfig(engine="pi"),
        tmp_path / "guard.log",
    )


def _legacy():
    return {
        "idea_id": "example",
        "discovery_db": "miiv",
        "population": {"adult": True},
        "exposure": {"key": "feature_value"},
        "outcome": {"key": "response_flag"},
        "covariates": [{"key": "adjustment_value"}],
        "method": {
            "tool": "pe_methods_linear",
            "arguments": {
                "table_path": "tables/example.parquet",
                "model": {
                    "outcome": "response_flag",
                    "covariates": ["feature_value", "adjustment_value"],
                },
            },
        },
    }


def _protocol():
    return _legacy() | {
        "kind": "confirmatory",
        "question": "How does the feature relate to the response?",
        "estimand": {
            "population_summary": "Eligible adults",
            "contrast": "Reference versus comparator",
            "measure": "Odds ratio",
            "intercurrent": "Use a treatment policy strategy",
        },
        "index_time": {"anchor": "landmark", "landmark_hours": 12},
        "endpoints": [
            {
                "id": "main",
                "priority": "primary",
                "kind": "effect",
                "outcome": {"key": "response_flag"},
                "exposure": "feature_value",
                "levels": ["reference", "comparator"],
                "measure": "OR",
                "subgroup": "Eligible adults",
                "method_tool": "pe_methods_linear",
            }
        ],
        "sensitivity_variants": [
            {"id": "alternate", "axis": "timing", "change": "Use a later window"}
        ],
    }


def _freeze(ctx, spec):
    return registry.dispatch("pe_spec_freeze", spec, ctx)


def test_full_protocol_round_trips_and_schema_describes_endpoints(ctx):
    spec = _protocol()
    tool = next(
        tool
        for tool in registry.catalog(ctx.config)
        if tool["name"] == "pe_spec_freeze"
    )
    assert spec.keys() <= tool["parameters"]["properties"].keys()
    assert (
        "copy the requested endpoints from the user's question"
        in tool["description"].lower()
    )
    assert _freeze(ctx, spec)["status"] == "ok"
    path = ctx.workspace / "results/specs/example.json"
    frozen = path.read_bytes()
    latest = safeguards.latest_protocol(ctx)
    assert latest == safeguards.Spec.model_validate_json(frozen)
    assert (
        latest.model_dump(mode="json", exclude_defaults=True)["endpoints"][0]
        == spec["endpoints"][0]
    )
    assert latest.question == spec["question"]
    assert latest.estimand.model_dump() == spec["estimand"]
    assert latest.index_time.model_dump() == spec["index_time"]
    assert [item.model_dump() for item in latest.sensitivity_variants] == spec[
        "sensitivity_variants"
    ]
    assert path.read_bytes() == frozen


def test_legacy_spec_freezes_with_legacy_serialization(ctx):
    result = _freeze(ctx, _legacy())
    assert result["status"] == "ok"
    frozen = json.loads((ctx.workspace / "results/specs/example.json").read_bytes())
    assert frozen.keys() == _legacy().keys() | {"target_trial", "negative_control"}
    assert safeguards.latest_protocol(ctx).idea_id == "example"


@pytest.mark.parametrize(
    "exemption", ["descriptive", "prevalence", "incidence", "descriptive_endpoint"]
)
def test_exposure_optional_for_descriptive_or_unexposed_endpoints(ctx, exemption):
    spec = _protocol()
    spec.pop("exposure")
    spec["method"]["arguments"]["model"]["covariates"] = ["adjustment_value"]
    if exemption == "descriptive":
        spec["kind"] = exemption
        spec.pop("endpoints")
    else:
        endpoint = spec["endpoints"][0]
        endpoint["kind"] = exemption.removesuffix("_endpoint")
        endpoint["measure"] = "proportion"
        endpoint.pop("exposure")
        endpoint.pop("levels")
    assert _freeze(ctx, spec)["status"] == "ok"
    latest = safeguards.latest_protocol(ctx)
    assert latest.exposure is None
    assert [concept.key for concept in latest.table().concepts] == [
        "response_flag",
        "adjustment_value",
    ]


@pytest.mark.parametrize("endpoints", ["effect", "empty", "mixed"])
def test_exposure_required_for_other_specs(ctx, endpoints):
    spec = _protocol()
    spec.pop("exposure")
    spec["method"]["arguments"]["model"]["covariates"] = ["adjustment_value"]
    if endpoints == "empty":
        spec["endpoints"] = []
    if endpoints == "mixed":
        spec["endpoints"].insert(
            0, spec["endpoints"][0] | {"id": "prevalence", "kind": "prevalence"}
        )
    assert _freeze(ctx, spec).get("error_code") == "pe_invalid_arguments"
    assert safeguards.latest_protocol(ctx) is None


def test_duplicate_endpoint_id_is_refused(ctx):
    spec = _protocol()
    safeguards.Spec.model_validate(spec)
    spec["endpoints"].append(deepcopy(spec["endpoints"][0]))
    assert _freeze(ctx, spec).get("error_code") == "pe_invalid_arguments"


def test_unknown_endpoint_measure_is_refused(ctx):
    spec = _protocol()
    spec["endpoints"][0]["measure"] = "unsupported_measure"
    result = _freeze(ctx, spec)
    assert result.get("error_code") == "pe_invalid_arguments"
    assert result["data"]["invalid_fields"][0].startswith("endpoints[].measure:")


@pytest.mark.parametrize(
    "index_time",
    [{"anchor": "landmark"}, {"anchor": "icu_admission", "landmark_hours": 12}],
)
def test_index_time_requires_hours_only_for_landmark(ctx, index_time):
    assert (
        _freeze(ctx, _protocol() | {"index_time": index_time}).get("error_code")
        == "pe_invalid_arguments"
    )
    assert safeguards.latest_protocol(ctx) is None


def test_amendment_preserves_original_and_appends_deviation(ctx):
    assert _freeze(ctx, _legacy())["status"] == "ok"
    original_path = ctx.workspace / "results/specs/example.json"
    original = original_path.read_bytes()
    amendment = _protocol() | {"idea_id": "revised", "amends": "example"}
    assert _freeze(ctx, amendment)["status"] == "ok"
    ledger_path = ctx.workspace / "results/ideas/ledger.jsonl"
    assert ledger_path.is_file()
    ledger = ledger_path.read_bytes()
    deviation = json.loads(ledger)
    assert (deviation["event"], deviation["idea_id"], deviation["amends"]) == (
        "deviation",
        "revised",
        "example",
    )
    assert safeguards.latest_protocol(ctx).idea_id == "revised"
    assert _freeze(ctx, amendment)["status"] == "ok"
    assert ledger_path.read_bytes() == ledger
    assert original_path.read_bytes() == original
    assert registry.dispatch("pe_ledger_summary", {}, ctx)["status"] == "ok"
    assert (
        _freeze(ctx, amendment | {"question": "A changed question"}).get("error_code")
        == "spec_already_frozen"
    )


def test_latest_protocol_follows_freeze_order_without_writes(ctx):
    assert safeguards.latest_protocol(ctx) is None
    assert list(ctx.workspace.iterdir()) == []
    assert _freeze(ctx, _legacy())["status"] == "ok"
    assert _freeze(ctx, _legacy() | {"idea_id": "z_independent"})["status"] == "ok"
    assert (
        _freeze(ctx, _legacy() | {"idea_id": "a_amended", "amends": "example"})[
            "status"
        ]
        == "ok"
    )
    assert (
        _freeze(ctx, _legacy() | {"idea_id": "last", "amends": "a_amended"})["status"]
        == "ok"
    )
    bindings = ctx.workspace / "receipts/discovery.jsonl"
    original = bindings.read_bytes()
    assert safeguards.latest_protocol(ctx).idea_id == "last"
    assert bindings.read_bytes() == original


def test_unknown_amendment_target_is_refused(ctx):
    registry.dispatch("pe_idea_register", {"idea_id": "example"}, ctx)
    spec = _legacy() | {"idea_id": "revised", "amends": "example"}
    assert _freeze(ctx, spec).get("error_code") == "amends_not_frozen"
    assert not (ctx.workspace / "results/specs/revised.json").exists()


@pytest.mark.parametrize("question", ["subject_id: SYNTHETIC", "1,2,3,4"])
def test_question_uses_existing_text_guard(ctx, question):
    assert (
        _freeze(
            ctx, _legacy() | {"idea_id": "worded", "question": "What is the response?"}
        )["status"]
        == "ok"
    )
    result = _freeze(ctx, _legacy() | {"question": question})
    assert result.get("error_code") == "pe_invalid_arguments"
    assert result["data"]["invalid_fields"][0].startswith("question:")


def test_question_length_is_bounded(ctx):
    tool = next(
        tool
        for tool in registry.catalog(ctx.config)
        if tool["name"] == "pe_spec_freeze"
    )
    question_schema = tool["parameters"]["properties"]["question"]["anyOf"]
    assert {"type": "string", "minLength": 1, "maxLength": 2000} in question_schema
    assert (
        _freeze(ctx, _legacy() | {"question": "a " * 1001}).get("error_code")
        == "pe_invalid_arguments"
    )


def test_unbound_analysis_is_identical_after_freeze_and_amendment(ctx, monkeypatch):
    spec = _protocol()
    method = spec["method"]
    args = method["arguments"]
    rng = np.random.default_rng(27)
    feature = rng.normal(size=80)
    adjustment = rng.normal(size=80)
    response = 2 * feature + adjustment + rng.normal(size=80)
    table = ctx.workspace / args["table_path"]
    table.parent.mkdir()
    pd.DataFrame(
        {
            "feature_value": feature,
            "adjustment_value": adjustment,
            "response_flag": response,
        }
    ).to_parquet(table, index=False)

    # Hold generated artifact names and model IDs constant across identical analyses.
    monkeypatch.setattr(tools_methods, "_token", lambda size: "a" * size)

    def analyse():
        result = registry.dispatch(method["tool"], args, ctx)
        for figure in (ctx.workspace / "figures").glob("*.png"):
            figure.unlink()
        return result

    before = analyse()
    assert before["status"] == "ok"
    assert before["data"]["estimates"]
    assert _freeze(ctx, spec)["status"] == "ok"
    frozen = analyse()
    amendment = dict(spec, idea_id="revision", amends=spec["idea_id"])
    assert _freeze(ctx, amendment)["status"] == "ok"
    amended = analyse()

    assert len(before["skills"]) == 1
    first_pointer = before["skills"][0]
    assert first_pointer["excerpt"]
    pointer = {key: value for key, value in first_pointer.items() if key != "excerpt"}
    assert set(pointer) == {"section", "skill"}
    assert frozen["skills"] == amended["skills"] == [pointer]
    envelopes = [
        {key: value for key, value in result.items() if key != "skills"}
        for result in (before, frozen, amended)
    ]
    assert canonical_json(envelopes[0]) == canonical_json(envelopes[1]) == canonical_json(envelopes[2])


def _requirement_findings(ctx, adapter):
    result = registry.dispatch(f"pe_validators_{adapter}", {"from_records": True}, ctx)
    assert result["status"] == "ok"
    return [finding["code"] for finding in result["data"]["findings"]]


def test_frozen_requirements_feed_both_record_validators(ctx):
    quote = "Provide figures and report a sensitivity analysis"
    spec = _legacy() | {
        "question": f"{quote}.",
        "requirements": [
            {
                "id": "r1",
                "kind": "analysis",
                "quote": quote,
                "clauses": ["Provide figures", "report a sensitivity analysis"],
                "coverage": "plan",
            }
        ],
    }
    assert _freeze(ctx, _legacy())["status"] == "ok"
    for adapter in ("question_requirements", "typed_requirement"):
        assert _requirement_findings(ctx, adapter) == ["validator_input_missing"]

    spec["idea_id"] = "requirements"
    assert _freeze(ctx, spec)["status"] == "ok"
    assert _freeze(ctx, spec)["status"] == "ok"
    assert "question_requirement_unanswered" in _requirement_findings(ctx, "question_requirements")
    assert _requirement_findings(ctx, "typed_requirement") == ["typed_requirement_unknown"]
    result = _freeze(ctx, spec | {"idea_id": "unbound", "question": "Report the primary result."})
    assert result["status"] == "error"


@pytest.mark.parametrize(
    "case", "empty missing_typed missing_plan missing_record nonmapping deleted tampered malformed".split()
)
def test_partial_frozen_question_record(ctx, case):
    spec = _legacy()
    assert _freeze(ctx, spec)["status"] == "ok"
    path = ctx.workspace / safeguards._spec_path(spec["idea_id"])
    if case == "deleted":
        path.unlink()
    else:
        payload = json.loads(path.read_bytes())
        bundle = {"typed": [{}], "plan": {}, "record": {}}
        if case == "empty":
            bundle["typed"] = []
        elif case.startswith("missing_"):
            del bundle[case.removeprefix("missing_")]
        payload["_question_record"] = [] if case == "nonmapping" else bundle
        raw = canonical_json(payload).encode()
        path.write_bytes(raw)
        if case == "tampered":
            result = registry.dispatch("pe_validators_typed_requirement", {"from_records": True}, ctx)
            assert (result["status"], result["error_code"]) == ("error", "pe_tool_failed")
            return
        receipts = ctx.workspace / safeguards._BINDINGS
        receipt = json.loads(receipts.read_bytes())
        receipt["sha256"] = safeguards.sha256_bytes(raw)
        receipts.write_text(canonical_json(receipt) + "\n")
    assert _requirement_findings(ctx, "typed_requirement") == ["validator_input_missing"]


def test_describe_requirements_keep_group_by(ctx):
    spec = _legacy()
    spec["method"]["tool"] = "pe_methods_describe"
    spec["method"]["arguments"]["model"] = dict(
        group_by="feature_value", group_levels=["reference", "comparator"], variables=[{"column": "response_flag"}]
    )
    quote = "Describe feature_value."
    spec["question"] = quote
    spec["requirements"] = [{"id": "r1", "kind": "data_description", "quote": quote, "coverage": "plan"}]
    assert _freeze(ctx, spec)["status"] == "ok"
    assert "question_requirement_unanswered" not in _requirement_findings(ctx, "question_requirements")
    assert "feature_value" in safeguards.latest_protocol(ctx)._question_record["plan"]["steps"][0]["inputs"]
