"""Bound the published catalog while exercising full validator dispatch."""

import json

import pytest

from easyicu.pi_engine.contracts import ENDPOINT_LABELS, EngineConfig, ToolContext
from easyicu.pi_engine.registry import all_tools, catalog, dispatch
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.schema import ResearchContext


_VALIDATOR = "pe_validators_robustness_independence"
_REPAIR_HINT = "Engine checks; invalid_fields has error path."


def _compact(value):
    return json.dumps(value, separators=(",", ":")).encode()


@pytest.fixture
def tool_context(tmp_path):
    return ToolContext("synthetic", "synthetic", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "guard.jsonl")


@pytest.fixture
def validator_arguments():
    # Recreate the clean robustness fixture from test_w2b_validators.py locally.
    context = ResearchContext.model_validate({
        "research_question": "How do the observed groups differ?",
        "cohort": {"cohort_name": "synthetic", "database": "miiv", "n_stays": 100},
        "variables": [{"name": name, "dtype": "float64"} for name in ("endpoint", "related_endpoint")],
        "target_outcome": "endpoint",
    })
    variant = RobustnessSpec("variant", "outcome", "Change endpoint", outcome_override={"column": "related_endpoint"})
    return {"context": context.model_dump(mode="json"), "variants": [variant.to_dict()]}



def _strip_schema_titles(schema):
    """Test-local reference for the published form: drop schema `title` metadata, keep names."""
    if isinstance(schema, list):
        return [_strip_schema_titles(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    return {
        key: (
            {name: _strip_schema_titles(child) for name, child in value.items()}
            if key in {"properties", "$defs"}
            else _strip_schema_titles(value)
        )
        for key, value in schema.items()
        if key != "title"
    }

def test_catalog_budget():
    published = catalog(EngineConfig(engine="pi"))
    assert max(len(_compact(tool)) for tool in published) <= 3_887
    assert len(_compact(published)) <= 89_774


def test_catalog_only_shallows_oversized_schemas():
    config = EngineConfig(engine="pi")
    published = {row["name"]: row["parameters"] for row in catalog(config)}
    specs = all_tools(config)
    assert published.keys() == {spec.name for spec in specs}
    small = large = 0
    for spec in specs:
        full = _strip_schema_titles(spec.params.model_json_schema())
        assert ("$defs" in published[spec.name]) == ("$defs" in full and len(_compact(full)) <= 6_000), spec.name
        if len(_compact(full)) > 6_000:
            large += 1
            assert "$defs" not in published[spec.name]
            assert published[spec.name].get("required") == full.get("required")
            assert published[spec.name]["properties"].keys() == full["properties"].keys()
            continue
        small += 1
        properties = full.get("properties", {})
        if spec.name.startswith("pe_methods_") and spec.name != "pe_methods_ext":
            # G2 endpoint labels are catalog-only; dispatch strips them before the method model.
            label = {"type": "string"}
            properties.update({key: label for key in ENDPOINT_LABELS})
        if spec.group == "methods" and "table_path" in properties:
            properties.update(
                idea_id={"type": "string", "description": "Idea name."},
                spec_hash={"type": "string", "description": "pe_spec_freeze SHA-256."},
            )
        if spec.name == "pe_methods_prediction_validation":
            nested = full["$defs"]["Prediction"]["properties"]["validation"]
            nested["title"] = "PredictionValidationSpec"
        assert published[spec.name] == full, spec.name
    assert small and large


def test_dispatch_rejects_invalid_nested_arguments(tool_context, validator_arguments):
    validator_arguments.update(variants=[], plan={
        "research_question": "How do the observed groups differ?",
        "steps": [{"step_id": [], "planned_analysis_role": "synthetic_unsupported"}],
    })
    result = dispatch(_VALIDATOR, validator_arguments, tool_context)
    assert result.get("error_code") == "pe_invalid_arguments"
    assert result["status"] == "error" and result["guard"] == "passed"
    fields = dict(entry.split(": ", 1) for entry in result["data"]["invalid_fields"])
    assert "string" in fields["plan.steps[].step_id"]
    assert "string" in fields["plan.steps[].intent"]
    assert fields["plan.steps[].planned_analysis_role"] == "Expected string. literal_error"
    assert "synthetic_unsupported" not in str(result)
    assert len(result["data"]["invalid_fields"]) <= 10
    assert all(len(entry) <= 300 for entry in result["data"]["invalid_fields"])
    schema = next(row["parameters"] for row in catalog(tool_context.config) if row["name"] == _VALIDATOR)
    assert "$defs" not in schema


def test_valid_full_document_still_passes(tool_context, validator_arguments):
    result = dispatch(_VALIDATOR, validator_arguments, tool_context)
    assert result == {
        "status": "ok",
        "summary": "Advisory check found no issues.",
        "data": {"findings": [], "more_findings": False},
        "files": [],
        "guard": "passed",
    }
    schema = next(row["parameters"] for row in catalog(tool_context.config) if row["name"] == _VALIDATOR)
    assert schema["properties"]["context"] == {
        "type": "object",
        "description": f"Recorded aggregate research context.\n{_REPAIR_HINT}",
    }
