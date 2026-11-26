"""Sensitivity comparisons require comparable evidence and honest labels."""

from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.validators_w2 import _RobustnessParams, _robustness


def _run(tmp_path, variant=None, claims=()):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    primary = {
        "id": "primary",
        "label": "signal",
        "measure": "OR",
        "method": "fit",
        "endpoint_id": "outcome_a",
        "estimate": 1.5,
        "ci_low": 1.2,
        "ci_high": 1.8,
    }
    document = ResultsDocument.model_validate(
        {
            "question": "Synthetic",
            "database": "synthetic",
            "cohort_flow": [],
            "definitions": [],
            "estimates": [primary] + ([variant] if variant else []),
        }
    )
    return {
        item["code"]: item["severity"]
        for item in _robustness(
            document, _RobustnessParams.model_validate({"variants": list(claims)}), ctx
        )
    }


def _variant(endpoint="outcome_a"):
    return {
        "id": "sensitivity",
        "label": "signal",
        "measure": "OR",
        "method": "fit",
        "variant_id": "alt",
        "endpoint_id": endpoint,
        "estimate": 0.8,
        "ci_low": 0.6,
        "ci_high": 1.1,
    }


def test_undeclared_variant(tmp_path):
    assert _run(tmp_path, _variant())["robustness_variants_undeclared"] == "warning"
    assert _run(tmp_path) == {}


def test_endpoints_must_match(tmp_path):
    claim = {
        "estimate_id": "sensitivity",
        "tier": "direction_opposite",
        "ci_includes_null": True,
    }
    assert (
        _run(tmp_path, _variant("outcome_b"), [claim])["robustness_variant_unavailable"]
        == "warning"
    )
    assert _run(tmp_path, _variant(), [claim]) == {}


def test_misrepresented_tier_and_null_are_blocking(tmp_path):
    bad = {
        "estimate_id": "sensitivity",
        "tier": "direction_consistent_magnitude_differs",
        "ci_includes_null": False,
    }
    findings = _run(tmp_path, _variant(), [bad])
    assert findings["robustness_tier_mismatch"] == "error"
    assert findings["robustness_null_inclusion_mismatch"] == "error"
    good = bad | {"tier": "direction_opposite", "ci_includes_null": True}
    assert _run(tmp_path, _variant(), [good]) == {}
