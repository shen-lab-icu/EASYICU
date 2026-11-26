import json

import pytest

from easyicu.pi_engine import registry
from easyicu.pi_engine.contracts import EngineConfig, ToolContext


@pytest.mark.parametrize(
    "name,args",
    [
        ("pe_numeric_audit_manuscript", {}),
        ("pe_validators_causal_language", {"study_design": "observational"}),
        ("pe_validators_replication", {}),
        (
            "pe_validators_method_definitions",
            {
                "context": {
                    "research_question": "Compare groups",
                    "cohort": {
                        "cohort_name": "synthetic",
                        "database": "miiv",
                        "n_stays": 100,
                    },
                    "variables": [],
                }
            },
        ),
        ("pe_validators_calibration_direction", {}),
        ("pe_validators_sensitivity_counts", {"panel": {"rows": []}}),
        ("pe_validators_manuscript_completeness", {}),
        ("pe_validators_reporting_checklist", {}),
        ("pe_validators_replication_claims", {"deviations": {}}),
    ],
)
def test_manuscript_precondition(tmp_path, monkeypatch, name, args):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    (tmp_path / "results").mkdir()
    results = tmp_path / "results/result_tables.json"
    results.write_text(
        json.dumps(
            {
                "question": "Compare groups",
                "database": "miiv",
                "cohort_flow": [],
                "definitions": [],
                "estimates": [],
            }
        )
    )
    result = registry.dispatch(name, args, ctx)
    assert result["status"] == "ok" and result["guard"] == "passed"
    assert result["data"] == {
        "not_applicable": "no_manuscript",
        "findings": [],
        "more_findings": False,
    }
    assert (
        registry.dispatch(name, {**args, "unexpected_parameter": True}, ctx)["status"]
        == "error"
    )
    directory = tmp_path / "manuscript"
    directory.mkdir()
    path = directory / "manuscript.md"
    for content in (b"", b"\xff", b"x" * 2_000_000, b"Synthetic manuscript."):
        path.write_bytes(content)
        actual = registry.dispatch(name, args, ctx)
        assert actual.get("data", {}).get("not_applicable") != "no_manuscript"
        with monkeypatch.context() as patch:
            patch.setattr(registry, "_MANUSCRIPT_ONLY", {})
            baseline = registry.dispatch(name, args, ctx)
        assert json.dumps(actual, sort_keys=True) == json.dumps(
            baseline, sort_keys=True
        )
    path.unlink()
    path.symlink_to(directory / "missing")
    assert (
        registry.dispatch(name, args, ctx).get("data", {}).get("not_applicable")
        != "no_manuscript"
    )
    path.unlink()
    (directory / "manuscript.pdf").write_bytes(b"not a PDF")
    pdf_result = registry.dispatch(name, args, ctx)
    if name in {
        "pe_numeric_audit_manuscript",
        "pe_validators_causal_language",
        "pe_validators_replication",
    }:
        assert pdf_result.get("data", {}).get("not_applicable") != "no_manuscript"
    else:
        assert pdf_result["data"]["not_applicable"] == "no_manuscript"
    (directory / "manuscript.pdf").unlink()
    with monkeypatch.context() as patch:
        states = iter(("no_manuscript", "present"))
        patch.setattr(registry, "_manuscript_state", lambda *_: next(states))
        assert (
            registry.dispatch(name, args, ctx).get("data", {}).get("not_applicable")
            != "no_manuscript"
        )
    with monkeypatch.context() as patch:
        original = registry.SecureDirectory.stat

        def denied(self, component):
            if component == "manuscript":
                raise PermissionError("synthetic")
            return original(self, component)

        patch.setattr(registry.SecureDirectory, "stat", denied)
        assert (
            registry.dispatch(name, args, ctx).get("data", {}).get("not_applicable")
            != "no_manuscript"
        )
    if name in {"pe_numeric_audit_manuscript", "pe_validators_causal_language"}:
        results.unlink()
        result = registry.dispatch(name, args, ctx)
        assert result.get("data", {}).get("not_applicable") != "no_manuscript"
        with monkeypatch.context() as patch:
            patch.setattr(registry, "_MANUSCRIPT_ONLY", {})
            assert result == registry.dispatch(name, args, ctx)
