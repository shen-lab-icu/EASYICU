import json

import pytest

from easyicu.pi_engine import validators, validators_w2b
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch


def context(path):
    return ToolContext("synthetic", "synthetic", path, {}, EngineConfig(engine="pi"), path / "guard.jsonl")


def results(path):
    (path / "results").mkdir()
    (path / "results/result_tables.json").write_text(json.dumps({
        "question": "Synthetic", "database": "miiv", "cohort_flow": [], "definitions": [], "estimates": []
    }))


@pytest.mark.parametrize("payload", [b"", b"\xff", b"x" * 2_000_001], ids=["empty", "invalid", "oversized"])
def test_definitions_rechecks_appearing_unreadable_snapshot(tmp_path, monkeypatch, payload):
    results(tmp_path)
    original = validators._read_results

    def appear(ctx):
        document = original(ctx)
        (tmp_path / "manuscript").mkdir()
        (tmp_path / "manuscript/manuscript.md").write_bytes(payload)
        return document

    monkeypatch.setattr(validators, "_read_results", appear)
    result = dispatch("pe_validators_definitions", {}, context(tmp_path))
    codes = {item["code"] for item in result["data"]["findings"]}
    assert "manuscript_unreadable" in codes
    assert "definition_disclosure_missing" in codes
    assert "not_applicable" not in result["data"]


@pytest.mark.parametrize("name,args,code", [
    ("reader_labels", {"labels": {"group_code": "Group label"}, "figure_captions": ["group_code"]}, "reader_display_label_issue"),
    ("literature_completeness", {"literature": {"research_question": "Synthetic", "citations": [{"key": "study", "title": "Synthetic", "year": "unknown", "venue": "Journal"}]}}, "incomplete_literature_reference"),
])
def test_appearing_manuscript_preserves_independent_findings(tmp_path, monkeypatch, name, args, code):
    original = validators._no_manuscript
    calls = 0

    def appear(ctx, pdf):
        nonlocal calls
        calls += 1
        if calls == 2:
            (tmp_path / "manuscript").mkdir()
            (tmp_path / "manuscript/manuscript.md").write_text("Synthetic manuscript.")
        return original(ctx, pdf)

    monkeypatch.setattr(validators, "_no_manuscript", appear)
    data = dispatch(f"pe_validators_{name}", args, context(tmp_path))["data"]
    assert code in {item["code"] for item in data["findings"]}
    assert "not_applicable" not in data


def test_recorded_replay_status_survives_notes(tmp_path, monkeypatch):
    def recorded(_name, _ctx, notes):
        notes.append(validators._finding("synthetic_note", "Review note.", "Review.", "results/"))
        return {"literature": {"research_question": "Synthetic", "citations": []}, "_replay_status": "synthetic"}

    monkeypatch.setattr(validators_w2b, "_record_inputs", recorded)
    data = dispatch("pe_validators_literature_completeness", {"from_records": True}, context(tmp_path))["data"]
    assert data["replay_status"] == "synthetic"


@pytest.mark.parametrize("payload", [b"", b"\xff", b"x" * 2_000_001], ids=["empty", "invalid", "oversized"])
def test_definitions_snapshot_after_independent_findings(tmp_path, monkeypatch, payload):
    results(tmp_path)
    original = validators._feedback
    created = False

    def appear(issues):
        nonlocal created
        result = original(issues)
        if not created:
            created = True
            (tmp_path / "manuscript").mkdir()
            (tmp_path / "manuscript/manuscript.md").write_bytes(payload)
        return result

    monkeypatch.setattr(validators, "_feedback", appear)
    data = dispatch("pe_validators_definitions", {}, context(tmp_path))["data"]
    assert "manuscript_unreadable" in {item["code"] for item in data["findings"]}
    assert "definition_disclosure_missing" in {item["code"] for item in data["findings"]}
    assert "not_applicable" not in data
