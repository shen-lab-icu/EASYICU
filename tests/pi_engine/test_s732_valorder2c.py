import json

import pytest

from easyicu.pi_engine import validators, validators_w2b
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch


def context(path):
    return ToolContext(
        "synthetic",
        "synthetic",
        path,
        {},
        EngineConfig(engine="pi"),
        path / "guard.jsonl",
    )


def results(path):
    (path / "results").mkdir()
    (path / "results/result_tables.json").write_text(
        json.dumps(
            {
                "question": "Synthetic",
                "database": "miiv",
                "cohort_flow": [],
                "definitions": [],
                "estimates": [],
            }
        )
    )


@pytest.mark.parametrize(
    "payload", [b"", b"\xff", b"x" * 2_000_001], ids=["empty", "invalid", "oversized"]
)
def test_definitions_rechecks_appearing_unreadable_snapshot(
    tmp_path, monkeypatch, payload
):
    results(tmp_path)
    original, original_read = validators._read_results, validators._read
    observed = False

    def read(workspace, relative, *args):
        nonlocal observed
        observed |= relative == validators._MANUSCRIPT
        return original_read(workspace, relative, *args)

    def appear(ctx):
        assert observed
        document = original(ctx)
        (tmp_path / "manuscript").mkdir()
        (tmp_path / "manuscript/manuscript.md").write_bytes(payload)
        return document

    monkeypatch.setattr(validators, "_read_results", appear)
    monkeypatch.setattr(validators, "_read", read)
    result = dispatch("pe_validators_definitions", {}, context(tmp_path))
    codes = {item["code"] for item in result["data"]["findings"]}
    assert "manuscript_unreadable" in codes
    assert "definition_disclosure_missing" in codes
    assert "not_applicable" not in result["data"]


@pytest.mark.parametrize(
    "name,args,code",
    [
        (
            "reader_labels",
            {
                "labels": {"group_code": "Group label"},
                "figure_captions": ["group_code"],
            },
            "reader_display_label_issue",
        ),
        (
            "literature_completeness",
            {
                "literature": {
                    "research_question": "Synthetic",
                    "citations": [
                        {
                            "key": "study",
                            "title": "Synthetic",
                            "year": "unknown",
                            "venue": "Journal",
                        }
                    ],
                }
            },
            "incomplete_literature_reference",
        ),
    ],
)
def test_appearing_manuscript_preserves_independent_findings(
    tmp_path, monkeypatch, name, args, code
):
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
        notes.append(
            validators._finding("synthetic_note", "Review note.", "Review.", "results/")
        )
        return {
            "literature": {"research_question": "Synthetic", "citations": []},
            "_replay_status": "synthetic",
        }

    monkeypatch.setattr(validators_w2b, "_record_inputs", recorded)
    data = dispatch(
        "pe_validators_literature_completeness",
        {"from_records": True},
        context(tmp_path),
    )["data"]
    assert data["replay_status"] == "synthetic"


@pytest.mark.parametrize(
    "payload", [b"", b"\xff", b"x" * 2_000_001], ids=["empty", "invalid", "oversized"]
)
def test_definitions_snapshot_after_independent_findings(
    tmp_path, monkeypatch, payload
):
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
    assert "definition_disclosure_missing" in {
        item["code"] for item in data["findings"]
    }
    assert "not_applicable" not in data


def test_privacy_rechecks_appearance(tmp_path, monkeypatch):
    original = validators._no_manuscript
    calls = 0

    def appear(ctx, pdf):
        nonlocal calls
        calls += 1
        if calls == 2:
            (tmp_path / "manuscript").mkdir()
            (tmp_path / "manuscript/manuscript.md").write_text(
                "Patient ID: SYNTHETIC-PRIVATE-ROW"
            )
        return original(ctx, pdf)

    monkeypatch.setattr(validators, "_no_manuscript", appear)
    data = dispatch("pe_validators_privacy", {}, context(tmp_path))["data"]
    assert "not_applicable" not in data
    assert "identifier_in_manuscript" in {item["code"] for item in data["findings"]}


def test_definitions_appearing_symlink_after_audit(tmp_path, monkeypatch):
    results(tmp_path)
    original = validators._feedback
    created = False

    def appear(issues):
        nonlocal created
        result = original(issues)
        if not created:
            created = True
            (tmp_path / "manuscript").mkdir()
            (tmp_path / "manuscript/manuscript.md").symlink_to("missing")
        return result

    monkeypatch.setattr(validators, "_feedback", appear)
    data = dispatch("pe_validators_definitions", {}, context(tmp_path))["data"]
    assert "manuscript_unreadable" in {item["code"] for item in data["findings"]}
    assert "not_applicable" not in data


def test_privacy_findings_against_base_payloads(tmp_path):
    # Findings captured from commit 3ca740ee0 using the same synthetic payloads.
    baseline = {
        "bibliography": [
            {
                "code": "results_unreadable",
                "finding_class": "integrity",
                "fix_hint": "Write a readable ResultsDocument to the expected location and rerun this check.",
                "location": "results/result_tables.json",
                "message": "The typed results document could not be read.",
                "severity": "error",
            },
            {
                "code": "identifier_in_manuscript",
                "finding_class": "integrity",
                "fix_hint": "Remove any identifiers and replace individual records with aggregate results.",
                "location": "manuscript/references.bib#line=1",
                "message": "A deliverable contains a possible identifier or record-level disclosure.",
                "severity": "error",
            },
            {
                "code": "manuscript_missing",
                "finding_class": "integrity",
                "fix_hint": "Write the manuscript in the expected workspace location.",
                "location": "manuscript/",
                "message": "No manuscript was available for review.",
                "severity": "error",
            },
        ],
        "pdf": [
            {
                "code": "results_unreadable",
                "finding_class": "integrity",
                "fix_hint": "Write a readable ResultsDocument to the expected location and rerun this check.",
                "location": "results/result_tables.json",
                "message": "The typed results document could not be read.",
                "severity": "error",
            },
            {
                "code": "manuscript_unreadable",
                "finding_class": "integrity",
                "fix_hint": "Provide a regular UTF-8 text file or a PDF with a text layer.",
                "location": "manuscript/manuscript.pdf",
                "message": "The manuscript artifact could not be read.",
                "severity": "error",
            },
        ],
        "symlink": [
            {
                "code": "results_unreadable",
                "finding_class": "integrity",
                "fix_hint": "Write a readable ResultsDocument to the expected location and rerun this check.",
                "location": "results/result_tables.json",
                "message": "The typed results document could not be read.",
                "severity": "error",
            },
            {
                "code": "manuscript_unreadable",
                "finding_class": "integrity",
                "fix_hint": "Provide a regular UTF-8 text file or a PDF with a text layer.",
                "location": "manuscript/manuscript.md",
                "message": "The manuscript artifact could not be read.",
                "severity": "error",
            },
        ],
    }
    for kind in ("bibliography", "pdf", "symlink"):
        path = tmp_path / kind
        (path / "manuscript").mkdir(parents=True)
        if kind == "bibliography":
            (path / "manuscript/references.bib").write_text(
                "@article{x, title={Patient ID: SYNTHETIC-PRIVATE-ROW}}"
            )
        elif kind == "pdf":
            (path / "manuscript/manuscript.pdf").write_bytes(b"%PDF-1.4 invalid")
        else:
            (path / "manuscript/manuscript.md").symlink_to("missing")
        data = dispatch("pe_validators_privacy", {}, context(path))["data"]
        expected = [f for f in baseline[kind] if f["code"] != "manuscript_missing"]
        assert data["findings"] == expected
        assert data.get("not_applicable") == (
            "no_manuscript" if kind == "bibliography" else None
        )


@pytest.mark.parametrize(
    "name,args,code",
    [
        (
            "reader_labels",
            {
                "labels": {"group_code": "Group label"},
                "figure_captions": ["group_code"],
            },
            "reader_display_label_issue",
        ),
        (
            "literature_completeness",
            {
                "literature": {
                    "research_question": "Synthetic",
                    "citations": [
                        {
                            "key": "study",
                            "title": "Synthetic",
                            "year": "unknown",
                            "venue": "Journal",
                        }
                    ],
                }
            },
            "incomplete_literature_reference",
        ),
    ],
)
def test_appearing_unreadable_preserves_independent_findings(
    tmp_path, monkeypatch, name, args, code
):
    original = validators._no_manuscript
    calls = 0

    def appear(ctx, pdf):
        nonlocal calls
        calls += 1
        if calls == 2:
            (tmp_path / "manuscript").mkdir()
            (tmp_path / "manuscript/manuscript.md").write_bytes(b"\xff")
        return original(ctx, pdf)

    monkeypatch.setattr(validators, "_no_manuscript", appear)
    data = dispatch(f"pe_validators_{name}", args, context(tmp_path))["data"]
    codes = {item["code"] for item in data["findings"]}
    assert {code, "manuscript_unreadable"} <= codes
    assert "not_applicable" not in data


def test_definitions_permission_error_on_retry(tmp_path, monkeypatch):
    results(tmp_path)
    original_feedback, original_read = validators._feedback, validators._read
    attempted = False

    def appear(issues):
        nonlocal attempted
        result = original_feedback(issues)
        attempted = True
        return result

    def unreadable(workspace, relative, *args):
        if attempted and relative == validators._MANUSCRIPT:
            raise PermissionError("synthetic")
        return original_read(workspace, relative, *args)

    monkeypatch.setattr(validators, "_feedback", appear)
    monkeypatch.setattr(validators, "_read", unreadable)
    data = dispatch("pe_validators_definitions", {}, context(tmp_path))["data"]
    assert {"manuscript_unreadable", "definition_disclosure_missing"} <= {
        f["code"] for f in data["findings"]
    }
    assert "not_applicable" not in data
