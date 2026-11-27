import json

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine import validators
from easyicu.pi_engine import validators_w2b


@pytest.mark.parametrize(
    "name,args,code",
    [
        ("definitions", {}, "definition_disclosure_missing"),
        ("privacy", {}, "results_unreadable"),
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
                    "research_question": "Synthetic question",
                    "citations": [
                        {
                            "key": "study",
                            "title": "Synthetic study",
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
def test_mixed_checks_keep_independent_findings(tmp_path, name, args, code):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    if name == "definitions":
        (tmp_path / "results").mkdir()
        (tmp_path / "results/result_tables.json").write_text(
            json.dumps(
                {
                    "question": "Synthetic question",
                    "database": "miiv",
                    "cohort_flow": [],
                    "definitions": [],
                    "estimates": [],
                }
            )
        )
    result = dispatch(f"pe_validators_{name}", args, ctx)
    assert result["status"] == "ok" and result["guard"] == "passed"
    assert result["data"]["not_applicable"] == "no_manuscript"
    assert code in {item["code"] for item in result["data"]["findings"]}
    assert "manuscript_missing" not in {
        item["code"] for item in result["data"]["findings"]
    }
    (tmp_path / "manuscript").mkdir()
    manuscript = tmp_path / "manuscript/manuscript.md"
    for content in (b"", b"Synthetic manuscript."):
        manuscript.write_bytes(content)
        actual = dispatch(f"pe_validators_{name}", args, ctx)
        assert actual.get("data", {}).get("not_applicable") != "no_manuscript"
        if not content and name == "definitions":
            assert "manuscript_unreadable" in {
                item["code"] for item in actual["data"]["findings"]
            }


def test_coding_findings_are_independent_of_missing_disclosure(tmp_path):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    (tmp_path / "results").mkdir()
    (tmp_path / "receipts").mkdir()
    document = {
        "question": "Synthetic question",
        "database": "miiv",
        "cohort_flow": [],
        "estimates": [],
        "definitions": [
            {
                "role": "exposure",
                "key": "custom:alpha",
                "note": "Synthetic",
                "absence_coded_negative": True,
            },
            {
                "role": "outcome",
                "key": "custom:beta",
                "note": "Synthetic",
                "absence_coded_negative": True,
            },
        ],
    }
    (tmp_path / "results/result_tables.json").write_text(json.dumps(document))
    receipt = {
        "tools_called": [
            {
                "tool": "pe_data_build_table",
                "guard_status": "passed",
                "absence_semantics": {
                    "custom:alpha": "missing_is_unknown",
                    "custom:beta": "positive_only_event",
                },
            }
        ]
    }
    (tmp_path / "receipts/run_receipt.json").write_text(json.dumps(receipt))
    result = dispatch("pe_validators_definitions", {}, ctx)
    codes = {item["code"] for item in result["data"]["findings"]}
    assert result["data"]["not_applicable"] == "no_manuscript"
    assert "unknown_absence_coded_negative" in codes
    assert "event_absence_disclosure_missing" not in codes


def test_recorded_literature_keeps_notes(tmp_path, monkeypatch):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )

    def recorded(_name, _ctx, notes):
        notes.append(
            validators._finding("synthetic_note", "Review note.", "Review.", "results/")
        )
        return {
            "literature": {"research_question": "Synthetic question", "citations": []}
        }

    monkeypatch.setattr(validators_w2b, "_record_inputs", recorded)
    result = dispatch(
        "pe_validators_literature_completeness", {"from_records": True}, ctx
    )
    assert result["data"]["not_applicable"] == "no_manuscript"
    assert [item["code"] for item in result["data"]["findings"]] == ["synthetic_note"]
