from __future__ import annotations

from tests.support.node import run_node

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from test_b3_analysis_two_sections import certify_export
from test_m1c_results import COMPLETE_MANUSCRIPT

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/pi_engine"
SECTIONS = {
    "title": "Synthetic aggregate study",
    "abstract": "We examined a synthetic contrast.",
    "introduction": "Previous synthetic research motivates this contrast.",
    "methods": "We summarized the synthetic observations.",
    "results": "We estimated the contrast.",
    "discussion": "The contrast is descriptive.",
    "limitations": "The data are synthetic.",
}
ESTIMATE = {
    "id": "contrast", "label": "Synthetic contrast", "measure": "mean_difference",
    "method": "sample mean difference", "estimate": 0.5, "n": 40,
}


@pytest.fixture
def context(tmp_path):
    (tmp_path / "tables").mkdir()
    return ToolContext("synthetic", "synthetic", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "guard.jsonl")


@pytest.mark.parametrize("code", [
    'from pathlib import Path\nPath("code/analysis.py").write_text("synthetic")',
    'raise ValueError("synthetic private diagnostic")',
    'import sys\nsys.exit("synthetic private diagnostic")',
], ids=["read-only", "raised", "unknown"])
def test_crash_reports_fixed_class(context, code):
    result = dispatch("pe_sandbox_run_python", {"code": code}, context)
    assert result.get("error_code") == "sandbox_failed"
    assert result["status"] == "error"
    assert result["data"] == {"error_class": "ScriptCrash"}
    assert "synthetic private diagnostic" not in json.dumps(result)
    assert "Traceback" not in json.dumps(result)


@pytest.mark.parametrize(("code", "reason"), [
    ('import sys\nprint("synthetic diagnostic", file=sys.stderr)', "unsafe_stream"),
    ('print("synthetic malformed output")', "invalid_aggregate_shape"),
    ("""print('{"aggregates":{"bad label":{"n":20}}}')""", "invalid_aggregate_label"),
    ("""print('{"aggregates":{"all":{"n":false}}}')""", "invalid_count"),
    ("""print('{"aggregates":{"all":{"n":20,"mean":"bad"}}}')""", "invalid_statistic"),
], ids=["stream", "shape", "label", "count", "statistic"])
def test_invalid_stream_reports_only_fixed_reason(context, code, reason):
    result = dispatch("pe_sandbox_run_python", {"code": code}, context)
    assert result.get("error_code") == "sandbox_output_rejected"
    assert (result["status"], result["guard"], result["data"]) == ("error", "blocked", {"reason": reason})
    assert "synthetic diagnostic" not in json.dumps(result)
    assert "synthetic malformed output" not in json.dumps(result)


def test_rows_like_json_stays_withheld(context):
    script = """import pandas as pd
print(pd.DataFrame({"synthetic_measure": range(20)}).head().to_json())
"""
    result = dispatch("pe_sandbox_run_python", {"code": script}, context)
    assert result["guard"] == "blocked"
    assert result.get("error_code") == "sandbox_output_rejected"
    assert result["data"] == {"reason": "invalid_aggregate_shape"}
    assert "synthetic_measure" not in json.dumps(result)


@pytest.fixture
def stub_pdf(monkeypatch):
    from easyicu.pi_engine import tools_results
    from easyicu.research_agent.reporting.pdf_render import PDFRenderResult

    def render(*, tex_path):
        pdf_path = tex_path.with_suffix(".pdf")
        pdf_path.write_bytes(b"%PDF-1.4\n")
        return PDFRenderResult(pdf_path, None, None, "test", True, [])

    monkeypatch.setattr(tools_results, "render_pdf_for_run", render)


def test_stub_gateway_searches_and_records_staged_literature(tmp_path, stub_pdf, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    from gateway_pi import PiGateway

    work = tmp_path / "work"
    work.mkdir()
    packet = tmp_path / "docs/literature"
    packet.mkdir(parents=True)
    key = "Fern-Study"
    abstract = "Verbatim wording about a fern canopy."
    bib = f"@article{{{key}, title={{A {{Fern}} study}}, author={{F. Tester}}, year={{2020}}}}\n"
    (packet / "references.bib").write_text(bib, encoding="utf-8")
    (packet / "abstracts.jsonl").write_text(json.dumps({"key": key, "abstract": abstract}) + "\n",
                                         encoding="utf-8")
    gateway = SimpleNamespace(
        run=tmp_path, config=EngineConfig(engine="pi"), source={}, stub=True, call_log=[], failed_calls=[],
        allowed_tools={"pe_literature_search", "pe_results_record", "pe_results_write_manuscript"},
    )

    result = PiGateway.dispatch_tool(gateway, "pe_literature_search", {"query": "canopy"})
    assert result["status"] == "ok"
    assert result["data"]["citations"].get(key, {}).get("abstract") == abstract
    assert "strobe_2007" in PiGateway.dispatch_tool(
        gateway, "pe_literature_search", {"query": "STROBE"},
    )["data"]["citations"]
    recorded = PiGateway.dispatch_tool(gateway, "pe_results_record", {
        "question": SECTIONS["title"], "database": "synthetic", "citation_keys": [key],
    })
    assert recorded["status"] == "ok"
    written = PiGateway.dispatch_tool(gateway, "pe_results_write_manuscript", {"sections": {
        **SECTIONS, "introduction": f"Previous work [@{key}] motivates this contrast.",
    }})
    assert written["status"] == "ok"
    bibliography = (work / "manuscript/references.bib").read_text(encoding="utf-8")
    assert re.search(r"@article\{Fern-Study,", bibliography)
    assert (packet / "references.bib").read_text(encoding="utf-8") == bib
    (work / "manuscript/manuscript.md").write_text(COMPLETE_MANUSCRIPT, encoding="utf-8")
    feedback = dispatch("pe_export_package", {}, ToolContext(
        "synthetic", "synthetic", work, {}, EngineConfig(engine="pi"), work / "guard.jsonl",
    ))["data"]
    assert {k: v for k, v in feedback.items() if k != "disclosure_findings"} == {
        "analysis_status": "not_completed",
        "protocol": "missing",
        "reason": "protocol_missing",
        "protocol_nudged": True,
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required")
@pytest.mark.parametrize("cite", [False, True], ids=["background", "citation"])
def test_empty_bibliography_fires_recovery_nudge(context, stub_pdf, cite):
    assert dispatch("pe_results_record", {
        "question": SECTIONS["title"], "database": "synthetic", "estimates": [ESTIMATE],
    }, context)["status"] == "ok"
    assert dispatch("pe_results_write_manuscript", {
        "sections": {**SECTIONS, "introduction": "" if cite else SECTIONS["introduction"]},
    }, context)["status"] == "ok"
    with (context.workspace / "manuscript/manuscript.md").open("a", encoding="utf-8") as handle:
        if cite:
            handle.write("\nPrior work [@missing_source] motivates this.\n")
        handle.write("\n\n" + COMPLETE_MANUSCRIPT)
    result = dispatch("pe_export_package", {}, context)
    assert result["status"] == "ok"
    assert {k: v for k, v in result["data"].items() if k != "disclosure_findings"} == {"analysis_status": "not_completed", "reason": "empty_bibliography"}
    receipt = json.loads((context.workspace / "receipts/deliverables.json").read_bytes())
    assert receipt["reason"] == "empty_bibliography"
    source = (TOOLS / "pi_runner.mjs").read_text(encoding="utf-8")
    classify = re.search(r'(    if \(e\.name === "pe_export_package".*?\n    \})\n', source, re.S)
    nudges = re.search(r'const NUDGE = .*?(?=if \(process\.argv\[1\])', source, re.S)
    choose = re.search(r'input = incomplete \? INCOMPLETE_NUDGE : NUDGE;', source)
    assert classify and nudges and choose
    js = (
        "let exported = false, incomplete = false, input; const e = {name: 'pe_export_package'};"
        f"const text = {json.dumps(json.dumps(result))};"
        + nudges.group() + classify.group() + choose.group()
        + "console.log(JSON.stringify({exported, incomplete, input}));"
    )
    proc = run_node("node", js, check=True, timeout=30)
    selected = json.loads(proc.stdout)
    assert selected["exported"] is False and selected["incomplete"] is True
    assert "bibliography" in selected["input"]


def test_bridge_delivers_standalone_analysis_and_value_free_lineage(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    from deliverables_bridge import AGENT_SECTION, bridge_deliverables
    from gateway_pi import PiGateway

    code = tmp_path / "work/code"
    code.mkdir(parents=True)
    (code / "analysis.py").write_text("assert sum((2, 3)) == 5\n", encoding="utf-8")
    calls = [{"tool": "pe_data_sources", "arguments": {}}]
    PiGateway.write_replay(SimpleNamespace(call_log=calls, source={"database": "miiv"}), code / "pe_tool_replay.py")
    guards = [
        {
            "tool": "pe_data_build_table",
            "status": "error",
            "arguments": {
                "concepts": [
                    {
                        "key": "synthetic_measure",
                        "window": {"start_hours": 0, "end_hours": 12},
                        "aggregation": "mean",
                    }
                ],
            },
        },
        {"tool": "pe_concepts_get", "status": "error", "arguments": {
            "key": "synthetic_missing", "value": 0.1234, "comment": "secret_result",
        }},
        {"tool": "pe_data_sources", "status": "ok", "data": {
            "tests": [{"p_value": 0.1234, "family": "secret_result"}], "alpha": 0.05,
        }},
    ]
    (tmp_path / "guard.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in guards), encoding="utf-8",
    )
    certify_export(tmp_path / "work")
    bridged = bridge_deliverables(tmp_path, {}, {})
    deliverables = tmp_path / "work/deliverables"
    analysis = deliverables / "analysis.py"
    _, marker, agent = analysis.read_text(encoding="utf-8").partition(AGENT_SECTION)
    assert marker and "easyicu.pi_engine" not in agent
    run = subprocess.run(
        [sys.executable, "deliverables/analysis.py"], cwd=deliverables.parent, capture_output=True, timeout=30
    )
    assert run.returncode == 0 and b"pe_data_sources ok" in run.stdout
    assert bridged.get("lineage.jsonl") is True
    lineage = (deliverables / "lineage.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in lineage.splitlines()]
    assert len(rows) == len(guards)
    assert [(row["tool"], row["status"]) for row in rows] == [(g["tool"], g["status"]) for g in guards]
    assert all(row["check_ids"] is None for row in rows)
    assert rows[0]["concept"] == ["synthetic_measure"]
    assert rows[0]["window"] == {"synthetic_measure": {"start_hours": 0, "end_hours": 12}}
    assert rows[0]["transform"] == {"synthetic_measure": {"aggregation": "mean"}}
    assert rows[1]["concept"] == ["synthetic_missing"]
    assert "0.1234" not in lineage and "secret_result" not in lineage and '"value"' not in lineage


def test_deliverable_analysis_excludes_unparseable_drafts(tmp_path):
    import ast
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "pi_engine"))
    from deliverables_bridge import AGENT_SECTION, bridge_deliverables

    code = tmp_path / "work" / "code"
    (code / "sandbox-a").mkdir(parents=True)
    (code / "sandbox-b").mkdir()
    (code / "sandbox-a" / "analysis.py").write_text('print("unterminated)\n', encoding="utf-8")
    (code / "sandbox-b" / "analysis.py").write_text("assert sum((2, 3)) == 5\n", encoding="utf-8")
    records = [
        {
            "tool": "pe_sandbox_run_python",
            "order": 1,
            "sandbox_script": "code/sandbox-a/analysis.py",
            "status": "error",
            "error_code": "sandbox_failed",
        },
        {
            "tool": "pe_sandbox_run_python",
            "order": 2,
            "sandbox_script": "code/sandbox-b/analysis.py",
            "status": "ok",
        },
    ]
    (tmp_path / "guard.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    certify_export(tmp_path / "work")
    bridge_deliverables(tmp_path, {}, {})
    analysis = (tmp_path / "work" / "deliverables" / "analysis.py").read_text(encoding="utf-8")
    ast.parse(analysis)
    _, marker, agent = analysis.partition(AGENT_SECTION)
    assert marker and "# sandbox-a/analysis.py: parse_error" in agent
    assert "assert sum((2, 3)) == 5" in agent and "unterminated" not in agent
