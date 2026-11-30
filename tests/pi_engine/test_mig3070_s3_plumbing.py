from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from easyicu.pi_engine import config, contracts, registry, tools_results, workspace
from easyicu.research_agent.reporting import pdf_render
from easyicu.webserver.pi_copilot.contracts import PiCopilotError
from easyicu.webserver.pi_copilot.host_tool_dispatcher import (
    HostToolDispatcher,
    HostToolDispatchRejected,
    HostToolOutcome,
)
from easyicu.webserver.pi_copilot.resource_lifecycle import (
    WebMemoryAdmission,
    WebMemoryPolicy,
)
from easyicu.webserver.pi_copilot.service import PiCopilotService


def _ctx(tmp_path: Path) -> contracts.ToolContext:
    ws = workspace.EngineWorkspace(tmp_path, "s3-plumb", "s3-study")
    return ws.create_run(
        "s3-sess", "s3-run", {"database": "miiv"}, config.EngineConfig(engine="pi")
    )


def _seed_results(ctx: contracts.ToolContext) -> None:
    est = {
        "id": "primary_or",
        "label": "Early vs delayed vasopressor",
        "measure": "odds_ratio",
        "estimate": 0.82,
        "ci_low": 0.65,
        "ci_high": 1.03,
        "p_value": 0.09,
        "n": 120,
        "events": 30,
        "method": "logistic_regression",
        "supported": True,
    }
    tbl = {
        "id": "table_1",
        "title": "Baseline (50% early_arm)",
        "columns": ["Var", "Val"],
        "rows": [["N", "120"]],
    }
    payload = {
        "question": "Does early vasopressor timing associate with 28-day mortality?",
        "database": "MIMIC-IV",
        "cohort_flow": [{"step": "Adult ICU stays", "n": 120}],
        "definitions": [{"role": "outcome", "key": "mortality_28d"}],
        "estimates": [est],
        "tables": [tbl],
        "limitations": ["Retrospective cohort."],
        "citation_keys": ["vincent_sofa_1996"],
    }
    assert registry.dispatch("pe_results_record", payload, ctx)["status"] == "ok"


def _stub_pdf_render(captured: dict[str, str]):
    def _fake(**kwargs: Any) -> pdf_render.PDFRenderResult:
        tex_path: Path = kwargs["tex_path"]
        captured["tex"] = tex_path.read_text(encoding="utf-8")
        out_dir = kwargs.get("output_dir") or tex_path.parent
        pdf_out, log_out = out_dir / "manuscript.pdf", out_dir / "manuscript.log"
        pdf_out.write_bytes(b"%PDF-1.4\n%%EOF\n")
        log_out.write_text("ok\n", encoding="utf-8")
        return pdf_render.PDFRenderResult(pdf_out, log_out, None, "stub", True, ())

    return _fake


def test_write_manuscript_renders_latex_via_scaffold_to_latex(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """LEG-066: pe_results_write_manuscript compiles LaTeX via scaffold_to_latex."""
    ctx = _ctx(tmp_path)
    _seed_results(ctx)

    captured: dict[str, str] = {}
    monkeypatch.setattr(tools_results, "render_pdf_for_run", _stub_pdf_render(captured))
    res = registry.dispatch(
        "pe_results_write_manuscript",
        {
            "sections": {
                "title": "Early Vasopressor Timing: 50% Cohort_A Evaluation",
                "abstract": "Observed mortality across 120 ICU stays (OR 0.82) [@vincent_sofa_1996].",
                "introduction": "Sepsis organ dysfunction uses SOFA [@vincent_sofa_1996].",
                "methods": "Analyzed 120 adult ICU stays with logistic regression.",
                "results": "Primary estimate was OR 0.82 (95% CI 0.65 to 1.03, p=0.09).",
                "discussion": "Consistent with prior observational ICU cohorts.",
                "limitations": "Observational design limits causal interpretation.",
            },
            "citation_keys": ["vincent_sofa_1996"],
        },
        ctx,
    )
    assert res["status"] == "ok", res
    tex = captured["tex"]
    assert "\\documentclass" in tex and "\\section{" in tex
    assert "50\\%" in tex and "Cohort\\_A" in tex
    files = {Path(f).name: ctx.workspace / f for f in res["files"]}
    assert files["manuscript.pdf"].is_file() and files["references.bib"].is_file()
    md = files["manuscript.md"].read_text(encoding="utf-8")
    for h in ("Abstract", "Introduction", "Methods", "Results", "Discussion"):
        assert f"## {h}" in md


def test_workflow_orchestration_and_role_handoff_wiring() -> None:
    root = Path(__file__).resolve().parents[2]
    runner = (root / "tools/pi_engine/pi_runner.mjs").read_text(encoding="utf-8")
    wf_path = root / "src/easyicu/pi_engine/prompts/research_workflow.md"
    workflow = wf_path.read_text(encoding="utf-8").lower()
    defined = {p.stem for p in (root / "src/easyicu/pi_engine/agents").glob("*.md")}
    roles = {"planner", "reviewer", "analyst", "writer", "auditor"}
    assert (
        "const sub = buildSubagentLoaderConfig();" in runner and wf_path.name in runner
    )
    assert "...(sub?.appendSystemPrompt ?? [])" in runner
    assert roles.issubset(defined)
    handoffs = [
        "`planner`:",
        "`reviewer`:",
        'agent: "analyst"',
        'agent: "writer"',
        'agent: "auditor"',
    ]
    positions = [workflow.index(handoff) for handoff in handoffs]
    assert positions == sorted(positions)
    ext = root / "src/easyicu/pi_engine/extensions/subagent/index.ts"
    assert ext.is_file()


def test_pi_copilot_memory_admission_and_host_tool_dispatcher(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """LEG-081 & LEG-176: WebMemoryAdmission on PiCopilotService and HostToolDispatcher."""
    adm = WebMemoryAdmission(WebMemoryPolicy(soft_rss_mb=50, emergency_rss_mb=100))
    svc = PiCopilotService(store_path=tmp_path / "sessions.json", memory_admission=adm)
    mem = svc.resource_status()["memory"]
    assert mem["soft_rss_mb"] == 50 and mem["emergency_rss_mb"] == 100

    rss_target = "easyicu.webserver.pi_copilot.resource_lifecycle.process_tree_rss_mb"
    monkeypatch.setattr(rss_target, lambda pid=None: 40.0)
    snap = svc._admit_new_work()
    assert snap["process_tree_rss_mb"] == 40.0 and snap["pressure"] == "normal"

    monkeypatch.setattr(rss_target, lambda pid=None: 150.0)
    with pytest.raises(PiCopilotError) as exc_info:
        svc._admit_new_work()
    assert exc_info.value.status_code == 429

    release, started = threading.Event(), threading.Event()
    outcomes: list[HostToolOutcome] = []
    dispatcher = HostToolDispatcher(max_workers=1, max_pending=2)

    def _submit(op_id: str, fn: Any) -> None:
        dispatcher.submit(
            session_id="s1",
            operation_id=op_id,
            mutating=False,
            execute=fn,
            respond=outcomes.append,
        )

    try:

        def _slow() -> dict[str, Any]:
            started.set()
            release.wait(timeout=5.0)
            return {"ok": True}

        _submit("op-1", _slow)
        assert started.wait(timeout=2.0)
        _submit("op-2", lambda: {"ok": True})
        with pytest.raises(HostToolDispatchRejected):
            _submit("op-3", lambda: {"ok": True})
        release.set()
        assert dispatcher.wait_until_idle(timeout=5.0)
        assert len(outcomes) == 2 and all(o.ok for o in outcomes)
    finally:
        release.set()
        dispatcher.shutdown()
