import hashlib
import json
import os

import pytest

from easyicu.pi_engine import guard, readiness
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import RunReceipt, dispatch_recorded

RESULTS = "pe_results_record"
SCIENTIFIC = "pe_validators_flow"
MANUSCRIPT = "pe_results_write_manuscript"
EVIDENCE = "pe_numeric_audit_manuscript"
PRIVACY = "pe_validators_privacy"
EXPORT = "pe_export_package"
ARTIFACT = readiness.READINESS_FILE
COVERAGE = {"analysis_status": "completed", "endpoints": {"delivered": ["response"]}}
CLEAN = {"findings": [], "more_findings": False}


@pytest.fixture
def ctx(tmp_path):
    workspace = tmp_path / "work"
    private = tmp_path / "private"
    workspace.mkdir()
    private.mkdir()
    return ToolContext(
        "session", "run", workspace, {}, EngineConfig(engine="pi"), tmp_path / "guard",
        private_dir=private,
    )


def matrix(ctx):
    return json.loads((ctx.workspace / ARTIFACT).read_bytes())


def observed(ctx, tool, data=None, *, decision="passed", status="ok", **extra):
    result = {
        "data": data,
        "files": [],
        "guard": decision,
        "status": status,
        **extra,
    }
    return readiness.record_readiness(tool, ctx, lambda: result)


def aggregate(ctx, *, estimates=True, flow=True):
    return dispatch_recorded(
        RESULTS,
        {
            "question": "Summarize the synthetic contrast",
            "database": "synthetic",
            "cohort_flow": [{"step": "included", "n": 40}] if flow else [],
            "estimates": [
                {
                    "id": "contrast",
                    "label": "Synthetic contrast",
                    "measure": "OR",
                    "method": "logistic",
                    "n": 40,
                    "estimate": 1.5,
                }
            ]
            if estimates
            else [],
        },
        ctx,
    )


@pytest.mark.parametrize("stage", ["reset", "publication"])
def test_recorded_results_reports_readiness_write_failure(ctx, monkeypatch, stage):
    receipt = ctx.workspace / ARTIFACT
    results = ctx.workspace / "results/result_tables.json"
    if stage == "reset":
        observed(ctx, SCIENTIFIC, CLEAN)
        assert matrix(ctx)["gates"]["scientific_block"] == "passed"
        load = readiness._load

        def obstruct_after_load(root):
            # The directory replaces the receipt between reading and reset.
            prior = load(root)
            receipt.unlink()
            receipt.mkdir()
            return prior

        monkeypatch.setattr(readiness, "_load", obstruct_after_load)
    else:
        receipt.mkdir(parents=True)

    result = aggregate(ctx)
    ran = stage == "publication"
    assert result["data"]["readiness_error"] == {
        "code": "pe_readiness_receipt_failed",
        "dispatch_ran": ran,
    }
    assert receipt.is_dir()
    assert results.is_file() == ran
    if ran:
        assert (result["status"], result["guard"]) == ("ok", "passed")
        assert result["files"] == ["results/result_tables.json"]
        assert json.loads(results.read_bytes())["question"] == (
            "Summarize the synthetic contrast"
        )
    else:
        assert (result["status"], result["guard"]) == ("error", "blocked")
        assert result["error_code"] == "pe_readiness_receipt_failed"
        assert result["files"] == []


def manuscript(ctx):
    assert aggregate(ctx)["status"] == "ok"
    assert dispatch_recorded(SCIENTIFIC, {}, ctx)["status"] == "ok"
    observed(ctx, MANUSCRIPT, COVERAGE)
    observed(ctx, EVIDENCE, CLEAN)


def test_all_tiers_and_hosted_inventory(ctx):
    receipt = RunReceipt(ctx, {}, {RESULTS, SCIENTIFIC}, {SCIENTIFIC})
    empty = aggregate(ctx, estimates=False)
    assert empty["status"] == "ok" and matrix(ctx)["status"] == "not_ready"
    actual = aggregate(ctx)
    receipt.record_tool(RESULTS, actual)
    body = (ctx.workspace / ARTIFACT).read_bytes()
    inventory = json.loads((ctx.workspace / "receipts/run_receipt.json").read_bytes())
    assert {
        item["sha256"] for item in inventory["deliverables"] if item["path"] == ARTIFACT
    } == {hashlib.sha256(body).hexdigest()}
    assert matrix(ctx)["status"] == "analysis_only"
    manuscript(ctx)
    assert matrix(ctx)["status"] == "manuscript_ready"
    observed(ctx, EXPORT, COVERAGE)
    assert matrix(ctx)["status"] == "manuscript_ready"
    observed(ctx, PRIVACY, CLEAN)
    assert matrix(ctx)["status"] == "publication_ready"
    assert matrix(ctx)["blocking_gate"] is None
    guarded, decision = guard.guard_output(
        {
            "status": "ok",
            "summary": "Readiness recorded.",
            "files": [ARTIFACT],
            "data": matrix(ctx),
        },
        ctx,
    )
    assert decision == "passed" and guarded["data"] == matrix(ctx)


@pytest.mark.parametrize(
    ("tool", "gate"),
    [
        (SCIENTIFIC, "scientific_block"),
        (EVIDENCE, "evidence_checks"),
        (MANUSCRIPT, "manuscript"),
        (PRIVACY, "artifact_privacy"),
        (EXPORT, "export_scan"),
    ],
)
def test_every_explicit_block_is_named_even_without_other_receipts(ctx, tool, gate):
    result = observed(ctx, tool, decision="blocked", status="error")
    assert result["guard"] == "blocked"
    assert matrix(ctx)["status"] == "blocked"
    assert matrix(ctx)["blocking_gate"] == gate


def test_flow_finding_blocks_and_replacement_supersedes_it(ctx):
    assert aggregate(ctx, flow=False)["status"] == "ok"
    result = dispatch_recorded(SCIENTIFIC, {}, ctx)
    assert result["status"] == "ok" and ARTIFACT in result["files"]
    assert matrix(ctx)["blocking_gate"] == "scientific_block"
    aggregate(ctx)
    assert matrix(ctx)["status"] == "analysis_only"


def test_invalid_and_inconclusive_flow_retries_keep_the_confirmed_block(ctx):
    aggregate(ctx, flow=False)
    assert dispatch_recorded(SCIENTIFIC, {}, ctx)["status"] == "ok"
    assert matrix(ctx)["blocking_gate"] == "scientific_block"
    result = dispatch_recorded(SCIENTIFIC, {"unexpected": True}, ctx)
    assert result["error_code"] == "pe_invalid_arguments"
    assert matrix(ctx)["blocking_gate"] == "scientific_block"
    observed(ctx, SCIENTIFIC, CLEAN | {"more_findings": True})
    assert matrix(ctx)["blocking_gate"] == "scientific_block"
    aggregate(ctx)
    assert dispatch_recorded(SCIENTIFIC, {}, ctx)["status"] == "ok"
    assert matrix(ctx)["gates"]["scientific_block"] == "passed"


def test_definition_validator_blocks_publication_even_after_flow_passes(ctx):
    manuscript(ctx)
    observed(ctx, PRIVACY, CLEAN)
    observed(ctx, EXPORT, COVERAGE)
    assert matrix(ctx)["status"] == "publication_ready"
    definitions = dispatch_recorded("pe_validators_definitions", {}, ctx)
    assert definitions["status"] == "ok"
    assert any(
        finding["code"] == "definition_disclosure_missing"
        and finding["finding_class"] == "integrity"
        for finding in definitions["data"]["findings"]
    )
    assert matrix(ctx)["blocking_gate"] == "scientific_block"
    dispatch_recorded(SCIENTIFIC, {}, ctx)
    assert matrix(ctx)["gates"]["scientific_block"] == "blocked"
    aggregate(ctx)
    assert matrix(ctx)["gates"]["scientific_block"] == "pending"


@pytest.mark.parametrize(
    ("stage", "code"),
    [
        (MANUSCRIPT, "scientific_review_blocked"),
        (EXPORT, "scientific_review_unavailable"),
    ],
)
def test_scientific_preflight_refusal_blocks_scientific_gate(ctx, stage, code):
    manuscript(ctx)
    observed(ctx, stage, status="error", error_code=code)
    dispatch_recorded(SCIENTIFIC, {}, ctx)
    assert matrix(ctx)["blocking_gate"] == "scientific_block"


@pytest.mark.parametrize(
    "incomplete",
    [
        None,
        {},
        {"findings": None},
        {"findings": [{}], "more_findings": False},
        CLEAN | {"more_findings": True},
        CLEAN | {"not_applicable": "no_manuscript"},
        {"findings": [], "more_findings": 0},
    ],
)
def test_incomplete_audit_never_passes(ctx, incomplete):
    manuscript(ctx)
    observed(ctx, EVIDENCE, incomplete)
    assert matrix(ctx)["status"] == "analysis_only"


def test_earlier_checks_do_not_certify_a_new_manuscript(ctx):
    manuscript(ctx)
    observed(ctx, PRIVACY, CLEAN)
    observed(ctx, EXPORT, COVERAGE)
    assert matrix(ctx)["status"] == "publication_ready"
    observed(ctx, MANUSCRIPT, COVERAGE)
    assert matrix(ctx)["status"] == "analysis_only"
    observed(ctx, EVIDENCE, CLEAN)
    assert matrix(ctx)["status"] == "manuscript_ready"


def test_blank_manuscript_coverage_and_failed_export_cannot_promote(ctx):
    manuscript(ctx)
    observed(ctx, MANUSCRIPT, COVERAGE | {"endpoints": {"delivered": [" "]}})
    observed(ctx, EVIDENCE, CLEAN)
    assert matrix(ctx)["status"] == "analysis_only"
    manuscript(ctx)
    observed(ctx, PRIVACY, CLEAN)
    observed(ctx, EXPORT, COVERAGE | {"reason": "empty_bibliography"})
    assert matrix(ctx)["status"] == "manuscript_ready"
    observed(ctx, EXPORT, status="error", error_code="disclosure_incomplete")
    assert matrix(ctx)["blocking_gate"] == "export_scan"


@pytest.mark.parametrize(
    "invalid", [b"null", b"{}", b'{"gates":', b'{"gates":{},"gates":{}}']
)
def test_corrupt_state_is_discarded(ctx, invalid):
    path = ctx.workspace / ARTIFACT
    path.parent.mkdir()
    path.write_bytes(invalid)
    observed(ctx, PRIVACY, CLEAN)
    assert matrix(ctx)["status"] == "not_ready"


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_nonprivate_state_is_never_used(ctx, kind):
    manuscript(ctx)
    artifact = ctx.workspace / ARTIFACT
    other = ctx.workspace / "synthetic.json"
    artifact.rename(other)
    if kind == "symlink":
        artifact.symlink_to(other)
    elif kind == "hardlink":
        os.link(other, artifact)
    else:
        os.mkfifo(artifact)
    observed(ctx, EXPORT, COVERAGE)
    assert matrix(ctx)["status"] == "not_ready"
    assert json.loads(other.read_bytes())["status"] == "manuscript_ready"


@pytest.mark.parametrize("position", [0, 1])
def test_malformed_journal_leaves_analysis_pending(ctx, position):
    from test_g2_endpoint_coverage import analysis, estimate, freeze

    (ctx.workspace / "receipts").mkdir()
    freeze(ctx, "response")
    row = estimate(endpoint_id="response", n=40)
    analysis(ctx, row)
    path = ctx.workspace / "receipts/analysis_calls.json"
    journal = json.loads(path.read_bytes())
    journal["analyses"].insert(position, None)
    path.write_text(json.dumps(journal), encoding="utf-8")
    result = dispatch_recorded(
        RESULTS,
        {
            "question": "Summarize the synthetic contrast",
            "database": "miiv",
            "estimates": [row],
        },
        ctx,
    )
    assert result["status"] == "ok" and result["guard"] == "passed"
    assert result["data"]["readiness_note"] == "endpoint_records_unreadable"
    assert matrix(ctx)["gates"]["analysis"] == "pending"


def _render_publication(ctx, monkeypatch):
    import fitz
    from easyicu.research_agent.reporting.pdf_render import PDFRenderResult
    from test_g2_endpoint_coverage import analysis, estimate, freeze

    def render(*, tex_path):
        output = tex_path.with_suffix(".pdf")
        with fitz.open() as pdf:
            pdf.new_page().insert_text((50, 50), "Synthetic response estimate.")
            pdf.save(output)
        return PDFRenderResult(output, None, None, "test", True, [])

    monkeypatch.setattr(readiness.tools, "render_pdf_for_run", render)
    (ctx.workspace / "receipts").mkdir(exist_ok=True)
    freeze(ctx, "response")
    row = estimate(endpoint_id="response", n=40)
    analysis(ctx, row)
    arguments = {
        "question": "Describe the response contrast",
        "database": "miiv",
        "cohort_flow": [{"step": "included", "n": 40}],
        "estimates": [row],
    }
    assert dispatch_recorded(RESULTS, arguments, ctx)["status"] == "ok"
    prose = "We evaluated the synthetic response for the prespecified comparison. " * 4
    sections = dict.fromkeys(
        "introduction methods results discussion limitations conclusion".split(), prose
    )
    sections["title"] = "Synthetic response study"
    sections["abstract"] = "\n\n".join(
        f"**{label}:** {prose}"
        for label in ("Background", "Methods", "Results", "Conclusions")
    )
    manuscript_arguments = {"sections": sections, "citation_keys": ["strobe_2007"]}
    for tool, args in (
        (SCIENTIFIC, {}),
        (MANUSCRIPT, manuscript_arguments),
        (EVIDENCE, {}),
    ):
        result = dispatch_recorded(tool, args, ctx)
        assert result["status"] == "ok" and ARTIFACT in result["files"]
    assert matrix(ctx)["status"] == "manuscript_ready"
    for tool in (PRIVACY, EXPORT):
        result = dispatch_recorded(tool, {}, ctx)
        assert result["status"] == "ok" and ARTIFACT in result["files"]
    assert matrix(ctx)["status"] == "publication_ready"
    return manuscript_arguments


def test_real_manuscript_and_evidence_producers(ctx, monkeypatch):
    _render_publication(ctx, monkeypatch)


def test_hosted_readiness_after_render_failure(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from easyicu.pi_engine.workspace import EngineWorkspace
    from easyicu.research_agent.reporting.pdf_render import PDFRenderResult
    from easyicu.webserver.pi_copilot.service import PiCopilotService
    from easyicu.webserver.routes import pi_copilot

    service = PiCopilotService(store_path=tmp_path / "projects.json")
    service.workspace_root = tmp_path / "workspaces"
    workspace = EngineWorkspace(service.workspace_root, "project", "study")
    run = workspace.create_run("session", "run", {}, EngineConfig(engine="pi"))
    receipt = RunReceipt(run, {}, {MANUSCRIPT, EXPORT})
    arguments = _render_publication(run, monkeypatch)
    receipt.record_tool(EXPORT, dispatch_recorded(EXPORT, {}, run))
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    app = FastAPI()
    app.include_router(pi_copilot.router)
    url = f"/api/copilot/pi/engine-runs/run/files/{ARTIFACT}"
    with TestClient(app) as client:
        ready = client.get(url)
        assert (
            ready.status_code == 200 and ready.json()["status"] == "publication_ready"
        )
        monkeypatch.setattr(
            readiness.tools,
            "render_pdf_for_run",
            lambda **_: PDFRenderResult(None, None, None, "test", False, []),
        )
        failed = dispatch_recorded(MANUSCRIPT, arguments, run)
        assert failed["error_code"] == "pdf_render_failed"
        receipt.record_tool(MANUSCRIPT, failed)
        blocked = client.get(url)
        assert blocked.status_code == 200 and blocked.json() == matrix(run)
        assert blocked.json()["blocking_gate"] == "manuscript"
        artifact = run.workspace / ARTIFACT
        artifact.write_text(json.dumps(matrix(run) | {"extra": "synthetic text"}))
        receipt.record_tool(MANUSCRIPT, failed)
        assert client.get(url).status_code == 404


@pytest.mark.parametrize("raw", [None, b"", b"{", b'{"observations":{},"observations":{}}', b"[]", b"null"])
def test_public_readiness_refuses_invalid_json(raw):
    assert not readiness.is_public_readiness(raw)
