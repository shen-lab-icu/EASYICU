"""Failing-first tests for manuscript_audit_appendix.md as a first-class run document (U41)."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.research_agent.contracts.product_files import (
    HOST_DELIVERY_SOURCES,
    RUN_DELIVERABLES,
    RUN_DELIVERY_ARTIFACT_NAMES,
    RUN_DOCUMENT_SPECS,
    requested_deliverable_kinds,
)
from easyicu.research_agent.reporting import pdf_render, write_phase
from easyicu.webserver import agent_pipeline_runs, agent_runs, search_sources
from easyicu.webserver.pi_copilot.projections import project_job
from easyicu.webserver.pi_copilot.tools import _document_resource
from easyicu.webserver.routes import pi_copilot as pi_routes
from easyicu.webserver.run_file_guide import run_file_guide


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_synthetic_run(
    base_dir: Path,
    *,
    run_id: str = "run_synth_appendix",
    include_appendix: bool = True,
    bind_appendix_in_receipt: bool = True,
    with_pipeline_owner: bool = True,
) -> dict[str, object]:
    """Build a synthetic wrapper (and optional pipeline owner) with PDF + bib (+ appendix)."""
    wrapper = base_dir / "wrapper"
    owner = wrapper / "pipeline" / run_id if with_pipeline_owner else wrapper
    owner.mkdir(parents=True, exist_ok=True)
    wrapper.mkdir(parents=True, exist_ok=True)

    bound_text = "# Synthetic Study\n\n## Results\n\nObserved estimate was 1.42.\n"
    tex_bytes = b"\\documentclass{article}\\begin{document}Synthetic\\end{document}\n"
    bib_bytes = b"@article{synth2025, title={Synthetic Ref}, author={Doe, J.}, year={2025}}\n"
    pdf_bytes = b"%PDF-1.4\n% synthetic watermarked draft\n%%EOF\n"
    appendix_bytes = (
        "# Manuscript Audit Appendix\n\n"
        "- evidence_id: synth_metric_01\n"
        "- numeric_provenance: value=1.42; step=synth_step\n"
    ).encode("utf-8")

    (owner / "manuscript_scaffold_bound.md").write_text(bound_text, encoding="utf-8")
    (owner / "manuscript_critique.json").write_text(
        json.dumps({"reviewer": "synthetic", "status": "pass"}),
        encoding="utf-8",
    )
    (owner / "manuscript_scaffold.tex").write_bytes(tex_bytes)
    (owner / "manuscript_scaffold.bib").write_bytes(bib_bytes)
    (owner / "manuscript_scaffold.pdf").write_bytes(pdf_bytes)
    if include_appendix:
        (owner / "manuscript_audit_appendix.md").write_bytes(appendix_bytes)

    receipt = {
        "schema_version": "easyicu.manuscript_pdf_receipt.v1",
        "status": "rendered",
        "draft_watermark": True,
        "bound_manuscript_sha256": _sha256(bound_text.encode("utf-8")),
        "security": {
            "network_allowed": False,
            "shell_escape_allowed": False,
            "untrusted_input_mode": True,
        },
        "pdf": {
            "name": "manuscript_scaffold.pdf",
            "sha256": _sha256(pdf_bytes),
            "bytes": len(pdf_bytes),
        },
        "source": {
            "name": "manuscript_scaffold.tex",
            "sha256": _sha256(tex_bytes),
        },
        "bibliography": {
            "name": "manuscript_scaffold.bib",
            "sha256": _sha256(bib_bytes),
        },
    }
    if include_appendix and bind_appendix_in_receipt:
        receipt["audit_appendix"] = {
            "name": "manuscript_audit_appendix.md",
            "sha256": _sha256(appendix_bytes),
        }
    receipt_bytes = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (owner / "manuscript_pdf_receipt.json").write_bytes(receipt_bytes)

    gates = {
        "execution_complete": True,
        "analysis_validated": True,
        "evidence_complete": True,
        "numeric_verified": True,
        "manuscript_ready": True,
        "manuscript_generated": True,
        "publication_ready": False,
        "paper_authorized": False,
    }
    (owner / "run_status.json").write_text(
        json.dumps(
            {
                "schema_version": "easyicu.run_status/2",
                "status": "analysis_only",
                "analysis_outcome": {"status": "completed", "reason_code": None},
                "manuscript_outcome": {"status": "ready", "reason_code": None},
                "gates": gates,
            }
        ),
        encoding="utf-8",
    )
    (owner / "manifest.json").write_text(json.dumps({"readiness": gates}), encoding="utf-8")

    # Project files into wrapper as the web boundary sees them.
    projected_docs = {
        "manuscript_scaffold.pdf": pdf_bytes,
        "manuscript_scaffold.tex": tex_bytes,
        "manuscript_scaffold.bib": bib_bytes,
        "manuscript_pdf_receipt.json": receipt_bytes,
    }
    if include_appendix:
        projected_docs["manuscript_audit_appendix.md"] = appendix_bytes
    for fname, raw in projected_docs.items():
        (wrapper / fname).write_bytes(raw)

    run_context = {
        "run_id": run_id,
        "question": "Synthetic cohort association question.",
        "source": {"label": "Synthetic ICU"},
    }
    quality_gate = {
        "gate": {
            "status": "analysis_only",
            "reason": "human_review_required",
            "reportable": False,
            "checks": [
                {"id": "execution_complete", "passed": True},
                {"id": "analysis_validated", "passed": True},
                {"id": "evidence_complete", "passed": True},
                {"id": "numeric_verified", "passed": True},
                {"id": "manuscript_ready", "passed": True},
                {"id": "publication_ready", "passed": False},
                {"id": "paper_authorized", "passed": False},
            ],
        }
    }
    manuscript_draft = {
        "run_id": run_id,
        "status": "locked_pending_human_review",
        "question": run_context["question"],
        "claims": [],
        "sentences": [],
        "markdown_preview": bound_text,
        "source": "research_agent_manuscript_scaffold_bound",
    }
    json_payloads = {
        "run_context.json": run_context,
        "quality_gate.json": quality_gate,
        "manuscript_draft.json": manuscript_draft,
    }
    for fname, payload in json_payloads.items():
        (wrapper / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ledger_artifacts = []
    for fname in (*json_payloads, *projected_docs):
        raw = (wrapper / fname).read_bytes()
        ledger_artifacts.append(
            {
                "name": fname,
                "sha256": _sha256(raw),
                "bytes": len(raw),
                "kind": "json" if fname.endswith(".json") else "document",
            }
        )
    (wrapper / "evidence_ledger.json").write_text(
        json.dumps(
            {
                "schema_version": "easyicu.web-research-pipeline-ledger/1",
                "run_id": run_id,
                "status": "analysis_only",
                "artifacts": ledger_artifacts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "wrapper": wrapper,
        "owner": owner,
        "run_id": run_id,
        "pdf_bytes": pdf_bytes,
        "bib_bytes": bib_bytes,
        "appendix_bytes": appendix_bytes,
        "appendix_sha": _sha256(appendix_bytes),
        "receipt": receipt,
    }


def test_contract_spec_and_deliverable_exclusion() -> None:
    spec = RUN_DOCUMENT_SPECS["manuscript_audit_appendix.md"]
    assert spec == {
        "media_type": "text/markdown; charset=utf-8",
        "max_bytes": 2 * 1024 * 1024,
    }
    for deliverable in RUN_DELIVERABLES.values():
        assert "manuscript_audit_appendix.md" not in deliverable.artifact_names
    assert "manuscript_audit_appendix.md" not in RUN_DELIVERY_ARTIFACT_NAMES
    for sources in HOST_DELIVERY_SOURCES.values():
        assert "manuscript_audit_appendix.md" not in sources
    assert requested_deliverable_kinds("include manuscript_audit_appendix.md") == ()


def test_pdf_receipt_binds_appendix_sha256_when_present_and_omits_when_absent(tmp_path: Path) -> None:
    tex = tmp_path / "manuscript_scaffold.tex"
    bib = tmp_path / "manuscript_scaffold.bib"
    pdf = tmp_path / "manuscript_scaffold.pdf"
    appendix = tmp_path / "manuscript_audit_appendix.md"
    bound = tmp_path / "manuscript_scaffold_bound.md"
    tex.write_text("synthetic tex", encoding="utf-8")
    bib.write_text("@article{s, title={S}, year={2025}}\n", encoding="utf-8")
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    bound.write_text("# Synthetic\n", encoding="utf-8")

    # Without appendix: receipt omits audit_appendix binding and succeeds.
    receipt_no_app = pdf_render._write_receipt(
        output_dir=tmp_path,
        tex_path=tex,
        bib_path=bib,
        pdf_path=pdf,
        engine="synthetic",
        draft_watermark=True,
    )
    payload_no_app = json.loads(receipt_no_app.read_text(encoding="utf-8"))
    assert payload_no_app.get("audit_appendix") is None

    # With appendix passed directly to _write_receipt: receipt binds sha256.
    appendix_bytes = b"# Audit Appendix\n\n- evidence_id: synth_1\n"
    appendix.write_bytes(appendix_bytes)
    receipt_with_app = pdf_render._write_receipt(
        output_dir=tmp_path,
        tex_path=tex,
        bib_path=bib,
        pdf_path=pdf,
        engine="synthetic",
        draft_watermark=True,
        audit_appendix_path=appendix,
    )
    payload_with_app = json.loads(receipt_with_app.read_text(encoding="utf-8"))
    assert payload_with_app["audit_appendix"] == {
        "name": "manuscript_audit_appendix.md",
        "sha256": _sha256(appendix_bytes),
    }

    # Binding via write_phase._bind_pdf_receipt_to_bound_manuscript also picks up the appendix.
    receipt_only_base = pdf_render._write_receipt(
        output_dir=tmp_path,
        tex_path=tex,
        bib_path=bib,
        pdf_path=pdf,
        engine="synthetic",
        draft_watermark=True,
    )
    write_phase._bind_pdf_receipt_to_bound_manuscript(
        receipt_path=receipt_only_base,
        bound_path=bound,
        bound=bound.read_text(encoding="utf-8"),
        run_dir=tmp_path,
    )
    bound_receipt = json.loads(receipt_only_base.read_text(encoding="utf-8"))
    assert bound_receipt["audit_appendix"] == {
        "name": "manuscript_audit_appendix.md",
        "sha256": _sha256(appendix_bytes),
    }


def test_synthetic_run_dir_with_appendix_lists_serves_guides_searches_and_projects(
    tmp_path: Path, monkeypatch
) -> None:
    fx = _write_synthetic_run(tmp_path, include_appendix=True, bind_appendix_in_receipt=True)
    wrapper: Path = fx["wrapper"]  # type: ignore[assignment]
    owner: Path = fx["owner"]  # type: ignore[assignment]
    appendix_bytes: bytes = fx["appendix_bytes"]  # type: ignore[assignment]
    appendix_sha: str = fx["appendix_sha"]  # type: ignore[assignment]
    run_id: str = fx["run_id"]  # type: ignore[assignment]

    # 1. Pipeline receipt validation includes the appendix with right sha & media_type.
    receipt, docs = agent_pipeline_runs._validated_manuscript_documents(owner)
    assert receipt is not None
    assert receipt["audit_appendix"]["sha256"] == appendix_sha
    docs_by_name = {row["name"]: row for row in docs}
    assert "manuscript_audit_appendix.md" in docs_by_name
    assert docs_by_name["manuscript_audit_appendix.md"]["content"] == appendix_bytes
    assert docs_by_name["manuscript_audit_appendix.md"]["media_type"] == "text/markdown; charset=utf-8"

    # 2. agent_runs document listing, byte download, JSON-viewer refusal, and bundle.
    listed = {row["name"]: row for row in agent_runs._run_artifacts(wrapper)}
    assert "manuscript_audit_appendix.md" in listed
    assert listed["manuscript_audit_appendix.md"]["sha256"] == appendix_sha

    loaded = agent_runs.read_run_artifact_bytes(str(wrapper), "manuscript_audit_appendix.md")
    assert loaded == {
        "ok": True,
        "name": "manuscript_audit_appendix.md",
        "content": appendix_bytes,
        "media_type": "text/markdown; charset=utf-8",
    }
    assert (
        agent_runs.read_run_artifact(str(wrapper), "manuscript_audit_appendix.md")["error"]
        == "artifact_json_not_allowed"
    )

    review = agent_runs.read_run_review(str(wrapper))
    assert review["ok"] is True
    assert "synth_metric_01" not in review["artifact_payloads"]["manuscript_draft.json"]["markdown_preview"]

    bundle = agent_runs.build_run_bundle(str(wrapper))
    assert bundle["ok"] is True
    with zipfile.ZipFile(io.BytesIO(bundle["content"])) as archive:
        assert archive.read("manuscript/manuscript_audit_appendix.md") == appendix_bytes
        assert "manuscript_audit_appendix.md" in archive.read("README.md").decode("utf-8")

    # 3. run_file_guide and search_sources include the appendix beside the bib.
    guide_entries = run_file_guide(
        ["manuscript_scaffold.pdf", "manuscript_scaffold.tex", "manuscript_scaffold.bib", "manuscript_audit_appendix.md"],
        gate_checks=[{"id": "manuscript_ready", "passed": True}],
    )
    guide_names = [entry.name for entry in guide_entries]
    assert guide_names.index("manuscript_audit_appendix.md") == guide_names.index("manuscript_scaffold.bib") + 1
    assert {e.name: e.folder for e in guide_entries}["manuscript_audit_appendix.md"] == "manuscript"

    revised_guide = {
        e.name: e.folder
        for e in run_file_guide(
            ["manuscript_revision.pdf", "manuscript_scaffold.pdf", "manuscript_audit_appendix.md"],
            gate_checks=[{"id": "manuscript_ready", "passed": True}],
        )
    }
    assert revised_guide["manuscript_audit_appendix.md"] == "provenance"
    assert "manuscript_audit_appendix.md" in search_sources.RUN_FILES

    # 4. Pi Copilot tool resource and job artifact_refs projection.
    resource = _document_resource(run_id, "manuscript_audit_appendix.md", sha256=appendix_sha)
    assert resource is not None
    assert resource["kind"] == "research_document"
    assert resource["artifact"] == "manuscript_audit_appendix.md"
    assert resource["media_type"] == "text/markdown"
    assert resource["sha256"] == appendix_sha

    projected = project_job(
        {
            "id": "job_appendix",
            "kind": "agent-run",
            "status": "completed",
            "result": {
                "run_id": run_id,
                "gate": {"status": "analysis_only", "checks": []},
                "artifacts": [
                    {"name": "manuscript_scaffold.pdf", "sha256": _sha256(fx["pdf_bytes"]), "bytes": 42},
                    {"name": "manuscript_audit_appendix.md", "sha256": appendix_sha, "bytes": len(appendix_bytes)},
                ],
            },
        }
    )
    refs = {row["artifact"]: row for row in projected["artifact_refs"]}
    assert refs["manuscript_audit_appendix.md"]["kind"] == "research_document"
    assert refs["manuscript_audit_appendix.md"]["sha256"] == appendix_sha

    # 5. HTTP document route accepts manuscript_audit_appendix.md and returns markdown headers.
    app = FastAPI()
    app.include_router(pi_routes.router)
    received: list[dict] = []

    def fake_get_document(**kwargs):
        received.append(kwargs)
        doc = agent_runs.read_run_artifact_bytes(str(wrapper), kwargs["document_name"])
        assert doc["ok"] is True
        return {
            "content": doc["content"],
            "media_type": doc["media_type"],
            "claim_ceiling": "analysis_only",
        }

    monkeypatch.setattr(
        pi_routes,
        "get_pi_copilot_service",
        lambda: SimpleNamespace(get_research_document=fake_get_document),
    )
    client = TestClient(app)
    url = (
        f"/api/copilot/pi/projects/proj_synth/runs/{run_id}"
        f"/documents/manuscript_audit_appendix.md?expected_sha256={appendix_sha}"
    )
    response = client.get(url)
    assert response.status_code == 200
    assert response.content == appendix_bytes
    assert response.headers["content-type"] == "text/markdown; charset=utf-8"
    assert 'filename="manuscript_audit_appendix.md"' in response.headers["content-disposition"]
    assert received[-1]["document_name"] == "manuscript_audit_appendix.md"
    assert received[-1]["expected_sha256"] == appendix_sha


def test_run_dir_without_appendix_is_unchanged_and_does_not_affect_readiness(tmp_path: Path) -> None:
    fx_without = _write_synthetic_run(tmp_path / "without", include_appendix=False)
    fx_with = _write_synthetic_run(tmp_path / "with", include_appendix=True)

    receipt, docs = agent_pipeline_runs._validated_manuscript_documents(fx_without["owner"])
    assert receipt is not None
    assert [row["name"] for row in docs] == [
        "manuscript_scaffold.pdf",
        "manuscript_scaffold.tex",
        "manuscript_scaffold.bib",
    ]

    listed_names = {row["name"] for row in agent_runs._run_artifacts(fx_without["wrapper"])}
    assert "manuscript_audit_appendix.md" not in listed_names
    assert {"manuscript_scaffold.pdf", "manuscript_scaffold.bib"} <= listed_names

    missing = agent_runs.read_run_artifact_bytes(str(fx_without["wrapper"]), "manuscript_audit_appendix.md")
    assert missing["ok"] is False
    assert missing["error"] == "artifact_not_found"

    # Readiness axes and gate checks are identical regardless of appendix presence.
    axes_without = agent_pipeline_runs._readiness_axes(fx_without["owner"])
    axes_with = agent_pipeline_runs._readiness_axes(fx_with["owner"])
    assert axes_without == axes_with
    gate_without = agent_pipeline_runs._gate_from_axes(axes_without, pending=False)
    gate_with = agent_pipeline_runs._gate_from_axes(axes_with, pending=False)
    assert gate_without == gate_with
    assert all("appendix" not in str(check.get("id") or "") for check in gate_with["checks"])


def test_tampered_missing_or_unbound_appendix_is_not_served_and_never_blocks_pdf(tmp_path: Path) -> None:
    # 1. Pipeline-backed run: untampered serves, tampered in owner omits appendix & keeps PDF served.
    fx = _write_synthetic_run(tmp_path / "tampered_pipeline", include_appendix=True, bind_appendix_in_receipt=True)
    wrapper: Path = fx["wrapper"]  # type: ignore[assignment]
    owner: Path = fx["owner"]  # type: ignore[assignment]

    assert agent_runs.read_run_artifact_bytes(str(wrapper), "manuscript_audit_appendix.md")["ok"] is True

    (owner / "manuscript_audit_appendix.md").write_bytes(b"# Tampered appendix\n")
    receipt, docs = agent_pipeline_runs._validated_manuscript_documents(owner)
    assert receipt is not None
    doc_names = [row["name"] for row in docs]
    assert "manuscript_audit_appendix.md" not in doc_names
    assert "manuscript_scaffold.pdf" in doc_names

    assert "manuscript_audit_appendix.md" not in {row["name"] for row in agent_runs._run_artifacts(wrapper)}
    tampered_res = agent_runs.read_run_artifact_bytes(str(wrapper), "manuscript_audit_appendix.md")
    assert tampered_res["ok"] is False
    assert tampered_res["error"] == "manuscript_current_projection_unavailable"
    assert agent_runs.read_run_artifact_bytes(str(wrapper), "manuscript_scaffold.pdf")["ok"] is True

    # 2. Missing appendix file despite receipt entry: omitted cleanly, PDF still served.
    (owner / "manuscript_audit_appendix.md").unlink()
    receipt_missing, docs_missing = agent_pipeline_runs._validated_manuscript_documents(owner)
    assert receipt_missing is not None
    assert "manuscript_audit_appendix.md" not in {row["name"] for row in docs_missing}
    assert "manuscript_scaffold.pdf" in {row["name"] for row in docs_missing}

    # 3. Standalone run dir (no pipeline/ subdir): valid receipt serves, tampered or unbound refuses.
    fx_standalone = _write_synthetic_run(
        tmp_path / "standalone",
        include_appendix=True,
        bind_appendix_in_receipt=True,
        with_pipeline_owner=False,
    )
    standalone_dir: Path = fx_standalone["wrapper"]  # type: ignore[assignment]
    assert agent_runs.read_run_artifact_bytes(str(standalone_dir), "manuscript_audit_appendix.md")["ok"] is True
    (standalone_dir / "manuscript_audit_appendix.md").write_bytes(b"# Altered standalone bytes\n")
    assert "manuscript_audit_appendix.md" not in {row["name"] for row in agent_runs._run_artifacts(standalone_dir)}
    standalone_tampered = agent_runs.read_run_artifact_bytes(str(standalone_dir), "manuscript_audit_appendix.md")
    assert standalone_tampered["ok"] is False
    assert standalone_tampered["error"] == "manuscript_current_projection_unavailable"

    # 4. Unbound appendix (file exists on disk, not bound in receipt): never served.
    fx_unbound = _write_synthetic_run(
        tmp_path / "unbound",
        include_appendix=True,
        bind_appendix_in_receipt=False,
    )
    unbound_wrapper: Path = fx_unbound["wrapper"]  # type: ignore[assignment]
    assert "manuscript_audit_appendix.md" not in {row["name"] for row in agent_runs._run_artifacts(unbound_wrapper)}
    unbound_res = agent_runs.read_run_artifact_bytes(str(unbound_wrapper), "manuscript_audit_appendix.md")
    assert unbound_res["ok"] is False
    assert unbound_res["error"] == "manuscript_current_projection_unavailable"
