"""Registry-backed local Research Agent preflight jobs.

This is the native WebApp bridge between the shared export-source registry and
Agent/Copilot run creation. The default path deliberately stops at a
deterministic preflight: summarise the active export, resolve denominators,
audit stay-id coverage, and write an evidence ledger. The optional ``full`` path
can use either the offline mock provider or an external provider after
canonical AI opt-in, per-run opt-in, env credential checks, STRICT-style claim
binding, artifact privacy scanning, and manuscript locking.
"""

from __future__ import annotations

from easyicu.runtime.platform_compat import open_nofollow

import hashlib
import io
import json
import os
import re
import stat
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from easyicu.research_agent.contracts.frozen_payload import thaw_payload
from easyicu.research_agent.contracts.product_files import (
    RUN_DELIVERY_ARTIFACT_NAMES,
    RUN_DOCUMENT_SPECS,
    host_delivery_owners,
    verified_host_deliveries,
)
from easyicu.webserver import state_paths
from easyicu.webserver import agent_outputs
from easyicu.webserver import dataio
from easyicu.webserver import numeric_evidence_audit
from easyicu.webserver import provider_adapter
from easyicu.webserver import provider_gate
from easyicu.webserver import run_artifact_disclosure
from easyicu.webserver import run_file_guide
from easyicu.webserver import run_figure_exports
from easyicu.webserver.research_evidence_preview import (
    EvidencePreviewError,
    build_evidence_preview,
)
from easyicu.webserver.figure_presentation import verified_presentation_gallery
from easyicu.webserver.research_input_progress import project_research_input_state
from easyicu.webserver.stop_next_actions import project_stop_next_actions
from easyicu.webserver import study_contexts as context_store
from easyicu.webserver.run_record import (
    MAX_ARTIFACT_SIZE_BYTES,
    RunDirectory,
    RunRecord,
    RunRecordReadError,
    RunRecordReadResult,
    read_error,
)


class AgentRunConfigError(ValueError):
    """Raised when a requested agent run would violate the local safety gate."""

    def __init__(self, detail: Dict[str, Any]) -> None:
        super().__init__(str(detail.get("error") or "agent_run_config_error"))
        self.detail = detail


_RUN_ARTIFACT_NAMES = [
    "run_context.json",
    "cohort_summary.json",
    "table1_summary.json",
    "missingness_audit.json",
    "roc_curve.json",
    "calibration_curve.json",
    "quality_gate.json",
    "agent_plan.json",
    "literature_evidence.json",
    "scientific_plan_review.json",
    "question_requirements.json",
    "question_requirements_review.json",
    "scientific_readiness.json",
    *RUN_DELIVERY_ARTIFACT_NAMES,
    "benchmark_scorecard.json",
    "workflow_graph.json",
    "system_validation_report.json",
    "system_validation_report_receipt.json",
    "source_run_manifest.json",
    "data_provenance.json",
    "evidence_ledger.json",
    "human_signoff.json",
]

# Generated manuscript documents are a separate, fixed browser boundary from
# JSON review payloads.  They may be downloaded/previewed but are never parsed
# as JSON or accepted from a browser-supplied path.
_RUN_DOCUMENT_SPECS = RUN_DOCUMENT_SPECS

_SIGNOFF_CONFIRMATIONS = {
    "evidence_reviewed",
    "claims_remain_locked",
    "no_patient_rows_persisted",
}
_AGENT_PREFLIGHT_FULL_SCAN_ROW_LIMIT = 1_000_000
_MAX_RUN_ARTIFACT_BYTES = 2 * 1024 * 1024
_NO_FIGURE_EXPORT = object()


def make_agent_run_runner(
    export_path: str,
    study_id: str = "study",
    mode: str = "analysis",
    question: Optional[str] = None,
    project_root: Optional[str] = None,
    run_type: str = "preflight",
    llm_provider: str = "mock",
    external_llm_opt_in: bool = False,
    ai_enabled: bool = False,
    study_context: Optional[Dict[str, Any]] = None,
    provider_environment: Optional[Mapping[str, str]] = None,
) -> Any:
    """Build a deterministic local runner for ``JobManager``."""
    resolved_run_type = normalize_run_type(run_type)
    context_binding = None
    resolved_question = question
    if study_context is not None:
        context_binding = context_store.build_agent_context_binding(
            study_context,
            export_path=export_path,
            request_question=question,
        )
        resolved_question = context_binding["applied"]["question"]
    provider = resolve_agent_provider_config(
        run_type=resolved_run_type,
        llm_provider=llm_provider,
        external_llm_opt_in=external_llm_opt_in,
        ai_enabled=ai_enabled,
        environ=provider_environment,
    )

    def runner(job: Any) -> Dict[str, Any]:
        started = time.time()
        run_id = f"run_{job.id}"
        root = (
            Path(project_root).expanduser()
            if project_root
            else state_paths.projects_root()
        )
        run_dir = RunDirectory.create(root, study_id, job.id).path
        run_dir.mkdir(parents=True, exist_ok=True)
        total_steps = 5 if resolved_run_type == "full" else 4

        job.emit(
            {
                "type": "start",
                "run_id": run_id,
                "study_id": study_id,
                "mode": mode,
                "run_type": resolved_run_type,
                "provider": dict(provider),
                "study_context_id": (
                    context_binding.get("study_context_id")
                    if context_binding is not None
                    else None
                ),
                "local_only": True,
                "uploads": 0,
                "tokens": 0,
            }
        )
        if getattr(job, "cancel_requested", False):
            return _cancelled_agent_result(
                job,
                run_id=run_id,
                study_id=study_id,
                mode=mode,
                run_type=resolved_run_type,
                run_dir=run_dir,
                provider=provider,
                phase="initializing",
            )

        source = dataio.describe_export_source(export_path)
        if not source.get("ok"):
            raise ValueError(str(source.get("error") or "invalid_export"))
        job.emit(
            {
                "type": "progress",
                "current": 1,
                "total": total_steps,
                "step": "source",
                "label": "Source registry resolved",
                "summary": source.get("summary", {}),
            }
        )
        if getattr(job, "cancel_requested", False):
            return _cancelled_agent_result(
                job,
                run_id=run_id,
                study_id=study_id,
                mode=mode,
                run_type=resolved_run_type,
                run_dir=run_dir,
                provider=provider,
                phase="source",
                source=source,
            )

        if _use_metadata_workspace(source, resolved_run_type):
            workspace = _metadata_workspace(source)
        else:
            workspace = dataio.summarize_export_workspace(export_path)
        if not workspace.get("ok"):
            raise ValueError(str(workspace.get("error") or "workspace_summary_failed"))
        summary = dict(workspace.get("summary") or {})
        cohort = dict(workspace.get("cohort") or {})
        quality = [_quality_public(q) for q in workspace.get("quality", [])]
        job.emit(
            {
                "type": "progress",
                "current": 2,
                "total": total_steps,
                "step": "snapshot",
                "label": (
                    "Export metadata snapshot resolved"
                    if summary.get("snapshot_basis") == "registry_metadata"
                    else "Export snapshot summarised"
                ),
                "stays": summary.get("stays"),
                "modules": summary.get("modules"),
                "snapshot_basis": summary.get(
                    "snapshot_basis", "bounded_row_level_sample"
                ),
            }
        )
        if getattr(job, "cancel_requested", False):
            return _cancelled_agent_result(
                job,
                run_id=run_id,
                study_id=study_id,
                mode=mode,
                run_type=resolved_run_type,
                run_dir=run_dir,
                provider=provider,
                phase="snapshot",
                source=source,
                summary=summary,
            )

        run_context = {
            "run_id": run_id,
            "study_id": study_id,
            "mode": mode,
            "question": resolved_question,
            "source": {
                "path": source.get("path"),
                "label": source.get("label"),
                "database": source.get("database"),
                "generated": source.get("generated"),
                "modules": source.get("modules", []),
            },
            "summary": summary,
            "local_first": {"uploads": 0, "tokens": 0},
        }
        if context_binding is not None:
            run_context["context_binding"] = context_binding
        artifacts = {
            "run_context.json": run_context,
            "cohort_summary.json": {
                "summary": summary,
                "cohort": cohort,
            },
            "quality_gate.json": {
                "quality": quality,
            },
        }
        artifacts.update(
            agent_outputs.build_agent_output_artifacts(
                export_path=export_path,
                source=source,
                summary=summary,
                cohort=cohort,
                quality=quality,
            )
        )
        strict_audit = None
        numeric_audit = None
        if getattr(job, "cancel_requested", False):
            return _cancelled_agent_result(
                job,
                run_id=run_id,
                study_id=study_id,
                mode=mode,
                run_type=resolved_run_type,
                run_dir=run_dir,
                provider=provider,
                phase="planning",
                source=source,
                summary=summary,
            )
        if resolved_run_type == "full":
            if provider.get("external"):
                provider_result = provider_adapter.generate_bound_provider_payload(
                    provider_meta=provider,
                    run_id=run_id,
                    study_id=study_id,
                    question=resolved_question,
                    summary=summary,
                    cohort=cohort,
                    quality=quality,
                    output_artifacts={
                        name: artifacts[name]
                        for name in agent_outputs.OUTPUT_ARTIFACT_NAMES
                        if name in artifacts
                    },
                    environ=provider_environment,
                )
                provider.update(provider_result["provider"])
                full_payload = {
                    "agent_plan": provider_result["agent_plan"],
                    "manuscript_draft": provider_result["manuscript_draft"],
                }
                progress_step = "full_agent_provider"
                progress_label = "External provider scaffold generated"
            else:
                provider["mock_calls"] = 1
                full_payload = _mock_full_agent_payload(
                    run_id=run_id,
                    study_id=study_id,
                    question=resolved_question,
                    summary=summary,
                    cohort=cohort,
                    quality=quality,
                )
                progress_step = "full_agent_mock"
                progress_label = "Mock full-agent scaffold generated"
            artifacts["agent_plan.json"] = full_payload["agent_plan"]
            artifacts["manuscript_draft.json"] = full_payload["manuscript_draft"]
            job.emit(
                {
                    "type": "progress",
                    "current": 3,
                    "total": total_steps,
                    "step": progress_step,
                    "label": progress_label,
                    "provider": dict(provider),
                }
            )
            if getattr(job, "cancel_requested", False):
                return _cancelled_agent_result(
                    job,
                    run_id=run_id,
                    study_id=study_id,
                    mode=mode,
                    run_type=resolved_run_type,
                    run_dir=run_dir,
                    provider=provider,
                    phase=progress_step,
                    source=source,
                    summary=summary,
                )

        gate, privacy_scan, strict_audit, numeric_audit = _evaluate_gate_with_ledger(
            run_id=run_id,
            run_dir=run_dir,
            artifacts=artifacts,
            source=source,
            summary=summary,
            quality=quality,
            run_type=resolved_run_type,
            provider=provider,
            strict_audit=strict_audit,
            numeric_audit=numeric_audit,
        )

        persisted_artifacts, privacy_scan = (
            run_artifact_disclosure.safe_artifacts_after_privacy_scan
        )(artifacts, privacy_scan)
        if not privacy_scan.get("passed"):
            # Audits are derived from the original artifacts and can copy a
            # patient identifier into an otherwise metadata-only ledger. A
            # privacy failure therefore persists only a newly built minimal
            # gate and drops every derived audit payload.
            gate = persisted_artifacts["quality_gate.json"]["gate"]
            strict_audit = None
            numeric_audit = None

        job.emit(
            {
                "type": "gate",
                "current": total_steps - 1,
                "total": total_steps,
                "step": "gate",
                "label": "Evidence gate evaluated",
                "gate": gate,
            }
        )
        if getattr(job, "cancel_requested", False):
            return _cancelled_agent_result(
                job,
                run_id=run_id,
                study_id=study_id,
                mode=mode,
                run_type=resolved_run_type,
                run_dir=run_dir,
                provider=provider,
                phase="gate",
                source=source,
                summary=summary,
            )

        written = [
            _artifact_payload(
                name,
                run_dir,
                payload,
                payload.get("summary") if isinstance(payload, dict) else None,
            )
            for name, payload in persisted_artifacts.items()
        ]
        ledger = _ledger_payload(
            run_id,
            gate,
            written,
            privacy_scan,
            resolved_run_type,
            provider,
            strict_audit,
            numeric_audit,
        )
        final_scan = run_artifact_disclosure.scan_artifact_payloads(
            {**persisted_artifacts, "evidence_ledger.json": ledger}
        )
        if not final_scan.get("passed"):
            persisted_artifacts, privacy_scan = (
                run_artifact_disclosure.safe_artifacts_after_privacy_scan
            )({**artifacts, "evidence_ledger.json": ledger}, final_scan)
            gate = persisted_artifacts["quality_gate.json"]["gate"]
            strict_audit = None
            numeric_audit = None
            written = [
                _artifact_payload(name, run_dir, payload)
                for name, payload in persisted_artifacts.items()
            ]
            ledger = _ledger_payload(
                run_id,
                gate,
                written,
                privacy_scan,
                resolved_run_type,
                provider,
                None,
                None,
            )
            if not run_artifact_disclosure.scan_artifact_payloads(
                {**persisted_artifacts, "evidence_ledger.json": ledger}
            ).get("passed"):
                raise RuntimeError("privacy failure package did not pass final scan")

        for name, payload in persisted_artifacts.items():
            out = run_dir / name
            _write_json(out, payload)
        ledger_path = run_dir / "evidence_ledger.json"
        _write_json(ledger_path, ledger)
        written.append(_artifact(ledger_path, run_dir))

        job.emit(
            {
                "type": "artifact",
                "current": total_steps,
                "total": total_steps,
                "step": "artifacts",
                "label": (
                    "Safe local artifacts written; row-level payloads withheld"
                    if privacy_scan.get("payloads_withheld")
                    else "Local artifacts written"
                ),
                "artifacts": written,
            }
        )

        return {
            "run_id": run_id,
            "run_label": run_id.replace("_", " "),
            "study_id": study_id,
            "mode": mode,
            "run_type": resolved_run_type,
            "project_dir": str(run_dir),
            "source": {
                "path": source.get("path"),
                "label": source.get("label"),
                "database": source.get("database"),
            },
            "summary": summary,
            "cohort": cohort,
            "quality": quality,
            "gate": gate,
            "provider": provider,
            "study_context_id": (
                context_binding.get("study_context_id")
                if context_binding is not None
                else None
            ),
            "strict_evidence_audit": strict_audit,
            "numeric_evidence_audit": numeric_audit,
            "artifacts": written,
            "duration_sec": round(time.time() - started, 2),
            "uploads": 0,
            "tokens": 0,
        }

    return runner


project_artifact_governance = run_artifact_disclosure.project_artifact_governance


def read_run_usage(project_dir: str) -> dict | None:
    """Read only bounded provider accounting, including an unfinished run."""
    from easyicu.webserver.research_run_usage import research_run_usage

    directory = RunDirectory.resolve(project_dir)
    return research_run_usage(directory.path) if directory is not None else None


def read_run_record(project_dir: str) -> RunRecordReadResult:
    """Read one typed, bounded local run record."""
    directory = RunDirectory.resolve(project_dir)
    if directory is None:
        return RunRecordReadError(ok=False, error="project_dir_required")
    run_dir = directory.path
    if not run_dir.exists() or not run_dir.is_dir():
        return RunRecordReadError(
            ok=False,
            error="run_dir_not_found",
            directory=directory,
        )

    loaded = _load_run_artifacts(run_dir)
    if not loaded.get("ok"):
        return read_error(loaded, directory)
    payloads = loaded["payloads"]
    if "quality_gate.json" not in payloads or "evidence_ledger.json" not in payloads:
        return RunRecordReadError(
            ok=False,
            error="not_agent_run_dir",
            directory=directory,
        )

    run_context = payloads.get("run_context.json") or {}
    ledger = payloads.get("evidence_ledger.json") or {}
    gate = (payloads.get("quality_gate.json") or {}).get("gate") or {}
    signoff = payloads.get("human_signoff.json")

    artifacts = loaded["artifacts"]
    if artifacts != _run_artifacts(run_dir):
        return RunRecordReadError(ok=False, error="run_record_changed_during_read", directory=directory)
    if run_context.get("run_id") and ledger.get("run_id") and run_context["run_id"] != ledger["run_id"]:
        return RunRecordReadError(ok=False, error="run_record_identity_conflict", directory=directory)
    signoff_integrity = run_artifact_disclosure.signoff_integrity(signoff, artifacts)
    readiness = _readiness_from_gate(
        gate,
        signed=bool(signoff),
        signoff_stale=bool(signoff_integrity.get("signoff_stale")),
    )

    return RunRecord.build(
        directory=directory,
        run_context=run_context,
        ledger=ledger,
        gate_payload=gate,
        readiness_payload=readiness,
        signoff_payload=signoff,
        signoff_integrity=signoff_integrity,
        artifacts=artifacts,
        artifact_payloads=_public_review_payloads(payloads),
    )


def read_run_review(project_dir: str) -> Dict[str, Any]:
    """Compatibility JSON projection for HTTP and legacy UI consumers."""
    return read_run_record(project_dir).to_dict()


def create_human_signoff(
    project_dir: str,
    reviewer: Optional[str] = None,
    confirmations: Optional[List[str]] = None,
    note: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist a local human signoff artifact without unlocking the draft."""
    record = read_run_record(project_dir)
    if isinstance(record, RunRecordReadError):
        return record.to_dict()
    if record.signed:
        return record.to_dict()

    if not record.readiness.signable:
        return {
            "ok": False,
            "error": "readiness_gate_not_signable",
            "project_dir": str(record.directory.path),
            "readiness": record.readiness.to_dict(),
        }

    provided = {
        str(item).strip() for item in (confirmations or []) if str(item).strip()
    }
    missing = sorted(_SIGNOFF_CONFIRMATIONS - provided)
    if missing:
        return {
            "ok": False,
            "error": "missing_signoff_confirmations",
            "missing_confirmations": missing,
            "required_confirmations": sorted(_SIGNOFF_CONFIRMATIONS),
        }

    reviewer_text = re.sub(r"\s+", " ", str(reviewer or "local_reviewer")).strip()[:120]
    note_text = re.sub(r"\s+", " ", str(note or "")).strip()[:1000]
    gate = record.gate
    signoff = {
        "run_id": record.run_id,
        "run_type": record.run_type,
        "study_id": record.study_id,
        "signed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "reviewer": reviewer_text or "local_reviewer",
        "status": "signed_analysis_only",
        "scope": "local_human_review",
        "confirmations": sorted(provided),
        "note": note_text,
        "reportable": False,
        "draft_unlocked": False,
        "uploads": 0,
        "tokens": 0,
        "external_calls": 0,
        "gate_before_signoff": {
            "status": gate.status,
            "reason": gate.reason,
            "reportable": False,
            "draft_unlocked": False,
            "checks": gate.to_dict().get("checks", []),
        },
        "artifact_names": [
            item.name
            for item in record.artifacts
            if item.name != "human_signoff.json"
        ],
        "signed_artifacts": [
            {
                "name": item.name,
                "sha256": item.sha256,
                "bytes": item.bytes,
            }
            for item in record.artifacts
            if item.name != "human_signoff.json"
        ],
    }
    signoff["privacy_scan"] = run_artifact_disclosure.scan_artifact_payloads(
        {"human_signoff.json": signoff}
    )
    if not signoff["privacy_scan"].get("passed"):
        return {
            "ok": False,
            "error": "signoff_privacy_scan_failed",
            "privacy_scan": signoff["privacy_scan"],
        }

    _write_json(record.directory.artifact("human_signoff.json"), signoff)
    return read_run_record(str(record.directory.path)).to_dict()


def list_run_history(
    study_id: Optional[str] = None,
    project_root: Optional[str] = None,
    limit: int = 50,
) -> Dict[str, Any]:
    """List local agent run directories by reading whitelisted artifacts only."""
    from easyicu.webserver.hosted import require_instance_path

    root = (
        Path(project_root).expanduser() if project_root else state_paths.projects_root()
    )
    root = root.resolve()
    require_instance_path(root)
    if not root.exists() or not root.is_dir():
        return {
            "ok": True,
            "project_root": str(root),
            "study_id": study_id,
            "runs": [],
            "count": 0,
        }
    study_dirs = []
    if study_id:
        study_dirs = [root / _slug(str(study_id))]
    else:
        study_dirs = [p for p in root.iterdir() if p.is_dir()]
    runs = []
    for study_dir in study_dirs:
        require_instance_path(study_dir)
        if not study_dir.exists() or not study_dir.is_dir():
            continue
        for run_dir in study_dir.iterdir():
            if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
                continue
            record = read_run_record(str(run_dir))
            if isinstance(record, RunRecordReadError):
                continue
            runs.append(_history_row(record, run_dir))
    runs.sort(key=lambda row: row.get("updated_at_epoch") or 0, reverse=True)
    limit = max(1, min(int(limit or 50), 200))
    return {
        "ok": True,
        "project_root": str(root),
        "study_id": study_id,
        "runs": runs[:limit],
        "count": len(runs),
    }


def _scanned_json_artifact(artifact_path: Path, raw: bytes) -> Dict[str, Any]:
    """Decode one JSON artifact and withhold it when row-level data are present."""

    try:
        payload = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return {
            "ok": False,
            "error": "artifact_json_invalid_encoding",
            "artifact": artifact_path.name,
        }
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "error": "artifact_json_invalid",
            "artifact": artifact_path.name,
            "message": str(exc),
        }
    if not isinstance(payload, dict):
        return {
            "ok": False,
            "error": "artifact_json_not_object",
            "artifact": artifact_path.name,
        }
    if artifact_path.name == "data_provenance.json":
        from .data_provenance_projection import scan_data_provenance_artifact
        return scan_data_provenance_artifact(payload)
    privacy_scan = run_artifact_disclosure.scan_artifact_payloads(
        {artifact_path.name: payload}
    )
    if not privacy_scan.get("passed"):
        return {
            "ok": False,
            "error": "artifact_privacy_scan_failed",
            "artifact": artifact_path.name,
            "privacy_scan": privacy_scan,
        }
    return {"ok": True, "payload": payload, "privacy_scan": privacy_scan}


def read_run_artifact(project_dir: str, artifact_name: str) -> Dict[str, Any]:
    """Return one whitelisted artifact as a bounded JSON viewer payload."""
    if str(artifact_name or "").strip() not in _RUN_ARTIFACT_NAMES:
        return {
            "ok": False,
            "error": "artifact_json_not_allowed",
            "artifact": artifact_name,
        }
    run_dir = _resolve_run_dir(project_dir)
    if run_dir is None:
        return {"ok": False, "error": "project_dir_required"}
    artifact_path, raw, path_error = _read_safe_artifact_bytes(run_dir, artifact_name)
    if artifact_path is None or raw is None:
        return {
            "ok": False,
            "error": path_error or "artifact_not_allowed",
            "artifact": artifact_name,
        }
    if artifact_path.name == "manuscript_pdf_receipt.json" and not _current_manuscript_projection_matches(run_dir, artifact_path.name, raw):
        return {"ok": False, "error": "manuscript_current_projection_unavailable", "artifact": artifact_name}
    decoded = _scanned_json_artifact(artifact_path, raw)
    if not decoded.get("ok"):
        return decoded
    payload = decoded["payload"]
    if artifact_name == "figure_gallery.json":
        payload = (
            verified_presentation_gallery(
                run_dir,
                payload,
                embed_pngs=True,
            )
            or payload
        )
        # Browser-only source locators are derived from the immutable evidence
        # registry.  The gallery on disk is never rewritten.
        from easyicu.webserver.research_evidence_preview import (
            project_figure_source_code,
        )

        payload = project_figure_source_code(run_dir, payload)
        payload = run_figure_exports.project_gallery_exports(run_dir, payload)
    privacy_scan = run_artifact_disclosure.scan_artifact_payloads(
        {artifact_path.name: payload}
    )
    if not privacy_scan.get("passed"):
        return {
            "ok": False,
            "error": "artifact_privacy_scan_failed",
            "artifact": artifact_path.name,
            "privacy_scan": privacy_scan,
        }
    return {
        "ok": True,
        "project_dir": str(run_dir),
        "artifact": _artifact_from_raw(artifact_path, run_dir, raw),
        "payload": _public_single_artifact_payload(artifact_path.name, payload),
        "privacy_scan": privacy_scan,
    }


def read_run_evidence_preview(
    project_dir: str, evidence_id: str, expected_sha256: str
) -> Dict[str, Any]:
    """Return one registry-resolved, digest-pinned evidence preview."""

    run_dir = _resolve_run_dir(project_dir)
    if run_dir is None:
        return {"ok": False, "error": "project_dir_required"}
    try:
        payload = build_evidence_preview(run_dir, evidence_id, expected_sha256)
    except EvidencePreviewError as exc:
        return {
            "ok": False,
            "error": exc.code,
            "message": exc.message,
            "evidence_id": str(evidence_id or ""),
        }
    privacy_scan = run_artifact_disclosure.scan_artifact_payloads(
        {"evidence_preview": payload}
    )
    if not privacy_scan.get("passed"):
        return {
            "ok": False,
            "error": "evidence_preview_privacy_scan_failed",
            "evidence_id": str(evidence_id or ""),
            "privacy_scan": privacy_scan,
        }
    return {
        "ok": True,
        "payload": payload,
        "privacy_scan": privacy_scan,
    }


_MANUSCRIPT_RECEIPT_BOUND_ARTIFACTS = frozenset({
    "manuscript_scaffold.pdf",
    "manuscript_scaffold.tex",
    "manuscript_scaffold.bib",
    "manuscript_audit_appendix.md",
    "manuscript_pdf_receipt.json",
})


def _standalone_audit_appendix_matches_receipt(run_dir: Path, raw: bytes) -> bool:
    """Verify ``manuscript_audit_appendix.md`` against a standalone run's PDF receipt."""
    _, receipt_raw, error = _read_safe_artifact_bytes(run_dir, "manuscript_pdf_receipt.json")
    if error or receipt_raw is None:
        return False
    try:
        receipt = json.loads(receipt_raw)
    except (UnicodeDecodeError, ValueError):
        return False
    if not isinstance(receipt, Mapping) or receipt.get("schema_version") != "easyicu.manuscript_pdf_receipt.v1":
        return False
    row = receipt.get("audit_appendix")
    if not isinstance(row, Mapping) or row.get("name") != "manuscript_audit_appendix.md":
        return False
    declared = str(row.get("sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", declared):
        return False
    return hashlib.sha256(raw).hexdigest() == declared


def _current_manuscript_projection_matches(run_dir: Path, name: str, raw: bytes) -> bool:
    """Recheck a cached wrapper manuscript against its current pipeline owner."""
    pipeline = run_dir / "pipeline"
    try:
        pipeline_info = pipeline.lstat()
    except FileNotFoundError:
        if name == "manuscript_audit_appendix.md":
            return _standalone_audit_appendix_matches_receipt(run_dir, raw)
        return True  # Legacy/non-pipeline run wrappers retain their old behavior.
    except OSError:
        return False
    if not stat.S_ISDIR(pipeline_info.st_mode) or stat.S_ISLNK(pipeline_info.st_mode):
        return False
    _, context_raw, error = _read_safe_artifact_bytes(run_dir, "run_context.json")
    if error or context_raw is None:
        return False
    from .research_pipeline_run_errors import ResearchPipelineRunError
    try:
        context = json.loads(context_raw)
        run_id = str(context.get("run_id") or "") if isinstance(context, dict) else ""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", run_id):
            return False
        owner = pipeline / run_id
        info = owner.lstat()
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
            return False
        if owner.resolve(strict=True).parent != pipeline.resolve(strict=True):
            return False
        from easyicu.research_agent.canonical_json import canonical_sha256
        from .literature_projection import load_current_plan_authority

        plan = load_current_plan_authority(owner)
        owners = host_delivery_owners(plan)
        kind = "references" if name == "manuscript_scaffold.bib" else "manuscript_pdf"
        if step_id := owners.get(kind):
            current = verified_host_deliveries(
                owner, run_id=run_id, plan_sha256=canonical_sha256(plan), owners={kind: step_id},
            ).get(kind)
            if current is None:
                return False
            if kind == "references":
                return raw == current[name]
        from .agent_pipeline_runs import _validated_manuscript_documents
        receipt, documents = _validated_manuscript_documents(owner)
        if receipt is None:
            return False
        if name == "manuscript_pdf_receipt.json":
            return json.loads(raw) == receipt
        return any(item.get("name") == name and item.get("content") == raw for item in documents)
    except (OSError, UnicodeDecodeError, ValueError, TypeError, ResearchPipelineRunError):
        return False


def read_run_artifact_bytes(
    project_dir: str, artifact_name: str, *, figure_export: Any = _NO_FIGURE_EXPORT,
) -> Dict[str, Any]:
    run_dir = _resolve_run_dir(project_dir)
    if run_dir is None:
        return {"ok": False, "error": "project_dir_required"}
    if figure_export is not _NO_FIGURE_EXPORT:
        return run_figure_exports.read_figure_export_bytes(run_dir, figure_export)
    artifact_path, raw, path_error = _read_safe_artifact_bytes(run_dir, artifact_name)
    if artifact_path is None or raw is None:
        return {
            "ok": False,
            "error": path_error or "artifact_not_allowed",
            "artifact": artifact_name,
        }
    if artifact_path.name in _MANUSCRIPT_RECEIPT_BOUND_ARTIFACTS:
        if not _current_manuscript_projection_matches(run_dir, artifact_path.name, raw):
            return {"ok": False, "error": "manuscript_current_projection_unavailable", "artifact": artifact_name}
    if artifact_path.name in _RUN_ARTIFACT_NAMES:
        decoded = _scanned_json_artifact(artifact_path, raw)
        if not decoded.get("ok"):
            return decoded
    return {
        "ok": True,
        "name": artifact_path.name,
        "content": raw,
        "media_type": _artifact_media_type(artifact_path.name),
    }


def build_run_bundle(project_dir: str) -> Dict[str, Any]:
    """Build a zip of the whitelisted run artifacts, foldered for a reader.

    ``run_file_guide`` owns the layout, the README and the reader copies.
    """
    run_dir = _resolve_run_dir(project_dir)
    if run_dir is None:
        return {"ok": False, "error": "project_dir_required"}
    if not run_dir.exists() or not run_dir.is_dir():
        return {"ok": False, "error": "run_dir_not_found", "project_dir": str(run_dir)}
    artifacts = _run_artifacts(run_dir)
    if not artifacts:
        return {"ok": False, "error": "no_artifacts", "project_dir": str(run_dir)}
    contents: Dict[str, bytes] = {}
    for artifact in artifacts:
        name = str(artifact.get("name") or "")
        loaded = read_run_artifact_bytes(str(run_dir), name)
        if not loaded.get("ok"):
            return loaded
        contents[name] = loaded["content"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, content in run_file_guide.bundle_files(contents):
            zf.writestr(path, content)
    filename = f"{run_dir.name}_artifacts.zip"
    return {
        "ok": True,
        "name": filename,
        "content": buffer.getvalue(),
        "media_type": "application/zip",
        "artifact_names": [a.get("name") for a in artifacts],
    }


def normalize_run_type(value: str) -> str:
    text = str(value or "preflight").strip().lower()
    if text in {"preflight", "analysis_only", "local_preflight"}:
        return "preflight"
    if text in {"full", "full_agent", "full_agent_mock"}:
        return "full"
    raise AgentRunConfigError({"error": "unsupported_run_type", "run_type": value})


def validate_agent_run_config(
    *,
    run_type: str,
    llm_provider: str,
    external_llm_opt_in: bool,
    ai_enabled: bool,
) -> None:
    """Fail closed before any external provider can be constructed."""
    resolve_agent_provider_config(
        run_type=run_type,
        llm_provider=llm_provider,
        external_llm_opt_in=external_llm_opt_in,
        ai_enabled=ai_enabled,
    )


def resolve_agent_provider_config(
    *,
    run_type: str,
    llm_provider: str,
    external_llm_opt_in: bool,
    ai_enabled: bool,
    environ: Optional[Mapping[str, str]] = None,
    database: str = "",
) -> Dict[str, Any]:
    """Resolve the provider boundary without loading credentials or clients."""
    resolved_run_type = normalize_run_type(run_type)
    try:
        provider = provider_gate.resolve_provider_gate(
            run_type=resolved_run_type,
            llm_provider=llm_provider,
            external_llm_opt_in=external_llm_opt_in,
            ai_enabled=ai_enabled,
            database=database,
            data_handling=str((environ or {}).get("EASYICU_PROVIDER_DATA_HANDLING", "unspecified")),
        )
    except provider_gate.ProviderGateError as exc:
        raise AgentRunConfigError(exc.detail) from exc
    if resolved_run_type == "full" and provider.get("external"):
        try:
            provider = provider_adapter.require_external_credentials(
                provider,
                environ=environ,
            )
        except provider_adapter.ProviderAdapterError as exc:
            raise AgentRunConfigError(exc.detail) from exc
    return provider


def _cancelled_agent_result(
    job: Any,
    *,
    run_id: str,
    study_id: str,
    mode: str,
    run_type: str,
    run_dir: Path,
    provider: Dict[str, Any],
    phase: str,
    source: Optional[Dict[str, Any]] = None,
    summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return an honest terminal payload for a cooperatively cancelled run.

    A cancelled native web run is not a resumable Python thread after process
    shutdown. The safe continuation is to retry from the active export and use
    local artifact history for completed prior runs.
    """
    return {
        "run_id": run_id,
        "run_label": run_id.replace("_", " "),
        "study_id": study_id,
        "mode": mode,
        "run_type": normalize_run_type(run_type),
        "project_dir": str(run_dir),
        "cancelled": True,
        "cancelled_at": phase,
        "cancel_reason": getattr(job, "cancel_reason", None) or "user_requested",
        "resumable": True,
        "resume_kind": "restart_from_active_export",
        "resume_label": "Retry from the active registered export",
        "source": {
            "path": (source or {}).get("path"),
            "label": (source or {}).get("label"),
            "database": (source or {}).get("database"),
        },
        "summary": summary or {},
        "gate": {
            "status": "cancelled",
            "reportable": False,
            "draft_unlocked": False,
            "reason": "agent_run_cancelled_before_artifacts",
            "checks": [],
        },
        "provider": provider,
        "artifacts": [],
        "uploads": 0,
        "tokens": 0,
        "external_calls": int(provider.get("external_calls") or 0),
    }


def _quality_public(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "module": row.get("module"),
        "file": row.get("file"),
        "rows": row.get("rows"),
        "columns": row.get("columns"),
        "unique_stays": row.get("unique_stays"),
        "coverage_pct": row.get("coverage_pct"),
        "coverage_basis": row.get("coverage_basis"),
        "denominator": row.get("denominator"),
        "status": row.get("status"),
    }


def _use_metadata_workspace(source: Dict[str, Any], run_type: str) -> bool:
    if normalize_run_type(run_type) != "preflight":
        return False
    summary = source.get("summary") if isinstance(source, dict) else {}
    try:
        total_rows = int((summary or {}).get("total_rows") or 0)
    except (TypeError, ValueError):
        total_rows = 0
    return total_rows > _AGENT_PREFLIGHT_FULL_SCAN_ROW_LIMIT


def _metadata_workspace(source: Dict[str, Any]) -> Dict[str, Any]:
    source_summary = dict(source.get("summary") or {})
    files = [f for f in source.get("files", []) if isinstance(f, dict)]
    modules = sorted(
        {str(f.get("module") or "") for f in files if str(f.get("module") or "")}
    )
    stays = source_summary.get("stays")
    summary = {
        **source_summary,
        "stays": stays,
        "modules": source_summary.get("modules") or len(modules),
        "file_count": source_summary.get("file_count") or len(files),
        "total_rows": source_summary.get("total_rows"),
        "snapshot_basis": "registry_metadata",
        "artifact_scope": "metadata_only_large_export_preflight",
        "row_scan_skipped": True,
        "row_scan_skip_reason": "export_total_rows_exceeds_preflight_limit",
        "preflight_row_limit": _AGENT_PREFLIGHT_FULL_SCAN_ROW_LIMIT,
    }
    cohort = {
        "status": "metadata_only",
        "basis": "registry_manifest",
        "survived": None,
        "deceased": None,
        "characteristics": [
            {
                "label": "Cohort stays",
                "value": stays,
                "unit": "registry denominator",
            },
            {
                "label": "Export modules",
                "value": summary.get("modules"),
                "unit": "manifest modules",
            },
            {
                "label": "Declared rows",
                "value": summary.get("total_rows"),
                "unit": "manifest rows",
            },
        ],
    }
    denominator = _safe_positive_int(stays)
    quality = []
    for file_meta in files:
        rows = _safe_positive_int(file_meta.get("rows"))
        column_count = len(file_meta.get("columns") or [])
        quality.append(
            {
                "module": file_meta.get("module"),
                "file": file_meta.get("file"),
                "rows": rows,
                "columns": column_count,
                "unique_stays": None,
                "coverage_pct": None,
                "coverage_basis": "manifest_file_inventory",
                "denominator": denominator,
                "status": "metadata_only",
            }
        )
    return {
        "ok": True,
        "path": source.get("path"),
        "database": source.get("database"),
        "generated": source.get("generated"),
        "files": files,
        "summary": summary,
        "quality": quality,
        "cohort": cohort,
    }


def _safe_positive_int(value: Any) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _quality_audit_passed(quality: List[Dict[str, Any]], run_type: str) -> bool:
    allowed = {"unique_stay_id_intersection"}
    if normalize_run_type(run_type) == "preflight":
        allowed.add("manifest_file_inventory")
    return all(q.get("coverage_basis") in allowed for q in quality)


def _gate(
    source: Dict[str, Any],
    summary: Dict[str, Any],
    quality: List[Dict[str, Any]],
    privacy_scan: Dict[str, Any],
    run_type: str = "preflight",
    provider: Optional[Dict[str, Any]] = None,
    strict_audit: Optional[Dict[str, Any]] = None,
    numeric_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    bad_modules = [
        str(q.get("module") or q.get("file"))
        for q in quality
        if q.get("status") == "bad"
    ]
    checks = [
        {
            "id": "source_valid",
            "label": "Export source valid",
            "passed": bool(source.get("ok") and source.get("path")),
            "evidence": "registry description",
        },
        {
            "id": "denominator_resolved",
            "label": "Cohort denominator resolved",
            "passed": bool(summary.get("stays")),
            "value": summary.get("stays"),
        },
        {
            "id": "quality_audited",
            "label": "Module stay-id coverage audited",
            "passed": _quality_audit_passed(quality, run_type),
            "modules": len(quality),
            "coverage_bases": sorted(
                {str(q.get("coverage_basis") or "") for q in quality}
            ),
        },
        {
            "id": "no_bad_non_event_coverage",
            "label": "No non-event module below coverage threshold",
            "passed": not bad_modules,
            "bad_modules": bad_modules,
        },
        {
            "id": "no_patient_rows_persisted",
            "label": "No patient rows persisted in agent artifacts",
            "passed": bool(privacy_scan.get("passed")),
            "evidence": "artifact_json_scan",
            "scanned_artifacts": privacy_scan.get("scanned_artifacts"),
            "row_level_markers": privacy_scan.get("row_level_markers", []),
        },
    ]
    if normalize_run_type(run_type) == "full":
        provider_ready = bool(
            provider
            and (
                not provider.get("external")
                or provider.get("provider_gate") == "external_provider_ready"
            )
        )
        checks.extend(
            [
                {
                    "id": "provider_opt_in",
                    "label": "LLM provider path resolved before invocation",
                    "passed": provider_ready,
                    "provider": (provider or {}).get("provider"),
                    "external": bool((provider or {}).get("external")),
                    "evidence": (
                        "external_provider_adapter_after_opt_in"
                        if bool((provider or {}).get("external"))
                        else "offline_mock"
                    ),
                    "credentials_loaded": bool(
                        (provider or {}).get("credentials_loaded")
                    ),
                    "client_constructed": bool(
                        (provider or {}).get("client_constructed")
                    ),
                },
                {
                    "id": "strict_evidence_bound_claims",
                    "label": "All manuscript claims bind to known evidence",
                    "passed": bool(strict_audit and strict_audit.get("claims_passed")),
                    "claim_count": (strict_audit or {}).get("claim_count", 0),
                    "unbound_claims": (strict_audit or {}).get("unbound_claims", []),
                    "missing_evidence": (strict_audit or {}).get(
                        "missing_evidence", []
                    ),
                },
                {
                    "id": "strict_evidence_bound_sentences",
                    "label": "All manuscript sentences bind to known evidence",
                    "passed": bool(
                        strict_audit and strict_audit.get("sentences_passed")
                    ),
                    "sentence_count": (strict_audit or {}).get("sentence_count", 0),
                    "unbound_sentences": (strict_audit or {}).get(
                        "unbound_sentences", []
                    ),
                    "missing_evidence": (strict_audit or {}).get(
                        "missing_evidence", []
                    ),
                },
                {
                    "id": "numeric_evidence_value_binding",
                    "label": "All numeric manuscript claims match artifact values",
                    "passed": bool(numeric_audit and numeric_audit.get("passed")),
                    "numeric_claim_count": (numeric_audit or {}).get(
                        "numeric_claim_count", 0
                    ),
                    "numeric_sentence_count": (numeric_audit or {}).get(
                        "numeric_sentence_count", 0
                    ),
                    "numeric_mention_count": (numeric_audit or {}).get(
                        "numeric_mention_count", 0
                    ),
                    "failure_count": (numeric_audit or {}).get("failure_count", 0),
                    "failures": (numeric_audit or {}).get("failures", []),
                    "tolerance_policy": (numeric_audit or {}).get(
                        "tolerance_policy", {}
                    ),
                },
            ]
        )
    checks.append(
        {
            "id": "human_signoff",
            "label": "Human sign-off before manuscript claims",
            "passed": False,
        }
    )
    hard_fail = any(not c["passed"] for c in checks if c["id"] != "human_signoff")
    return {
        "status": "blocked" if hard_fail else "analysis_only",
        "reportable": False,
        "draft_unlocked": False,
        "reason": _gate_reason(checks, hard_fail, run_type),
        "checks": checks,
    }


def _gate_reason(checks: List[Dict[str, Any]], hard_fail: bool, run_type: str) -> str:
    if not hard_fail:
        if normalize_run_type(run_type) == "full":
            return "full_agent_complete_human_signoff_required"
        return "preflight_complete_human_signoff_required"
    failed = {str(c.get("id")) for c in checks if not c.get("passed")}
    if "numeric_evidence_value_binding" in failed:
        return "numeric_evidence_gate_failed"
    if any(item.startswith("strict_evidence") for item in failed):
        return "strict_evidence_gate_failed"
    if "no_patient_rows_persisted" in failed:
        return "privacy_gate_failed"
    return "coverage_gate_failed"


def _resolve_run_dir(project_dir: str) -> Optional[Path]:
    directory = RunDirectory.resolve(project_dir)
    return directory.path if directory is not None else None


def _safe_artifact_path(
    run_dir: Path,
    artifact_name: str,
) -> tuple[Optional[Path], Optional[str]]:
    name = str(artifact_name or "").strip()
    if name not in _RUN_ARTIFACT_NAMES and name not in _RUN_DOCUMENT_SPECS:
        return None, "artifact_not_allowed"
    if Path(name).name != name:
        return None, "artifact_not_allowed"
    candidate = run_dir / name
    try:
        metadata = candidate.lstat()
    except FileNotFoundError:
        return candidate, None
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        return None, "artifact_path_unsafe"
    if metadata.st_size > _artifact_max_bytes(name):
        return None, "artifact_too_large"
    try:
        resolved_root = run_dir.resolve(strict=True)
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(resolved_root)
    except (FileNotFoundError, ValueError):
        return None, "artifact_path_unsafe"
    return resolved, None


def _read_safe_artifact_bytes(
    run_dir: Path,
    artifact_name: str,
) -> tuple[Optional[Path], Optional[bytes], Optional[str]]:
    """Open one allowed regular artifact without following a replacement link."""

    path, path_error = _safe_artifact_path(run_dir, artifact_name)
    if path is None:
        return None, None, path_error
    if not path.exists():
        return None, None, "artifact_not_found"
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = open_nofollow(path, flags)
    except FileNotFoundError:
        return None, None, "artifact_not_found"
    except OSError:
        return None, None, "artifact_path_unsafe"
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            return None, None, "artifact_path_unsafe"
        max_bytes = _artifact_max_bytes(path.name)
        if metadata.st_size > max_bytes:
            return None, None, "artifact_too_large"
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = -1
            raw = handle.read(max_bytes + 1)
        if len(raw) > max_bytes:
            return None, None, "artifact_too_large"
        return path, raw, None
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _run_artifacts(run_dir: Path) -> List[Dict[str, Any]]:
    artifacts = []
    for name in [*_RUN_ARTIFACT_NAMES, *_RUN_DOCUMENT_SPECS]:
        path, raw, _path_error = _read_safe_artifact_bytes(run_dir, name)
        if path is not None and raw is not None:
            if name in _MANUSCRIPT_RECEIPT_BOUND_ARTIFACTS and not _current_manuscript_projection_matches(run_dir, name, raw):
                continue
            artifacts.append(_artifact_from_raw(path, run_dir, raw))
    return artifacts


def _artifact_max_bytes(name: str) -> int:
    spec = _RUN_DOCUMENT_SPECS.get(str(name))
    return int(spec["max_bytes"]) if spec is not None else _MAX_RUN_ARTIFACT_BYTES


def _artifact_media_type(name: str) -> str:
    spec = _RUN_DOCUMENT_SPECS.get(str(name))
    return str(spec["media_type"]) if spec is not None else "application/json"


def _load_run_artifacts(run_dir: Path) -> Dict[str, Any]:
    payloads: Dict[str, Dict[str, Any]] = {}
    artifacts: List[Dict[str, Any]] = []
    for name in [*_RUN_ARTIFACT_NAMES, *_RUN_DOCUMENT_SPECS]:
        path, raw, path_error = _read_safe_artifact_bytes(run_dir, name)
        if path_error == "artifact_not_found":
            continue
        if path is None or raw is None:
            return {"ok": False, "error": path_error, "artifact": name}
        if name in _MANUSCRIPT_RECEIPT_BOUND_ARTIFACTS and not _current_manuscript_projection_matches(run_dir, name, raw):
            continue
        artifacts.append(_artifact_from_raw(path, run_dir, raw))
        if name not in _RUN_ARTIFACT_NAMES:
            continue
        try:
            payload = json.loads(raw.decode("utf-8"))
        except UnicodeDecodeError:
            return {
                "ok": False,
                "error": "artifact_json_invalid_encoding",
                "artifact": name,
            }
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "error": "artifact_json_invalid",
                "artifact": name,
                "message": str(exc),
            }
        if isinstance(payload, dict):
            payloads[name] = payload
        else:
            return {"ok": False, "error": "artifact_json_not_object", "artifact": name}
    return {"ok": True, "payloads": payloads, "artifacts": artifacts}


def _readiness_from_gate(
    gate: Dict[str, Any],
    signed: bool = False,
    signoff_stale: bool = False,
) -> Dict[str, Any]:
    checks = gate.get("checks") if isinstance(gate, dict) else []
    if not isinstance(checks, list):
        checks = []
    non_human_failures = [
        str(check.get("id") or "check")
        for check in checks
        if isinstance(check, dict)
        and check.get("id") != "human_signoff"
        and not check.get("passed")
    ]
    human_check = next(
        (
            check
            for check in checks
            if isinstance(check, dict) and check.get("id") == "human_signoff"
        ),
        None,
    )
    eligible = bool(checks) and not non_human_failures
    if not eligible:
        status = "blocked"
    elif signoff_stale:
        status = "signoff_stale"
    elif signed:
        status = "signed_analysis_only"
    else:
        status = "awaiting_human_signoff"
    return {
        "status": status,
        "signable": bool(eligible and not signed),
        "signed": bool(signed),
        "signoff_stale": bool(signoff_stale),
        "reportable": False,
        "draft_unlocked": False,
        "gate_status": gate.get("status") if isinstance(gate, dict) else None,
        "gate_reason": gate.get("reason") if isinstance(gate, dict) else None,
        "checks_total": len(checks),
        "checks_passed": sum(
            1 for check in checks if isinstance(check, dict) and check.get("passed")
        ),
        "non_human_failures": non_human_failures,
        "human_signoff_passed_in_gate": bool(human_check and human_check.get("passed")),
        "required_confirmations": sorted(_SIGNOFF_CONFIRMATIONS),
    }


def _history_row(review: RunRecord, run_dir: Path) -> Dict[str, Any]:
    readiness = review.readiness
    gate = review.gate
    artifacts = review.artifacts
    artifact_payloads = review.artifact_payloads
    agent_plan = artifact_payloads.get("agent_plan.json")
    source_manifest = artifact_payloads.get("source_run_manifest.json") or {}
    pending_reviews = source_manifest.get("pending_reviews") or []
    pending_reason_codes = sorted(
        {
            str(item.get("reason_code") or "").strip()
            for item in pending_reviews
            if isinstance(item, Mapping) and str(item.get("reason_code") or "").strip()
        }
    )
    updated = max((run_dir / artifact.name).stat().st_mtime for artifact in artifacts)
    gate_checks = {
        str(item.get("id") or "").strip(): bool(item.get("passed"))
        for item in gate.checks
        if isinstance(item, Mapping) and str(item.get("id") or "").strip()
    }
    return {
        "run_id": review.run_id or run_dir.name,
        "run_label": str(review.run_id or run_dir.name).replace("_", " "),
        "study_id": review.study_id,
        "scientific_configuration_sha256": review.scientific_configuration_sha256,
        "mode": review.mode,
        "engine": review.engine,
        "run_type": review.run_type,
        "project_dir": str(review.directory.path),
        **{key: value.model_dump() for key, value in (
            ("analysis_outcome", gate.analysis_outcome), ("manuscript_outcome", gate.manuscript_outcome),
        ) if value is not None},
        "gate_status": gate.status,
        "gate_reason": gate.reason,
        "next_actions": project_stop_next_actions(
            gate.to_dict(), pending_reason_codes=pending_reason_codes,
        ),
        # The blocked data foundation's lower-layer cause (codes and concept
        # ids only), carried so the run record can name what the data lacked.
        # Thawed, not copied: the frozen gate payload nests read-only mappings
        # (a progressive-compile stop's ``plan_repair``) that JSON cannot encode.
        "gate_detail": (
            thaw_payload(gate.payload.get("detail"))
            if isinstance(gate.payload.get("detail"), Mapping)
            else None
        ),
        "gate_checks": gate_checks,
        "run_status": ("completed" if gate.analysis_outcome is not None
                       and gate.analysis_outcome.status == "completed"
                       else source_manifest.get("status")),
        "research_input_state": project_research_input_state(source_manifest.get("research_input_state")),
        "pending_review_reason_codes": pending_reason_codes,
        "plan_approval_allowed": source_manifest.get("plan_approval_allowed"),
        "scientific_plan_review_status": source_manifest.get(
            "scientific_plan_review_status"
        ),
        "scientific_plan_review_score": source_manifest.get(
            "scientific_plan_review_score"
        ),
        "plan_revision_source_run_id": source_manifest.get(
            "plan_revision_source_run_id"
        ),
        "plan_revision_nonconvergent": source_manifest.get(
            "plan_revision_nonconvergent"
        ),
        "readiness_status": readiness.status,
        "signed": review.signed,
        "signoff_stale": review.signoff_stale,
        "integrity_status": review.signoff_integrity.get("status"),
        "reportable": False,
        "draft_unlocked": False,
        "artifact_count": len(artifacts),
        "artifact_names": [artifact.name for artifact in artifacts],
        # Blocked projections intentionally write an empty diagnostic
        # agent_plan.json. File presence alone is therefore not plan authority.
        "plan_available": bool(
            isinstance(agent_plan, Mapping) and agent_plan
        ),
        "updated_at_epoch": updated,
        "updated_at": datetime.fromtimestamp(updated, timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
    }


def _public_review_payloads(
    payloads: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    public: Dict[str, Dict[str, Any]] = {}
    if "run_context.json" in payloads:
        row = payloads["run_context.json"]
        public["run_context.json"] = {
            "run_id": row.get("run_id"),
            "study_id": row.get("study_id"),
            "scientific_configuration_sha256": row.get(
                "scientific_configuration_sha256"
            ),
            "mode": row.get("mode"),
            "engine": row.get("engine"),
            "question": row.get("question"),
            "summary": row.get("summary"),
            "local_first": row.get("local_first"),
            "source": row.get("source"),
            "context_binding": row.get("context_binding"),
        }
        # The compiled candidate this plan continues (B10), as its launch recorded it.
        compiled_source = row.get("compiled_configuration_source_run_id")
        if isinstance(compiled_source, str) and compiled_source:
            public["run_context.json"]["compiled_configuration_source_run_id"] = compiled_source[:160]
        # The run's groupings, as the host projected them for its readers
        # (pi_copilot/exposure_group_notes): labels and codes, never a path.
        if row.get("exposure_groups") is not None:
            public["run_context.json"]["exposure_groups"] = row["exposure_groups"]
    if "cohort_summary.json" in payloads:
        row = payloads["cohort_summary.json"]
        public["cohort_summary.json"] = {
            "summary": row.get("summary"),
            "cohort": row.get("cohort"),
        }
    for name in agent_outputs.OUTPUT_ARTIFACT_NAMES:
        if name in payloads:
            public[name] = payloads[name]
    if "quality_gate.json" in payloads:
        row = payloads["quality_gate.json"]
        public["quality_gate.json"] = {
            "gate": row.get("gate"),
            "quality": row.get("quality"),
        }
    if "agent_plan.json" in payloads:
        public["agent_plan.json"] = payloads["agent_plan.json"]
    if "literature_evidence.json" in payloads:
        public["literature_evidence.json"] = payloads["literature_evidence.json"]
    if "scientific_plan_review.json" in payloads:
        public["scientific_plan_review.json"] = payloads["scientific_plan_review.json"]
    # What the question asks of its plan, as planned and as judged on the plan
    # offered for review: host records naming no path and no patient row.
    for name in ("question_requirements.json", "question_requirements_review.json"):
        if name in payloads:
            public[name] = payloads[name]
    if "scientific_readiness.json" in payloads:
        public["scientific_readiness.json"] = payloads["scientific_readiness.json"]
    if "manuscript_draft.json" in payloads:
        from easyicu.research_agent.reporting.manuscript_reader import refresh_reader_bibliography

        row = payloads["manuscript_draft.json"]
        public["manuscript_draft.json"] = {
            "run_id": row.get("run_id"),
            "status": row.get("status"),
            "question": row.get("question"),
            "claims": row.get("claims", []),
            "sentences": row.get("sentences", []),
            "markdown_preview": row.get("markdown_preview"),
            "source": row.get("source"),
            "report_revision": row.get("report_revision"),
            "reader": refresh_reader_bibliography(row.get("reader")),
        }
    if "manuscript_provenance.json" in payloads:
        # This artifact is already a path-free host projection.  Preserve its
        # typed reader structure; the normal payload privacy scan still runs
        # before it crosses the Web boundary.
        from easyicu.research_agent.reporting.manuscript_reader import refresh_reader_bibliography

        public["manuscript_provenance.json"] = refresh_reader_bibliography(payloads["manuscript_provenance.json"])
    for name in (
        "benchmark_scorecard.json",
        "workflow_graph.json",
        "figure_gallery.json",
        "result_tables.json",
        "system_validation_report.json",
        "system_validation_report_receipt.json",
        "source_run_manifest.json",
        # File names and digests of the rendered draft documents.
        "manuscript_pdf_receipt.json",
    ):
        if name in payloads:
            public[name] = payloads[name]
    if "evidence_ledger.json" in payloads:
        row = payloads["evidence_ledger.json"]
        public["evidence_ledger.json"] = {
            "run_id": row.get("run_id"),
            "run_type": row.get("run_type"),
            "status": row.get("status"),
            "artifacts": row.get("artifacts", []),
            "provider": row.get("provider", {}),
            "strict_evidence_audit": row.get("strict_evidence_audit"),
            "numeric_evidence_audit": row.get("numeric_evidence_audit"),
            "privacy": row.get("privacy", {}),
        }
    if "human_signoff.json" in payloads:
        public["human_signoff.json"] = payloads["human_signoff.json"]
    if "data_provenance.json" in payloads:
        from .data_provenance_projection import public_data_provenance
        public["data_provenance.json"] = public_data_provenance(payloads["data_provenance.json"])
    return public


def _public_single_artifact_payload(
    name: str, payload: Dict[str, Any]
) -> Dict[str, Any]:
    public = _public_review_payloads({name: payload}).get(name)
    if public is not None:
        return public
    return {}


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    from easyicu.webserver.hosted import require_instance_path

    require_instance_path(path)
    path.write_bytes(_json_bytes(payload))


def _json_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def _ledger_payload(
    run_id: str,
    gate: Dict[str, Any],
    artifacts: List[Dict[str, Any]],
    privacy_scan: Dict[str, Any],
    run_type: str = "preflight",
    provider: Optional[Dict[str, Any]] = None,
    strict_audit: Optional[Dict[str, Any]] = None,
    numeric_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    detected = not bool(privacy_scan.get("passed"))
    withheld = list(privacy_scan.get("payloads_withheld") or [])
    return {
        "run_id": run_id,
        "run_type": normalize_run_type(run_type),
        "status": gate["status"],
        "artifacts": artifacts,
        "provider": provider or {},
        "strict_evidence_audit": strict_audit,
        "numeric_evidence_audit": numeric_audit,
        "privacy": {
            "patient_rows_detected": detected,
            "patient_rows_persisted": bool(detected and not withheld),
            "payloads_withheld": withheld,
            "ui_preview_payload_excluded": True,
            "uploads": 0,
            "tokens": 0,
            "artifact_scan": privacy_scan,
        },
    }


def _evaluate_gate_with_ledger(
    *,
    run_id: str,
    run_dir: Path,
    artifacts: Dict[str, Dict[str, Any]],
    source: Dict[str, Any],
    summary: Dict[str, Any],
    quality: List[Dict[str, Any]],
    run_type: str,
    provider: Dict[str, Any],
    strict_audit: Optional[Dict[str, Any]],
    numeric_audit: Optional[Dict[str, Any]],
) -> tuple[
    Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]]
]:
    if normalize_run_type(run_type) == "full":
        strict_audit = _strict_evidence_audit(artifacts)
        numeric_audit = numeric_evidence_audit.audit_numeric_evidence(artifacts)
    privacy_scan = run_artifact_disclosure.scan_artifact_payloads(artifacts)
    gate = _gate(
        source,
        summary,
        quality,
        privacy_scan,
        run_type,
        provider,
        strict_audit,
        numeric_audit,
    )
    artifacts["quality_gate.json"]["gate"] = gate
    # Gate metadata is itself persisted inside quality_gate.json and mirrored
    # inside the ledger, so rescan a bounded fixed point before writing.
    for _ in range(2):
        written_preview = [
            _artifact_payload(name, run_dir, payload, payload.get("summary"))
            for name, payload in artifacts.items()
        ]
        ledger = _ledger_payload(
            run_id,
            gate,
            written_preview,
            privacy_scan,
            run_type,
            provider,
            strict_audit,
            numeric_audit,
        )
        privacy_scan = run_artifact_disclosure.scan_artifact_payloads(
            {**artifacts, "evidence_ledger.json": ledger}
        )
        gate = _gate(
            source,
            summary,
            quality,
            privacy_scan,
            run_type,
            provider,
            strict_audit,
            numeric_audit,
        )
        artifacts["quality_gate.json"]["gate"] = gate
    return gate, privacy_scan, strict_audit, numeric_audit


def _mock_full_agent_payload(
    *,
    run_id: str,
    study_id: str,
    question: Optional[str],
    summary: Dict[str, Any],
    cohort: Dict[str, Any],
    quality: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    evidence_ids = ["run_context.json", "cohort_summary.json", "quality_gate.json"]
    claim_text = (
        "The active export snapshot contains "
        f"{summary.get('stays', 'unknown')} stays across "
        f"{summary.get('modules', 'unknown')} modules."
    )
    return {
        "agent_plan": {
            "run_id": run_id,
            "study_id": study_id,
            "provider": "MockLLMClient",
            "execution": "full_agent_mock_skeleton",
            "steps": [
                {
                    "id": "snapshot",
                    "title": "Resolve registry export snapshot",
                    "evidence_ids": ["run_context.json", "cohort_summary.json"],
                },
                {
                    "id": "gate",
                    "title": "Bind every draft sentence to artifact evidence",
                    "evidence_ids": evidence_ids,
                },
            ],
        },
        "manuscript_draft": {
            "run_id": run_id,
            "status": "locked_until_human_signoff",
            "question": question,
            "claims": [
                {
                    "claim_id": "claim_001",
                    "text": claim_text,
                    "evidence_ids": ["cohort_summary.json"],
                },
                {
                    "claim_id": "claim_002",
                    "text": "Module stay-id coverage was audited before drafting.",
                    "evidence_ids": ["quality_gate.json"],
                },
            ],
            "sentences": [
                {
                    "sentence_id": "sent_001",
                    "text": claim_text,
                    "evidence_ids": ["cohort_summary.json"],
                },
                {
                    "sentence_id": "sent_002",
                    "text": "This scaffold is not reportable until strict evidence checks and human sign-off pass.",
                    "evidence_ids": ["quality_gate.json"],
                },
            ],
            "bounded_inputs": {
                "summary": summary,
                "cohort_groups": {
                    "survived": cohort.get("survived"),
                    "deceased": cohort.get("deceased"),
                },
                "quality_modules": [q.get("module") for q in quality],
            },
        },
    }


def _strict_evidence_audit(artifacts: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    evidence_ids = set(artifacts.keys())
    draft = artifacts.get("manuscript_draft.json") or {}
    claims = draft.get("claims") if isinstance(draft, dict) else []
    sentences = draft.get("sentences") if isinstance(draft, dict) else []
    if not isinstance(claims, list):
        claims = []
    if not isinstance(sentences, list):
        sentences = []

    unbound_claims = []
    unbound_sentences = []
    missing_evidence = []
    for row in claims:
        if not isinstance(row, dict):
            continue
        evidence = [str(e) for e in row.get("evidence_ids") or []]
        if not evidence:
            unbound_claims.append(
                str(row.get("claim_id") or row.get("text") or "claim")
            )
        for item in evidence:
            if item not in evidence_ids:
                missing_evidence.append(
                    {
                        "owner": str(row.get("claim_id") or "claim"),
                        "evidence_id": item,
                    }
                )
    for row in sentences:
        if not isinstance(row, dict):
            continue
        evidence = [str(e) for e in row.get("evidence_ids") or []]
        if not evidence:
            unbound_sentences.append(
                str(row.get("sentence_id") or row.get("text") or "sentence")
            )
        for item in evidence:
            if item not in evidence_ids:
                missing_evidence.append(
                    {
                        "owner": str(row.get("sentence_id") or "sentence"),
                        "evidence_id": item,
                    }
                )
    return {
        "mode": "strict",
        "evidence_ids": sorted(evidence_ids),
        "claim_count": len(claims),
        "sentence_count": len(sentences),
        "claims_passed": bool(claims) and not unbound_claims and not missing_evidence,
        "sentences_passed": bool(sentences)
        and not unbound_sentences
        and not missing_evidence,
        "unbound_claims": unbound_claims,
        "unbound_sentences": unbound_sentences,
        "missing_evidence": missing_evidence,
    }


def _artifact_payload(
    name: str,
    root: Path,
    payload: Dict[str, Any],
    summary: Any = None,
) -> Dict[str, Any]:
    raw = _json_bytes(payload)
    out = {
        "name": name,
        "path": str(root / name),
        "relative_path": name,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "kind": Path(name).suffix.lstrip(".") or "file",
    }
    if summary is not None:
        out["summary"] = summary
    return out


def _artifact_from_raw(
    path: Path,
    root: Path,
    raw: bytes,
    summary: Any = None,
) -> Dict[str, Any]:
    out = {
        "name": path.name,
        "path": str(path),
        "relative_path": str(path.relative_to(root)),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "kind": path.suffix.lstrip(".") or "file",
    }
    try:
        size = path.stat(follow_symlinks=False).st_size
    except OSError:
        pass
    else:
        if type(size) is int and 0 <= size <= MAX_ARTIFACT_SIZE_BYTES:
            out["size_bytes"] = size
    if summary is not None:
        out["summary"] = summary
    return out


def _artifact(path: Path, root: Path, summary: Any = None) -> Dict[str, Any]:
    return _artifact_from_raw(path, root, path.read_bytes(), summary)


def _slug(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "study")).strip("._")
    return text[:80] or "study"
