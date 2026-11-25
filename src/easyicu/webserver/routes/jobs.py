"""Background job submission and lifecycle API routes."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from easyicu.concept.minute_resolution import SubhourSelectionError
from easyicu.webserver import crossdb_review
from easyicu.webserver import dataio
from easyicu.webserver import hosted
from easyicu.webserver import jobs as job_store
from easyicu.webserver import settings as settings_store
from easyicu.webserver import sources as source_store
from easyicu.webserver import study_contexts as context_store
from easyicu.webserver.extraction_modules import HOSTED_SUBHOUR_CODE
from easyicu.webserver.routes.request_parsing import body_bool

submission_router = APIRouter()
lifecycle_router = APIRouter()


def _launch_local_path(path: Path) -> str:
    """Open one server-authorized local path with the operating-system shell."""

    if sys.platform == "darwin":
        command = ["/usr/bin/open", str(path)]
    elif os.name == "nt":  # pragma: no cover - exercised on Windows builds
        os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606 - server-authorized path
        return "application"
    else:  # pragma: no cover - exercised on Linux builds
        command = ["xdg-open", str(path)]
    try:
        subprocess.run(  # noqa: S603 - executable and path are server-owned
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=10,
        )
        return "finder" if path.is_dir() and sys.platform == "darwin" else "application"
    except subprocess.CalledProcessError:
        if sys.platform != "darwin" or not path.is_file():
            raise
        subprocess.run(  # noqa: S603 - fixed Finder reveal command
            ["/usr/bin/open", "-R", str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=10,
        )
        return "finder"


def _declared_extraction_output_files(result: Dict[str, Any]) -> set[str]:
    declared: set[str] = set()
    for key in ("files", "definition_files"):
        rows = result.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, dict):
                name = str(row.get("file") or "").strip()
                if name:
                    declared.add(name)
    for key in ("manifest", "readme", "feature_definitions", "feature_definitions_csv", "column_metadata"):
        name = str(result.get(key) or "").strip()
        if name:
            declared.add(name)
    return declared


def _study_source_matches(
    *,
    requested_path: str,
    requested_database: str,
    bound_source: Dict[str, Any],
    registered_export_path: Any,
) -> bool:
    """Accept the bound path or its manifest-sealed raw extraction source."""

    try:
        bound_path = context_store.normalize_path(bound_source.get("path"))
        normalized_request = context_store.normalize_path(requested_path)
    except context_store.StudyContextError:
        return False
    if not bound_path or not normalized_request:
        return False
    if bound_path == normalized_request:
        return True
    if not registered_export_path:
        return False
    try:
        claimed_export = context_store.normalize_path(registered_export_path)
    except context_store.StudyContextError:
        return False
    if claimed_export != bound_path:
        return False
    try:
        binding = dataio.resolve_registered_export_binding(
            claimed_export, requested_database
        )
        sealed_raw_path = context_store.normalize_path(
            binding.get("source_data_path")
        )
    except (dataio.ExportCohortError, context_store.StudyContextError):
        return False
    return bool(sealed_raw_path and sealed_raw_path == normalized_request)


def _registered_active_source(registry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The registry row of the export that registration just made active."""

    if not registry.get("ok"):
        return None
    active_path = str(registry.get("active_path") or "")
    return next(
        (
            row
            for row in registry.get("sources") or []
            if isinstance(row, dict) and active_path and row.get("path") == active_path
        ),
        None,
    )


def _study_binding_for_extraction(
    study_context_id: str, registered: Dict[str, Any]
) -> Optional[tuple[int, Dict[str, str]]]:
    """``(revision, data_source)`` when the export is the study's own extraction.

    The extraction handoff owner decides whether the export holds what the
    study's setup requests; the StudyContext owner binds it only at the
    revision read here.
    """

    from easyicu.webserver.pi_copilot.extraction_handoff import (
        study_binding_for_export,
    )

    study = context_store.get_context(study_context_id)
    if not study:
        return None
    data_source = study_binding_for_export(study, registered)
    if data_source is None:
        return None
    return int(study.get("revision") or 0), data_source


def submit_job(kind: str, runner: Any):
    """Submit a local job while preserving the public capacity error contract."""
    try:
        return job_store.MANAGER.submit(kind, runner)
    except job_store.JobCapacityError as exc:
        raise HTTPException(
            status_code=429,
            detail={
                "error": "job_capacity_exceeded",
                "running": exc.running,
                "max_running": exc.max_running,
                "reason": "Wait for a running local job to finish before retrying.",
            },
        ) from exc


@submission_router.post("/api/jobs/convert")
def jobs_convert(body: Dict[str, Any]) -> dict:
    """Start a raw->Parquet conversion as a background job. Returns ``{job_id}``;
    progress streams from ``/api/jobs/{id}/events``."""
    path = str(body.get("path", ""))
    database = str(body.get("database") or "")
    if not path or not database:
        raise HTTPException(status_code=400, detail="path and database are required")
    job = submit_job("convert", dataio.make_convert_runner(path, database))
    return {"job_id": job.id, "kind": job.kind, "status": job.status}


@submission_router.post("/api/jobs/extract")
def jobs_extract(body: Dict[str, Any]) -> dict:
    return submit_extraction(body)


def submit_extraction(body: Dict[str, Any], *, submit=None) -> dict:
    """Start a feature-module extraction/export as a background job. Returns
    ``{job_id}``; progress streams from ``/api/jobs/{id}/events``."""
    path = str(body.get("path", ""))
    database = str(body.get("database") or "")
    if not path or not database:
        raise HTTPException(status_code=400, detail="path and database are required")
    settings = settings_store.load_settings()
    out_dir = body.get("out_dir") or (None if hosted.is_hosted() else settings.get("export_dir"))
    try:
        memory_budget = settings_store.extraction_memory_budget(settings)
        export_runner = dataio.make_export_runner(
            data_path=path,
            database=database,
            modules=body.get("modules"),
            concepts=body.get("concepts"),
            export_format=str(body.get("format") or "csv"),
            merge=body_bool(body, "merge"),
            out_dir=out_dir,
            create_run_subdir=True,
            max_patients=body.get("max_patients"),
            cohort=body.get("cohort"),
            memory_budget=memory_budget,
            include_feature_definitions=body_bool(
                body, "include_feature_definitions", True
            ),
        )
    except settings_store.SettingsValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc
    except SubhourSelectionError as exc:
        status_code = 403 if exc.code == HOSTED_SUBHOUR_CODE else 400
        raise HTTPException(status_code=status_code, detail=exc.detail) from exc

    study_context_id = str(body.get("study_context_id") or "").strip()
    expected_revision = body.get("study_context_revision")
    study_context = None
    source_identity = None
    if study_context_id:
        try:
            study_context = context_store.get_context(study_context_id)
        except context_store.StudyContextError as exc:
            raise HTTPException(status_code=400, detail=exc.detail) from exc
        if study_context is None:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "study_context_not_found",
                    "study_context_id": study_context_id,
                },
            )
        current_revision = int(study_context.get("revision") or 0)
        if expected_revision is not None and expected_revision != current_revision:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "study_context_revision_conflict",
                    "study_context_id": study_context_id,
                    "expected_revision": expected_revision,
                    "current_revision": current_revision,
                },
            )
        bound_source = study_context.get("data_source")
        bound_source = bound_source if isinstance(bound_source, dict) else {}
        if str(bound_source.get("database") or "").strip() != database:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "study_context_database_mismatch",
                    "study_context_id": study_context_id,
                },
            )
        if not _study_source_matches(
            requested_path=path,
            requested_database=database,
            bound_source=bound_source,
            registered_export_path=body.get("registered_export_path"),
        ):
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "study_context_source_mismatch",
                    "study_context_id": study_context_id,
                },
            )
        # Freeze the registration only after its raw extraction binding agrees.
        source_identity = source_store.registered_source_identity(str(bound_source.get("path") or ""))
    start_gate = threading.Event()
    start_abort: Dict[str, Any] = {}

    def runner(job: Any) -> dict:
        start_gate.wait()
        if start_abort:
            error = str(start_abort.get("error") or "study_context_sync_failed")
            raise RuntimeError(f"extract_start_blocked:{error}")
        terminal_stage = "extract_failed"
        result: Dict[str, Any] | None = None
        registered: Optional[Dict[str, Any]] = None
        try:
            result = export_runner(job)
            out_path = str((result or {}).get("out_dir") or "")
            if out_path and result.get("manifest") and not result.get("cancelled_at"):
                exported = [row.get("module") for row in result.get("files") or [] if isinstance(row, dict)]
                registry = source_store.register_source(
                    out_path,
                    label=body.get("label"),
                    active=True,
                    # Registered, but selected for comparison only when the gate can
                    # line it up and the instance is not hosted (crossdb_review owns it).
                    crossdb=crossdb_review.selects_finished_extraction(exported),
                    source_identity=source_identity.to_dict() if source_identity is not None else None,
                )
                result["registered_source"] = {
                    "ok": bool(registry.get("ok")),
                    "active_path": registry.get("active_path"),
                    "source_count": len(registry.get("sources") or []),
                }
                registered = _registered_active_source(registry)
            terminal_stage = (
                "extract_cancelled" if job.cancel_requested else "extract_review"
            )
            return result
        finally:
            if study_context is not None:
                bind_export = None
                if terminal_stage == "extract_review" and registered is not None:
                    try:
                        bind_export = _study_binding_for_extraction(
                            study_context_id, registered
                        )
                    except Exception:
                        # The job pointer is still cleared below.
                        bind_export = None
                try:
                    cleanup = context_store.clear_active_job_if(
                        study_context_id,
                        job.id,
                        current_stage=terminal_stage,
                        last_route="extract",
                        bind_export=bind_export,
                    )
                    if isinstance(result, dict):
                        result["study_context_revision"] = int(
                            cleanup["context"].get("revision") or 0
                        )
                        result["study_context_rebound"] = bool(cleanup.get("rebound"))
                except Exception:
                    pass

    job = (submit or submit_job)("extract", runner)
    synced_context = None
    try:
        if study_context is not None:
            synced_context = context_store.handoff_context(
                study_context_id,
                current_stage="extract",
                last_route="extract",
                active_job_id=job.id,
                expected_revision=int(study_context.get("revision") or 0),
            )
    except context_store.StudyContextError as exc:
        start_abort.update(exc.detail)
    except Exception as exc:
        start_abort.update(
            {
                "error": "study_context_active_job_sync_failed",
                "reason": type(exc).__name__,
            }
        )
    finally:
        start_gate.set()
    if start_abort:
        error = str(start_abort.get("error") or "study_context_sync_failed")
        status_code = 409 if error.startswith("study_context_revision_") else 500
        raise HTTPException(
            status_code=status_code,
            detail={**start_abort, "job_id": job.id, "job_started": False},
        )
    return {
        "job_id": job.id,
        "kind": job.kind,
        "status": job.status,
        "study_context_id": study_context_id or None,
        "study_context_revision": (
            int(synced_context.get("revision") or 0) if synced_context else None
        ),
    }


@submission_router.post("/api/jobs/crossdb-summary")
def jobs_crossdb_summary(body: Dict[str, Any]) -> dict:
    """Start a leased, cancellable registered-export Cross-DB summary job."""
    try:
        runner = crossdb_review.make_crossdb_review_summary_runner(body)
    except crossdb_review.CrossdbReviewError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc

    lease_receipt = runner.source_lease_receipt()
    try:
        job = submit_job("crossdb-summary", runner)
    except Exception:
        runner.release()
        raise
    return {
        "job_id": job.id,
        "kind": job.kind,
        "status": job.status,
        "selection_receipt": runner.selection_receipt,
        "source_lease": lease_receipt,
        "deadline_seconds": runner.deadline_seconds,
        "deadline_at": runner.deadline_at,
    }


@submission_router.post("/api/jobs/crossdb-raw-distribution")
def jobs_crossdb_raw_distribution(body: Dict[str, Any]) -> dict:
    """Start a raw local Cross-DB density aggregation job.

    Full raw-database density comparisons can span several ICU databases and
    many concepts, so the native UI runs them through the same local job/SSE
    model as extraction instead of a foreground request.
    """
    try:
        runner = crossdb_review.make_crossdb_raw_distribution_runner(body)
    except crossdb_review.CrossdbReviewError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc
    job = submit_job("crossdb-raw-distribution", runner)
    return {"job_id": job.id, "kind": job.kind, "status": job.status}


@lifecycle_router.get("/api/jobs/{job_id}")
def jobs_get(job_id: str) -> dict:
    """Full snapshot of a job (events history + terminal state) for reconnect."""
    job = job_store.MANAGER.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job")
    return job.snapshot()


@lifecycle_router.post("/api/jobs/{job_id}/cancel")
def jobs_cancel(job_id: str, body: Optional[Dict[str, Any]] = None) -> dict:
    """Request cooperative cancellation for a running local job."""
    job = job_store.MANAGER.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job")
    reason = str((body or {}).get("reason") or "user_requested")
    requested = job.request_cancel(reason=reason)
    snap = job.snapshot()
    snap["cancel_request_accepted"] = requested
    return snap


@lifecycle_router.post("/api/jobs/{job_id}/open-output")
def jobs_open_output(job_id: str, body: Optional[Dict[str, Any]] = None) -> dict:
    """Open a completed extraction folder or one declared output file locally.

    The client never supplies an absolute path. The job result owns the output
    directory, and individual files must be present in its declared artifact
    list. This keeps the endpoint from becoming arbitrary host-file access.
    """

    job = job_store.MANAGER.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"error": "unknown_job"})
    if job.kind != "extract" or job.status != "done" or not isinstance(job.result, dict):
        raise HTTPException(
            status_code=409,
            detail={"error": "extraction_output_unavailable"},
        )
    result = job.result
    raw_out_dir = str(result.get("out_dir") or "").strip()
    if not raw_out_dir:
        raise HTTPException(
            status_code=409,
            detail={"error": "extraction_output_unavailable"},
        )
    try:
        out_dir = Path(raw_out_dir).expanduser().resolve(strict=True)
    except OSError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error": "extraction_output_missing"},
        ) from exc
    if not out_dir.is_dir():
        raise HTTPException(
            status_code=409,
            detail={"error": "extraction_output_missing"},
        )

    requested_file = str((body or {}).get("file") or "").strip()
    target = out_dir
    target_kind = "folder"
    if requested_file:
        if Path(requested_file).name != requested_file or requested_file in {".", ".."}:
            raise HTTPException(
                status_code=400,
                detail={"error": "invalid_extraction_output_file"},
            )
        if requested_file not in _declared_extraction_output_files(result):
            raise HTTPException(
                status_code=404,
                detail={"error": "extraction_output_file_not_declared"},
            )
        try:
            target = (out_dir / requested_file).resolve(strict=True)
        except OSError as exc:
            raise HTTPException(
                status_code=404,
                detail={"error": "extraction_output_file_missing"},
            ) from exc
        if target.parent != out_dir:
            raise HTTPException(
                status_code=409,
                detail={"error": "extraction_output_path_escape"},
            )
        if not target.is_file():
            raise HTTPException(
                status_code=409,
                detail={"error": "extraction_output_file_invalid"},
            )
        target_kind = "file"

    try:
        open_method = _launch_local_path(target)
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "local_open_unavailable"},
        ) from exc
    return {
        "ok": True,
        "target": target_kind,
        "name": target.name,
        "method": open_method or ("finder" if target_kind == "folder" else "application"),
    }


@lifecycle_router.get("/api/jobs/{job_id}/events")
async def jobs_events(job_id: str) -> StreamingResponse:
    """Server-Sent Events: replay the job's event history, then tail live events
    until the job reaches a terminal status."""
    job = job_store.MANAGER.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job")

    async def gen():
        sent = 0
        while True:
            # Read the event slice and status under the Job's per-instance lock.
            events, status = job.events_since(sent)
            for ev in events:
                if (ev.get("type") == "end" and ev.get("result_omitted")
                        and not ev.get("recovered")):
                    # Bound retained progress memory, not the terminal wire
                    # contract. Existing clients consume the full end result.
                    terminal = job.snapshot()
                    ev = {
                        "type": "end", "seq": ev["seq"],
                        "status": terminal["status"],
                        "result": terminal["result"], "error": terminal["error"],
                    }
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            if events:
                sent = events[-1]["seq"] + 1
            if status != "running":
                break
            await asyncio.sleep(0.15)

    return StreamingResponse(gen(), media_type="text/event-stream")


__all__ = ["lifecycle_router", "submission_router", "submit_job"]
