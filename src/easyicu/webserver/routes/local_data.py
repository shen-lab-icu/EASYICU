"""Local filesystem and single-workspace API routes."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Body, HTTPException

from easyicu.runtime import data_root
from easyicu.webserver import dataio, hosted, sources

router = APIRouter()


@router.get("/api/fs/list")
def fs_list(path: str | None = None) -> dict:
    """Server-side directory listing for the data-folder picker (local-first)."""
    return dataio.list_dir(path)


@router.post("/api/fs/mkdir")
def fs_mkdir(body: Dict[str, Any]) -> dict:
    """Create a local directory for picker destinations."""
    result = dataio.create_dir(body.get("path"))
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result)
    return result


@router.get("/api/data/candidates")
def data_candidates(database: str | None = None) -> dict:
    refusal = dict(ok=False, selected=None, candidates=[])
    if hosted.is_hosted():
        return dict(refusal, error="candidates_unavailable_hosted")
    try:
        config = sources._CONFIG_PATH
        saved = data_root._json(config, 262_144) if config.is_file() else {}
    except (OSError, ValueError, RecursionError):
        return dict(refusal, error="data_root_registry_invalid")
    if not isinstance(saved, dict):
        return dict(refusal, error="data_root_registry_invalid")
    rows, removed = saved.get("sources", []), saved.get("removed_paths", [])
    if not isinstance(rows, list) or not isinstance(removed, list):
        return dict(refusal, error="data_root_registry_invalid")
    admitted = set()
    for row in rows:
        path = row.get("path") if isinstance(row, dict) else None
        if isinstance(path, str) and path not in removed:
            admitted.add(path)
    return data_root.discover_data_root_candidates(database, admitted=admitted)


@router.post("/api/data/scan")
def data_scan(body: Any = Body(None)) -> dict:
    """Inspect a folder: detect database, layout, and extraction readiness."""
    path = dataio.root_request_text(body, "path", optional=True)
    return dataio.scan_path(path or "", body.get("source"))


@router.post("/api/data/setup-candidates")
def data_setup_candidates() -> dict:
    if hosted.is_hosted():
        raise HTTPException(status_code=403, detail="local_setup_only")
    return dataio.setup_data_candidates()


@router.post("/api/workspace/summary")
def workspace_summary(body: Dict[str, Any]) -> dict:
    """Summarise an EasyICU export folder for Patient/Cohort review screens."""
    path = str(body.get("path", ""))
    if not path:
        raise HTTPException(status_code=400, detail="path is required")
    result = dataio.summarize_export_workspace(path)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result)
    return result


__all__ = ["router"]
