"""Local filesystem and single-workspace API routes."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from easyicu.runtime.data_root import discover_data_root_candidates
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
    rs = [(r, "hosted") for r in hosted.data_roots()] if hosted.is_hosted() else None
    reg = sources.load_registry(planning_metadata_only=True, registered_only=True)
    adm = [s["path"] for s in reg["sources"] if s.get("path")]
    return discover_data_root_candidates(database, rs, adm, hosted.path_allowed)


@router.post("/api/data/scan")
def data_scan(body: Dict[str, Any]) -> dict:
    """Inspect a folder: detect database, layout, and extraction readiness."""
    return dataio.scan_path(str(body.get("path", "")), body.get("source"))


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
