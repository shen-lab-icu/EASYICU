"""Contract tests for the registered export selection owner."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from easyicu.webserver import cohort_review, extraction_filters, sources
from easyicu.webserver import patient_drilldown
from easyicu.webserver.app import app


def test_default_discovery_requires_confirmation(tmp_path, monkeypatch):
    config = tmp_path / "sources.json"
    monkeypatch.setattr(sources, "_CONFIG_PATH", config)
    monkeypatch.setattr(sources.state_paths, "user_home", lambda: tmp_path)
    # firstrun3c: legacy ~/easyicu_export discovery is opt-in; discovered candidates still need admission.
    monkeypatch.setattr(sources.settings_store, "load_settings", lambda: {"discover_legacy_exports": True})
    export = tmp_path / "easyicu_export" / "easyicu_export_miiv"
    export.mkdir(parents=True)
    tables = ["demographics", "vitals", "labs", "sofa2_score"]
    files = [{"module": table, "file": f"{table}.csv", "rows": 0} for table in tables]
    for member in files:
        (export / member["file"]).write_text("stay_id\n", encoding="utf-8")
    (export / "_manifest.json").write_text(json.dumps({"database": "miiv", "files": files}))
    path = str(export)
    client = TestClient(app)
    registry = sources.load_registry()
    candidate, = registry["candidates"]
    assert candidate["ok"] and candidate["path"] == path and candidate["file_count"] == 4
    for view in (registry, client.get("/api/workspaces/registry").json()):
        assert (view["sources"], view["active_path"], view["crossdb_paths"]) == ([], None, [])
    for requested, code in ((path, "source_not_registered"), (None, "no_active_export")):
        with pytest.raises(sources.RegisteredExportSelectionError, match=code):
            sources.resolve_registered_export(requested)
    with pytest.raises(sources.SourcePathLeaseError, match="source_not_registered"):
        sources.acquire_path_lease([path])
    assert sources.rename_source(path, "Candidate")["error"] == "source_not_registered"
    assert sources.save_registry({"sources": [path]})["error"] == "source_not_registered"
    assert not config.exists()

    config.write_text("{")
    saved = sources.save_registry({"active_path": f" {path} ", "crossdb_paths": [None, "", path, path]})
    assert (saved["active_path"], saved["crossdb_paths"]) == (None, [])
    assert json.loads(config.read_text())["sources"] == []

    confirmed = client.post("/api/workspaces/register", json={"path": path})
    assert confirmed.status_code == 200
    assert confirmed.json()["candidates"] == []
    assert confirmed.json()["crossdb_paths"] == [path]
    assert sources.resolve_registered_export(f" {path}/ ").description["ok"]
    assert sources.resolve_registered_export().source["path"] == path


@pytest.mark.parametrize(
    ("requested", "expected_error"),
    [
        (None, "no_active_export"),
        ("/missing/export", "source_not_registered"),
    ],
)
def test_selection_fails_closed_without_registered_export(
    monkeypatch: pytest.MonkeyPatch,
    requested: str | None,
    expected_error: str,
) -> None:
    monkeypatch.setattr(
        sources,
        "load_registry",
        lambda **_kwargs: {"sources": [], "active_path": None},
    )

    with pytest.raises(sources.RegisteredExportSelectionError) as exc_info:
        sources.resolve_registered_export(requested)

    assert exc_info.value.detail["error"] == expected_error
    if requested:
        assert len(exc_info.value.detail["path_hash"]) == 12
        assert "path" not in exc_info.value.detail


def test_selection_validates_description_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    export_path = str(tmp_path / "registered")
    source = {"id": "source-1", "path": export_path, "database": "miiv"}
    calls: list[str] = []
    monkeypatch.setattr(
        sources,
        "load_registry",
        lambda **_kwargs: {"sources": [source], "active_path": export_path},
    )

    def describe(path: str):
        calls.append(path)
        return {"ok": True, "path": path, "database": "miiv"}

    monkeypatch.setattr(sources.dataio, "describe_export_source", describe)

    selection = sources.resolve_registered_export()

    assert selection.source == source
    assert selection.description["database"] == "miiv"
    assert calls == [export_path]


def test_selection_rejects_unregistered_active_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sources,
        "load_registry",
        lambda **_kwargs: {"sources": [], "active_path": "/stale/export"},
    )

    with pytest.raises(sources.RegisteredExportSelectionError) as exc_info:
        sources.resolve_registered_export()

    assert exc_info.value.detail["error"] == "active_source_not_registered"
    assert len(exc_info.value.detail["path_hash"]) == 12


def test_selection_rejects_invalid_registered_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = {"id": "source-1", "path": "/registered/export"}
    monkeypatch.setattr(
        sources,
        "load_registry",
        lambda **_kwargs: {"sources": [source], "active_path": source["path"]},
    )
    monkeypatch.setattr(
        sources.dataio,
        "describe_export_source",
        lambda _path: {"ok": False, "error": "manifest_missing"},
    )

    with pytest.raises(sources.RegisteredExportSelectionError) as exc_info:
        sources.resolve_registered_export()

    assert exc_info.value.detail == {
        "error": "invalid_export",
        "detail": "manifest_missing",
    }


@pytest.mark.parametrize(
    "adapter",
    [
        cohort_review._resolve_registered_source,
        extraction_filters._resolve_registered_source,
        patient_drilldown._resolve_registered_source,
    ],
)
def test_review_adapters_delegate_complete_selection(adapter) -> None:
    implementation = inspect.getsource(adapter)

    assert implementation.count("resolve_registered_export(") == 1
    assert "load_registry(" not in implementation
    assert "describe_export_source(" not in implementation
