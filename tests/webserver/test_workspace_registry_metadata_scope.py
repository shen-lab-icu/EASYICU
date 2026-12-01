"""Real metadata-only registry route over synthetic registered/discovered exports."""
from fastapi.testclient import TestClient
from easyicu.webserver import sources
from easyicu.webserver.app import app
from tests.support.typed_export import typed_export
from tests.support.workspace_registry_no_read import forbid_source_table_reads


def test_registry_registered_and_autodiscovered_typed_exports_do_not_open_tables(tmp_path, monkeypatch):
    export_root = tmp_path / 'exports'
    export_root.mkdir()
    registered = typed_export(export_root / 'registered')
    discovered = typed_export(export_root / 'discovered')
    monkeypatch.setattr(sources, '_CONFIG_DIR', tmp_path / 'cfg')
    monkeypatch.setattr(sources, '_CONFIG_PATH', tmp_path / 'cfg' / 'sources.json')
    monkeypatch.setattr(sources.settings_store, 'load_settings', lambda: {'export_dir': str(export_root)})
    client = TestClient(app)
    response = client.post('/api/workspaces/register', json={'path':str(registered)})
    assert response.status_code == 200
    with monkeypatch.context() as guarded:
        accesses = forbid_source_table_reads(guarded, roots=[registered, discovered])
        response = client.get('/api/workspaces/registry')
    assert accesses == []
    assert response.status_code == 200
    rows = {item['path']: item for item in response.json()['sources']}
    candidates = {item['path']: item for item in response.json()['candidates']}
    assert rows[str(registered)]['ok'] is True
    assert candidates[str(discovered)]['ok'] is True
    assert rows[str(registered)]['file_count'] == 2
    assert candidates[str(discovered)]['file_count'] == 2
    assert response.json()['crossdb_paths'] == [str(registered)]


def test_legacy_export_discovery_requires_opt_in_and_state_exports_require_registration(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    monkeypatch.setattr(sources, "_CONFIG_PATH", tmp_path / "registry.json")
    monkeypatch.setattr(sources.settings_store, "_CONFIG_PATH", tmp_path / "settings.json")
    legacy, conventional, state_export = (tmp_path / name for name in (
        "easyicu_export/legacy", "easyicu/exports/conventional", ".easyicu/exports/state-export",
    ))
    for path in (legacy, conventional, state_export):
        path.parent.mkdir(parents=True)
        typed_export(path)
    (legacy.parent / "linked-state-export").symlink_to(state_export, target_is_directory=True)
    client = TestClient(app)

    def paths():
        body = client.get("/api/workspaces/registry").json()
        return {row["path"] for row in body["sources"] + body["candidates"]}

    assert paths() == set()
    response = client.post("/api/settings", json={"discover_legacy_exports": True, "export_dir": str(state_export.parent)})
    assert response.status_code == 200
    assert paths() == {str(legacy), str(conventional)}
    assert client.post("/api/workspaces/register", json={"path": str(state_export)}).json()["ok"]
    assert str(state_export) in paths()
