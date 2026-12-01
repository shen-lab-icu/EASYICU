"""Tests for explicit ICU data root resolver and read-only candidates API (X70-X75)."""

from __future__ import annotations

import json
import os
import stat
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from easyicu.runtime.data_root import (
    DataRootError,
    discover_data_root_candidates,
    historical_os_data_roots,
    require_data_root,
    resolve_data_root,
)
from easyicu.runtime import data_root
from easyicu.webserver import dataio, hosted, settings, sources
from easyicu.webserver.app import app


def _make_synthetic_db(folder: Path, kind: str = "miiv") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "miiv":
        (folder / "hosp").mkdir(exist_ok=True)
        (folder / "icu").mkdir(exist_ok=True)
        (folder / "icu" / "icustays.csv").write_text("subject_id,hadm_id,stay_id\n", encoding="utf-8")
        (folder / "hosp" / "patients.csv").write_text("subject_id,gender\n", encoding="utf-8")
    elif kind == "mimic":
        (folder / "icustays.csv").write_text("subject_id,hadm_id,icustay_id\n", encoding="utf-8")
        (folder / "patients.csv").write_text("subject_id,gender\n", encoding="utf-8")
    elif kind == "eicu":
        (folder / "patient.csv").write_text("patientunitstayid,gender\n", encoding="utf-8")
        (folder / "apachepatientresult.csv").write_text("patientunitstayid,apachescore\n", encoding="utf-8")
    elif kind == "export_miiv":
        (folder / "_manifest.json").write_text(json.dumps({"database": "miiv"}), encoding="utf-8")
        (folder / "demographics.parquet").write_bytes(b"PAR1")
    return folder


def test_fresh_home_with_implicit_dirs_selects_nothing(tmp_path, monkeypatch):
    home, cwd, mount_like = tmp_path / "home", tmp_path / "cwd", tmp_path / "data"
    _make_synthetic_db(home / "data" / "mimic", "mimic")
    _make_synthetic_db(cwd / "data" / "mimic", "mimic")
    _make_synthetic_db(mount_like / "mimic", "mimic")
    _make_synthetic_db(home / ".local" / "share" / "easyicu" / "mimic", "mimic")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("EASYICU_DATA_PATH", raising=False)
    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    monkeypatch.chdir(cwd)
    assert resolve_data_root() is None
    assert resolve_data_root(db="mimic") is None
    with pytest.raises(DataRootError) as exc:
        require_data_root(db="mimic")
    assert exc.value.code == "data_root_not_configured"
    assert dataio.scan_path("")["error"] == "data_root_not_configured"
    assert sources.register_source("")["error"] == "data_root_not_configured"
    with pytest.raises(DataRootError) as conv_exc:
        dataio.make_convert_runner("", "miiv")(None)
    assert conv_exc.value.code == "data_root_not_configured"
    with pytest.raises(DataRootError) as exp_exc:
        dataio.make_export_runner("   ", "miiv")(None)
    assert exp_exc.value.code == "data_root_not_configured"


def test_precedence_admitted_env_explicit_and_confirmed_settings(tmp_path):
    admitted_dir = _make_synthetic_db(tmp_path / "admitted_miiv", "export_miiv")
    env_root = tmp_path / "env_root"
    env_miiv = _make_synthetic_db(env_root / "mimiciv" / "3.1", "miiv")
    explicit_dir = _make_synthetic_db(tmp_path / "explicit_eicu", "eicu")
    settings_dir = _make_synthetic_db(tmp_path / "settings_eicu", "eicu")
    admitted = [{"path": str(admitted_dir), "database": "miiv"}]

    res_adm = resolve_data_root(db="MIMIC-IV", admitted=admitted, env={})
    assert res_adm == {"path": admitted_dir.resolve(), "origin": "admitted_registration", "database": "miiv"}

    res_env = resolve_data_root(db="mimiciv", admitted=admitted, cfg=settings_dir, env={"EASYICU_DATA_PATH": str(env_root)})
    assert res_env == {"path": env_miiv.resolve(), "origin": "env", "database": "miiv"}

    res_exp = resolve_data_root(explicit_dir, db="eicu", admitted=admitted, env={"EASYICU_DATA_PATH": str(env_root)})
    assert res_exp == {"path": explicit_dir.resolve(), "origin": "explicit", "database": "eicu"}

    res_cfg = resolve_data_root(db="eicu", admitted=admitted, cfg=settings_dir, env={})
    assert res_cfg == {"path": settings_dir.resolve(), "origin": "settings", "database": "eicu"}

    with pytest.raises(DataRootError) as bad_env:
        resolve_data_root(admitted=admitted, env={"EASYICU_DATA_PATH": str(tmp_path / "missing")})
    assert bad_env.value.code == "env_data_path_invalid"


@pytest.mark.parametrize("route", ["/api/data/scan", "/api/jobs/convert", "/api/jobs/extract"])
@pytest.mark.parametrize("invalid", [None, 4, True, [], {}, "", "   ", "valid\n", "\u0085valid"])
def test_invalid_root_requests_are_rejected_before_work(route, invalid, tmp_path, monkeypatch):
    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    monkeypatch.chdir(tmp_path)
    _make_synthetic_db(tmp_path / "None")

    def unexpected(*args, **kwargs):
        pytest.fail("invalid input reached data or job work")

    for name in ("scan_path", "make_convert_runner", "make_export_runner"):
        monkeypatch.setattr(dataio, name, unexpected)
    monkeypatch.setattr(settings, "load_settings", unexpected)
    client = TestClient(app)
    fields = ("path",) if route == "/api/data/scan" else ("path", "database")
    for field in fields:
        response = client.post(route, json={"path": "valid", "database": "miiv", field: invalid})
        assert response.status_code == 400
        assert response.json()["detail"] == {"error": "invalid_data_root_request", "field": field}
    assert client.post(route, content="null", headers={"Content-Type": "application/json"}).status_code == 400


def test_live_scan_uses_configured_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    explicit, env, admitted, confirmed = [
        _make_synthetic_db(tmp_path / name) for name in ("explicit", "environment", "saved", "settings")
    ]
    registry = tmp_path / "sources.json"
    monkeypatch.setattr(sources, "_CONFIG_PATH", registry)
    monkeypatch.setattr(settings, "_CONFIG_PATH", tmp_path / "settings.json")
    settings.update_settings({"data_dir": str(confirmed), "data_dir_confirmed": True})
    row = {"path": str(admitted), "database": "miiv"}
    registry.write_text(json.dumps({"sources": [row, row]}))
    monkeypatch.setenv("EASYICU_DATA_PATH", str(env))
    client = TestClient(app)

    def expect(path, body):
        response = client.post("/api/data/scan", json=body)
        assert response.status_code == 200
        assert response.json()["ok"] is True
        assert response.json()["path"] == str(path.resolve())

    expect(explicit, {"path": f" {explicit} ", "source": None})
    expect(env, {})
    monkeypatch.delenv("EASYICU_DATA_PATH")
    expect(admitted, {})
    registry.write_text(json.dumps({"sources": [row], "removed_paths": [str(admitted)]}))
    expect(confirmed, {})
    registry.write_text('{"sources":')
    expect(confirmed, {})
    settings.update_settings({"data_dir_confirmed": False})
    assert client.post("/api/data/scan", json={}).json()["error"] == "data_root_not_configured"


@pytest.mark.parametrize("kind", ["convert", "convert_windows_omission", "extract"])
def test_live_workers_use_resolved_database_directory(kind, tmp_path, monkeypatch):
    from easyicu import synthetic_sources
    from easyicu.io import data_converter

    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    monkeypatch.setattr(sources, "_CONFIG_PATH", tmp_path / "sources.json")
    monkeypatch.setattr(settings, "_CONFIG_PATH", tmp_path / "settings.json")
    root = tmp_path / "root"
    selected = _make_synthetic_db(root / "mimiciv" / "3.1")
    monkeypatch.setenv("EASYICU_DATA_PATH", str(root))
    seen = []

    class DestinationReached(Exception):
        pass

    def record(path=None, *, data_path=None, **kwargs):
        seen.append(Path(data_path or path))
        raise DestinationReached

    monkeypatch.setattr(data_converter, "DataConverter", record)
    monkeypatch.setattr(synthetic_sources, "verify_source", record)
    if kind == "convert_windows_omission":
        _patch_scandir_without_link_counts(monkeypatch)
    factory = dataio.make_export_runner if kind == "extract" else dataio.make_convert_runner
    with pytest.raises(DestinationReached):
        factory("", "miiv")(None)
    assert seen == [selected.resolve()]


def test_historical_os_roots_for_macos_windows_and_xdg(tmp_path):
    home = tmp_path / "u"
    mac = historical_os_data_roots(system="Darwin", home=home, env={})
    assert mac == (((home / "Library/Application Support/easyicu").resolve(strict=False), "macos_app_support"),)

    win = historical_os_data_roots(
        system="Windows",
        home=home,
        env={"LOCALAPPDATA": str(tmp_path / "local"), "APPDATA": str(tmp_path / "roam")},
    )
    assert [tag for _, tag in win] == ["windows_localappdata", "windows_appdata"]
    assert historical_os_data_roots(system="Windows", home=home, env={})[0][1] == "windows_home"

    xdg = historical_os_data_roots(system="Linux", home=home, env={"XDG_DATA_HOME": str(tmp_path / "xdg")})
    assert xdg[0] == ((tmp_path / "xdg/easyicu").resolve(strict=False), "xdg_data_home")
    assert xdg[1] == ((home / ".local/share/easyicu").resolve(strict=False), "xdg_data_home")


@pytest.fixture(
    params=("LOCALAPPDATA", "APPDATA", "USERPROFILE") if os.name == "nt" else ("XDG_DATA_HOME",)
)
def native_candidate_root(tmp_path, monkeypatch, request):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)

    if request.param == "USERPROFILE":
        return home / "easyicu"
    if sys.platform == "darwin":
        return home / "Library/Application Support/easyicu"
    app_data = tmp_path / request.param
    monkeypatch.setenv(request.param, str(app_data))
    return app_data / "easyicu"


def test_candidates_api_lists_os_locations_counts_only_without_selecting(
    tmp_path, monkeypatch, native_candidate_root,
):
    home = tmp_path / "mac_home"
    mac_miiv = _make_synthetic_db(home / "Library/Application Support/easyicu/miiv", "miiv")
    eicu = _make_synthetic_db(native_candidate_root / "eicu", "eicu")
    corrupt = native_candidate_root / "broken"
    corrupt.mkdir(parents=True)
    (corrupt / "_manifest.json").write_text("{truncated", encoding="utf-8")

    mac_res = discover_data_root_candidates(
        roots=historical_os_data_roots(system="Darwin", home=home, env={}),
        admitted=[mac_miiv],
    )
    assert mac_res["ok"] is True and mac_res["selected"] is None
    assert len(mac_res["candidates"]) == 1
    row = mac_res["candidates"][0]
    assert row["path"] == str(mac_miiv.resolve())
    assert row["database"] == "miiv" and row["database_label"] == "MIMIC-IV"
    assert row["csv_count"] == 2 and row["parquet_count"] == 0 and row["admitted"] is True
    assert "icustays.csv" not in json.dumps(mac_res)

    monkeypatch.setattr(sources, "_CONFIG_PATH", tmp_path / "state" / "webserver_sources.json")
    resp = TestClient(app).get("/api/data/candidates")
    assert resp.status_code == 200
    body = resp.json()
    assert body["selected"] is None
    assert [c["path"] for c in body["candidates"]] == [str(eicu.resolve())]
    assert body["candidates"][0]["database_label"] == "eICU"
    assert "patient.csv" not in resp.text
    assert resolve_data_root(env={}) is None


def test_hosted_candidates_and_validation_fail_closed(tmp_path, monkeypatch):
    home, allowed, outside = tmp_path / "home", tmp_path / "allowed", tmp_path / "outside"
    _make_synthetic_db(home / ".local/share/easyicu/mimic", "mimic")
    _make_synthetic_db(allowed / "eicu", "eicu")
    outside_miiv = _make_synthetic_db(outside / "miiv", "export_miiv")

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("EASYICU_HOSTED", "1")
    monkeypatch.setenv("EASYICU_DATA_ROOTS", str(allowed))
    cfg = tmp_path / "state" / "webserver_sources.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps({"sources": [{"path": str(outside_miiv)}]}))
    monkeypatch.setattr(sources, "_CONFIG_PATH", cfg)
    with monkeypatch.context() as patch:
        for module, method in [(hosted, "data_roots"), (sources, "_read_raw"),
                               (sources, "load_registry"), (data_root, "_json"), (data_root, "_entries")]:
            patch.setattr(module, method, lambda *a, **kw: pytest.fail("hosted filesystem probe"))
        resp = TestClient(app).get("/api/data/candidates")

    assert resp.status_code == 200
    assert resp.json() == {"ok": False, "error": "candidates_unavailable_hosted",
                           "selected": None, "candidates": []}

    with pytest.raises(DataRootError) as bad_ctrl:
        resolve_data_root("bad\npath", env={})
    assert bad_ctrl.value.code == "data_root_invalid"

    with pytest.raises(DataRootError) as dis:
        resolve_data_root(outside_miiv, env={}, allow=hosted.path_allowed)
    assert dis.value.code == "data_root_disallowed"


def test_existing_admitted_registration_in_sources_json_works_without_migration(
    tmp_path, monkeypatch, native_candidate_root,
):
    saved = _make_synthetic_db(native_candidate_root / "miiv_export", "export_miiv")
    cfg_path = tmp_path / "state" / "webserver_sources.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps({"sources": [{"path": str(saved), "database": "miiv"}], "active_path": str(saved)}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sources, "_CONFIG_PATH", cfg_path)
    reg = sources.load_registry(planning_metadata_only=True, registered_only=True)
    res = resolve_data_root(db="miiv", admitted=reg["sources"], env={})
    assert res == {"path": saved.resolve(), "origin": "admitted_registration", "database": "miiv"}
    monkeypatch.setattr(sources, "load_registry", lambda **kw: pytest.fail("revalidation"))
    body = TestClient(app).get("/api/data/candidates").json()
    assert body["selected"] is None
    assert any(c["path"] == str(saved.resolve()) and c["admitted"] is True for c in body["candidates"])


def test_candidates_skips_a_linked_child_of_a_search_root(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside_db = _make_synthetic_db(outside / "eicu", "eicu")
    (root / "linked").symlink_to(outside_db, target_is_directory=True)
    res = discover_data_root_candidates(roots=[(root, "local")])
    assert res == {"ok": True, "selected": None, "candidates": []}


@pytest.mark.skipif(sys.platform == "win32", reason="Uses POSIX filesystem FIFOs for candidate discovery")
def test_candidates_skips_fifos_without_hanging(tmp_path):
    root = tmp_path / "root"
    fifo_dir = root / "fifo_dir"
    fifo_dir.mkdir(parents=True)
    os.mkfifo(fifo_dir / "_manifest.json")
    os.mkfifo(fifo_dir / "icustays.csv")
    res = discover_data_root_candidates(roots=[(root, "xdg_data_home")])
    assert res == {"ok": True, "selected": None, "candidates": []}


def test_picker_layout_ignores_linked_schema_and_offers_database_root(tmp_path):
    root = tmp_path / "picker"
    valid = _make_synthetic_db(root / "release")
    for name in ("icu", "hosp"):
        (valid / name).rename(valid / name.upper())
    outside = _make_synthetic_db(tmp_path / "outside", "eicu")
    nested = root / "nested"
    nested.mkdir()
    (nested / "other.csv").touch()
    (nested / "patient.csv").symlink_to(outside / "patient.csv")
    (nested / "apachepatientresult.csv").symlink_to(outside / "apachepatientresult.csv")
    link = tmp_path / "historical"
    link.symlink_to(outside, target_is_directory=True)
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    rows = discover_data_root_candidates(roots=[(link, "local"), (loop, "local"), (root, "local")])
    assert [(r["path"], r["csv_count"]) for r in rows["candidates"]] == [(str(valid), 2)]


@pytest.mark.parametrize("database,table", [("miiv", False), ("test-file.csv", True), ("MIMIC-IV", True),
                                             ("miiv", True)])
def test_picker_requires_bounded_canonical_manifest_and_tables(tmp_path, database, table):
    payload = {"database": database}
    if database == "miiv" and table:
        payload["padding"] = " " * 65_536
    (tmp_path / "_manifest.json").write_text(json.dumps(payload))
    if table:
        (tmp_path / "demographics.parquet").touch()
    assert discover_data_root_candidates(roots=[(tmp_path, "local")])["candidates"] == []


def test_picker_streams_one_budget_across_roots(tmp_path, monkeypatch):
    for name in ("first", "second"):
        for index in range(76):
            (tmp_path / name / str(index)).mkdir(parents=True)
    scandir, observed = os.scandir, []

    @contextmanager
    def count_entries(directory):
        with scandir(directory) as entries:
            def stream():
                for entry in entries:
                    observed.append(None)
                    yield entry
            yield stream()

    monkeypatch.setattr(os, "scandir", count_entries)
    roots = [(tmp_path / name, "local") for name in ("first", "second")]
    assert discover_data_root_candidates(roots=roots)["candidates"] == []
    assert len(observed) == 64


def test_resolver_checks_identity_controls_loops_and_alias_fence(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = _make_synthetic_db(tmp_path / "outside" / "3.1", "miiv").parent
    wrong = _make_synthetic_db(tmp_path / "mimiciv", "eicu")
    (allowed / "miiv").symlink_to(outside, target_is_directory=True)
    loop = allowed / "loop"
    loop.symlink_to(loop)
    iterdir, listdir = Path.iterdir, os.listdir

    def check(path, read):
        assert not Path(path).resolve().is_relative_to(outside)
        return read(path)

    monkeypatch.setattr(Path, "iterdir", lambda path: check(path, iterdir))
    monkeypatch.setattr(os, "listdir", lambda path: check(path, listdir))
    assert resolve_data_root(db="miiv", admitted=[wrong], env={}) is None
    for kwargs, code in [
        (dict(path=allowed, allow=lambda p: p.is_relative_to(allowed)), "data_root_disallowed"),
        (dict(path=loop), "data_root_invalid"),
        (dict(path=f"{wrong}\n"), "data_root_invalid"),
        (dict(env={"EASYICU_DATA_PATH": str(wrong)}), "data_root_database_mismatch"),
    ]:
        with pytest.raises(DataRootError) as caught:
            resolve_data_root(db="miiv", **({"env": {}} | kwargs))
        assert caught.value.code == code


def test_picker_reports_invalid_registry_shape(tmp_path, monkeypatch):
    cfg = tmp_path / "webserver_sources.json"
    cfg.write_text('{"sources":[],"removed_paths":17}')
    monkeypatch.setattr(sources, "_CONFIG_PATH", cfg)
    monkeypatch.setenv("EASYICU_HOSTED", "0")
    response = TestClient(app).get("/api/data/candidates")
    assert response.status_code == 200
    assert response.json()["error"] == "data_root_registry_invalid"


@pytest.mark.parametrize("unsafe", [
    "table_link",
    "layout_link",
    pytest.param("fifo", marks=pytest.mark.skipif(sys.platform == "win32", reason="os.mkfifo requires POSIX")),
    "hardlink",
    "fence",
])
def test_resolver_refuses_unsafe_descendants_before_schema_read(tmp_path, monkeypatch, unsafe):
    selected = _make_synthetic_db(tmp_path / "allowed", "eicu")
    outside = _make_synthetic_db(tmp_path / "outside", "eicu")
    patient = selected / "patient.csv"
    target = outside / patient.name
    if unsafe == "table_link":
        patient.unlink()
        patient.symlink_to(target)
    elif unsafe == "layout_link":
        (selected / "icu").symlink_to(outside, target_is_directory=True)
    elif unsafe == "fifo":
        patient.unlink()
        os.mkfifo(patient)
    elif unsafe == "hardlink":
        patient.unlink()
        os.link(target, patient)
    opened = []
    monkeypatch.setattr(data_root.pd, "read_csv", lambda *a, **kw: opened.append(None))
    with pytest.raises(DataRootError) as caught:
        resolve_data_root(selected, db="eicu", env={}, allow=lambda p: (
            p.is_relative_to(selected) and (unsafe != "fence" or p != patient)
        ))
    assert caught.value.code == "data_root_disallowed"
    assert opened == []


def _patch_scandir_stat(monkeypatch, os_name, snapshot):
    scandir = os.scandir

    class Entry:
        def __init__(self, entry):
            self._entry = entry
            self.name = entry.name

        def stat(self, *, follow_symlinks):
            info = self._entry.stat(follow_symlinks=follow_symlinks)
            return snapshot(self.name, info)

    @contextmanager
    def scandir_with_snapshots(directory):
        with scandir(directory) as entries:
            yield (Entry(entry) for entry in entries)

    # Keep pathlib and SecureDirectory on the actual host platform.
    patched_os = vars(os) | {"name": os_name, "scandir": scandir_with_snapshots}
    monkeypatch.setattr(data_root, "os", SimpleNamespace(**patched_os))


def _stat_snapshot(info, **overrides):
    fields = dict(
        st_mode=info.st_mode,
        st_nlink=info.st_nlink,
        st_ino=info.st_ino,
        st_size=info.st_size,
        st_mtime_ns=info.st_mtime_ns,
        st_file_attributes=getattr(info, "st_file_attributes", 0),
    )
    return SimpleNamespace(**(fields | overrides))


def _patch_scandir_without_link_counts(monkeypatch, reparse_name=None):
    def snapshot(name, info):
        overrides = {"st_file_attributes": 0x400} if name == reparse_name else {}
        return _stat_snapshot(info, st_nlink=0, st_ino=0, **overrides)

    _patch_scandir_stat(monkeypatch, "nt", snapshot)


def test_resolver_accepts_export_when_scandir_omits_link_counts(tmp_path, monkeypatch):
    root = _make_synthetic_db(tmp_path / "export", "export_miiv")
    with monkeypatch.context() as patch:
        _patch_scandir_without_link_counts(patch)
        assert require_data_root(root, db="miiv", env={})["path"] == root.resolve()
        rows = discover_data_root_candidates(roots=[(root, "local")])["candidates"]
    assert [row["database"] for row in rows] == ["miiv"]


@pytest.mark.parametrize(
    "os_name,nlink,ino",
    [("posix", 0, 0), ("posix", 2, 0), ("nt", 2, 0), ("nt", 0, 1)],
    ids=["posix-zero", "posix-hardlink", "windows-hardlink", "windows-known-inode"],
)
def test_resolver_refuses_reported_link_counts_without_restat(
    tmp_path, monkeypatch, os_name, nlink, ino
):
    root = _make_synthetic_db(tmp_path / "export", "export_miiv")
    entry = root / "extra.txt"
    entry.touch()
    full_stat = data_root.SecureDirectory.stat
    restats = []

    def snapshot(name, info):
        if name == entry.name:
            return _stat_snapshot(info, st_nlink=nlink, st_ino=ino)
        return info

    def record_restat(directory, name):
        if name == entry.name:
            restats.append(name)
        return full_stat(directory, name)

    _patch_scandir_stat(monkeypatch, os_name, snapshot)
    monkeypatch.setattr(data_root.SecureDirectory, "stat", record_restat)
    with pytest.raises(DataRootError) as caught:
        require_data_root(root, db="miiv", env={})
    assert caught.value.code == "data_root_disallowed"
    assert restats == []


@pytest.mark.parametrize("field", ["st_size", "st_mtime_ns", "st_file_attributes"])
def test_resolver_refuses_changed_file_during_windows_restat(tmp_path, monkeypatch, field):
    root = _make_synthetic_db(tmp_path / "export", "export_miiv")
    entry = root / "extra.txt"
    entry.touch()
    full_stat = data_root.SecureDirectory.stat

    def changed(directory, name):
        info = full_stat(directory, name)
        if name == entry.name:
            value = getattr(info, field, 0)
            return _stat_snapshot(info, **{field: value ^ 1})
        return info

    _patch_scandir_without_link_counts(monkeypatch)
    monkeypatch.setattr(data_root.SecureDirectory, "stat", changed)
    with pytest.raises(DataRootError) as caught:
        require_data_root(root, db="miiv", env={})
    assert caught.value.code == "data_root_disallowed"


@pytest.mark.parametrize(
    "unsafe",
    ["hardlink", "reparse", "restat_error", "restat_reparse", "restat_nonregular", "restat_zero"],
)
def test_resolver_refuses_unsafe_files_when_scandir_omits_link_counts(tmp_path, monkeypatch, unsafe):
    root = _make_synthetic_db(tmp_path / "export", "export_miiv")
    entry = root / "extra.txt"
    if unsafe == "hardlink":
        target = tmp_path / "target.txt"
        target.touch()
        os.link(target, entry)
    else:
        entry.touch()

    with monkeypatch.context() as patch:
        _patch_scandir_without_link_counts(patch, entry.name if unsafe == "reparse" else None)
        if unsafe.startswith("restat_"):
            full_stat = data_root.SecureDirectory.stat

            def restat(directory, name):
                if name != entry.name:
                    return full_stat(directory, name)
                if unsafe == "restat_error":
                    raise FileNotFoundError
                overrides = {
                    "restat_reparse": {"st_file_attributes": stat.FILE_ATTRIBUTE_REPARSE_POINT},
                    "restat_nonregular": {"st_mode": stat.S_IFIFO},
                    "restat_zero": {"st_nlink": 0},
                }
                return _stat_snapshot(full_stat(directory, name), **overrides[unsafe])

            patch.setattr(data_root.SecureDirectory, "stat", restat)
        with pytest.raises(DataRootError) as caught:
            require_data_root(root, db="miiv", env={})
    expected = "data_root_invalid" if unsafe == "restat_error" else "data_root_disallowed"
    assert caught.value.code == expected


@pytest.mark.parametrize("database", ["miiv", "eicu"])
@pytest.mark.parametrize("with_marker", [False, True])
def test_schema_must_agree_with_requested_and_manifest_database(tmp_path, database, with_marker):
    root = _make_synthetic_db(tmp_path / "release", "eicu")
    if not with_marker:
        (root / "apachepatientresult.csv").unlink()
    (root / "_manifest.json").write_text(json.dumps({"database": "miiv"}))
    with pytest.raises(DataRootError) as caught:
        resolve_data_root(root, db=database, env={})
    assert caught.value.code == "data_root_database_mismatch"
    assert discover_data_root_candidates(roots=[(root, "local")])["candidates"] == []


@pytest.mark.parametrize("filename", ["notes.csv", "unrelated.parquet", "icustays.notes.csv"])
def test_manifest_needs_a_recognizable_table_in_the_scan(tmp_path, filename):
    (tmp_path / "_manifest.json").write_text(json.dumps({"database": "miiv"}))
    (tmp_path / filename).write_text("notes\n")
    with pytest.raises(DataRootError) as caught:
        resolve_data_root(tmp_path, db="miiv", env={})
    assert caught.value.code == "data_root_database_mismatch"
    assert discover_data_root_candidates(roots=[(tmp_path, "local")])["candidates"] == []


@pytest.mark.parametrize("manifest", ['{"database":', '{"database":[]}', '{"database":""}'])
def test_corrupt_manifest_leaves_valid_schema_usable(tmp_path, manifest):
    root = _make_synthetic_db(tmp_path / "release", "mimic")
    (root / "_manifest.json").write_text(manifest)
    assert resolve_data_root(root, db="mimic", env={})["path"] == root
    rows = discover_data_root_candidates(roots=[(root, "local")])["candidates"]
    assert [row["database"] for row in rows] == ["mimic"]


def test_conflicting_canonical_manifests_refuse_an_export(tmp_path):
    _make_synthetic_db(tmp_path, "export_miiv")
    (tmp_path / "easyicu_export_manifest.json").write_text(json.dumps({"database": "eicu"}))
    with pytest.raises(DataRootError) as caught:
        resolve_data_root(tmp_path, db="miiv", env={})
    assert caught.value.code == "data_root_database_mismatch"
    assert discover_data_root_candidates(roots=[(tmp_path, "local")])["candidates"] == []
