"""First-run completion uses the per-home Settings store."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from easyicu.webserver import settings
from easyicu.webserver.app import app


def test_first_run_completion_is_scoped_to_the_home_and_survives_restart(tmp_path, monkeypatch):
    home = tmp_path / "onboarding-home"
    monkeypatch.setattr(settings, "_CONFIG_DIR", home / ".easyicu")
    monkeypatch.setattr(settings, "_CONFIG_PATH", home / ".easyicu" / "webserver_settings.json")
    client = TestClient(app)
    assert client.get("/api/settings").json()["first_run_completed"] is False
    refused = client.post("/api/settings", json={"first_run_completed": []})
    assert refused.status_code == 400
    assert client.get("/api/settings").json()["first_run_completed"] is False
    saved = client.post("/api/settings", json={"first_run_completed": True})
    assert saved.status_code == 200
    assert saved.json()["first_run_completed"] is True

    script = "from easyicu.webserver.settings import load_settings; print(load_settings()['first_run_completed'])"
    for root, expected in ((home, "True"), (tmp_path / "another-home", "False")):
        run = subprocess.run(
            [sys.executable, "-c", script], env={**os.environ, "EASYICU_HOME": str(root)},
            capture_output=True, text=True, check=True,
        )
        assert run.stdout.strip() == expected


def test_new_setup_strings_have_english_and_chinese_values():
    assets = Path(settings.__file__).parent / "static" / "js"
    source = (assets / "i18n.js").read_text()
    block = source.split("const firstRun = {", 1)[1].split("};", 1)[0]
    translations = {}
    for key, english, chinese in re.findall(r"(\w+): \['([^']+)', '([^']+)'\]", block):
        assert english.strip() and re.search(r"[\u3400-\u9fff]", chinese)
        translations[key] = (english, chinese)
    assert len(translations) == block.count(": [")
    assert {"model", "data", "examples", "status", "modelError", "dataError", "dataReady"} <= translations.keys()
    assert not re.search(r"unsupported|discouraged|不支持|不推荐", block, re.IGNORECASE)
    wizard = (assets / "screens-guided-pi-first-run.js").read_text()
    settings_ui = (assets / "screens-settings.js").read_text()
    used = re.findall(r"\bt\('([a-zA-Z]+)'\)", wizard) + re.findall(r"\btext\('([a-zA-Z]+)'\)", settings_ui)
    assert set(used) <= translations.keys()


def test_setup_scan_uses_only_listed_folder_signatures(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    demo = tmp_path / "Documents" / "mimic-iv-demo"
    for relative in ("icu/icustays.csv.gz", "hosp/patients.csv", "hosp/admissions.parquet"):
        table = demo / relative
        table.parent.mkdir(parents=True, exist_ok=True)
        table.touch()  # The suggestion uses names and never opens table contents.
    (tmp_path / "Downloads" / "mimic-iv-empty").mkdir(parents=True)
    (tmp_path / "another" / "eicu").mkdir(parents=True)
    for name in ("patient.csv", "apachepatientresult.csv"):
        (tmp_path / "another" / "eicu" / name).touch()
    (tmp_path / "duplicate").symlink_to(demo, target_is_directory=True)
    (tmp_path / "Data").symlink_to(tmp_path / "another", target_is_directory=True)
    response = TestClient(app).post("/api/data/setup-candidates", json={})
    assert response.status_code == 200
    assert response.json() == {"candidates": [{"path": str(demo), "db": "MIMIC-IV"}]}
    monkeypatch.setenv("EASYICU_HOSTED", "1")
    assert TestClient(app).post("/api/data/setup-candidates", json={}).status_code == 403


@pytest.mark.parametrize("deny", ["root", "child"])
def test_setup_scan_skips_unreadable_locations(tmp_path, monkeypatch, deny):
    monkeypatch.setenv("HOME", str(tmp_path))
    locked = tmp_path / ("Data" if deny == "root" else "PrivateLocked")
    locked.mkdir()
    demo = tmp_path / "Documents" / "mimic-iv-demo"
    demo.mkdir(parents=True)
    for name in ("icustays.csv.gz", "patients.csv", "admissions.parquet"):
        (demo / name).touch()
    glob, is_symlink = Path.glob, Path.is_symlink

    def guarded_glob(path, pattern):
        if deny == "root" and path == locked:
            raise PermissionError
        return glob(path, pattern)

    def guarded_is_symlink(path):
        if deny == "child" and path == locked / "icu":
            raise PermissionError
        return is_symlink(path)

    monkeypatch.setattr(Path, "glob", guarded_glob)
    monkeypatch.setattr(Path, "is_symlink", guarded_is_symlink)
    response = TestClient(app).post("/api/data/setup-candidates")
    assert response.status_code == 200
    assert response.json() == {"candidates": [{"path": str(demo), "db": "MIMIC-IV"}]}


def test_inference_preference_and_setup_completion_are_independent(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "_CONFIG_PATH", tmp_path / "setup.json")
    client = TestClient(app)
    assert client.get("/api/settings").json()["inference_location"] == "online"
    for malformed in (None, "", [], "on_device"):
        assert client.post("/api/settings", json={"inference_location": malformed}).status_code == 400
    saved = client.post("/api/settings", json={"inference_location": "local", "first_run_completed": True}).json()
    assert saved["inference_location"] == "local"
    assert saved["ai_enabled"] is False
    assert settings.load_settings()["inference_location"] == "local"
    assert client.post("/api/settings/reset").json()["first_run_completed"] is True
    assert client.post("/api/settings", json={"first_run_completed": False}).json()["first_run_completed"] is False
