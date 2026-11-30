"""First-run completion uses the per-home Settings store."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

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
