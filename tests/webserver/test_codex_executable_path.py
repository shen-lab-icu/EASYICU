"""Contract tests for X19 user-chosen Codex executable path and validation API."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from easyicu.research_agent.providers import codex_app_server
from easyicu.research_agent.providers.codex_app_server import (
    CodexAppServerError,
    _probe_exec_path,
    normalize_codex_path,
    resolve_codex_app_server_executable,
    validate_codex_executable,
)
from easyicu.research_agent.providers.subprocess_env import CODEX_APP_SERVER_EXECUTABLE_ENV
from easyicu.webserver import codex_account_sessions, settings as settings_store
from easyicu.webserver.app import app


def _make_bin(path: Path, body: str = 'echo "codex-cli 0.42.0"\n', mode: int = 0o700) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(mode)
    return path


@pytest.fixture()
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg_dir = tmp_path / "cfg"
    monkeypatch.setattr(settings_store, "_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(settings_store, "_CONFIG_PATH", cfg_dir / "webserver_settings.json")
    monkeypatch.setattr(codex_app_server, "_CHATGPT_APP_CODEX", tmp_path / "no-app" / "codex")
    monkeypatch.setattr(codex_app_server, "_CHATGPT_APP_CODEX_CLI", tmp_path / "no-cli" / "codex")
    monkeypatch.setattr(codex_app_server, "bundled_codex_executable", lambda: None)
    monkeypatch.setattr(codex_app_server, "_account_home", lambda: tmp_path / "empty-home")
    monkeypatch.setattr(codex_app_server, "_login_shell_codex", lambda: None)
    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    return tmp_path


@pytest.mark.skipif(os.name == "nt", reason="POSIX fake executables")
def test_resolution_order_env_then_setting_then_bundled_then_path(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_bin = _make_bin(isolated / "env" / "codex")
    user_bin = _make_bin(isolated / "user" / "codex")
    bundled_bin = _make_bin(isolated / "bundled" / "codex")
    path_bin = _make_bin(isolated / "path" / "codex")
    monkeypatch.setattr(codex_app_server, "bundled_codex_executable", lambda: bundled_bin)
    settings_store.update_settings({"codex_executable_path": str(user_bin)})

    # 1. Env override wins over user setting, bundled, PATH.
    assert resolve_codex_app_server_executable(
        {CODEX_APP_SERVER_EXECUTABLE_ENV: f'"{env_bin}"', "PATH": str(path_bin.parent)}
    ) == str(env_bin.resolve())
    # 2. User setting wins over bundled and PATH when env override absent.
    assert resolve_codex_app_server_executable({"PATH": str(path_bin.parent)}) == str(
        user_bin.resolve()
    )
    # 3. Empty setting restores byte-identical default: bundled wins over PATH.
    settings_store.update_settings({"codex_executable_path": None})
    assert resolve_codex_app_server_executable({"PATH": str(path_bin.parent)}) == str(
        bundled_bin.resolve()
    )
    # 4. Without bundled, PATH wins.
    monkeypatch.setattr(codex_app_server, "bundled_codex_executable", lambda: None)
    assert resolve_codex_app_server_executable({"PATH": str(path_bin.parent)}) == str(
        path_bin.resolve()
    )
    # 5. Works from EASYICU_HOME/webserver_settings.json even when settings module is unloaded.
    home_cfg = isolated / "home2" / ".easyicu" / "webserver_settings.json"
    home_cfg.parent.mkdir(parents=True)
    home_cfg.write_text(json.dumps({"codex_executable_path": str(user_bin)}), encoding="utf-8")
    monkeypatch.setenv("EASYICU_HOME", str(isolated / "home2"))
    monkeypatch.delitem(sys.modules, "easyicu.webserver.settings", raising=False)
    assert resolve_codex_app_server_executable({"PATH": str(path_bin.parent)}) == str(user_bin.resolve())


@pytest.mark.skipif(os.name == "nt", reason="POSIX fake executables")
def test_broken_saved_setting_fails_closed(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    user_bin = _make_bin(isolated / "gone" / "codex")
    bundled_bin = _make_bin(isolated / "bundled" / "codex")
    monkeypatch.setattr(codex_app_server, "bundled_codex_executable", lambda: bundled_bin)
    settings_store.update_settings({"codex_executable_path": str(user_bin)})
    user_bin.unlink()
    with pytest.raises(CodexAppServerError, match="codex_auth_executable_setting_invalid"):
        resolve_codex_app_server_executable({"PATH": str(bundled_bin.parent)})


@pytest.mark.skipif(os.name == "nt", reason="POSIX fake executables")
def test_validation_codes_including_timeout_and_fifo(isolated: Path) -> None:
    good = _make_bin(isolated / "My Tools" / "codex.exe", 'echo "codex-cli 0.42.0"\n')
    no_exec = _make_bin(isolated / "noexec" / "codex", mode=0o600)
    bad_exit = _make_bin(isolated / "fail" / "codex", "exit 2\n")
    no_ver = _make_bin(isolated / "nover" / "codex", 'echo "PATH=/opt/v1.2.3/bin"\n')
    slow = _make_bin(isolated / "slow" / "codex", "exec sleep 5\n")
    broken_link = isolated / "broken-link"
    broken_link.symlink_to(isolated / "does-not-exist")
    fifo = isolated / "named.fifo"
    os.mkfifo(fifo)

    assert validate_codex_executable(f'  "{good}"  ') == {"code": "ok", "version": "codex-cli 0.42.0"}
    assert validate_codex_executable(f"'{good}'") == {"code": "ok", "version": "codex-cli 0.42.0"}
    for bad in (None, "", "  ", '""', 123, True, "codex", "./codex", f"{good}\x00", str(broken_link), str(isolated / "missing")):
        assert validate_codex_executable(bad) == {"code": "not_found", "version": None}
    for non_exec in (str(no_exec), str(isolated), str(fifo)):
        assert validate_codex_executable(non_exec) == {"code": "not_executable", "version": None}
    assert validate_codex_executable(str(bad_exit)) == {"code": "no_version", "version": None}
    assert validate_codex_executable(str(no_ver)) == {"code": "no_version", "version": None}
    assert validate_codex_executable(str(slow), timeout=0.2) == {"code": "timeout", "version": None}


def test_macos_and_windows_path_rules(isolated: Path) -> None:
    win_quoted = '  "C:\\Program Files\\OpenAI Codex\\codex.exe"  '
    assert normalize_codex_path(win_quoted, is_windows=True) == "C:\\Program Files\\OpenAI Codex\\codex.exe"
    with pytest.raises(ValueError):
        normalize_codex_path("C:relative\\codex.exe", is_windows=True)
    assert normalize_codex_path('"/Applications/My App/codex"', is_windows=False) == "/Applications/My App/codex"
    exe = _make_bin(isolated / "win bin" / "codex.exe")
    txt = _make_bin(isolated / "win bin" / "codex.txt")
    assert _probe_exec_path(exe, win=True) == (exe.resolve(), "ok")
    assert _probe_exec_path(exe.with_suffix(""), win=True) == (exe.resolve(), "ok")
    assert _probe_exec_path(txt, win=True) == (None, "not_executable")


@pytest.mark.skipif(os.name == "nt", reason="POSIX fake executables")
def test_api_validate_set_clear_hosted_and_no_leakage(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = "CANARY_SECRET_9911"
    monkeypatch.setenv("OPENAI_API_KEY", sentinel)
    monkeypatch.setenv(CODEX_APP_SERVER_EXECUTABLE_ENV, str(isolated / "env-canary" / "codex"))
    leaky = _make_bin(
        isolated / "secret dir" / "codex",
        f'echo "codex-cli 1.2.3 ({isolated}) HOME=$HOME KEY=$OPENAI_API_KEY"\n',
    )
    shutdowns: list[int] = []
    monkeypatch.setattr(codex_account_sessions, "shutdown_all", lambda: shutdowns.append(1))
    client = TestClient(app)

    val_resp = client.post("/api/settings/codex-path/validate", json={"path": f'"{leaky}"'})
    assert val_resp.status_code == 200
    assert val_resp.json() == {"code": "ok", "version": "codex-cli 1.2.3"}
    assert settings_store.load_settings()["codex_executable_path"] is None

    bad_resp = client.post("/api/settings/codex-path", json={"path": str(isolated / "missing")})
    assert bad_resp.status_code == 400
    assert bad_resp.json()["detail"] == {"code": "not_found", "version": None}
    assert client.post("/api/settings", json={"codex_executable_path": str(isolated / "missing")}).status_code == 400

    set_resp = client.post("/api/settings/codex-path", json={"path": f'"{leaky}"'})
    assert set_resp.status_code == 200
    assert set_resp.json() == {"code": "ok", "version": "codex-cli 1.2.3"}
    assert settings_store.load_settings()["codex_executable_path"] == str(leaky)
    assert len(shutdowns) == 1

    clr_resp = client.post("/api/settings/codex-path/clear")
    assert clr_resp.status_code == 200 and clr_resp.json() == {"code": "ok", "version": None}
    assert settings_store.load_settings()["codex_executable_path"] is None
    assert client.delete("/api/settings/codex-path").status_code == 200

    for text in (val_resp.text, bad_resp.text, set_resp.text, clr_resp.text):
        for forbidden in (str(isolated), str(leaky), "env-canary", sentinel, "OPENAI_API_KEY", "HOME=", "PATH="):
            assert forbidden not in text

    monkeypatch.setenv("EASYICU_HOSTED", "1")
    for ep in ("/api/settings/codex-path/validate", "/api/settings/codex-path", "/api/settings/codex-path/clear"):
        r = client.post(ep, json={"path": str(leaky)})
        assert r.status_code == 403 and r.json()["detail"]["error"] == "unavailable_when_hosted"
    assert "codex_executable_path" not in client.get("/api/settings").json()
    assert json.loads(settings_store._CONFIG_PATH.read_text("utf-8"))["codex_executable_path"] is None
