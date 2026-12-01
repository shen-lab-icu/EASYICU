"""Synthetic X19 tests through the picker and App Server resolution."""
import json
import os
import sys
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from easyicu.research_agent.providers import codex_app_server as codex
from easyicu.research_agent.providers.subprocess_env import CODEX_APP_SERVER_EXECUTABLE_ENV
from easyicu.webserver import codex_account_sessions, settings
from easyicu.webserver.app import app
from easyicu.webserver.routes import system

SAVE = "/api/settings/codex-path"
TEST = SAVE + "/validate"
POSIX = pytest.mark.skipif(os.name == "nt", reason="Uses synthetic POSIX launchers")


def executable(path, script='echo "codex-cli 0.42.0"'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + script + "\n", encoding="utf-8")
    path.chmod(0o700)
    return path


@pytest.fixture
def picker(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "_CONFIG_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(system, "_last_codex_test", None)
    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    monkeypatch.setattr(codex, "_CHATGPT_APP_CODEX", tmp_path / "no-app")
    monkeypatch.setattr(codex, "_CHATGPT_APP_CODEX_CLI", tmp_path / "no-cli")
    return TestClient(app)


def select(client, route, path):
    return client.post(route, json={"path": str(path)})


def rejected(response, code):
    assert response.status_code == 400
    assert response.json() == {"detail": {"code": code, "version": None}}


def test_malformed_picker_bodies(picker):
    for route in (TEST, SAVE):
        for body in (b'"/synthetic/canary"', b'{"path":"/synthetic/canary"', b'',
                     b'{"path":null}', b'{}', b'[["path","/synthetic/canary"]]',
                     b'{"path":"","path":"/synthetic/canary"}', b'{"path":"x","extra":1}'):
            rejected(picker.post(route, content=body), "invalid_request")


@POSIX
def test_only_test_runs_and_save_reuses_one_shot_result(picker, tmp_path, monkeypatch):
    marker = tmp_path / "ran"
    monkeypatch.setenv("OPENAI_API_KEY", "SYNTHETIC_X19_CANARY")
    path = executable(tmp_path / "My Tools" / "codex", f'''
test ! -e "{marker}" || exit 2
test -z "$OPENAI_API_KEY" || exit 3
: > "{marker}"
echo "codex-cli 1.2.3 HOME=$HOME PATH=$PATH"
''')
    patch = {"codex_executable_path": str(path), "extraction_memory_budget_confirmed_mb": 42}
    assert picker.post("/api/settings", json=patch).status_code == 400
    assert not marker.exists()
    rejected(select(picker, SAVE, path), "test_required")
    assert not marker.exists()
    expected = {"code": "ok", "version": "1.2.3"}
    assert select(picker, TEST, f' "{path}" ').json() == expected
    assert marker.exists()
    assert settings.load_settings()["codex_executable_path"] is None
    rejected(select(picker, SAVE, executable(tmp_path / "elsewhere")), "test_required")
    assert select(picker, SAVE, f"'{path}'").json() == expected
    assert settings.load_settings()["codex_executable_path"] == str(path)
    rejected(select(picker, TEST, path), "no_version")
    rejected(select(picker, SAVE, path), "test_required")


@POSIX
def test_cheap_path_and_strict_version(picker, tmp_path):
    good = executable(tmp_path / "codex")
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    no_exec = executable(tmp_path / "noexec")
    no_exec.chmod(0o600)
    broken = tmp_path / "broken-link"
    broken.symlink_to(tmp_path / "missing")
    for path in (
        "", " ", '""', "codex", "./codex", f"{good}\0", broken, tmp_path / "missing",
        "~easyicu-synthetic-no-such-account/bin/codex",
    ):
        rejected(select(picker, TEST, path), "not_found")
    for path in (fifo, no_exec, tmp_path):
        rejected(select(picker, TEST, path), "not_executable")
    for output in ("other-tool 1.2.3", "banner\ncodex-cli 1.2.3", "codex 1.2.3-arbitrary"):
        rejected(select(picker, TEST, executable(good, f'printf "%s\\n" "{output}"')), "no_version")


def test_windows_batch_paths_refused(picker, tmp_path, monkeypatch):
    monkeypatch.setattr(codex, "os", SimpleNamespace(name="nt", access=os.access, X_OK=os.X_OK))
    native = executable(tmp_path / "codex.exe")
    assert codex.selected_codex_path(str(native)) == native
    for suffix in (".cmd", ".bat", ".com"):
        path = executable(tmp_path / f"codex{suffix}", "exit 1")
        rejected(select(picker, TEST, path), "not_executable")
        rejected(select(picker, SAVE, path), "not_executable")


@POSIX
def test_version_budget_combines_streams(picker, tmp_path):
    path = executable(tmp_path / "codex", f'''exec "{sys.executable}" - <<'EOF'
import os
os.write(1, b"codex-cli 1.2.3\\n" + b"x" * 2000)
os.write(2, b"x" * 2100)
while True:
    os.write(2, b"x" * 4096)
EOF''')
    rejected(select(picker, TEST, path), "no_version")


@POSIX
@pytest.mark.parametrize("tail", ["wait", "exit 0"], ids=["waiting", "exited"])
def test_timeout_kills_and_reaps_launcher_group(tmp_path, tail):
    ready = tmp_path / "child-ready"
    escaped = tmp_path / "child-finished"
    path = executable(tmp_path / "codex", f'''
(sleep 1; : > "{escaped}") &
: > "{ready}"
{tail}
''')
    with pytest.raises(codex.CodexAppServerError, match="^timeout$"):
        codex.probe_codex_version(path, timeout=0.25)
    assert ready.exists()
    time.sleep(1)
    assert not escaped.exists()


@POSIX
def test_saved_recovery_and_resolution_order(picker, tmp_path, monkeypatch):
    user = executable(tmp_path / "chosen path" / "codex")
    override = executable(tmp_path / "override" / "codex")
    bundled = executable(tmp_path / "bundled" / "codex")
    on_path = executable(tmp_path / "path" / "codex")
    monkeypatch.setattr(codex, "bundled_codex_executable", lambda: None)
    env = {"PATH": str(on_path.parent)}
    for raw in ("relative/codex", str(tmp_path / "absent"), 12, False, []):
        settings._CONFIG_PATH.write_text(json.dumps({"codex_executable_path": raw}))
        with pytest.raises(codex.CodexAppServerError, match="codex_auth_executable_setting_invalid"):
            codex.resolve_codex_app_server_executable(env)
        assert codex.resolve_codex_app_server_executable({CODEX_APP_SERVER_EXECUTABLE_ENV: str(override)}) == str(override)
    settings._CONFIG_PATH.write_text(json.dumps({"codex_executable_path": str(user)}) + "trailing")
    assert codex.resolve_codex_app_server_executable(env) == str(user)
    assert picker.get(SAVE).json() == {"path": str(user), "source": "setting"}
    monkeypatch.setattr(codex, "bundled_codex_executable", lambda: bundled)
    assert codex.resolve_codex_app_server_executable(env) == str(bundled)
    assert picker.get(SAVE).json() == {"path": str(user), "source": "default"}
    monkeypatch.setenv(CODEX_APP_SERVER_EXECUTABLE_ENV, str(override))
    assert picker.get(SAVE).json() == {"path": str(user), "source": "environment"}
    with monkeypatch.context() as hosted:
        hosted.setenv("EASYICU_HOSTED", "1")
        assert codex.resolve_codex_app_server_executable(env) == str(bundled)
        assert codex.resolve_codex_app_server_executable({CODEX_APP_SERVER_EXECUTABLE_ENV: str(override)}) == str(override)
        for route in (TEST, SAVE):
            assert select(picker, route, user).json()["detail"]["error"] == "unavailable_when_hosted"
        assert "codex_executable_path" not in picker.get("/api/settings").json()
        assert picker.get(SAVE).status_code == 403
    shutdowns = []
    monkeypatch.setattr(codex_account_sessions, "shutdown_all", lambda: shutdowns.append(True))
    assert picker.post("/api/settings/reset").status_code == 200
    assert shutdowns == [True]
    assert settings.load_settings()["codex_executable_path"] is None
    assert codex.resolve_codex_app_server_executable(env) == str(bundled)
    monkeypatch.setattr(codex, "bundled_codex_executable", lambda: None)
    assert codex.resolve_codex_app_server_executable(env) == str(on_path)


@POSIX
def test_settings_keeps_unavailable_codex_path_visible(picker, tmp_path, monkeypatch):
    monkeypatch.delenv(CODEX_APP_SERVER_EXECUTABLE_ENV, raising=False)
    path = executable(tmp_path / "codex")
    assert select(picker, TEST, path).status_code == select(picker, SAVE, path).status_code == 200
    path.chmod(0o600)
    assert picker.get(SAVE).json() == {"path": str(path), "source": "unavailable"}
    path.unlink()
    assert picker.get(SAVE).json() == {"path": str(path), "source": "unavailable"}


@POSIX
def test_clear_removes_only_the_saved_codex_path_and_its_test(picker, tmp_path, monkeypatch):
    path = executable(tmp_path / "chosen" / "codex")
    monkeypatch.setenv(CODEX_APP_SERVER_EXECUTABLE_ENV, str(executable(tmp_path / "override" / "codex")))
    rejected(picker.post(TEST, json={"clear": True}), "invalid_request")
    assert select(picker, TEST, path).status_code == select(picker, SAVE, path).status_code == 200
    before = settings.update_settings({"density": "compact"})
    for body in (b"", b'{"clear":null}', b'{"clear":false}', b'{"clear":1}', b'{"clear":true', b'{"clear":true,"clear":true}', b'{"clear":true,"path":""}'):
        rejected(picker.post(SAVE, content=body), "invalid_request")
    with monkeypatch.context() as hosted:
        hosted.setenv("EASYICU_HOSTED", "1")
        assert picker.post(SAVE, json={"clear": True}).json()["detail"]["error"] == "unavailable_when_hosted"
    assert settings.load_settings() == before
    assert picker.post(SAVE, json={"clear": True}).json() == {"code": "ok", "version": None}
    assert settings.load_settings() == {**before, "codex_executable_path": None}
    assert picker.get(SAVE).json() == {"path": None, "source": "environment"}
    rejected(select(picker, SAVE, path), "test_required")


@pytest.fixture
def login_shell_install(picker, tmp_path, monkeypatch):
    import pwd

    marker = tmp_path / "login-shell-ran"
    path = executable(tmp_path / "Installed Tools" / "codex")
    shell = executable(tmp_path / "login-shell", f'''
: > "{marker}"
test "$1" = -lc && test "$2" = 'command -v codex' || exit 2
test "$HOME" = "{tmp_path}" && test -z "$X92_SYNTHETIC_ENV" || exit 3
printf '%s\\n' 'startup banner' "{path}"
''')
    account = SimpleNamespace(pw_dir=str(tmp_path), pw_shell=str(shell))
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: account)
    monkeypatch.setenv("X92_SYNTHETIC_ENV", "ambient")
    monkeypatch.setattr(codex, "bundled_codex_executable", lambda: None)
    monkeypatch.setattr(codex, "_installed_codex_candidates", lambda: [])
    return path, marker, {"PATH": str(tmp_path / "empty-path")}, account


@POSIX
def test_automatic_discovery_leaves_login_shell_untouched(login_shell_install):
    _, marker, env, _ = login_shell_install
    with pytest.raises(codex.CodexAppServerError, match="^codex_auth_executable_missing$"):
        codex.resolve_codex_app_server_executable(env)
    assert not marker.exists()


@POSIX
def test_explicit_find_tests_and_returns_path_for_save(picker, login_shell_install, monkeypatch):
    path, marker, env, account = login_shell_install
    action = {"find_installed": True}
    rejected(select(picker, SAVE, path), "test_required")
    rejected(picker.post(SAVE, json=action), "invalid_request")
    for body in (
        b'{"find_installed":false}', b'{"find_installed":1}', b'{"find_installed":"true"}',
        b'{"find_installed":null}', b'{"find_installed":true',
        b'{"find_installed":true,"find_installed":true}',
        b'{"find_installed":true,"path":""}', b'[["find_installed",true]]',
    ):
        rejected(picker.post(TEST, content=body), "invalid_request")
    with monkeypatch.context() as hosted:
        hosted.setenv("EASYICU_HOSTED", "1")
        assert picker.post(TEST, json=action).status_code == 403
    with monkeypatch.context() as relative:
        relative.setattr(account, "pw_shell", "login-shell")
        rejected(picker.post(TEST, json=action), "not_found")
    assert not marker.exists()

    result = picker.post(TEST, json=action)
    assert result.status_code == 200
    expected = {"code": "ok", "version": "0.42.0"}
    assert result.json() == {**expected, "path": str(path)}
    assert marker.exists()
    assert picker.get("/api/settings").json()["codex_executable_path"] is None
    with pytest.raises(codex.CodexAppServerError, match="^codex_auth_executable_missing$"):
        codex.resolve_codex_app_server_executable(env)
    marker.unlink()
    assert select(picker, SAVE, result.json()["path"]).json() == expected
    assert not marker.exists()
    assert codex.resolve_codex_app_server_executable(env) == str(path)


@POSIX
def test_symlink_launcher_keeps_sibling_node(picker, tmp_path, monkeypatch):
    target = executable(tmp_path / "package" / "cli.js")
    target.write_text("#!/usr/bin/env node\n")
    launcher = tmp_path / "bin" / "codex"
    executable(launcher.with_name("node"))
    launcher.symlink_to(target)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    assert select(picker, TEST, launcher).json() == {"code": "ok", "version": "0.42.0"}
    assert select(picker, SAVE, launcher).status_code == 200
    found = codex.resolve_codex_app_server_executable({})
    assert codex.codex_child_path(found, {}) == str(launcher.parent)
    launcher.unlink()
    launcher.symlink_to(executable(tmp_path / "other"))
    rejected(select(picker, SAVE, launcher), "test_required")


@POSIX
@pytest.mark.xfail(strict=True, reason="Saved aliases still resolve again after server restart")
def test_repointed_saved_launcher_requires_new_test(picker, tmp_path):
    launcher = tmp_path / "codex"
    launcher.symlink_to(executable(tmp_path / "tested"))
    assert select(picker, TEST, launcher).status_code == 200
    assert select(picker, SAVE, launcher).status_code == 200
    launcher.unlink()
    launcher.symlink_to(executable(tmp_path / "untested"))
    with pytest.raises(codex.CodexAppServerError, match="codex_auth_executable_setting_invalid"):
        codex.resolve_codex_app_server_executable({})
