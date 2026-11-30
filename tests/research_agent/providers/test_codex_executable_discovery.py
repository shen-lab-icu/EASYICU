"""Automatic and explicit Codex executable discovery for ChatGPT sign-in."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from easyicu.research_agent.providers import codex_app_server
from easyicu.research_agent.providers.codex_app_server import (
    CodexAppServerError,
    codex_child_path,
    find_installed_codex,
    resolve_codex_app_server_executable,
)

MINIMAL_PATH = "/usr/bin:/bin"


def _executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o700)
    return path


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """No ChatGPT app, no bundled copy, an empty account home, no login-shell answer."""
    home = tmp_path / "account"
    home.mkdir()
    monkeypatch.setenv("EASYICU_HOSTED", "1")
    monkeypatch.setattr(
        codex_app_server, "_CHATGPT_APP_CODEX", tmp_path / "no-chatgpt" / "codex"
    )
    monkeypatch.setattr(codex_app_server, "bundled_codex_executable", lambda: None)
    monkeypatch.setattr(
        codex_app_server,
        "_CHATGPT_APP_CODEX_CLI",
        tmp_path / "no-chatgpt-cli" / "codex",
    )
    monkeypatch.setattr(codex_app_server, "_account_home", lambda: home)
    monkeypatch.setattr(codex_app_server, "_login_shell_codex", lambda: None)
    return home


def test_the_bundled_codex_wins_over_chatgpt_app_and_path(
    tmp_path, monkeypatch, isolated
):
    bundled = _executable(tmp_path / "resources" / "codex" / "codex")
    chatgpt = _executable(tmp_path / "ChatGPT.app" / "codex")
    on_path = _executable(tmp_path / "path" / "codex")
    monkeypatch.setattr(codex_app_server, "bundled_codex_executable", lambda: bundled)
    monkeypatch.setattr(codex_app_server, "_CHATGPT_APP_CODEX", chatgpt)
    assert resolve_codex_app_server_executable({"PATH": str(on_path.parent)}) == str(
        bundled.resolve()
    )


def test_the_frozen_backend_finds_codex_beside_it(tmp_path, monkeypatch):
    backend = _executable(tmp_path / "resources" / "backend" / "easyicu-backend")
    monkeypatch.setattr(codex_app_server.sys, "frozen", True, raising=False)
    monkeypatch.setattr(codex_app_server.sys, "executable", str(backend))
    name = "codex.exe" if os.name == "nt" else "codex"
    assert (
        codex_app_server.bundled_codex_executable()
        == (tmp_path / "resources" / "codex" / name).resolve()
    )


def test_a_source_checkout_has_no_bundled_codex(monkeypatch):
    monkeypatch.delattr(codex_app_server.sys, "frozen", raising=False)
    assert codex_app_server.bundled_codex_executable() is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX install locations")
def test_explicit_find_checks_the_users_local_bin_codex(isolated):
    local = _executable(isolated / ".local" / "bin" / "codex")
    with pytest.raises(CodexAppServerError, match="codex_auth_executable_missing"):
        resolve_codex_app_server_executable({"PATH": str(isolated)})
    assert find_installed_codex() == local


@pytest.mark.skipif(os.name == "nt", reason="POSIX install locations")
def test_the_newest_nvm_codex_is_found_and_its_node_directory_leads_path(isolated):
    _executable(isolated / ".nvm" / "versions" / "node" / "v20.1.0" / "bin" / "codex")
    newer = _executable(
        isolated / ".nvm" / "versions" / "node" / "v22.19.0" / "bin" / "codex"
    )
    found = str(find_installed_codex())
    assert found == str(newer)
    assert codex_child_path(found, {"PATH": MINIMAL_PATH}).split(os.pathsep)[0] == str(
        newer.parent
    )


def test_explicit_find_uses_the_login_shell_when_known_locations_miss(tmp_path, monkeypatch, isolated):
    shell_codex = _executable(tmp_path / "shell-only" / "codex")
    monkeypatch.setattr(codex_app_server, "_installed_codex_candidates", lambda: [])
    monkeypatch.setattr(codex_app_server, "_login_shell_codex", lambda: shell_codex)
    assert find_installed_codex() == shell_codex


@pytest.mark.skipif(os.name == "nt", reason="POSIX login shell")
def test_the_login_shell_is_asked_with_the_users_own_profile(tmp_path, monkeypatch):
    found = _executable(tmp_path / "profile-bin" / "codex")
    shell = tmp_path / "fake-shell"
    shell.write_text(
        f'#!/bin/sh\n[ "$1" = -lc ] && echo noise && echo {found}\n', encoding="utf-8"
    )
    shell.chmod(0o700)

    class Account:
        pw_dir = str(tmp_path)
        pw_shell = str(shell)

    import pwd

    monkeypatch.setattr(pwd, "getpwuid", lambda uid: Account)
    assert codex_app_server._login_shell_codex() == found


def test_nothing_found_fails_closed_with_the_stable_code(isolated):
    with pytest.raises(CodexAppServerError, match="codex_auth_executable_missing"):
        resolve_codex_app_server_executable({"PATH": MINIMAL_PATH})


def test_a_configured_non_default_name_is_not_widened(tmp_path, isolated):
    _executable(isolated / ".local" / "bin" / "codex")
    with pytest.raises(CodexAppServerError, match="codex_auth_executable_missing"):
        resolve_codex_app_server_executable(
            {"PATH": MINIMAL_PATH}, configured="codex-beta"
        )


def test_child_path_keeps_an_existing_entry_once():
    assert (
        codex_child_path("/opt/x/codex", {"PATH": "/opt/x:/usr/bin"})
        == "/opt/x:/usr/bin"
    )
    assert codex_child_path("/opt/x/codex", {}) == "/opt/x"


def test_the_chatgpt_desktop_apps_codex_cli_is_found(tmp_path, monkeypatch, isolated):
    cli = _executable(
        tmp_path
        / "ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
    )
    monkeypatch.setattr(codex_app_server, "_CHATGPT_APP_CODEX_CLI", cli)
    assert find_installed_codex() == cli
