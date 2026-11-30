"""A missing Codex says what to do, not only a code (S3057)."""

from easyicu.webserver import codex_account_sessions


def test_a_missing_codex_carries_a_bilingual_way_on():
    detail = codex_account_sessions.error_detail("codex_auth_executable_missing")
    assert detail["error"] == "codex_auth_executable_missing"
    reason = detail["reason"]
    assert "重新安装" in reason and "API key" in reason and "Reinstall" in reason


def test_an_unlisted_code_keeps_only_the_code():
    assert codex_account_sessions.error_detail("codex_auth_login_required") == {
        "error": "codex_auth_login_required"
    }


def test_the_login_route_returns_the_reason(monkeypatch):
    from fastapi import HTTPException
    import pytest
    from easyicu.webserver.routes import agent

    def missing(request, response):
        raise codex_account_sessions.CodexAccountSessionError(
            "codex_auth_executable_missing"
        )

    monkeypatch.setattr(codex_account_sessions, "start_login", missing)
    with pytest.raises(HTTPException) as caught:
        agent.post_agent_run_codex_auth_login(None, None)
    assert caught.value.status_code == 400
    assert caught.value.detail["error"] == "codex_auth_executable_missing"
    assert "Reinstall" in caught.value.detail["reason"]
