import pytest

from easyicu.pi_engine.config import EngineConfig
from easyicu.pi_engine.contracts import ToolContext
from easyicu.pi_engine.guard import guard_output, log_guard, safe_text

FAKE_GITHUB = "ghp_" + "fake" * 5

@pytest.fixture
def ctx(tmp_path):
    return ToolContext("s", "r", tmp_path, {}, EngineConfig(), tmp_path / "guard.jsonl")


@pytest.mark.parametrize("text", [
    "-----BEGIN PRIVATE KEY-----\nFAKE\n-----END PRIVATE KEY-----", "See https://fake:fake@example.invalid/",
    "Authorization: Bearer fakefake", "Cookie: fake=fake", "dsn=fake", "clientSecret=x",
    "sk-" + "fake" * 4, FAKE_GITHUB, "AKIA" + "FAKE" * 4, ".".join(("eyJfakefake", "fakefake", "fakefake")),
], ids="pem url authorization cookie dsn inline openai github aws jwt".split())
def test_blocks_secret_text(ctx, text):
    result, decision = guard_output({"status": "ok", "data": {"label": text}}, ctx)
    assert (decision, result.get("error_code"), safe_text(text)) == ("blocked", "secret_blocked", False)


def test_blocks_secret_metadata(ctx):
    for data in ({"id": FAKE_GITHUB}, {"dbPassword": True}, {"columns": ["refresh_token"], "rows": []}):
        assert guard_output({"status": "ok", "data": data}, ctx)[1] == "blocked"
    assert guard_output({"status": "ok", "files": ["results/" + FAKE_GITHUB + ".json"]}, ctx)[1] == "blocked"
    output, decision = guard_output({"status": "error", "error_code": FAKE_GITHUB, "summary": f"password={FAKE_GITHUB}"}, ctx)
    assert decision == "redacted" and output["summary"] == "Tool execution failed." and "error_code" not in output
    log_guard(ctx, "test", "blocked", ["secret_blocked", FAKE_GITHUB])
    record = ctx.guard_log.read_text()
    assert "secret_blocked" in record and FAKE_GITHUB not in record


def test_keeps_benign_payload(ctx):
    data = {"key": "PEEP", "citation_key": "Demo", "mean": 8.1, "adjusted": True, "median": None}
    payload = {"status": "ok", "summary": "Adjusted respiratory model", "data": data, "files": ["results/model.json"]}
    assert guard_output(payload, ctx) == (payload, "passed")
