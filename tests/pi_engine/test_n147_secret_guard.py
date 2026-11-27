import pytest

from easyicu.pi_engine.config import EngineConfig
from easyicu.pi_engine.contracts import ToolContext
from easyicu.pi_engine.guard import guard_output, log_guard, safe_text

FAKE_GITHUB = "ghp_" + "fake" * 5


@pytest.fixture
def ctx(tmp_path):
    return ToolContext("s", "r", tmp_path, {}, EngineConfig(), tmp_path / "guard.jsonl")


@pytest.mark.parametrize(
    "text",
    [
        "-----BEGIN PRIVATE KEY-----\nFAKE\n-----END PRIVATE KEY-----",
        "See https://fake:fake@example.invalid/",
        "Authorization: Bearer fakefake",
        "Cookie: fake=fake",
        "dsn=fake",
        "clientSecret=x",
        "sk-" + "fake" * 4,
        FAKE_GITHUB,
        "AKIA" + "FAKE" * 4,
        ".".join(("eyJfakefake", "fakefake", "fakefake")),
    ],
    ids="pem url authorization cookie dsn inline openai github aws jwt".split(),
)
def test_blocks_secret_text(ctx, text):
    result, decision = guard_output({"status": "ok", "data": {"label": text}}, ctx)
    assert (decision, result.get("error_code"), safe_text(text)) == (
        "blocked",
        "secret_blocked",
        False,
    )


def test_blocks_secret_metadata(ctx):
    for data in (
        {"id": FAKE_GITHUB},
        {"dbPassword": True},
        {"columns": ["refresh_token"], "rows": []},
    ):
        assert guard_output({"status": "ok", "data": data}, ctx)[1] == "blocked"
    assert (
        guard_output(
            {"status": "ok", "files": ["results/" + FAKE_GITHUB + ".json"]}, ctx
        )[1]
        == "blocked"
    )
    output, decision = guard_output(
        {
            "status": "error",
            "error_code": FAKE_GITHUB,
            "summary": f"password={FAKE_GITHUB}",
        },
        ctx,
    )
    assert (
        decision == "redacted"
        and output["summary"] == "Tool execution failed."
        and "error_code" not in output
    )
    log_guard(ctx, "test", "blocked", ["secret_blocked", FAKE_GITHUB])
    record = ctx.guard_log.read_text()
    assert "secret_blocked" in record and FAKE_GITHUB not in record


def test_keeps_benign_payload(ctx):
    data = {
        "key": "PEEP",
        "citation_key": "Demo",
        "mean": 8.1,
        "adjusted": True,
        "median": None,
    }
    payload = {
        "status": "ok",
        "summary": "Adjusted respiratory model",
        "data": data,
        "files": ["results/model.json"],
    }
    assert guard_output(payload, ctx) == (payload, "passed")


@pytest.mark.parametrize(
    ("data", "files"),
    [
        pytest.param(
            {}, ["results/cohort_flow_AKIAFAKEFAKEFAKEFAKE.json"], id="provider-file"
        ),
        pytest.param({"id": "m1_AKIAFAKEFAKEFAKEFAKE"}, [], id="provider-artifact"),
        pytest.param({"id": "AKIAFAKEFAKEFAKEFAKE"}, [], id="bare-provider-artifact"),
        pytest.param(
            {
                "estimates": [
                    {"id": "m1_ghp_fakefakefakefakefake", "model_id": "m1", "n": 20}
                ],
                "tables": [],
            },
            [],
            id="provider-estimate",
        ),
        pytest.param(
            {}, ["results/run_sk-fakefakefakefakefake.json"], id="provider-sk"
        ),
        pytest.param(
            {}, ["results/run_ghp_fakefakefakefakefake.json"], id="provider-github"
        ),
        pytest.param({}, ["results/my.api_key.json"], id="dotted-file"),
        pytest.param(
            {
                "estimates": [],
                "tables": [
                    {
                        "id": "my.api_key",
                        "title": "Summary",
                        "columns": ["group"],
                        "rows": [],
                    }
                ],
            },
            [],
            id="dotted-table",
        ),
    ],
)
def test_review_rejects_unsafe_metadata(ctx, data, files):
    _, decision = guard_output({"status": "ok", "data": data, "files": files}, ctx)
    assert decision == "blocked"


@pytest.mark.parametrize(
    ("message", "decision"),
    [
        pytest.param(
            "First dialysis session: lactate fell", "passed", id="session-prose"
        ),
        pytest.param(
            "Prior authorization: required for transfer",
            "passed",
            id="authorization-prose",
        ),
        pytest.param("Dialysis session: completed", "passed", id="single-word-prose"),
        pytest.param("Patient received basic monitoring", "passed", id="basic-prose"),
        pytest.param("session: mock_cookie", "blocked", id="colon-assignment"),
        pytest.param("authorization=mock", "blocked", id="equals-assignment"),
        pytest.param(
            "Authorization: Basic demovalue", "blocked", id="authorization-header"
        ),
        pytest.param(
            "Auth failed: Bearer tok_demo_1234", "blocked", id="embedded-bearer"
        ),
        pytest.param("Sent Basic dXNlcjpwYXNz", "blocked", id="embedded-basic"),
        pytest.param(
            "client_secret: super-secret-1234", "blocked", id="dashed-compound-secret"
        ),
        pytest.param(
            "refresh_token: rt-abcde-12345", "blocked", id="dashed-refresh-token"
        ),
        pytest.param(
            '{"client_secret": "tok.demo.1234"}', "blocked", id="dotted-quoted-secret"
        ),
        pytest.param(
            "Auth failed: token tok-demo-1234", "blocked", id="dashed-embedded-token"
        ),
        pytest.param("Sent api-key live-key-1234", "blocked", id="dashed-embedded-key"),
        pytest.param(
            "db_password:pw.demo.1234", "blocked", id="dotted-unspaced-secret"
        ),
        pytest.param(
            "Sent Basic tok.DemoValue", "blocked", id="dotted-mixed-case-token"
        ),
        pytest.param(
            "Authorization: myscheme tok_12345678", "blocked", id="custom-scheme-header"
        ),
        pytest.param(
            "Authorization: mysecrettoken failed",
            "blocked",
            id="lowercase-header-token",
        ),
        pytest.param(
            "Authorization: x abcdefgh_foo", "blocked", id="short-scheme-header"
        ),
        pytest.param(
            "Prior authorization: Transfer required",
            "passed",
            id="capitalized-approval-prose",
        ),
        pytest.param(
            "Prior authorization: approved", "passed", id="single-word-approval-prose"
        ),
    ],
)
def test_review_scans_messages(ctx, message, decision):
    payload = {"status": "ok", "data": {"msg": message}}
    result, actual = guard_output(payload, ctx)
    assert actual == decision
    if decision == "passed":
        assert result["data"] == payload["data"]


def test_review_marks_dropped_error_code(ctx):
    payload = {
        "status": "error",
        "error_code": "ghp_fakefakefakefakefake",
        "summary": "Tool failed",
        "data": {},
        "files": [],
    }
    result, decision = guard_output(payload, ctx)
    assert decision == "redacted"
    assert "error_code" not in result and result["summary"] == payload["summary"]
