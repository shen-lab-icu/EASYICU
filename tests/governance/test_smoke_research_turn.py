import http.client
import io
import json
import runpy
from pathlib import Path
from urllib.parse import urlsplit

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "desktop/scripts/smoke_research_turn.py"
GATE = runpy.run_path(str(SCRIPT))


def test_stub_serves_catalog_probe_and_streamed_turn():
    model = GATE["MODEL"]
    with GATE["model_stub"]() as url:
        endpoint = urlsplit(url)
        conn = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=2)
        try:
            conn.request("GET", "/v1/models")
            listing = conn.getresponse()
            assert listing.status == 200
            assert [entry["id"] for entry in json.load(listing)["data"]] == [model]

            for stream in (False, True):
                body = {
                    "model": model,
                    "messages": [{"role": "user", "content": "Reply briefly."}],
                    "stream": stream,
                }
                if stream:
                    body["stream_options"] = {"include_usage": True}
                else:
                    body["max_tokens"] = 8
                headers = {"Content-Type": "application/json"}
                conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
                response = conn.getresponse()
                assert response.status == 200
                if not stream:
                    assert response.getheader("Content-Type") == "application/json"
                    choice = json.load(response)["choices"][0]
                    assert choice["message"] == {"role": "assistant", "content": "OK"}
                    assert choice["finish_reason"] == "stop"
                    continue
                assert response.getheader("Content-Type") == "text/event-stream"
                events = response.read().decode().strip().split("\n\n")
                assert all(event.startswith("data: ") for event in events)
                assert events[-1] == "data: [DONE]"
                delta, stop, usage = [
                    json.loads(event.removeprefix("data: ")) for event in events[:-1]
                ]
                assert delta["object"] == "chat.completion.chunk"
                assert delta["choices"][0]["delta"]["content"] == GATE["REPLY"]
                assert stop["choices"][0]["finish_reason"] == "stop"
                assert usage["choices"] == []
                assert usage["usage"]["completion_tokens"] == 1
        finally:
            conn.close()


@pytest.mark.parametrize(
    ("create_status", "turn_status", "reply", "expected"),
    [
        (500, None, None, "session create: HTTP 500"),
        (200, "failed", None, "first turn: failed"),
        (200, "done", None, "first turn: completed without the stub reply"),
        (200, "done", GATE["REPLY"], None),
    ],
)
def test_gate_reports_outcome(
    monkeypatch, capsys, create_status, turn_status, reply, expected
):
    api = GATE["API"]
    token = "synthetic-desktop-token"
    provider = api + "/provider-config"
    declaration = provider + "/declaration"
    session_path = api + "/sessions/pi-test"
    calls = []
    config = {"connection_verified": True, "inference_verified": True}
    declaration_state = {
        "connection": {},
        "notice_key": "notice",
        "notice_version": "test",
    }
    created = {"session": {"session_id": "pi-test"}, "detail": token}
    assistant = {
        "role": "assistant",
        "content": [{"type": "text", "text": reply or ""}],
    }
    session = {
        "last_turn_status": turn_status,
        "transcript": [assistant],
        "detail": token,
    }
    responses = {
        ("POST", provider): (200, {"configuration": config}),
        ("GET", declaration): (200, declaration_state),
        ("POST", declaration): (200, {"value": "on_device"}),
        ("POST", api + "/projects/initialize"): (200, {"ok": True}),
        ("POST", api + "/sessions"): (create_status, created),
        ("POST", session_path + "/message"): (200, {"job_id": "job-test"}),
        ("GET", session_path): (200, {"session": session}),
    }

    class MockConnection:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 80)
            assert timeout > 0

        def request(self, method, path, body, headers):
            assert headers["X-EasyICU-Desktop-Token"] == token
            calls.append((method, path))
            self.route = (method, path.split("?")[0])
            if self.route == ("POST", api + "/sessions"):
                payload = json.loads(body)
                assert payload["agent_mode"] == "research"
                assert payload["research_provider"] == "api"

        def getresponse(self):
            status, result = responses[self.route]
            response = io.BytesIO(json.dumps(result).encode())
            response.status = status
            return response

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", MockConnection)
    code = GATE["main"](["--backend-port", "80", "--token", token])
    captured = capsys.readouterr()
    assert captured.err == "" and token not in captured.out
    outcome = json.loads(captured.out)
    assert outcome["gate"] == "research_turn"
    assert outcome["ok"] is (expected is None)
    assert outcome["failure"] == expected
    assert code == int(expected is not None)
    assert outcome["seconds"]["session_create"] >= 0
    assert (outcome["seconds"]["first_turn"] is None) is (create_status != 200)
    assert calls[:4] == [
        ("POST", provider),
        ("GET", declaration),
        ("POST", declaration),
        ("POST", provider),
    ]
    polled = any(path.startswith(session_path + "?project_id=") for _, path in calls)
    assert polled is (create_status == 200)
