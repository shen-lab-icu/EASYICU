import http.client
import json
import runpy
import threading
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
    ("create_status", "turn_status", "reply", "slow_part", "expected"),
    [
        (500, None, None, None, "session create: HTTP 500"),
        (200, "failed", None, None, "first turn: failed"),
        pytest.param(
            200, "cancelled", None, None, "first turn: cancelled", id="cancelled"
        ),
        (200, "done", None, None, "first turn: completed without the stub reply"),
        (200, "done", GATE["REPLY"], None, None),
        pytest.param(
            200,
            "done",
            GATE["REPLY"],
            "headers",
            "first turn poll: timed out",
            id="slow-terminal-headers",
        ),
        pytest.param(
            200,
            "done",
            GATE["REPLY"],
            "body",
            "first turn poll: timed out",
            id="slow-terminal-body",
        ),
    ],
)
def test_gate_reports_outcome(
    capsys, create_status, turn_status, reply, slow_part, expected
):
    api = GATE["API"]
    token = "synthetic-desktop-token"
    provider = api + "/provider-config"
    declaration = provider + "/declaration"
    session_path = api + "/sessions/pi-test"
    calls = []
    authenticated = []
    session_options = []
    stop_stream = threading.Event()
    sent_multiple_chunks = threading.Event()
    reply_finished = threading.Event()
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

    class BackendHandler(GATE["ModelHandler"]):
        def do_GET(self):
            self.respond()

        def do_POST(self):
            self.respond()

        def respond(self):
            calls.append((self.command, self.path))
            authenticated.append(self.headers.get("X-EasyICU-Desktop-Token") == token)
            route = (self.command, self.path.split("?")[0])
            request = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if route == ("POST", api + "/sessions"):
                session_options.append(json.loads(request))
            status, result = responses[route]
            if slow_part and route == ("GET", session_path):
                self.send_slow(status, json.dumps(result).encode())
            else:
                self.send_json(status, result)

        def send_slow(self, status, body):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if slow_part == "headers":
                self.flush_headers()
                chunks = [b"X-Test: pending\r\n"] * 10
                tail = b"\r\n" + body
            else:
                self.end_headers()
                chunks = [body[index : index + 1] for index in range(10)]
                tail = body[10:]
            for index, chunk in enumerate(chunks):
                self.wfile.write(chunk)
                if index == 1:
                    sent_multiple_chunks.set()
                if stop_stream.wait(0.12):
                    return
            reply_finished.set()
            self.wfile.write(tail)

    with GATE["ModelServer"]((GATE["HOST"], 0), BackendHandler) as server:
        server_thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}
        )
        server_thread.start()
        try:
            code = GATE["main"](
                [
                    "--backend-port",
                    str(server.server_port),
                    "--token",
                    token,
                    "--timeout",
                    "0.8",
                ]
            )
        finally:
            stop_stream.set()
            server.shutdown()
            server_thread.join()

    captured = capsys.readouterr()
    clean_output = captured.err == "" and token not in captured.out
    assert clean_output
    outcome = json.loads(captured.out)
    assert outcome["gate"] == "research_turn"
    assert outcome["ok"] is (expected is None)
    assert outcome["failure"] == expected
    assert code == int(expected is not None)
    assert outcome["seconds"]["session_create"] >= 0
    assert (outcome["seconds"]["first_turn"] is None) is (create_status != 200)
    assert all(authenticated)
    assert len(session_options) == 1
    assert session_options[0]["agent_mode"] == "research"
    assert session_options[0]["research_provider"] == "api"
    assert calls[:4] == [
        ("POST", provider),
        ("GET", declaration),
        ("POST", declaration),
        ("POST", provider),
    ]
    polls = [path for _, path in calls if path.startswith(session_path + "?project_id=")]
    assert len(polls) == (1 if create_status == 200 else 0)
    assert sent_multiple_chunks.is_set() is bool(slow_part)
    assert not reply_finished.is_set()
