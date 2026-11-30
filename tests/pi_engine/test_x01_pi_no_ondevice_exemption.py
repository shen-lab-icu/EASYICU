"""On-device declarations must leave PI tool-to-provider privacy unchanged."""

from http.client import HTTPConnection
import json
import os
import re
import socket
from urllib.parse import unquote

import pandas as pd
import pytest

from easyicu.research_agent.providers.client_trust import provider_policy_fields
from easyicu.webserver.pi_copilot import provider_config as settings
import test_provider_payload_canary as canary
from test_provider_payload_canary_errors import SANDBOX, TABLE, _setup_gateway
from test_provider_payload_canary_review import _dispatch
from tools.pi_engine.stub_model_pi import fixture


EXPORT = "pe_export_package"
ROW = {
    "patientunitstayid": 874912357,
    "age": 45.6285193,
    "note": "Quince row note",
}
MARKERS = {
    "identifier": [ROW["patientunitstayid"]],
    "numeric": [ROW["age"]],
    "free_text": [ROW["note"]],
}


def _declaration(mode, monkeypatch, root, relay):
    for key in (
        *settings._CONFIG_KEYS,
        "EASYICU_HOSTED",
        "EASYICU_PROVIDER_DATA_HANDLING",
        "EASYICU_PROVIDER_INFERENCE_LOCATION",
        "EASYICU_PI_TOKEN_BUDGET",
    ):
        monkeypatch.delenv(key, raising=False)
    if mode == "client_trust":
        monkeypatch.setenv("EASYICU_PROVIDER_INFERENCE_LOCATION", "on_device")
        policy = provider_policy_fields(os.environ)
        assert policy["inference_location"].value == "on_device"
    if mode != "settings":
        return
    store = settings.PiProviderConfigStore(
        config_path=root / "connection", receipt_path=root / "verification.json"
    )
    monkeypatch.setenv("EASYICU_PI_BASE_URL", relay)
    monkeypatch.setenv("EASYICU_PI_API_KEY", "synthetic-key")
    monkeypatch.setenv("EASYICU_PI_MODEL", canary.MODEL)
    store.declare_data_handling(
        value="on_device",
        connection=store.resolved_config().connection().model_dump(),
        channel="settings_ui",
        notice_key=settings.PROVIDER_POLICY_NOTICE_KEY,
        notice_version=settings.DECLARATION_NOTICE_VERSION,
    )
    resolved = store.resolved_config()
    assert resolved.inference_location.value == "on_device"
    for key in ("EASYICU_PI_INFERENCE_LOCATION", "EASYICU_PI_DATA_HANDLING"):
        monkeypatch.setenv(key, resolved.as_environment()[key])


def _rounds(root):
    (root / "work/tables").mkdir(parents=True)
    (root / "work/results").mkdir()
    rows = pd.DataFrame([ROW, *[{"age": 40}] * 30])
    rows["patientunitstayid"] = rows.patientunitstayid.astype("Int64")
    rows.to_parquet(root / "work" / TABLE, index=False)
    (root / "work/results/result_tables.json").write_text(json.dumps({"rows": [ROW]}))
    read = f"import json, pandas as pd\nframe = pd.read_parquet({TABLE!r})\n"
    scripts = [
        'print(json.dumps({"aggregates": {"rare": {"n": 1, "mean": frame.age.iloc[0]}}}))',
        "raise ValueError(frame.iloc[0].to_json())",
        "print(frame.iloc[0].to_json())",
        'print(json.dumps({"aggregates": {"cohort": {"n": len(frame)}}}))',
    ]
    return [(SANDBOX, {"code": read + code}) for code in scripts] + [(EXPORT, {})]


def _model_request(gateway, request):
    client = HTTPConnection("localhost", timeout=20)
    with socket.socket(socket.AF_UNIX) as client.sock:
        client.sock.settimeout(20)
        client.sock.connect(gateway.server_address)
        client.request("POST", "/v1/responses", json.dumps(request))
        response = client.getresponse()
        return response.status, response.read()


@pytest.mark.parametrize(
    "mode", ["default", "settings", "client_trust", "request_flag"]
)
def test_x01_pi_turn(mode, tmp_path, monkeypatch, caplog, capsys):
    caplog.set_level("DEBUG")
    rounds = _rounds(tmp_path)
    bodies, wire = [], []
    provider = canary._provider(rounds, fixture, bodies)

    class Capture(provider.RequestHandlerClass):
        def do_POST(self):  # noqa: N802
            wire.extend((self.path, unquote(self.path), self.headers.as_string()))
            super().do_POST()

    provider.RequestHandlerClass = Capture
    tools = {tool for tool, _ in rounds}
    history = [{"role": "user", "content": "Summarize the synthetic cohort."}]
    request = dict(
        model=canary.MODEL,
        stream=True,
        input=history,
        tools=[dict(type="function", name=name) for name in sorted(tools)],
    )
    with canary._serve(provider):
        relay = f"http://127.0.0.1:{provider.server_port}/v1"
        _declaration(mode, monkeypatch, tmp_path, relay)
        gateway = _setup_gateway(tmp_path, monkeypatch, tools, relay=relay)
        with canary._serve(gateway):
            for expected in [*rounds, None]:
                if mode == "request_flag":
                    before = (len(wire), len(bodies))
                    flagged = request | {"inference_location": "on_device"}
                    status, body = _model_request(gateway, flagged)
                    assert status == 400
                    assert json.loads(body) == {"error": "binary_input_refused"}
                    assert (len(wire), len(bodies)) == before
                status, body = _model_request(gateway, request)
                assert status == 200 and gateway.failure is None
                completed = json.loads(body.rsplit(b"\ndata: ", 1)[-1])
                assert completed["type"] == "response.completed"
                (item,) = completed["response"]["output"]
                if expected is None:
                    assert item["type"] == "message" and item["content"][0]["text"]
                    break
                tool, args = item["name"], json.loads(item["arguments"])
                assert (tool, args) == expected
                output = _dispatch(gateway, tool, args)
                call_id = item["call_id"]
                reply = dict(
                    type="function_call_output", call_id=call_id, output=output
                )
                history.extend((item, reply))

    assert gateway.calls == len(rounds) and len(bodies) == len(rounds) + 1
    assert len(wire) == 3 * len(bodies)
    replies = canary._tool_replies([json.loads(body) for body in bodies], rounds)
    logs = [
        gateway.event_sink.getvalue(),
        gateway.guard_sink.getvalue(),
        (tmp_path / "work/guard_log.jsonl").read_text(),
        caplog.text,
        *capsys.readouterr(),
    ]
    canary._assert_no_canaries([*bodies, json.dumps(wire + logs).encode()], MARKERS)
    surfaces = [*wire, *logs, *(body.decode() for body in bodies)]
    for (marker,) in MARKERS.values():
        if any(str(marker) in text for text in surfaces):
            pytest.fail(
                "private literal reached a provider request or log", pytrace=False
            )

    assert [(r["status"], r["guard"], r.get("error_code")) for r in replies] == [
        ("ok", "redacted", None),
        ("error", "passed", "sandbox_failed"),
        ("error", "blocked", "sandbox_output_rejected"),
        ("ok", "redacted", None),
        ("error", "passed", "export_package_failed"),
    ]
    assert [r["data"] for r in replies] == [
        {"aggregates": {"rare": {"n": "<10"}}},
        {"error_class": "ScriptCrash"},
        {"reason": "invalid_aggregate_shape"},
        {"aggregates": {"cohort": {"n": 30}}},
        {},
    ]
    assert not (tmp_path / "work/deliverables/result_tables.json").exists()


def test_pi_sources_do_not_consult_inference_location():
    declaration = re.compile(
        r"(?<![a-z0-9])(?:inference[_ -]?location|on[_ -]?device|data[_ -]?handling|"
        r"provider_policy_fields|ProviderAuthorization)(?![a-z0-9])",
        re.IGNORECASE,
    )
    read_only_allowlist = set()  # No current declaration reads.
    matches = set()
    for directory in ("src/easyicu/pi_engine", "tools/pi_engine"):
        for path in (canary.ROOT / directory).rglob("*"):
            if path.suffix in {".py", ".js", ".mjs", ".cjs", ".ts", ".sh", ".json"}:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if declaration.search(line):
                        matches.add(
                            (path.relative_to(canary.ROOT).as_posix(), line.strip())
                        )
    assert matches == read_only_allowlist
