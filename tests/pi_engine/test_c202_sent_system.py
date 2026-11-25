from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/pi_engine"))
import gateway_pi  # noqa: E402
import deliverables_bridge  # noqa: E402
import launch_pi  # noqa: E402
import sandbox_pi  # noqa: E402


def test_bridge_system_metadata_reaches_receipt(tmp_path, monkeypatch):
    module = tmp_path / "modules/@earendil-works/pi-coding-agent/dist/index.js"
    module.parent.mkdir(parents=True)
    (module.parent.parent / "package.json").write_text('{"type":"module"}')
    module.write_text('export class ModelRuntime { static async create() { return new this(); } '
                      'async getAvailable() { return [{id:"synthetic", api:"a", provider:"p"}]; } '
                      'async completeSimple(_model, context) { if (!context.systemPrompt) throw Error(); '
                      'return {content:[], usage:{}, model:"synthetic"}; } }')
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.delenv(key, raising=False)
    gw = SimpleNamespace(node_bin=sandbox_pi.node_binary(), pi_modules=tmp_path / "modules", proxy_env={},
                         model="synthetic", run=tmp_path, lock=Lock(), sent_system_turns={}, failure=None,
                         event_sink=io.StringIO(), utc_now=lambda: "time")
    handler = object.__new__(gateway_pi._PiGatewayHandler)
    handler.server = gw
    handler._stream_sse = lambda lines, selected: list(lines)
    request = {"instructions": "base Ω", "input": [
        {"role": "developer", "content": [{"text": "developer"}, {"text": " skill"}]},
        {"role": "system", "content": "system"}]}
    expected = "base Ω\n\ndeveloper skill\n\nsystem".encode()
    handler._forward_codex(json.dumps(request).encode(), set(), 0)
    receipt = deliverables_bridge.write_run_receipt(tmp_path, {"engine_identity": launch_pi.engine_identity(gateway=gw)})
    identity = json.loads(receipt.read_text())["engine_identity"]
    assert identity["sent_system_sha256"] == hashlib.sha256(expected).hexdigest()
    assert identity["sent_system_bytes"] == len(expected)
    assert "sent_system_distinct" not in identity
    request["instructions"] = "last"
    handler._forward_codex(json.dumps(request).encode(), set(), 2)
    request["instructions"] = "changed"
    handler._forward_codex(json.dumps(request).encode(), set(), 1)
    identity = launch_pi.engine_identity(gateway=gw)
    expected_changed = "changed\n\ndeveloper skill\n\nsystem".encode()
    expected_last = "last\n\ndeveloper skill\n\nsystem".encode()
    assert identity["sent_system_distinct"] == [hashlib.sha256(x).hexdigest() for x in (expected, expected_changed, expected_last)]
    assert identity["sent_system_bytes"] == len(expected)
    handler._send = lambda status, *_: setattr(gw, "response_status", status)
    monkeypatch.setattr(gateway_pi.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, b"data: {}\n", b""))
    handler._forward_codex(b"{}", set(), 3)
    assert gw.failure == "codex_bridge_system_metadata_missing"
    assert gw.response_status == 502
