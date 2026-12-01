from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
from threading import Lock
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/pi_engine"
sys.path.insert(0, str(TOOLS))
import gateway_pi  # noqa: E402
import launch_pi  # noqa: E402
import sandbox_pi  # noqa: E402


def _translated_metadata(request, directory):
    script = directory / "translate.mjs"
    script.write_text(
        f"import {{ translate }} from {json.dumps((TOOLS / 'codex_bridge_request.mjs').as_uri())};"
        'import { json } from "node:stream/consumers";'
        'import { createHash } from "node:crypto";'
        'const { systemPrompt } = translate(await json(process.stdin), {});'
        'const bytes = Buffer.from(systemPrompt, "utf8");'
        'process.stdout.write(JSON.stringify([createHash("sha256").update(bytes).digest("hex"), bytes.length]));',
        encoding="utf-8",
    )
    result = subprocess.run(
        [str(sandbox_pi.node_binary()), str(script)],
        input=json.dumps(request).encode(), capture_output=True, check=True, timeout=30,
    )
    return tuple(json.loads(result.stdout))


def _launch_with_capture():
    sys.argv = sys.argv[2:]  # The runner passes -B, launch_pi.py, then the run arguments.
    capture = Path(os.environ["C209_CAPTURE"])
    handle_model = gateway_pi._PiGatewayHandler._handle_model

    def capture_first(handler, request):
        if handler.server.model_requests == 0:
            capture.write_text(json.dumps(_translated_metadata(request, capture.parent)), encoding="utf-8")
        handle_model(handler, request)

    gateway_pi._PiGatewayHandler._handle_model = capture_first
    runpy.run_path(sys.argv[0], run_name="__main__")


def _stub_turn(node_bin, *, lock=None, turns=None, **system_parts):
    gateway = SimpleNamespace(
        stub=True, model="synthetic", node_bin=node_bin, config=SimpleNamespace(subagents=False),
        allowed_tools=set(), stub_rounds=[], model_requests=0, lock=lock or Lock(), sent_system_turns=turns if turns is not None else {},
        budget=gateway_pi.ProviderBudget(), scope_checked=True,  # X162: system metadata, not the first-prompt gate
    )
    handler = object.__new__(gateway_pi._PiGatewayHandler)
    handler.server = gateway
    handler._stream_sse = lambda *_: None
    request = {"model": gateway.model, "stream": True, **system_parts}
    handler._handle_model(request)
    return gateway, request


def test_stub_de1_receipt_records_first_request(tmp_path):
    capture, run, wrapper = (tmp_path / name for name in ("metadata.json", "stub", "python-wrapper"))
    wrapper.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -B {shlex.quote(__file__)} "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o700)
    result = subprocess.run(
        [str(TOOLS / "run_engine_pi.sh"), "DE1", str(run), "--stub", "--synthetic"],
        env={**os.environ, "PI_ENGINE_PYTHON": str(wrapper), "C209_CAPTURE": str(capture)},
        cwd=ROOT, capture_output=True, timeout=120,
    )
    assert result.returncode == 0
    digest, size = json.loads(capture.read_text(encoding="utf-8"))
    receipt = json.loads((run / "work/receipts/run_receipt.json").read_text(encoding="utf-8"))
    identity = receipt["engine_identity"]
    assert identity["sent_system_bytes"] == size
    assert identity["sent_system_sha256"] == digest
    assert "sent_system_reason" not in identity


def test_stub_records_join_of_instructions_and_two_developer_items(tmp_path):
    gateway, request = _stub_turn(
        sandbox_pi.node_binary(), instructions="Règles",
        input=[
            {"role": "developer", "content": [{"text": "β"}, {"text": " suite"}]},
            {"role": "developer", "content": "終"},
        ],
    )
    expected = "Règles\n\nβ suite\n\n終".encode("utf-8")
    expected_size = len(expected)
    digest, size = gateway.sent_system_turns.get(0, (None, None))
    assert size == expected_size
    assert (digest, size) == _translated_metadata(request, tmp_path)
    assert digest == hashlib.sha256(expected).hexdigest()


@pytest.mark.parametrize("node_available", [True, False], ids=["no-system-text", "missing-node"])
def test_stub_keeps_reason_for_null_metadata(tmp_path, node_available):
    if node_available:
        gateway, _ = _stub_turn(sandbox_pi.node_binary(), input=[{"role": "user", "content": "question"}])
    else:
        gateway, _ = _stub_turn(tmp_path / "missing-node", instructions="synthetic system text")
    metadata = gateway.sent_system_turns.get(0)
    assert metadata == (None, None)
    identity = launch_pi.engine_identity(gateway=gateway)
    assert (identity["sent_system_sha256"], identity["sent_system_bytes"]) == (None, None)
    assert identity["sent_system_reason"] == "stub_provider"


def test_import_with_metadata_argument_and_cli(tmp_path):
    try:
        node = sandbox_pi.node_binary()
    except (OSError, RuntimeError):
        pytest.skip("node unavailable")
    script = tmp_path / "probe.mjs"
    script.write_text(f"import {{ translate }} from {json.dumps((TOOLS / 'codex_bridge_request.mjs').as_uri())}; console.log('probe');")
    request = json.dumps({"instructions": "synthetic"}).encode()
    probe = subprocess.run([str(node), str(script), "--system-metadata"], input=request, capture_output=True, timeout=30)
    assert probe.returncode == 0 and probe.stdout == b"probe\n" and not probe.stderr
    cli = subprocess.run([str(node), str(TOOLS / "codex_bridge_request.mjs"), "--system-metadata"], input=request, capture_output=True, check=True, timeout=30)
    assert json.loads(cli.stdout) == [hashlib.sha256(b"synthetic").hexdigest(), len(b"synthetic")]


@pytest.mark.parametrize("fails", [False, True])
def test_stub_metadata_assignment_holds_lock(monkeypatch, fails):
    class RecordingLock:
        held = False
        def __enter__(self):
            assert not self.held
            self.held = True
        def __exit__(self, *_):
            self.held = False
    class RecordingTurns(dict):
        def __setitem__(self, key, value):
            assert lock.held
            super().__setitem__(key, value)
    lock, turns = RecordingLock(), RecordingTurns()
    def metadata(*args, **kwargs):
        assert not lock.held
        if fails:
            raise OSError("synthetic")
        return b'["digest", 17]'
    monkeypatch.setattr(gateway_pi.subprocess, "check_output", metadata)
    _stub_turn(None, lock=lock, turns=turns)
    assert list(turns.values()) == ([(None, None)] if fails else [("digest", 17)])


if __name__ == "__main__":
    _launch_with_capture()
