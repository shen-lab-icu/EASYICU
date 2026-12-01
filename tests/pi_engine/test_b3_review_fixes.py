import json
import subprocess
import sys
from collections import Counter
from io import StringIO
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pytest

from easyicu.pi_engine import sandbox
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.webserver import demo_source_storage as storage
from test_b3_analysis_two_sections import certify_export

SANDBOX = "pe_sandbox_run_python"
TOOLS = Path(__file__).resolve().parents[2] / "tools" / "pi_engine"


@pytest.fixture
def export(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    monkeypatch.setenv(storage.CACHE_ENV, str(tmp_path / "empty-cache"))
    from deliverables_bridge import bridge_deliverables
    from gateway_pi import PiGateway

    work = tmp_path / "work"
    (work / "tables").mkdir(parents=True)
    (work / "code").mkdir()
    certify_export(work)

    def build(calls=(), source=None, stage=None, journal=""):
        gateway = SimpleNamespace(
            call_log=calls, source=source or {}, stage=stage or {}
        )
        PiGateway.write_replay(gateway, work / "code" / "pe_tool_replay.py")
        (tmp_path / "guard.jsonl").write_text(journal, encoding="utf-8")
        bridge_deliverables(tmp_path, {}, {})
        return work / "deliverables" / "analysis.py"

    def note(label, body, order):
        script = work / "code" / f"sandbox-{label}" / "analysis.py"
        script.parent.mkdir()
        script.write_bytes(body)
        return json.dumps(
            {
                "tool": SANDBOX,
                "status": "ok",
                "order": order,
                "sandbox_script": script.relative_to(work).as_posix(),
            }
        )

    return SimpleNamespace(work=work, build=build, note=note)


def _run(path, cwd, *args):
    return subprocess.run(
        [sys.executable, str(path), *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=40,
    )




def test_guarded_sandbox_failures_are_explained(export, tmp_path, monkeypatch):
    from gateway_pi import PiGateway, _PiGatewayHandler

    journal, events = StringIO(), StringIO()
    gateway = SimpleNamespace(
        run=tmp_path,
        source={},
        config=EngineConfig(engine="pi"),
        allowed_tools={SANDBOX},
        call_log=[],
        failed_calls=[],
        calls=0,
        lock=Lock(),
        stamp=lambda *_: None,
        utc_now=lambda: "synthetic-time",
        guard_sink=journal,
        event_sink=events,
        tool_call_counts=Counter(),
        guard_status_counts=Counter(),
    )
    gateway.audit = PiGateway.audit.__get__(gateway)
    gateway.dispatch_tool = PiGateway.dispatch_tool.__get__(gateway)
    responses = []
    handler = SimpleNamespace(
        server=gateway, _send=lambda *args: responses.append(args[2])
    )
    monkeypatch.setattr(sandbox, "_command", lambda *_: [])

    def raise_capture(exc):
        raise exc

    cases = {
        "sandbox_timeout": TimeoutError(),
        "sandbox_cancelled": InterruptedError(),
        "sandbox_output_blocked": ValueError(),
        "sandbox_unavailable": OSError(),
        "sandbox_failed": (1, b"", b""),
        "sandbox_output_rejected": (0, b"synthetic-rejected-output", b""),
        "sandbox_artifact_blocked": (0, b"", b""),
    }
    for result in cases.values():
        monkeypatch.setattr(
            sandbox,
            "_capture",
            lambda _, r=result: raise_capture(r) if isinstance(r, Exception) else r,
        )
        monkeypatch.setattr(sandbox, "_artifacts", lambda _: raise_capture(OSError()))
        _PiGatewayHandler._handle_tool(
            handler,
            {"name": SANDBOX, "arguments": {"code": "print('excluded-script')"}},
        )

    # An unavailable input can reject a call before there is a script to name.
    def fail_input(*_, **__):
        raise OSError

    monkeypatch.setattr(sandbox, "_input", fail_input)
    _PiGatewayHandler._handle_tool(
        handler, {"name": SANDBOX, "arguments": {"code": "print('excluded-script')"}}
    )
    assert all(json.loads(response)["status"] == "error" for response in responses)
    assert all(b"synthetic-rejected-output" not in response for response in responses)
    source = export.build(journal=journal.getvalue()).read_text(encoding="utf-8")
    for record, code in zip(map(json.loads, journal.getvalue().splitlines()), cases):
        script = record.get("sandbox_script")
        assert script is not None, code
        expected = "nonzero_exit (sandbox_failed)" if code == "sandbox_failed" else code
        assert f"# sandbox-{record['order']}/{Path(script).name}: {expected}" in source
    assert f"# {SANDBOX}: sandbox_unavailable" in source
    assert "unrecorded" not in source
    assert "excluded-script" not in source


def test_non_utf8_recorded_script_gets_parse_error(export):
    journal = export.note("invalid-encoding", bytes([255, 254]), 1)
    source = export.build(journal=journal).read_text(encoding="utf-8")
    assert "# sandbox-invalid-encoding/analysis.py: parse_error" in source


def test_scripts_keep_workspace_context_and_do_not_replay_a_call_twice(
    export, tmp_path
):
    workspace = tmp_path / "alternate-workspace"
    workspace.mkdir()
    script = b"""
import os
import sys
from pathlib import Path

assert Path.cwd() == Path(os.environ["EASYICU_SANDBOX_WORKSPACE"])
assert Path(sys.argv[0]) == Path(__file__) and len(sys.argv) == 1
assert Path(__file__).name == "analysis.py"
Path("script-ran").touch()
"""
    journal = "\n".join(
        [
            export.note("duplicate", b"from pathlib import Path\nPath('sandbox-replayed').touch()\n", 1),
            export.note("independent", script, 2),
        ]
    )
    path = export.build(
        [
            {
                "tool": SANDBOX,
                "arguments": {"code": "print('governed-only')"},
                "order": 1,
            }
        ],
        journal=journal,
    )
    driver = tmp_path / "sandbox_stub.py"
    driver.write_text(
        "import runpy, sys\n"
        "from easyicu.pi_engine import receipts\n"
        "calls = []\n"
        "def dispatch(name, args, ctx):\n"
        "    calls.append(name)\n"
        "    return {'status': 'ok'}\n"
        "receipts.dispatch_recorded = dispatch\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
        "assert calls == []\n",
        encoding="utf-8",
    )
    (workspace / "results").mkdir(exist_ok=True)
    (workspace / "results/result_tables.json").write_text("{}", encoding="utf-8")
    proc = _run(driver, tmp_path, path, workspace, tmp_path / "source")
    assert proc.returncode == 0
    assert (workspace / "script-ran").is_file()
    assert not (tmp_path / "script-ran").is_file()
    assert (workspace / "sandbox-replayed").is_file()
