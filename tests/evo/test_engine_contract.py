import json
import os
from unittest.mock import MagicMock, Mock

import pytest

from tools.evo import stub_round


@pytest.mark.parametrize("timeout", [False, True], ids=["exit", "timeout"])
def test_persistent_group(tmp_path, monkeypatch, capsys, timeout):
    code = stub_round.subprocess.TimeoutExpired("engine", 1) if timeout else 1
    engine = MagicMock(**{"__enter__.return_value.wait.side_effect": [code]})
    fake = Mock(**(vars(stub_round.subprocess) | {"Popen": lambda *args, **kw: engine}))
    monkeypatch.setattr(stub_round, "subprocess", fake)
    monkeypatch.setattr(stub_round, "killpg", Mock())
    monkeypatch.setattr(stub_round, "sleep", Mock())
    stub_round._synthetic(tmp_path, "probes")
    stop = json.loads((tmp_path / "ledger/ledger.jsonl").read_text().splitlines()[-1])
    assert (stop["kind"], stop["reason"]) == ("stop", "engine_group_not_empty")
    assert capsys.readouterr().out.strip() == f"stop={stop['reason']}"


@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    engine = tmp_path / "engine"
    engine.write_text('#!/bin/sh -e\nmkdir "${11}"\nsleep 4 &\necho $$ >"$0.pid"\nwait')
    engine.chmod(0o700)
    monkeypatch.setattr(stub_round.sys, "executable", str(engine))


def test_engine_contract(tmp_path, monkeypatch, fake_engine):
    task = tmp_path / "writer"
    stub_round.write_task(task, "EVX01", snapshot_id="synthetic")
    assert (task / "engine/task.json").is_file()
    assert stub_round.run_engine.__kwdefaults__["timeout"] == 14400
    monkeypatch.setitem(stub_round.run_engine.__kwdefaults__, "timeout", 1)
    stub_round._synthetic(tmp_path, "probes")
    stop = json.loads((tmp_path / "ledger/ledger.jsonl").read_text().splitlines()[-1])
    assert (stop["kind"], stop["reason"]) == ("stop", "engine_timeout")
    with pytest.raises(ProcessLookupError):
        os.killpg(int((tmp_path / "engine.pid").read_text()), 0)
    engine = tmp_path / "engine"
    engine.write_text(
        '#!/bin/sh\nsleep 30 &\necho "$$ $!" > "$0.pids"\necho crash-marker >&2\nexit 3\n'
    )
    stub_round._synthetic(tmp_path / "crash", "probes")
    pgid, child = map(int, (tmp_path / "engine.pids").read_text().split())
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)
    assert next((tmp_path / "crash").rglob("*.stderr")).stat().st_size > 0
    assert "crash-marker" not in (tmp_path / "crash/ledger/ledger.jsonl").read_text()
