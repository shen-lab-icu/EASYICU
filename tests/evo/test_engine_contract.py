import json
import os

import pytest

from tools.evo import stub_round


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
