import json
import os
import subprocess
import sys
import time
from functools import partial

import pytest

from tools.evo import stub_round

FAKE_ENGINE = """
import os
import subprocess
import sys
import time
from pathlib import Path

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(4)"])
assert os.getpgid(child.pid) == os.getpgrp()
Path(sys.argv[1]).write_text(str(os.getpgrp()))
time.sleep(4)
"""


def test_engine_timeout(tmp_path, monkeypatch):
    group_file = tmp_path / "process_group"
    launch = subprocess.Popen

    def fake_engine(command, *args, **kwargs):
        if command[1:3] == ["-m", "easyicu.pi_engine.evo"]:
            command = [sys.executable, "-c", FAKE_ENGINE, str(group_file)]
        return launch(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", fake_engine)
    monkeypatch.setattr(
        stub_round, "run_engine", partial(stub_round.run_engine, timeout=1)
    )
    stub_round._synthetic(tmp_path, "probes")
    stop = json.loads((tmp_path / "ledger/ledger.jsonl").read_text().splitlines()[-1])
    assert (stop["kind"], stop["reason"]) == ("stop", "engine_timeout")

    group = int(group_file.read_text())
    for _ in range(25):
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    pytest.fail("engine process group survived the timeout")
