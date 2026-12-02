"""X339 (S3194b): the deliverables bridge runs after proc.wait() on the sandbox (launch_pi.py); no sandbox descendant may outlive it."""

import shutil
import subprocess
import time
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("bwrap"), reason="bwrap is required")
def test_background_child_cannot_write_after_the_agent_exits(tmp_path: Path) -> None:
    from sandbox_pi import base  # agent_command() starts with base() (sandbox_pi.py)

    script = "(sleep 1; echo late > /out/late) & exit 0"
    subprocess.run(
        [*base(), "--bind", str(tmp_path), "/out", "/bin/sh", "-c", script],
        check=True,
        timeout=30,
    )
    time.sleep(2.5)
    assert not (tmp_path / "late").exists()
