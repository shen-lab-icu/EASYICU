"""Scratch and subprocess helpers for offline Pi launcher tests."""

from collections.abc import Iterator, Mapping
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest

from tools.pi_engine.sandbox_pi import private_root

_ROOT = Path(__file__).resolve().parents[2]
_TOOLS = _ROOT / "tools/pi_engine"


@pytest.fixture
def private_pi_tmp_path(tmp_path: Path) -> Iterator[Path]:
    """Give the launcher a pytest scratch path outside world-writable trees."""
    if private_root(tmp_path.resolve()):
        yield tmp_path
        return
    configured = os.environ.get("EASYICU_PI_TEST_PRIVATE_ROOT")
    if not configured:
        pytest.fail("Set EASYICU_PI_TEST_PRIVATE_ROOT to a unit-owned scratch directory")
    parent = Path(configured).resolve()
    if not parent.is_dir() or not private_root(parent):
        pytest.fail("EASYICU_PI_TEST_PRIVATE_ROOT must resolve to a private directory")
    with TemporaryDirectory(prefix="easyicu-pytest-pi-", dir=parent) as scratch:
        yield Path(scratch)


def run_synthetic_pi(
    run: Path,
    *,
    env: Mapping[str, str] | None = None,
    capture_script: str | None = None,
) -> subprocess.CompletedProcess[str]:
    child_env = dict(os.environ if env is None else env)
    python_paths = [str(_ROOT / "src"), str(_ROOT), str(_TOOLS)]
    if inherited := child_env.get("PYTHONPATH"):
        python_paths.append(inherited)
    child_env.update(PYTHONPATH=os.pathsep.join(python_paths), PYTHONNOUSERSITE="1")
    command = [sys.executable, "-B"]
    if capture_script is not None:
        command.append(str(capture_script))
    command.extend(
        [str(_TOOLS / "launch_pi.py"), "DE1", str(run), "--stub", "--synthetic"]
    )
    return subprocess.run(
        command, env=child_env, cwd=_ROOT, capture_output=True, text=True, timeout=120
    )
