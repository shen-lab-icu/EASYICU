"""Unit contracts for the L2 E2E harness environment and serial guard (X06/X07)."""

from __future__ import annotations

import pytest

from tests.e2e.conftest import READY_TIMEOUT_S, build_web_env, ensure_serial_l2


def test_build_web_env_minimal_and_path_strip_only_for_missing_codex(tmp_path):
    base = {
        "PATH": "/opt/tools/bin:/usr/bin:/bin",
        "LANG": "en_US.UTF-8",
        "RUN_WW3_GUARD": "/synthetic/guard",
        "PYTHONPATH": "/synthetic/extra",
        "EASYICU_CODEX_EXECUTABLE": "/synthetic/host/codex",
    }
    normal = build_web_env(tmp_path / "h", tmp_path, strip_path=False, base_env=base)
    stripped = build_web_env(tmp_path / "h", tmp_path, strip_path=True, base_env=base)

    assert normal["PATH"] == "/opt/tools/bin:/usr/bin:/bin"
    assert stripped["PATH"] == "/usr/bin:/bin"
    assert "EASYICU_CODEX_EXECUTABLE" not in normal
    assert "EASYICU_CODEX_EXECUTABLE" not in stripped
    assert normal["HOME"] == str(tmp_path / "h")
    assert normal["TMPDIR"] == str(tmp_path)
    assert normal["LANG"] == "en_US.UTF-8"
    assert "PYTHONHASHSEED" not in normal
    assert normal["PYTHONPATH"].endswith(":/synthetic/guard:/synthetic/extra")
    assert READY_TIMEOUT_S == 30.0


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, None),
        ("", None),
        ("  ", None),
        ("bad", None),
        ("0", "0"),
        ("random", "random"),
    ],
)
def test_build_web_env_pythonhashseed_unset_safe(tmp_path, raw, expected):
    base = (
        {"PATH": "/usr/bin:/bin"}
        if raw is None
        else {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": raw}
    )
    env = build_web_env(tmp_path / "h", tmp_path, base_env=base)
    assert env.get("PYTHONHASHSEED") == expected
    assert env["LANG"] == "C.UTF-8"


def test_ensure_serial_l2_rejects_xdist_worker():
    ensure_serial_l2({})
    with pytest.raises(RuntimeError, match="serially"):
        ensure_serial_l2({"PYTEST_XDIST_WORKER": "gw0"})
