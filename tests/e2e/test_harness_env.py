"""Unit contracts for the L2 E2E harness environment and serial guard (X06/X07)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.e2e.conftest import (
    READY_TIMEOUT_S,
    build_web_env,
    ensure_serial_l2,
    pytest_configure as configure_e2e,
)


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
        ("²", None),
        ("١", None),
        ("+1", None),
        ("-1", None),
        (" 1 ", None),
        ("random ", None),
        ("1_2", None),
        ("4294967296", None),
        pytest.param("9" * 5000, None, id="over-int-conversion-limit"),
        (True, None),
        ("0", "0"),
        ("00042", "00042"),
        ("4294967295", "4294967295"),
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


@pytest.mark.parametrize("artifacts", [None, "synthetic-artifacts"])
def test_configure_e2e_refuses_xdist_regardless_of_artifacts(artifacts):
    config = SimpleNamespace(
        option=SimpleNamespace(numprocesses=2),
        getoption=lambda *_args, **_kwargs: artifacts,
    )
    with pytest.raises(pytest.UsageError, match=r"serially \(-n 0\)"):
        configure_e2e(config)
    assert config.option.numprocesses == 2


@pytest.mark.parametrize("workers", [None, 0, "0"])
def test_configure_e2e_accepts_serial(workers):
    configure_e2e(SimpleNamespace(option=SimpleNamespace(numprocesses=workers)))


def test_configure_e2e_refuses_worker_discovering_e2e_during_collection():
    config = SimpleNamespace(option=SimpleNamespace(numprocesses=None), workerinput={})
    with pytest.raises(pytest.UsageError, match="must run serially"):
        configure_e2e(config)
