"""Synthetic custody selection and typed failure causes."""

import json

import pytest

from easyicu.pi_engine import evo


@pytest.fixture
def run(tmp_path, monkeypatch):
    root, skills = (tmp_path / name for name in ("task", "skills"))
    counter = iter(range(10))
    root.mkdir()
    skills.mkdir()
    monkeypatch.setattr(
        evo, "read_task", lambda *a, **k: (_ for _ in ()).throw(RuntimeError())
    )

    def invoke(*extra):
        out = tmp_path / f"out{next(counter)}"
        code = evo.main(
            [
                "run",
                "--item",
                "synthetic",
                "--task-dir",
                str(root),
                "--skills-dir",
                str(skills),
                "--out-dir",
                str(out),
                "--stub",
                *extra,
            ]
        )
        return code, json.loads(
            (out / "status.json").read_text()
        ) if out.exists() else None

    return invoke


@pytest.mark.parametrize("selection", ["env", "flag", "empty"])
def test_keep_source(run, tmp_path, monkeypatch, selection):
    env, flag = tmp_path / "env", tmp_path / "flag"
    if selection == "empty":
        monkeypatch.setenv("EASYICU_EVO_KEEP_FAILED_DIR", str(env))
        assert run()[1]["keep_source"] == "env"
    monkeypatch.setenv(
        "EASYICU_EVO_KEEP_FAILED_DIR", "" if selection == "empty" else str(env)
    )
    code, status = run(
        *(["--keep-failed-dir", str(flag)] if selection == "flag" else [])
    )
    assert code == 1
    if selection == "empty":
        assert "kept_path" not in status
    else:
        expected = flag if selection == "flag" else env
        assert status["kept_path"] == str(expected)
        assert status["keep_source"] == selection
        assert expected.is_dir()
        if selection == "flag":
            assert not env.exists()
        else:

            def fail_copy(*args, **kwargs):
                raise OSError("synthetic")

            monkeypatch.setattr(evo.shutil, "copytree", fail_copy)
            monkeypatch.setenv("EASYICU_EVO_KEEP_FAILED_DIR", str(tmp_path / "failed"))
            failed = run()[1]
            assert failed["custody_error"] == "copy_failed"
            assert failed["keep_source"] == "env"


@pytest.mark.parametrize("kind", ["empty", "nonempty", "mode", "symlink"])
def test_existing_custody(run, tmp_path, kind):
    if kind != "empty":
        good = tmp_path / "good"
        good.mkdir(mode=0o700)
        assert run("--keep-failed-dir", str(good))[1]["kept_path"] == str(good)
    target = tmp_path / "custody"
    if kind == "symlink":
        real = tmp_path / "real"
        real.mkdir(mode=0o700)
        target.symlink_to(real)
    else:
        target.mkdir(mode=0o700)
        if kind == "nonempty":
            (target / "marker").write_text("synthetic")
        if kind == "mode":
            target.chmod(0o755)
    inode = target.lstat().st_ino
    code, status = run("--keep-failed-dir", str(target))
    assert code == 1
    if kind == "empty":
        assert status["kept_path"] == str(target)
        assert target.stat().st_ino == inode
    else:
        assert status is None


@pytest.mark.parametrize("code", [-9, 137])
def test_signal_and_caps(tmp_path, code):
    (tmp_path / "meter.json").write_text(
        json.dumps({"cap_hit": True, "cap_kind": "memory"})
    )
    cause = evo._failure_cause(tmp_path, code, None)
    assert (cause["signal"], cause["signal_name"]) == (9, "SIGKILL")
    assert (cause["cap_hit"], cause["cap_kind"]) == (True, "memory")
    (tmp_path / "meter.json").write_text(
        json.dumps({"cap_hit": False, "cap_kind": None})
    )
    assert evo._failure_cause(tmp_path, code, None)["cap_hit"] is False
    assert "cap_kind" not in evo._failure_cause(tmp_path, code, None)
    assert "signal_name" not in evo._failure_cause(tmp_path, -999, None)
    assert "signal" not in evo._failure_cause(tmp_path, 128, None)


@pytest.mark.parametrize(
    "meter",
    [
        "cap_hit",
        123,
        None,
        {"cap_hit": "secret", "cap_kind": {"path": "/private"}},
        {"cap_hit": 1, "cap_kind": "bad/path"},
    ],
)
def test_meter_rejects_untyped_values(tmp_path, meter):
    (tmp_path / "meter.json").write_text(json.dumps(meter))
    cause = evo._failure_cause(tmp_path, 1, None)
    assert "cap_hit" not in cause and "cap_kind" not in cause
    assert "signal" not in cause and "signal_name" not in cause


@pytest.mark.parametrize(
    "token", ["/super/secret_dir/patient_smith_file.parquet", "deadbea1b2c3d4e5"]
)
def test_mask_before_tail_cut(tmp_path, token):
    # The old 2048-byte seek begins inside the token.
    tail = "Z" * 2100 + " " + token + " " + "x" * (2048 - len(token) // 2)
    (tmp_path / "codex.stderr.log").write_text(tail)
    cause = evo._failure_cause(tmp_path, 0, None)
    assert token[len(token) // 2 + 1 :] not in cause["stderr_tail"]
    assert len(cause["stderr_tail"].encode()) <= 2048
    assert "signal" not in cause and "signal_name" not in cause


def test_partial_events_preserve_last_phase(tmp_path):
    (tmp_path / "events.jsonl").write_text(
        '{"type":"start"}\n{"type":"tool.call"}\n\n{"type":"partial'
    )
    assert evo._failure_cause(tmp_path, 1, None)["last_phase"] == "tool.call"


def test_mask_expansion_preserves_end_of_tail(tmp_path):
    (tmp_path / "codex.stderr.log").write_text("/a " * 18000 + "final_marker")
    tail = evo._failure_cause(tmp_path, 1, None)["stderr_tail"]
    assert tail.endswith("final_marker") and len(tail.encode()) <= 2048
