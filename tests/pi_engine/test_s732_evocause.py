"""Synthetic failure custody and stderr contracts."""

import json
import os
import subprocess
import sys

import pytest

from easyicu.pi_engine import evo


@pytest.fixture
def task(tmp_path):
    skills, root = tmp_path / "skills", tmp_path / "task"
    assert evo.main(["init-skills", "--skills-dir", str(skills)]) == 0
    root.mkdir()
    (root / "prompt.md").write_text("Synthetic task.")
    (root / "task.json").write_text(
        json.dumps(
            {
                "seed": 1,
                "studies": {
                    "alpha": {
                        "snapshot": "fixture",
                        "database": "miiv",
                        "data_root": None,
                        "check_ids": [],
                        "variable_ids": [],
                    }
                },
            }
        )
    )
    return skills, root


def args(task, out):
    skills, root = task
    return [
        "run",
        "--item",
        "synthetic",
        "--skills-dir",
        str(skills),
        "--task-dir",
        str(root),
        "--out-dir",
        str(out),
        "--stub",
    ]


def fail_attempt(_item, root, **_kwargs):
    (root / "meter.json").write_text(
        json.dumps({"exit_code": 7, "launch_error": "wall_clock"})
    )
    (root / "events.jsonl").write_text(
        '{"type":"start","payload":"SECRET"}\n{"type":"finish","payload":"SECRET"}\n'
    )
    (root / "codex.stderr.log").write_text("failure /fake/private 12345")
    return 7


def test_failure_cause_and_custody(task, tmp_path, monkeypatch):
    monkeypatch.setattr(evo.launcher(), "run_engine_pi", fail_attempt)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    out, kept = tmp_path / "out", tmp_path / "kept"
    assert evo.main(args(task, out) + ["--keep-failed-dir", str(kept)]) == 1
    status = json.loads((out / "status.json").read_text())
    assert status["reason"] == "engine_run_failed"
    assert status["cause"] == {
        "exit_code": 7,
        "launch_error": "wall_clock",
        "last_phase": "finish",
        "stderr_tail": "failure <path> #",
    }
    assert status["kept_path"] == str(kept)
    assert (kept / "0/meter.json").is_file() and (kept / "0/events.jsonl").is_file()
    assert not (kept / "skills").exists() and (kept.stat().st_mode & 0o777) == 0o700
    out2 = tmp_path / "out2"
    assert evo.main(args(task, out2)) == 1
    assert "kept_path" not in json.loads((out2 / "status.json").read_text())
    assert not list(tmp_path.glob("evo-*"))
    task_file = task[1] / "task.json"
    data = json.loads(task_file.read_text())
    data["studies"]["beta"] = data["studies"]["alpha"].copy()
    task_file.write_text(json.dumps(data))
    out3 = tmp_path / "out3"
    assert evo.main(args(task, out3)) == 1
    assert json.loads((out3 / "status.json").read_text())["cause"]["study"] == "alpha"


def test_generic_failure_custody(task, tmp_path, monkeypatch):
    def broken(_item, root, **_kwargs):
        (root / "marker").write_text("synthetic")
        raise RuntimeError("synthetic")

    monkeypatch.setattr(evo.launcher(), "run_engine_pi", broken)
    out, kept = tmp_path / "out", tmp_path / "kept"
    assert evo.main(args(task, out) + ["--keep-failed-dir", str(kept)]) == 1
    assert (
        json.loads((out / "status.json").read_text())["reason"]
        == "engine_infrastructure_failed"
    )
    assert (kept / "0/marker").exists()
    original_copy = evo.shutil.copytree

    def broken_copy(src, dst, **kwargs):
        if dst == tmp_path / "failed-copy":
            raise evo.shutil.Error("synthetic")
        return original_copy(src, dst, **kwargs)

    monkeypatch.setattr(evo.shutil, "copytree", broken_copy)
    out2 = tmp_path / "out2"
    assert (
        evo.main(
            args(task, out2) + ["--keep-failed-dir", str(tmp_path / "failed-copy")]
        )
        == 1
    )
    assert (
        json.loads((out2 / "status.json").read_text())["custody_error"] == "copy_failed"
    )


@pytest.mark.parametrize(
    "where", ["task", "skills", "existing", "nonprivate", "symlink"]
)
def test_invalid_custody(task, tmp_path, where, monkeypatch):
    (tmp_path / "link").symlink_to(tmp_path / "missing")
    private_root = evo.launcher().private_root
    monkeypatch.setattr(
        evo.launcher(),
        "private_root",
        lambda p: p != tmp_path / "nonprivate" and private_root(p),
    )
    destinations = {
        "task": task[1] / "child",
        "skills": task[0] / "child",
        "existing": tmp_path,
        "nonprivate": tmp_path / "nonprivate",
        "symlink": tmp_path / "link",
    }
    out = tmp_path / "out"
    assert (
        evo.main(args(task, out) + ["--keep-failed-dir", str(destinations[where])]) == 1
    )
    assert not out.exists()


def test_capture_stderr(task, tmp_path, monkeypatch):
    launch = evo.launcher()
    original = subprocess.Popen
    monkeypatch.setattr(launch, "leak_probe", lambda *a: True)
    monkeypatch.setattr(launch, "compute_leak_probe", lambda *a: True)

    def injected(command, *a, **kw):
        if (
            "/pi_engine/pi_runner.mjs" in command
            and kw.get("stdout") == subprocess.DEVNULL
        ):
            command = [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('synthetic diagnostic\\n'); sys.exit(7)",
            ]
        return original(command, *a, **kw)

    monkeypatch.setattr(launch.subprocess, "Popen", injected)
    out, kept = tmp_path / "out", tmp_path / "kept"
    assert evo.main(args(task, out) + ["--keep-failed-dir", str(kept)]) == 1
    assert (kept / "0/codex.stderr.log").read_text() == "synthetic diagnostic\n"
    assert (
        json.loads((out / "status.json").read_text())["cause"]["stderr_tail"]
        == "synthetic diagnostic"
    )
