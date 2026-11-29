"""Synthetic failure custody and stderr contracts."""

import json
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
    return [
        "run",
        "--item",
        "synthetic",
        "--skills-dir",
        str(task[0]),
        "--task-dir",
        str(task[1]),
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
        "error_class": "Refused",
        "reason": "engine_run_failed",
    }
    assert status["kept_path"] == str(kept)
    assert all(
        (kept / f"attempt/data/0/{name}").is_file()
        for name in ("meter.json", "events.jsonl")
    )
    assert not (kept / "skills").exists() and kept.stat().st_mode & 0o777 == 0o700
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
    assert (kept / "attempt/data/0/marker").exists()
    original_copy = evo.shutil.copytree

    def broken_copy(src, dst, **kwargs):
        if str(dst).endswith("/data"):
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
    launch, original = evo.launcher(), subprocess.Popen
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
    assert (
        kept / "attempt/data/0/codex.stderr.log"
    ).read_text() == "synthetic diagnostic\n"
    status = (out / "status.json").read_text()
    assert "synthetic diagnostic" not in status
    assert "stderr_tail" not in json.loads(status)["cause"]


@pytest.mark.parametrize("swap", ["symlink", "nonempty", "mode", "replaced"])
def test_custody_changed_during_run(task, tmp_path, monkeypatch, swap):
    kept, victim = tmp_path / "kept", tmp_path / "victim"
    kept.mkdir(mode=0o700)
    victim.mkdir(mode=0o700)

    def changed(_item, root, **_kwargs):
        (root / "marker").write_text("synthetic")
        if swap == "symlink":
            kept.rmdir()
            kept.symlink_to(victim)
        elif swap == "replaced":
            kept.rename(tmp_path / "original")
            kept.mkdir(mode=0o700)
        elif swap == "mode":
            kept.chmod(0o755)
        else:
            (kept / "intruder").write_text("synthetic")
        return 7

    monkeypatch.setattr(evo.launcher(), "run_engine_pi", changed)
    out = tmp_path / "out"
    assert evo.main(args(task, out) + ["--keep-failed-dir", str(kept)]) == 1
    status = json.loads((out / "status.json").read_text())
    assert status["reason"] == "engine_run_failed" and status["cause"]["exit_code"] == 7
    assert status["custody_error"] == "copy_failed" and "kept_path" not in status
    assert not (victim / "0/marker").exists()


def test_custody_exclusions_and_private_parents(task, tmp_path, monkeypatch):
    def failed(_item, root, **_kwargs):
        for name in ("bridge/gateway.sock", "pi_config/pi_skills/secret"):
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        return 7

    monkeypatch.setattr(evo.launcher(), "run_engine_pi", failed)
    out, kept = tmp_path / "out", tmp_path / "newparent/kept"
    assert evo.main(args(task, out) + ["--keep-failed-dir", str(kept)]) == 1
    assert kept.parent.stat().st_mode & 0o777 == 0o700
    assert kept.stat().st_mode & 0o777 == 0o700
    assert not list(kept.rglob("gateway.sock")) and not list(kept.rglob("pi_skills"))


@pytest.mark.parametrize("kind", ["nested_out", "ancestor_symlink"])
def test_custody_rejects_overlaps_and_symlink_ancestors(task, tmp_path, kind):
    out = tmp_path / "out"
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    kept = out / "child" if kind == "nested_out" else link / "child"
    assert evo.main(args(task, out) + ["--keep-failed-dir", str(kept)]) == 1
    assert not out.exists()


def test_custody_lstat_immediately_before_copy(task, tmp_path, monkeypatch):
    kept = tmp_path / "kept"
    kept.mkdir(mode=0o700)
    original = evo.os.lstat
    seen = []

    def checked(path, *a, **kw):
        if path == kept.name and kw.get("dir_fd") is not None:
            seen.append(True)
            (kept / "intruder").touch()
        return original(path, *a, **kw)

    monkeypatch.setattr(evo.os, "lstat", checked)
    monkeypatch.setattr(evo.launcher(), "run_engine_pi", fail_attempt)
    out = tmp_path / "out"
    assert evo.main(args(task, out) + ["--keep-failed-dir", str(kept)]) == 1
    status = json.loads((out / "status.json").read_text())
    assert seen and status["custody_error"] == "copy_failed"
    assert status["reason"] == "engine_run_failed" and status["cause"]["exit_code"] == 7


def test_custody_unexpected_copy_exception_preserves_cause(task, tmp_path, monkeypatch):
    monkeypatch.setattr(evo.launcher(), "run_engine_pi", fail_attempt)
    monkeypatch.setattr(
        evo,
        "_custody_copy",
        lambda *a: (_ for _ in ()).throw(RuntimeError("synthetic")),
    )
    out, kept = tmp_path / "out", tmp_path / "kept"
    assert evo.main(args(task, out) + ["--keep-failed-dir", str(kept)]) == 1
    status = json.loads((out / "status.json").read_text())
    assert status["reason"] == "engine_run_failed" and status["cause"]["exit_code"] == 7
    assert status["custody_error"] == "copy_failed"
