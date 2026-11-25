import json
import subprocess
from pathlib import Path

import pytest

from tools.evo import edits, stub_round


def test_task_writer_records_snapshot(tmp_path):
    stub_round.write_task(tmp_path, "EVX01", snapshot_id="synthetic-evolve")
    task = json.loads((tmp_path / "engine/task.json").read_text())
    assert task["snapshot_id"] == "synthetic-evolve"
    assert "data_root" not in task


def test_task_writer_refuses_data_root_without_stub(tmp_path):
    with pytest.raises(ValueError):
        stub_round.write_task(
            tmp_path, "EVX01", snapshot_id="synthetic-evolve", data_root=tmp_path
        )
    assert not (tmp_path / "engine/task.json").exists()


def test_task_writer_accepts_stub_data_root(tmp_path):
    stub_round.write_task(
        tmp_path, "EVX01", snapshot_id="synthetic-evolve", stub=True, data_root=tmp_path
    )
    assert json.loads((tmp_path / "engine/task.json").read_text())["data_root"] == str(
        tmp_path
    )


@pytest.mark.parametrize("pre_ok,post_ok", [(True, True), (False, True), (True, False)])
def test_c198_hook_uses_cli_and_checks_locks(tmp_path, monkeypatch, pre_ok, post_ok):
    skills, task, out = (tmp_path / name for name in ("skills", "task", "out"))
    source = tmp_path / "source"
    source.mkdir()
    (source / "s.md").write_text("synthetic\n")
    edits.init_root(source, None, skills)
    tree = subprocess.check_output(
        ["git", "-C", str(skills), "rev-parse", "HEAD^{tree}"], text=True
    ).strip()
    stub_round.write_task(task, "EVX01", snapshot_id="synthetic-evolve", stub=True)
    launch = subprocess.Popen

    def fake_engine(command, **kwargs):
        if command[0] == "git":
            return launch(command, **kwargs)
        assert command[1:6] == ["-m", "easyicu.pi_engine.evo", "run", "--item", "EVX01"]
        options = dict(zip(command[6:-1:2], command[7:-1:2], strict=True))
        assert command[-1] == "--stub"
        assert options == {
            "--skills-dir": str(skills),
            "--task-dir": str(task / "engine"),
            "--out-dir": str(out),
        }
        out.mkdir()
        (out / "pre.lock").write_text(
            json.dumps({"skills": {"tree": tree if pre_ok else "other"}})
        )
        if post_ok:
            (out / "post.lock").write_text(
                json.dumps({"sha256": {"result.json": "synthetic"}})
            )
        return launch([command[0], "-c", "pass"], **kwargs)

    monkeypatch.setattr(stub_round.subprocess, "Popen", fake_engine)
    if pre_ok and post_ok:
        assert stub_round.run_engine("EVX01", skills, task, out, stub=True) == out
    else:
        with pytest.raises(edits.IntegrityError):
            stub_round.run_engine("EVX01", skills, task, out, stub=True)


def test_builtin_skill_and_rule_inventory(tmp_path):
    engine = Path(__file__).resolve().parents[2] / "src/easyicu/pi_engine"
    if not (engine / "evo.py").is_file():
        pytest.fail("C198 engine unavailable")
    skills = set((engine / "skills").glob("*.md"))
    rules = set((engine / "rules").glob("*.json"))
    assert skills and rules
    root = tmp_path / "builtins"
    edits.init_root(engine / "skills", engine / "rules", root)
    items = edits.inventory(root)
    assert {row["path"] for row in items} == {
        f"{source.parent.name}/{source.name}" for source in skills | rules
    }
    for source in rules:
        rule = source.read_bytes()
        edits._check(source, rule, rule)
