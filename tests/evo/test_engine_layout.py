import subprocess
import sys
from pathlib import Path

from tools.evo import stub_round


def test_engine_layout(tmp_path, monkeypatch):
    task, out = tmp_path / "task", tmp_path / "work/runs/attempt"
    stub_round.write_task(task, "EVX01", snapshot_id="synthetic")
    (task / "engine").mkdir(exist_ok=True)
    (task / "engine/prompt.md").write_text("Synthetic prompt")
    launch = subprocess.Popen

    def fake_engine(command, **kwargs):
        assert "--stub" not in command
        engine_task = Path(command[command.index("--task-dir") + 1])
        engine_out = Path(command[command.index("--out-dir") + 1])
        assert (engine_task / "task.json").is_file()
        assert (engine_task / "prompt.md").is_file()
        assert engine_out.parent.is_dir()
        engine_out.mkdir()
        (engine_out / "pre.lock").write_text('{"skills":{"tree":"synthetic"}}')
        (engine_out / "post.lock").write_text('{"sha256":{"result.json":"synthetic"}}')
        return launch([sys.executable, "-c", "pass"], **kwargs)

    monkeypatch.setattr(stub_round, "_git", lambda *_: "synthetic")
    monkeypatch.setattr(subprocess, "Popen", fake_engine)
    assert stub_round.run_engine("EVX01", tmp_path, task, out) == out
