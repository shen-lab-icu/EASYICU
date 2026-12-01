import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch


@pytest.mark.parametrize("count", [12, 15])
def test_publish_result_respects_configured_floor(tmp_path, count):
    (tmp_path / "tables").mkdir()
    config = EngineConfig(engine="pi", min_cell=15)
    ctx = ToolContext("session", "run", tmp_path, {}, config, tmp_path / "guard.jsonl")
    code = (
        "from pathlib import Path\n"
        "Path('results/aggregate.json').write_text('{}')\n"
        f"Path('results/groups.csv').write_text('group,n\\nalpha,{count}\\n')\n"
        'print(\'{"aggregates":{"alpha":{"n":20}}}\')'
    )
    result = dispatch("pe_sandbox_run_python", {"code": code}, ctx)
    published = sorted(path.name for path in (tmp_path / "results").rglob("*.*"))
    if count < 15:
        assert result["status"] == "error"
        assert result["error_code"] == "sandbox_artifact_blocked"
        assert result["guard"] == "blocked"
        assert result["data"] == {
            "artifact": "results/artifact-2",
            "reason": "small_cell",
        }
        assert published == [] and len(result["files"]) == 1
    else:
        assert result["status"] == "ok"
        assert published == ["aggregate.json", "groups.csv"]
