import json
import runpy
import sys
from types import SimpleNamespace

import pytest

from easyicu.pi_engine import receipts


def synthetic_fit(tool, args, ctx):
    estimate = {
        "id": f"{ctx.workspace.name}_logistic_1",
        "label": "Synthetic contrast",
        "measure": "odds ratio",
        "method": "logistic",
        "estimate": args.get("value", 1.5),
        "ci_low": 1.1,
        "ci_high": 2.0,
    }
    data = {"estimates": [estimate]}
    raw = ctx.workspace / "results/result_tables.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps(data), encoding="utf-8")
    return {"status": "ok", "data": data}


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("tools/pi_engine")
    monkeypatch.setattr(receipts, "dispatch_recorded", synthetic_fit)

    from deliverables_bridge import _write_analysis
    from gateway_pi import PiGateway

    tool = "pe_synthetic_fit"
    recorded = tmp_path / "recorded"
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    estimates = synthetic_fit(tool, {}, SimpleNamespace(workspace=recorded))["data"]["estimates"]
    sidecar = recorded / "workspace/code/pe_tool_replay.py"
    combined = recorded / "deliverables/analysis.py"

    def execute(*, combined_recipe, value=1.5):
        calls = [{"tool": tool, "arguments": {"value": value}, "estimates": estimates}]
        PiGateway.write_replay(SimpleNamespace(call_log=calls, source={}), sidecar)
        path = sidecar
        if combined_recipe:
            _write_analysis(recorded, sidecar, combined)
            path = combined
        monkeypatch.setattr(sys, "argv", [str(path), str(fresh)])
        runpy.run_path(str(path), run_name="__main__")

    return execute, fresh, estimates[0]["id"]


@pytest.mark.parametrize("combined_recipe", [False, True], ids=["standalone", "combined"])
def test_replay_deliverables_use_recorded_estimate_id(replay, combined_recipe):
    execute, fresh, recorded_id = replay
    execute(combined_recipe=combined_recipe)
    raw = json.loads((fresh / "results/result_tables.json").read_text(encoding="utf-8"))
    assert raw["estimates"][0]["id"] != recorded_id
    expected = json.loads((fresh / "deliverables/result_tables.json").read_text(encoding="utf-8"))
    assert list(expected["estimates"]) == [recorded_id]
    assert list(expected["intervals"]) == [recorded_id]


def test_replay_value_drift_is_reported_before_projection(replay):
    execute, fresh, recorded_id = replay
    with pytest.raises(SystemExit, match="estimate mismatch"):
        execute(combined_recipe=True, value=1.8)
    report = json.loads((fresh / "results/replay_deviation.json").read_text(encoding="utf-8"))
    assert report["estimates"][recorded_id]["passed"] is False
    assert report["calls"][0]["error"] == "replay_estimate_mismatch"
    assert not (fresh / "deliverables/result_tables.json").exists()
