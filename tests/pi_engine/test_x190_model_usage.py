"""Run-scoped metering using synthetic provider accounting."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

from easyicu.pi_engine.workspace import atomic_write


def test_headless_receipts_meter_only_their_own_run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "tools/pi_engine")
    )
    launch = importlib.import_module("launch_pi")
    bridge = importlib.import_module("deliverables_bridge")
    budget_module = importlib.import_module("provider_budget")
    writer = SimpleNamespace(
        write_json=lambda path, body: atomic_write(path, json.dumps(body))
    )
    monkeypatch.setattr(bridge, "import_s2432", lambda _: writer)
    wrapper = tmp_path / "wrapper"
    atomic_write(wrapper / "meter.json", '{"usage":{"total_tokens":9999}}')

    def finalize(name, model, counts, *, complete=True):
        budget = budget_module.ProviderBudget("relay", model)
        reserved = budget.reserve(b"", 16)
        assert budget.settle(reserved, budget_module.ProviderUsage(*counts))
        run = wrapper / name
        receipt = dict(run_id=name, model=model, provider="relay", offline_stub=False)
        launch._write_metered_receipt(
            run, receipt, budget.receipt()["usage"], complete=complete
        )
        return json.loads((run / "work/receipts/run_receipt.json").read_bytes())

    fields = "input_tokens cached_input_tokens output_tokens estimated_cost_usd cost_reason_code".split()
    cases = (
        ("priced", "gpt-4o-mini", (4, 2, 1, 3), (7, 2, 3, 0.00000285, None)),
        ("unpriced", "mock", (8, 3, 0, 2), (11, 3, 2, None, "price_unavailable")),
        ("partial", "gpt-4o-mini", (4, 2, 1, 3), (7, 2, 3, None, "usage_unavailable")),
    )
    for name, model, counts, expected in cases:
        receipt = finalize(name, model, counts, complete=name != "partial")
        assert receipt["run_id"] == name
        assert receipt["model_usage"] == dict(zip(fields, expected)) | {
            "schema_version": "easyicu.pi-run-usage/1",
            "model": model,
        }
