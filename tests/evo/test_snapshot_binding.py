import json
from unittest.mock import Mock, call

import pytest

from tools.evo import runner

CASES = """valid dev held_out registry_entry_sha256 empty invalid_input_directory invalid_input_member invalid_task_member
snapshot_registry_invalid snapshot_unregistered role_not_allowed snapshot_database_mismatch snapshot_sealed_path_refused
snapshot_path_refused snapshot_manifest_mismatch invalid_task evaluator_snapshot_hosted_refused unknown_refusal""".split()


@pytest.mark.parametrize("case", CASES)
def test_study_binding(tmp_path, monkeypatch, case):
    git = Mock(
        side_effect=lambda _, command, *args: (
            "" if command == "for-each-ref" else "tree"
        )
    )
    monkeypatch.setattr(runner, "_git", git)
    evolve = dict(role="evolve", registry_entry_sha256="r", manifest_sha256="m")
    studies = {db: dict(evolve, snapshot_id=db) for db in ("mimic", "eicu")}
    studies["eicu"]["role"] = case if case in ("dev", "held_out") else "evolve"
    studies["eicu"]["manifest_sha256"] = "" if case == "empty" else "m"
    studies["eicu"].pop(case, None)
    refused = case not in {"valid", "dev", "held_out", "registry_entry_sha256", "empty"}
    status = dict(status="failed" if refused else "ok", reason=case)
    (tmp_path / "pre.lock").write_text(json.dumps({"studies": studies}))
    (tmp_path / "status.json").write_text(json.dumps(status))
    run, hooks = Mock(return_value=tmp_path), Mock(return_value={})
    ledger = runner.Ledger(tmp_path / "ledger.jsonl")
    ledger.append = Mock(wraps=ledger.append)
    decision = Mock(query=hooks, public_queries=list)
    args = (tmp_path, ["EVX01"], run, *[hooks] * 4, Mock(), decision, tmp_path, ledger)
    runner.run_rounds(*args, audit=lambda _: {}, signed_manifest={})
    stop = ledger.append.call_args.kwargs
    assert stop["reason"] == ("no_eligible" if case == "valid" else "isolation")
    assert run.called and stop.get("engine_reason") == (case if refused else None)
    assert case == "valid" or not hooks.mock_calls
    assert case == "valid" or ledger.append.call_args_list == [
        call("run_started", round=1, attempt=1, item_id="EVX01"),
        call("stop", **stop),
    ]
    if case == "valid":
        assert ledger.append.call_args_list[1].kwargs["studies"] == studies
