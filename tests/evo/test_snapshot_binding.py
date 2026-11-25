import json
from unittest.mock import Mock

import pytest

from tools.evo import runner

CASES = """valid dev registry_entry_sha256 invalid_input_directory invalid_input_member invalid_task_member
snapshot_registry_invalid snapshot_unregistered role_not_allowed snapshot_database_mismatch snapshot_sealed_path_refused
snapshot_path_refused snapshot_manifest_mismatch invalid_task evaluator_snapshot_hosted_refused unknown_refusal""".split()


@pytest.mark.parametrize("case", CASES)
def test_study_binding(tmp_path, monkeypatch, case):
    monkeypatch.setattr(runner, "_git", lambda *_: "tree")
    evolve = dict(role="evolve", registry_entry_sha256="r", manifest_sha256="m")
    studies = {db: dict(evolve, snapshot_id=db) for db in ("mimic", "eicu")}
    studies["eicu"]["role"] = "dev" if case == "dev" else "evolve"
    studies["eicu"].pop(case, None)
    refused = case not in {"valid", "dev", "registry_entry_sha256"}
    status = dict(status="failed" if refused else "ok", reason=case)
    (tmp_path / "pre.lock").write_text(json.dumps({"studies": studies}))
    (tmp_path / "status.json").write_text(json.dumps(status))
    run, ledger = Mock(return_value=tmp_path), Mock()
    args = (tmp_path, ["EVX01"], run, lambda _: {}, *[Mock()] * 5, tmp_path, ledger)
    runner.run_rounds(*args, audit=lambda _: {}, signed_manifest={})
    stop = ledger.append.call_args.kwargs
    assert stop["reason"] == ("no_eligible" if case == "valid" else "isolation")
    assert run.called and stop.get("engine_reason") == (case if refused else None)
    if case == "valid":
        assert ledger.append.call_args_list[0].kwargs["studies"] == studies
