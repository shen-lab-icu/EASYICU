"""Run-private ownership and publication checks using synthetic aggregates."""

import json
from stat import S_IMODE

from easyicu.pi_engine import cancel, receipts, registry, tools_data, tools_replication
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.workspace import EngineWorkspace, run_directories
from easyicu.webserver.pi_copilot.service import PiCopilotService

NAME = "synthetic_flow"
FLOW = f"cohort_flow_{NAME}.json"
PUBLIC = [{"n_remaining": 30, "n_excluded": "<10"}]
EXACT = {"n_rows": 30}


def test_hosted_private_directory_is_excluded_from_run_listings(tmp_path):
    service = PiCopilotService(store_path=tmp_path / "copilot.json")
    service.workspace_root = tmp_path / "workspace"
    service.project_store.bind("project", "study")
    owner = EngineWorkspace(service.workspace_root, "project", "study")
    run = owner.create_run("session", "synthetic-run", {}, EngineConfig(engine="pi"))

    assert run.workspace.name == run.run_id
    assert run.workspace.parent.name == "runs"
    assert run.private_dir == run.workspace.parent / ".private" / run.run_id
    assert S_IMODE(run.private_dir.parent.stat().st_mode) == 0o700
    assert S_IMODE(run.private_dir.stat().st_mode) == 0o700
    assert cancel.pids_file(run.workspace) == run.workspace / "run_pids.jsonl"

    receipts.RunReceipt(run, {}, set()).finish("done")
    # Make the private parent look like a run to any listing that drops the
    # coordinate check. Its receipt is synthetic and should never be returned.
    hidden = run.private_dir.parent / receipts.RECEIPT_FILE
    hidden.parent.mkdir()
    hidden.write_text(
        json.dumps(
            {"run_id": ".private", "started": "", "ended": "", "status": "done"}
        ),
        encoding="utf-8",
    )
    listed = service.list_engine_runs("project")
    assert [entry["run_id"] for entry in listed] == [run.run_id]
    assert list(run_directories(service.workspace_root)) == [run.workspace]
    assert list(run_directories(service.workspace_root, run_id=".private")) == []
    assert service.engine_run_resource(run.run_id)[0] == run.workspace


def test_omitted_private_directory_only_writes_public_flow(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    relative = receipts.write_cohort_flow(work, NAME, PUBLIC, EXACT)

    assert relative == f"results/{FLOW}"
    assert json.loads((work / relative).read_bytes()) == PUBLIC
    assert list(tmp_path.rglob(FLOW)) == [work / relative]
    assert not (tmp_path / "private").exists()
    context = ToolContext(
        "session", "run", work, {}, EngineConfig(), work / "guard.jsonl"
    )
    assert context.private_dir is None


def test_replication_build_leaves_primary_private_flow_unchanged(tmp_path, monkeypatch):
    primary = EngineWorkspace(tmp_path, "project", "study").create_run(
        "session", "primary", {}, EngineConfig(engine="pi")
    )
    original = primary.private_dir / FLOW
    original.write_bytes(b'{"n_rows": 40}\n')
    before = original.read_bytes()
    effect = tools_replication._Effect(
        n=30, estimate=1.5, ci_low=1.2, ci_high=2.0, measure="OR"
    )
    locations = []
    evidence = {"path": f"tables/{NAME}.parquet", "definitions": [tools_data.definition_record(NAME, {})]}
    monkeypatch.setattr(tools_replication, "read_builder_definitions", lambda _: [evidence])
    monkeypatch.setattr(
        tools_replication, "bind_demo_source", lambda _: {"database": "fixture"}
    )
    monkeypatch.setattr(tools_replication, "_coverage", lambda *_: {})

    def dispatch(tool, arguments, target):
        if tool == "pe_methods_logistic":
            return {
                "status": "ok",
                "data": {
                    "estimates": [
                        {
                            "id": "logistic_1",
                            "label": NAME,
                            "supported": True,
                            **effect.model_dump(),
                        }
                    ]
                },
            }
        assert tool == "pe_data_build_table"
        filename = receipts.write_cohort_flow(
            target.workspace,
            arguments["name"],
            PUBLIC,
            EXACT,
            private_dir=target.private_dir,
        )
        assert (target.workspace / filename).is_file()
        assert target.private_dir is not None
        assert receipts.private_flow(target.private_dir, NAME) == EXACT
        locations.append((target.workspace, target.private_dir))
        return {
            "status": "ok",
            "data": evidence | {"n_rows": 30},
        }

    monkeypatch.setattr(registry, "dispatch", dispatch)
    report = tools_replication._replicate(
        "fixture",
        primary,
        {
            "table": {"name": NAME},
            "arguments": {"table_path": f"tables/{NAME}.parquet"},
            "tool": "pe_methods_logistic",
        },
        {"id": "logistic_1", "label": NAME},
        effect,
    )

    assert original.read_bytes() == before, (
        "replication changed the primary private receipt"
    )
    assert report.status == "replicated_estimate"
    [(work, private)] = locations
    assert private.parent == work.parent and private != work
    assert not work.parent.exists()
