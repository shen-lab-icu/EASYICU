"""Offline source-binding checks using disposable synthetic snapshots."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from easyicu.pi_engine import evo, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace
from easyicu.research_agent.canonical_json import canonical_sha256


def _write(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")


@dataclass
class Fixture:
    root: Path
    entry: dict
    study: dict

    def register(self):
        registry = self.root / "snapshots.json"
        _write(registry, [self.entry])
        registry.chmod(0o600)
        return registry

    def run(self, *, stub=False):
        task, skills, out = (self.root / part for part in ("task", "skills", "out"))
        assert evo.main(["init-skills", "--skills-dir", str(skills)]) == 0
        task.mkdir()
        (task / "prompt.md").write_text("Analyze the synthetic fixture.", encoding="utf-8")
        _write(task / "task.json", {"seed": 8, "studies": {"fixture": self.study}})
        rc = evo.main([
            "run", "--item", "fixture", "--task-dir", str(task), "--skills-dir", str(skills),
            "--out-dir", str(out), *(["--stub"] if stub else []),
        ])
        return rc, out

    def assert_refused(self, reason):
        rc, out = self.run()
        assert rc != 0
        assert json.loads((out / "status.json").read_bytes()) == {"status": "failed", "reason": reason}


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    snapshot = tmp_path / "private-snapshot"
    snapshot.mkdir()
    parquet = snapshot / "fixture.parquet"
    pd.DataFrame({"synthetic": [True] * 21}).to_parquet(parquet)
    entry = {
        "snapshot_id": "fixture-snapshot", "database": "miiv", "release": "fixture-release",
        "restriction": "fixture-restriction", "role": "evolve", "path": str(snapshot),
        "manifest": {parquet.name: hashlib.sha256(parquet.read_bytes()).hexdigest()},
    }
    study = {"snapshot_id": entry["snapshot_id"], "database": "miiv", "check_ids": []}
    built = Fixture(tmp_path, entry, study)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(built.register()))
    monkeypatch.setattr(evo.launcher(), "run_engine_pi", lambda *_args, **_kwargs: 1)
    return built


def test_unregistered_snapshot(fixture):
    fixture.study["snapshot_id"] = "unregistered"
    fixture.assert_refused("snapshot_unregistered")


def test_manifest_mismatch(fixture):
    parquet = Path(fixture.entry["path"]) / "fixture.parquet"
    data = parquet.read_bytes()
    parquet.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    fixture.assert_refused("snapshot_manifest_mismatch")


@pytest.mark.parametrize("role", ["held_out", "dev"])  # S2604: EVO binds evolve only
def test_held_out_snapshot(fixture, role):
    fixture.entry["role"] = role
    fixture.register()
    fixture.assert_refused("snapshot_role_refused")


@pytest.mark.parametrize("kind", ["mode", "symlink"])
def test_registry_file_refused(fixture, kind):
    path = fixture.root / "snapshots.json"
    if kind == "mode":
        path.chmod(0o644)
    else:
        real = path.rename(path.with_suffix(".real"))
        path.symlink_to(real)
    fixture.assert_refused("snapshot_registry_invalid")


def test_snapshot_database_mismatch(fixture):
    fixture.study["database"] = "eicu"
    fixture.assert_refused("snapshot_database_mismatch")


@pytest.mark.parametrize("directory", ["task", "skills", "out"])
def test_snapshot_path_overlap(fixture, directory):
    fixture.entry["path"] = str(fixture.root / directory)
    fixture.register()
    fixture.assert_refused("snapshot_path_refused")


def test_study_rejects_data_root(fixture):
    with pytest.raises(ValidationError) as error:
        evo.Study.model_validate({**fixture.study, "data_root": fixture.entry["path"]})
    assert any(
        issue["loc"] == ("data_root",) and issue["type"] == "extra_forbidden"
        for issue in error.value.errors()
    )


def test_hosted_refuses_evaluator_binding(tmp_path):
    workspace = EngineWorkspace(tmp_path, "synthetic", "synthetic")
    with pytest.raises(ValueError, match="evaluator_snapshot_hosted_refused"):
        workspace.create_run("synthetic", "synthetic", {"binding": "evaluator_snapshot"}, EngineConfig())
    assert not list(tmp_path.iterdir())


def test_evolve_binds_builds_rounded_aggregates_and_records_identity(fixture, monkeypatch):
    launch = evo.launcher()
    entry = fixture.entry
    snapshot = Path(entry["path"])
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _path: None)

    def select(_population, _database, source):
        assert source == snapshot
        frame = pd.read_parquet(source / "fixture.parquet")
        return frame.index.tolist(), {"synthetic_step": {"n": len(frame), "excluded": 3}}

    def load(column, _database, _source, id_col, stays):
        return pd.DataFrame({id_col: stays, column.key: True}), None

    monkeypatch.setattr(tools_data, "_select_stays", select)
    monkeypatch.setattr(tools_data, "_load_column", load)

    def run(_item, attempt, *, source_override, **_kwargs):
        assert source_override["binding"] == "evaluator_snapshot"
        assert source_override["snapshot_id"] == entry["snapshot_id"]
        (attempt / "private").mkdir()
        ctx = ToolContext("synthetic", "synthetic", attempt / "work", source_override, EngineConfig(engine="pi"),
                          attempt / "guard.jsonl", private_dir=attempt / "private")
        result = dispatch("pe_data_build_table", {"name": "fixture_table", "outcomes": ["death"]}, ctx)
        assert result["status"] == "ok", result.get("error_code")
        assert result["data"]["n_rows"] == 20
        assert result["data"]["cohort_flow"]["synthetic_step"]["excluded"] == "<10"
        assert str(snapshot) not in json.dumps(result)
        for rel in ("PROMPT.md", "stage.json"):
            assert str(snapshot) not in (attempt / rel).read_text(encoding="utf-8")
        parquet = snapshot / "fixture.parquet"
        original = parquet.read_bytes()
        parquet.write_bytes(original + b"\x00")
        denied = dispatch("pe_data_build_table", {"name": "changed_table", "outcomes": ["death"]}, ctx)
        assert denied["status"] == "error" and denied["files"] == []
        parquet.write_bytes(original)
        entry["role"] = "held_out"
        fixture.register()
        denied = dispatch("pe_data_build_table", {"name": "denied_table", "outcomes": ["death"]}, ctx)
        assert denied["status"] == "error"
        assert denied["files"] == []
        launch.write_run_receipt(attempt, {"engine_identity": launch.engine_identity(source=source_override)})
        dest = attempt / "work/deliverables"
        dest.mkdir(exist_ok=True)
        (dest / "analysis.py").write_text("# Synthetic fixture.\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(launch, "run_engine_pi", run)
    rc, out = fixture.run()
    assert rc == 0
    entry["role"] = "evolve"
    pre = json.loads((out / "pre.lock").read_bytes())
    assert pre["studies"]["fixture"] == {
        "snapshot_id": entry["snapshot_id"],
        "role": "evolve",
        "registry_entry_sha256": canonical_sha256(entry),
        "manifest_sha256": canonical_sha256(entry["manifest"]),
    }
    receipt = json.loads((out / "run_receipt.json").read_bytes())
    assert receipt["engine_identity"]["source_binding"] == {
        "kind": "evaluator_snapshot", "snapshot_id": entry["snapshot_id"],
    }
    assert str(snapshot) not in json.dumps(receipt)


def test_agent_cannot_change_source_binding(fixture, monkeypatch):
    def demo_lookup(_path):
        pytest.fail("An evaluator binding may only be checked against the registry.")

    monkeypatch.setattr(tools_data, "verified_public_demo_raw", demo_lookup)
    ctx = ToolContext("synthetic", "synthetic", fixture.root, {
        "database": "miiv", "path": fixture.entry["path"], "binding": "evaluator_snapshot",
        "snapshot_id": "unregistered",
    }, EngineConfig(engine="pi"), fixture.root / "guard.jsonl")
    params = {"name": "fixture_table", "outcomes": ["death"]}
    forged = dispatch("pe_data_build_table", {
        **params, "binding": "evaluator_snapshot", "snapshot_id": fixture.entry["snapshot_id"],
        "path": fixture.entry["path"],
    }, ctx)
    assert forged["error_code"] == "pe_invalid_arguments"
    assert ctx.source["snapshot_id"] == "unregistered"
    assert fixture.entry["path"] not in json.dumps(forged)
    denied = dispatch("pe_data_build_table", params, ctx)
    assert denied["status"] == "error"
    assert denied["summary"] == "A verified, bound analysis source is required."


def test_stub_needs_no_registry(fixture, monkeypatch):
    (fixture.root / "snapshots.json").unlink()
    launch = evo.launcher()

    def run(_item, attempt, *, source_override, **_kwargs):
        assert source_override["binding"] == "synthetic"
        assert Path(source_override["path"]).is_relative_to(attempt)
        dest = attempt / "work/deliverables"
        dest.mkdir(exist_ok=True)
        (dest / "analysis.py").write_text("# Synthetic fixture.\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(launch, "run_engine_pi", run)
    rc, _out = fixture.run(stub=True)
    assert rc == 0
